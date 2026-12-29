import os
os.environ["FLAGS_use_mkldnn"] = "0"

import io
import json
import re
import time
from difflib import SequenceMatcher
import requests
import fitz  # PyMuPDF
from PIL import Image, ImageOps
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from typing import Optional
from paddleocr import PaddleOCR
from google import genai
from google.genai import types

load_dotenv()

app = FastAPI(title="TradeGuard AI OCR Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Disable doc orientation classification and UVDoc unwarping so OCR bounding boxes
# remain 1:1 pixel-aligned with the original document image/PDF coordinates.
# Enable return_word_box so merged "Label: Value" lines have exact word-level boxes.
ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    return_word_box=True,
    lang="en",
    enable_mkldnn=False,
)

gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


class ExtractRequest(BaseModel):
    fileUrl: str
    fileFormat: str = "PDF"


class OverlayItem(BaseModel):
    fieldValue: str
    bbox: dict


class ExportPdfRequest(BaseModel):
    fileUrl: str
    overlays: list[OverlayItem] = []


def _box_to_xyxy(box) -> tuple[float, float, float, float]:
    """Convert either [x1, y1, x2, y2] or 4-point polygon [[x, y], ...] to pixel xyxy."""
    if len(box) == 4 and not isinstance(box[0], (list, tuple, np.ndarray)):
        return float(box[0]), float(box[1]), float(box[2]), float(box[3])
    xs = [float(p[0]) for p in box]
    ys = [float(p[1]) for p in box]
    return min(xs), min(ys), max(xs), max(ys)


def _xyxy_to_pct_bbox(
    x1: float, y1: float, x2: float, y2: float, page_num: int, img_w: int, img_h: int
) -> dict:
    """Convert pixel xyxy coordinates into normalized percentage bbox dict."""
    x1 = max(0.0, min(float(img_w), x1))
    y1 = max(0.0, min(float(img_h), y1))
    x2 = max(x1, min(float(img_w), x2))
    y2 = max(y1, min(float(img_h), y2))
    return {
        "page": page_num,
        "x": round((x1 / img_w) * 100.0, 2),
        "y": round((y1 / img_h) * 100.0, 2),
        "w": round(((x2 - x1) / img_w) * 100.0, 2),
        "h": round(((y2 - y1) / img_h) * 100.0, 2),
    }


def _char_weight(ch: str) -> float:
    """Estimate relative visual width of characters for sub-word cropping."""
    if ch in " :;.,!|'`iIl1":
        return 0.45
    if ch in "mwMW":
        return 1.35
    if ch.isupper() or ch.isdigit():
        return 1.0
    return 0.82


def _slice_word_bbox(word_bbox: dict, full_text: str, start_c: int, end_c: int) -> dict:
    """Proportionally slice a single word's bbox horizontally for character span [start_c:end_c]."""
    if start_c <= 0 and end_c >= len(full_text):
        return dict(word_bbox)
    total_w = sum(_char_weight(c) for c in full_text)
    if total_w <= 0:
        return dict(word_bbox)
    prefix_w = sum(_char_weight(c) for c in full_text[:start_c])
    span_w = sum(_char_weight(c) for c in full_text[start_c:end_c])
    new_x = word_bbox["x"] + word_bbox["w"] * (prefix_w / total_w)
    new_w = max(word_bbox["w"] * (span_w / total_w), 0.15)
    return {
        "page": word_bbox["page"],
        "x": round(new_x, 2),
        "y": word_bbox["y"],
        "w": round(new_w, 2),
        "h": word_bbox["h"],
    }


def _build_word_entries(
    raw_text: str,
    line_bbox: dict,
    line_words: Optional[list],
    line_word_boxes: Optional[list],
    page_num: int,
    img_w: int,
    img_h: int,
) -> list[dict]:
    """Build ordered word entries with exact percentage bboxes for a single OCR line."""
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in raw_text)
    if (
        not has_cjk
        and line_words is not None
        and line_word_boxes is not None
        and len(line_words) > 0
        and len(line_words) == len(line_word_boxes)
    ):
        entries = []
        for w_txt, w_box in zip(line_words, line_word_boxes):
            w_str = str(w_txt)
            if not w_str:
                continue
            wx1, wy1, wx2, wy2 = _box_to_xyxy(w_box)
            wb = _xyxy_to_pct_bbox(wx1, wy1, wx2, wy2, page_num, img_w, img_h)
            entries.append({"text": w_str, "bbox": wb})
        if entries:
            return entries

    # Fallback: synthesize word entries proportionally from the line bbox
    parts = [p for p in re.split(r"(\s+)", raw_text) if p]
    if not parts:
        return [{"text": raw_text, "bbox": dict(line_bbox)}]
    entries = []
    pos = 0
    for part in parts:
        wb = _slice_word_bbox(line_bbox, raw_text, pos, pos + len(part))
        entries.append({"text": part, "bbox": wb})
        pos += len(part)
    return entries


def _split_segment_at_colon(word_entries: list[dict]) -> list[list[dict]]:
    """
    If a line segment looks like 'Label: Value' (e.g. 'PO Number: S7688888' or
    'Contact Number: +66803981403'), split it into [label_words, value_words] at
    the first label colon so Gemini receives separate label & value tokens.
    """
    full_str = "".join(e["text"] for e in word_entries)
    if ":" not in full_str:
        return [word_entries]

    # Locate the first colon that acts as a label delimiter (not a time like 9:27 or URL http://)
    running_prefix = ""
    for idx, entry in enumerate(word_entries):
        txt = entry["text"]
        for c_pos, ch in enumerate(txt):
            if ch != ":":
                continue
            before = (running_prefix + txt[:c_pos]).rstrip()
            after_in_word = txt[c_pos + 1 :]
            after_rest = "".join(e["text"] for e in word_entries[idx + 1 :])
            after = (after_in_word + after_rest).strip()

            # Must have alphabetic label text before ':', non-empty value after ':',
            # not end with a digit (avoids splitting times like 9:27:20), and not be a URL
            if (
                before
                and after
                and any(c.isalpha() for c in before)
                and not before[-1].isdigit()
                and not (after_in_word + after_rest).startswith("//")
            ):
                left_words = list(word_entries[:idx])
                left_piece = txt[: c_pos + 1]
                if left_piece:
                    left_words.append(
                        {
                            "text": left_piece,
                            "bbox": _slice_word_bbox(entry["bbox"], txt, 0, c_pos + 1),
                        }
                    )

                right_words = []
                # Preserve non-whitespace symbols right after ':' (e.g. '+' in ': +6680...', '$' in ': $100')
                stripped_after = after_in_word.lstrip()
                if stripped_after:
                    lead_ws = len(after_in_word) - len(stripped_after)
                    s_idx = c_pos + 1 + lead_ws
                    right_words.append(
                        {
                            "text": stripped_after,
                            "bbox": _slice_word_bbox(entry["bbox"], txt, s_idx, len(txt)),
                        }
                    )
                right_words.extend(word_entries[idx + 1 :])

                # Trim leading/trailing pure whitespace entries from each side
                while left_words and not left_words[-1]["text"].strip():
                    left_words.pop()
                while right_words and not right_words[0]["text"].strip():
                    right_words.pop(0)

                if left_words and right_words:
                    return [left_words, right_words]
        running_prefix += txt

    return [word_entries]


def _split_line_into_segments(word_entries: list[dict], line_bbox: dict) -> list[list[dict]]:
    """
    Split a single OCR line into distinct segments whenever there is:
    1. A wide horizontal tab/column gap (> 1.8x line height) between adjacent words, or
    2. A 'Label: Value' colon delimiter.
    """
    if not word_entries:
        return []

    line_h = max(line_bbox["h"], 0.5)
    # Approximate horizontal gap threshold in % of page width using visual line height ratio
    # (For typical A4/letter portrait pages, h% * 1.4 ~ 1.8x pixel line height in w%)
    gap_thresh_x = line_h * 1.4

    # First split by wide horizontal gaps between non-whitespace words
    gap_segments: list[list[dict]] = []
    curr_seg: list[dict] = []
    last_visible_x2: Optional[float] = None

    for entry in word_entries:
        is_ws = not entry["text"].strip()
        if not is_ws:
            x1 = entry["bbox"]["x"]
            if curr_seg and last_visible_x2 is not None and (x1 - last_visible_x2) > gap_thresh_x:
                while curr_seg and not curr_seg[-1]["text"].strip():
                    curr_seg.pop()
                if curr_seg:
                    gap_segments.append(curr_seg)
                curr_seg = [entry]
            else:
                curr_seg.append(entry)
            last_visible_x2 = entry["bbox"]["x"] + entry["bbox"]["w"]
        else:
            if curr_seg:
                curr_seg.append(entry)

    while curr_seg and not curr_seg[-1]["text"].strip():
        curr_seg.pop()
    if curr_seg:
        gap_segments.append(curr_seg)

    # Next split any 'Label: Value' segment at its label colon
    final_segments: list[list[dict]] = []
    for seg in gap_segments:
        final_segments.extend(_split_segment_at_colon(seg))

    return final_segments


def _compute_words_bbox(
    words: list[dict],
    line_bbox: Optional[dict] = None,
    snap_left: bool = False,
    snap_right: bool = False,
    prev_x2: Optional[float] = None,
    next_x1: Optional[float] = None,
) -> Optional[dict]:
    """Compute a tight union bbox across word entries with safe glyph-edge padding."""
    visible = [w for w in words if w.get("text", "").strip() and w.get("bbox")]
    if not visible:
        visible = [w for w in words if w.get("bbox")]
    if not visible:
        return None

    page = visible[0]["bbox"]["page"]
    same_page = [w for w in visible if w["bbox"]["page"] == page]

    x1 = min(w["bbox"]["x"] for w in same_page)
    y1 = min(w["bbox"]["y"] for w in same_page)
    x2 = max(w["bbox"]["x"] + w["bbox"]["w"] for w in same_page)
    y2 = max(w["bbox"]["y"] + w["bbox"]["h"] for w in same_page)

    line_h = line_bbox["h"] if line_bbox else max(y2 - y1, 0.5)
    small_pad_x = min(0.25, line_h * 0.14)

    if snap_left and line_bbox:
        x1 = min(x1, line_bbox["x"])
    elif prev_x2 is not None:
        gap = max(0.0, x1 - prev_x2)
        x1 = x1 - min(small_pad_x, gap * 0.35)
    else:
        x1 = max(0.0, x1 - small_pad_x * 0.5)

    if snap_right and line_bbox:
        x2 = max(x2, line_bbox["x"] + line_bbox["w"])
    elif next_x1 is not None:
        gap = max(0.0, next_x1 - x2)
        x2 = x2 + min(small_pad_x, gap * 0.35)
    else:
        x2 = min(100.0, x2 + small_pad_x * 0.5)

    x1 = max(0.0, min(100.0, x1))
    y1 = max(0.0, min(100.0, y1))
    x2 = max(x1, min(100.0, x2))
    y2 = max(y1, min(100.0, y2))

    return {
        "page": page,
        "x": round(x1, 2),
        "y": round(y1, 2),
        "w": round(max(x2 - x1, 0.3), 2),
        "h": round(max(y2 - y1, 0.3), 2),
    }


def collect_ocr_tokens(
    rec_texts: list,
    rec_boxes: list,
    page_num: int,
    img_w: int,
    img_h: int,
    start_id: int,
    text_words: Optional[list] = None,
    text_word_boxes: Optional[list] = None,
):
    """Extract normalized % bounding boxes with unique token IDs, word boxes, and spatially sorted lines."""
    tokens = []
    if not rec_texts:
        return [], [], start_id

    has_boxes = rec_boxes is not None and len(rec_boxes) == len(rec_texts)
    has_word_info = (
        text_words is not None
        and text_word_boxes is not None
        and len(text_words) == len(rec_texts)
        and len(text_word_boxes) == len(rec_texts)
    )
    items = []
    curr_id = start_id

    for idx, text in enumerate(rec_texts):
        raw_text = str(text)
        clean_text = raw_text.strip()
        if not clean_text:
            continue

        if has_boxes:
            x1, y1, x2, y2 = _box_to_xyxy(rec_boxes[idx])
            line_bbox = _xyxy_to_pct_bbox(x1, y1, x2, y2, page_num, img_w, img_h)
            word_entries = _build_word_entries(
                raw_text,
                line_bbox,
                text_words[idx] if has_word_info else None,
                text_word_boxes[idx] if has_word_info else None,
                page_num,
                img_w,
                img_h,
            )

            segments = _split_line_into_segments(word_entries, line_bbox)
            if not segments:
                segments = [word_entries]

            # Precompute visible boundaries for each segment so sub-token boxes stay crisp
            seg_bounds = []
            for seg in segments:
                vis = [w for w in seg if w["text"].strip()]
                if vis:
                    seg_bounds.append(
                        (
                            min(w["bbox"]["x"] for w in vis),
                            max(w["bbox"]["x"] + w["bbox"]["w"] for w in vis),
                        )
                    )
                else:
                    seg_bounds.append((line_bbox["x"], line_bbox["x"] + line_bbox["w"]))

            for seg_i, seg in enumerate(segments):
                seg_text = "".join(w["text"] for w in seg).strip()
                if not seg_text:
                    continue

                is_first_seg = seg_i == 0
                is_last_seg = seg_i == len(segments) - 1
                prev_seg_x2 = seg_bounds[seg_i - 1][1] if seg_i > 0 else None
                next_seg_x1 = seg_bounds[seg_i + 1][0] if seg_i + 1 < len(segments) else None

                seg_bbox = _compute_words_bbox(
                    seg,
                    line_bbox=line_bbox,
                    snap_left=is_first_seg,
                    snap_right=is_last_seg,
                    prev_x2=prev_seg_x2,
                    next_x1=next_seg_x1,
                ) or dict(line_bbox)

                # Attach per-word neighbor metadata for exact value-only cropping later
                enriched_words = []
                vis_indices = [k for k, w in enumerate(seg) if w["text"].strip()]
                for k, w in enumerate(seg):
                    w_prev_x2 = prev_seg_x2
                    for p in range(k - 1, -1, -1):
                        if seg[p]["text"].strip():
                            w_prev_x2 = seg[p]["bbox"]["x"] + seg[p]["bbox"]["w"]
                            break
                    w_next_x1 = next_seg_x1
                    for n in range(k + 1, len(seg)):
                        if seg[n]["text"].strip():
                            w_next_x1 = seg[n]["bbox"]["x"]
                            break
                    enriched_words.append(
                        {
                            "text": w["text"],
                            "bbox": w["bbox"],
                            "line_bbox": line_bbox,
                            "snap_left": is_first_seg and (not vis_indices or k == vis_indices[0]),
                            "snap_right": is_last_seg and (not vis_indices or k == vis_indices[-1]),
                            "prev_x2": w_prev_x2,
                            "next_x1": w_next_x1,
                        }
                    )

                tokens.append(
                    {
                        "id": curr_id,
                        "text": seg_text,
                        "bbox": seg_bbox,
                        "words": enriched_words,
                    }
                )
                y_center = (seg_bbox["y"] + seg_bbox["h"] / 2.0) * img_h / 100.0
                x_min = seg_bbox["x"] * img_w / 100.0
                height = max(1.0, seg_bbox["h"] * img_h / 100.0)
                items.append((y_center, x_min, height, f"[{curr_id}] {seg_text}"))
                curr_id += 1
        else:
            items.append((float(idx), 0.0, 10.0, clean_text))

    # Sort top-to-bottom, then group into visual rows left-to-right
    items.sort(key=lambda item: item[0])
    rows = []
    for item in items:
        y_center, x_min, height, text = item
        if not rows:
            rows.append([item])
        else:
            last_row_y = rows[-1][0][0]
            tolerance = max(height, rows[-1][0][2]) * 0.6
            if abs(y_center - last_row_y) <= tolerance:
                rows[-1].append(item)
            else:
                rows.append([item])

    formatted_lines = []
    for row in rows:
        row.sort(key=lambda item: item[1])
        formatted_lines.append("  |  ".join(item[3] for item in row))

    return formatted_lines, tokens, curr_id


def merge_bboxes(token_ids: list, token_map: dict) -> Optional[dict]:
    """Compute the exact union bounding box for the given OCR token IDs."""
    boxes = []
    for tid in token_ids or []:
        try:
            tok = token_map.get(int(tid))
            if tok and tok.get("bbox"):
                boxes.append(tok["bbox"])
        except (ValueError, TypeError):
            continue

    if not boxes:
        return None

    # Keep boxes on the same page as the first matched token
    page = boxes[0]["page"]
    same_page = [b for b in boxes if b["page"] == page]

    x1 = min(b["x"] for b in same_page)
    y1 = min(b["y"] for b in same_page)
    x2 = max(b["x"] + b["w"] for b in same_page)
    y2 = max(b["y"] + b["h"] for b in same_page)

    return {
        "page": page,
        "x": round(x1, 2),
        "y": round(y1, 2),
        "w": round(x2 - x1, 2),
        "h": round(y2 - y1, 2),
    }


def _sort_tokens_reading_order(tokens: list[dict]) -> list[dict]:
    """Sort tokens top-to-bottom in visual rows, left-to-right within each row."""
    if len(tokens) <= 1:
        return tokens
    ordered = sorted(tokens, key=lambda t: t["bbox"]["y"] + t["bbox"]["h"] / 2.0)
    rows: list[list[dict]] = []
    for tok in ordered:
        yc = tok["bbox"]["y"] + tok["bbox"]["h"] / 2.0
        if not rows:
            rows.append([tok])
        else:
            ref = rows[-1][0]["bbox"]
            ref_yc = ref["y"] + ref["h"] / 2.0
            tol = max(tok["bbox"]["h"], ref["h"]) * 0.65
            if abs(yc - ref_yc) <= tol:
                rows[-1].append(tok)
            else:
                rows.append([tok])
    result = []
    for row in rows:
        row.sort(key=lambda t: t["bbox"]["x"])
        result.extend(row)
    return result


def _bbox_from_char_span(
    word_items: list[dict], char_map: list[Optional[tuple[int, int]]], start_c: int, end_c: int
) -> Optional[dict]:
    """Build an exact union bbox from a character span [start_c:end_c] across flattened word_items."""
    selected: list[dict] = []
    seen_word_spans: dict[int, list[int]] = {}
    for ci in range(max(0, start_c), min(len(char_map), end_c)):
        ref = char_map[ci]
        if ref is None:
            continue
        w_idx, c_offset = ref
        if w_idx not in seen_word_spans:
            seen_word_spans[w_idx] = [c_offset, c_offset + 1]
        else:
            seen_word_spans[w_idx][0] = min(seen_word_spans[w_idx][0], c_offset)
            seen_word_spans[w_idx][1] = max(seen_word_spans[w_idx][1], c_offset + 1)

    if not seen_word_spans:
        return None

    sorted_w_indices = sorted(seen_word_spans.keys())
    for pos_i, w_idx in enumerate(sorted_w_indices):
        wi = word_items[w_idx]
        w_text = wi["text"]
        s_off, e_off = seen_word_spans[w_idx]
        if not w_text[s_off:e_off].strip():
            continue

        is_partial = s_off > 0 or e_off < len(w_text)
        wb = _slice_word_bbox(wi["bbox"], w_text, s_off, e_off) if is_partial else dict(wi["bbox"])

        line_bbox = wi.get("line_bbox")
        line_h = line_bbox["h"] if line_bbox else max(wb["h"], 0.5)
        small_pad_x = min(0.25, line_h * 0.14)

        x1 = wb["x"]
        x2 = wb["x"] + wb["w"]

        # Apply safe edge snapping/padding on the start and end of each matched line segment
        if not is_partial and wi.get("snap_left") and line_bbox:
            x1 = min(x1, line_bbox["x"])
        elif pos_i == 0 and not is_partial and wi.get("prev_x2") is not None:
            gap = max(0.0, x1 - wi["prev_x2"])
            x1 = x1 - min(small_pad_x, gap * 0.35)

        if not is_partial and wi.get("snap_right") and line_bbox:
            x2 = max(x2, line_bbox["x"] + line_bbox["w"])
        elif pos_i == len(sorted_w_indices) - 1 and not is_partial and wi.get("next_x1") is not None:
            gap = max(0.0, wi["next_x1"] - x2)
            x2 = x2 + min(small_pad_x, gap * 0.35)

        selected.append(
            {
                "page": wb["page"],
                "x": max(0.0, min(100.0, x1)),
                "y": wb["y"],
                "w": max(0.1, min(100.0, x2) - max(0.0, min(100.0, x1))),
                "h": wb["h"],
            }
        )

    if not selected:
        return None

    page = selected[0]["page"]
    same_page = [b for b in selected if b["page"] == page]
    rx1 = min(b["x"] for b in same_page)
    ry1 = min(b["y"] for b in same_page)
    rx2 = max(b["x"] + b["w"] for b in same_page)
    ry2 = max(b["y"] + b["h"] for b in same_page)

    return {
        "page": page,
        "x": round(rx1, 2),
        "y": round(ry1, 2),
        "w": round(max(rx2 - rx1, 0.3), 2),
        "h": round(max(ry2 - ry1, 0.3), 2),
    }


def _find_all_occurrences(haystack: str, needle: str) -> list[int]:
    if not needle:
        return []
    starts = []
    pos = 0
    while True:
        idx = haystack.find(needle, pos)
        if idx == -1:
            break
        starts.append(idx)
        pos = idx + 1
    return starts


def resolve_value_bbox(
    token_ids: list,
    token_map: dict,
    field_name: str,
    field_value: str,
) -> Optional[dict]:
    """
    Resolve an exact VALUE-ONLY bounding box across one or more OCR tokens.
    Guarantees that field labels (e.g. 'PO Number:') are excluded even if:
      - PaddleOCR merged 'Label: Value' into a single box, or
      - Gemini included both the label token ID and the value token ID in tokenIds, or
      - A multi-line value starts on the same line as its label.
    """
    tokens = []
    seen_ids = set()
    for tid in token_ids or []:
        try:
            int_tid = int(tid)
        except (ValueError, TypeError):
            continue
        if int_tid in seen_ids:
            continue
        tok = token_map.get(int_tid)
        if tok and tok.get("bbox"):
            seen_ids.add(int_tid)
            tokens.append(tok)

    if not tokens:
        return None

    page = tokens[0]["bbox"]["page"]
    tokens = [t for t in tokens if t["bbox"]["page"] == page]

    val = (field_value or "").strip()
    if not val:
        return merge_bboxes([t["id"] for t in tokens], token_map)

    tokens = _sort_tokens_reading_order(tokens)

    # Flatten all tokens into one ordered word stream + character-to-word mapping
    word_items: list[dict] = []
    full_chars: list[str] = []
    char_map: list[Optional[tuple[int, int]]] = []

    for tok_i, tok in enumerate(tokens):
        if tok_i > 0:
            full_chars.append(" ")
            char_map.append(None)
        tok_words = tok.get("words") or [
            {
                "text": tok.get("text", ""),
                "bbox": tok["bbox"],
                "line_bbox": tok["bbox"],
                "snap_left": True,
                "snap_right": True,
                "prev_x2": None,
                "next_x1": None,
            }
        ]
        for wi in tok_words:
            w_idx = len(word_items)
            word_items.append(wi)
            for c_off, ch in enumerate(wi["text"]):
                full_chars.append(ch)
                char_map.append((w_idx, c_off))

    full_text = "".join(full_chars)
    if not full_text.strip():
        return merge_bboxes([t["id"] for t in tokens], token_map)

    # Estimate where any leading label prefix ends (used to break ties if value repeats)
    label_alnum = re.sub(r"[^a-z0-9]", "", (field_name or "").lower())

    # --- Strategy A: Exact normalized (lowercase, collapsed whitespace) substring match ---
    norm_chars: list[str] = []
    norm_to_orig: list[int] = []
    prev_was_ws = True
    for orig_i, ch in enumerate(full_text):
        if ch.isspace():
            if not prev_was_ws:
                norm_chars.append(" ")
                norm_to_orig.append(orig_i)
                prev_was_ws = True
        else:
            norm_chars.append(ch.lower())
            norm_to_orig.append(orig_i)
            prev_was_ws = False
    if norm_chars and norm_chars[-1] == " ":
        norm_chars.pop()
        norm_to_orig.pop()

    norm_full = "".join(norm_chars)
    norm_val = re.sub(r"\s+", " ", val.lower()).strip()

    if norm_val and norm_val != norm_full:
        occ = _find_all_occurrences(norm_full, norm_val)
        if occ:
            # Prefer the last occurrence so a label preceding the value is never picked
            match_start = occ[-1]
            match_end = match_start + len(norm_val) - 1
            orig_start = norm_to_orig[match_start]
            orig_end = norm_to_orig[match_end] + 1
            res_bbox = _bbox_from_char_span(word_items, char_map, orig_start, orig_end)
            if res_bbox:
                return res_bbox
    elif norm_val == norm_full:
        res_bbox = _bbox_from_char_span(word_items, char_map, 0, len(full_text))
        if res_bbox:
            return res_bbox

    # --- Strategy B: Alphanumeric-only match (handles commas, spaces, punctuation differences) ---
    alnum_chars: list[str] = []
    alnum_to_orig: list[int] = []
    for orig_i, ch in enumerate(full_text):
        if ch.isalnum():
            alnum_chars.append(ch.lower())
            alnum_to_orig.append(orig_i)

    alnum_full = "".join(alnum_chars)
    alnum_val = re.sub(r"[^a-z0-9]", "", val.lower())

    if alnum_val and len(alnum_val) < len(alnum_full):
        occ = _find_all_occurrences(alnum_full, alnum_val)
        if occ:
            match_start = occ[-1]
            match_end = match_start + len(alnum_val) - 1
            orig_start = alnum_to_orig[match_start]
            orig_end = alnum_to_orig[match_end] + 1

            # Include leading sign/currency/bracket if field_value starts with it (e.g. '+66...', '$100')
            if val and not val[0].isalnum():
                k = orig_start - 1
                while k >= 0 and full_text[k].isspace():
                    k -= 1
                if k >= 0 and full_text[k] == val[0]:
                    orig_start = k
            # Include trailing punctuation if field_value ends with it (e.g. '%', ')')
            if val and not val[-1].isalnum():
                k = orig_end
                while k < len(full_text) and full_text[k].isspace():
                    k += 1
                if k < len(full_text) and full_text[k] == val[-1]:
                    orig_end = k + 1

            res_bbox = _bbox_from_char_span(word_items, char_map, orig_start, orig_end)
            if res_bbox:
                return res_bbox
    elif alnum_val and alnum_val == alnum_full:
        res_bbox = _bbox_from_char_span(word_items, char_map, 0, len(full_text))
        if res_bbox:
            return res_bbox

    # --- Strategy C: Label-prefix stripping fallback (handles OCR typos inside the value) ---
    if label_alnum and len(alnum_full) > len(label_alnum):
        prefix_alnum = alnum_full[: len(label_alnum)]
        sim = SequenceMatcher(None, prefix_alnum, label_alnum).ratio()
        if sim >= 0.78:
            after_label_orig = alnum_to_orig[len(label_alnum) - 1] + 1
            while after_label_orig < len(full_text) and full_text[after_label_orig] in " \t:.-|":
                after_label_orig += 1
            if after_label_orig < len(full_text):
                res_bbox = _bbox_from_char_span(word_items, char_map, after_label_orig, len(full_text))
                if res_bbox:
                    return res_bbox

    # Also check if there's a label colon whose left side resembles field_name
    colon_idx = full_text.find(":")
    if colon_idx != -1:
        left_part = full_text[:colon_idx].strip()
        right_part = full_text[colon_idx + 1 :].strip()
        left_alnum = re.sub(r"[^a-z0-9]", "", left_part.lower())
        if (
            left_alnum
            and right_part
            and label_alnum
            and SequenceMatcher(None, left_alnum, label_alnum).ratio() >= 0.65
        ):
            after_colon = colon_idx + 1
            while after_colon < len(full_text) and full_text[after_colon].isspace():
                after_colon += 1
            res_bbox = _bbox_from_char_span(word_items, char_map, after_colon, len(full_text))
            if res_bbox:
                return res_bbox

    # --- Strategy D: Fallback to full union of the selected tokens ---
    return merge_bboxes([t["id"] for t in tokens], token_map)

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]

def _call_gemini_with_retry(prompt: str, max_retries: int = 2):
    """Retry on transient 503/429 errors and fall back to another fast model if overloaded."""
    last_error = None
    for model_name in GEMINI_MODELS:
        for attempt in range(max_retries):
            try:
                return gemini_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
            except Exception as e:
                last_error = e
                err_str = str(e)
                is_transient = any(
                    code in err_str
                    for code in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "overloaded")
                )
                if not is_transient:
                    raise
                time.sleep(1.5 * (attempt + 1))
    raise last_error

def map_fields_with_gemini(raw_text: str, token_map: dict) -> list[dict]:
    if not raw_text.strip():
        return []

    prompt = f"""
You are a strict trade document data extraction engine for Commercial Invoices, Packing Lists, and Delivery Orders.
Each OCR text fragment below is prefixed with its exact token ID in brackets, like [12] INV-2026-001.

STRICT RULES:
1. USE EXACT DOCUMENT FIELD NAMES: Use the exact field label printed in the document. Strip only trailing colons (":").
2. EXTRACT 100% OF FIELDS: Include EVERY field present in the document. Do NOT skip, merge, or summarize anything.
3. BLANK VALUES = EMPTY STRING (""): If a field label appears on the document but its value is blank/empty, include it with "fieldValue": "". NEVER substitute "0", "0.00", "N/A", "-", or "None".
4. LINE ITEMS / TABLES: For every row in a goods/items table, use the exact column header prefixed with the row number (e.g. "Row 1 - <Exact Column Header>").
5. EXACT VALUE-ONLY TOKEN IDs: For each field, return "tokenIds" containing ONLY the integer ID(s) of the OCR fragment(s) that hold the fieldValue itself. NEVER include the token ID of the field label/name (for example, given "[10] PO Number:  |  [11] S7688888", return "tokenIds": [11], NOT [10, 11]). Only when fieldValue is completely blank (""), return the tokenId(s) of the field label instead.
6. DO NOT INVENT FIELDS.

Return ONLY a valid JSON object:
{{
  "fields": [
    {{ "fieldName": "Exact Document Field Label", "fieldValue": "Exact Value or empty string", "tokenIds": [12] }}
  ]
}}

Raw OCR Text with Token IDs:
{raw_text}
"""

    response = _call_gemini_with_retry(prompt)

    parsed = json.loads(response.text)
    raw_fields = parsed.get("fields", [])

    cleaned = []
    seen_names = {}
    for item in raw_fields:
        raw_name = str(item.get("fieldName") or "").strip().rstrip(":").strip()
        raw_val = item.get("fieldValue")
        value = "" if raw_val is None else str(raw_val).strip()
        if not raw_name:
            continue

        if raw_name in seen_names:
            seen_names[raw_name] += 1
            name = f"{raw_name} ({seen_names[raw_name]})"
        else:
            seen_names[raw_name] = 1
            name = raw_name

        token_ids = item.get("tokenIds", [])
        bbox = resolve_value_bbox(token_ids, token_map, raw_name, value)
        cleaned.append({"fieldName": name, "fieldValue": value, "bbox": bbox})

    return cleaned


@app.get("/preview-page")
def preview_page(fileUrl: str = Query(...), page: int = Query(1, ge=1)):
    """Render a PDF page (or image) as PNG so React can draw highlight & text overlays over it."""
    try:
        resp = requests.get(fileUrl, timeout=30)
        resp.raise_for_status()
        file_bytes = resp.content
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download file: {e}")

    if fileUrl.lower().endswith(".pdf") or file_bytes[:4] == b"%PDF":
        pdf = fitz.open(stream=file_bytes, filetype="pdf")
        page_idx = min(page - 1, len(pdf) - 1)
        pix = pdf[page_idx].get_pixmap(dpi=150)
        png_bytes = pix.tobytes("png")
        pdf.close()
        return Response(content=png_bytes, media_type="image/png")

    return Response(content=file_bytes, media_type="image/png")


@app.post("/export-pdf")
def export_edited_pdf(req: ExportPdfRequest):
    """Overlay edited field values onto the original document and return a downloadable/printable PDF."""
    try:
        resp = requests.get(req.fileUrl, timeout=30)
        resp.raise_for_status()
        file_bytes = resp.content
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download file: {e}")

    if req.fileUrl.lower().endswith(".pdf") or file_bytes[:4] == b"%PDF":
        pdf = fitz.open(stream=file_bytes, filetype="pdf")
    else:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB")
        pdf = fitz.open()
        page = pdf.new_page(width=img.width, height=img.height)
        img_buf = io.BytesIO()
        img.save(img_buf, format="PNG")
        page.insert_image(page.rect, stream=img_buf.getvalue())

    for overlay in req.overlays:
        bbox = overlay.bbox or {}
        page_num = int(bbox.get("page", 1))
        if page_num < 1 or page_num > len(pdf):
            continue

        page = pdf[page_num - 1]
        pw, ph = page.rect.width, page.rect.height

        x0 = (float(bbox.get("x", 0)) / 100.0) * pw
        y0 = (float(bbox.get("y", 0)) / 100.0) * ph
        x1 = ((float(bbox.get("x", 0)) + float(bbox.get("w", 0))) / 100.0) * pw
        y1 = ((float(bbox.get("y", 0)) + float(bbox.get("h", 0))) / 100.0) * ph

        rect = fitz.Rect(x0, y0, x1, y1)
        # Cover original text with a white box
        page.draw_rect(rect, color=(1, 1, 1), fill=(1, 1, 1))

        # Draw edited text inside the box
        fontsize = max(6.0, min(rect.height * 0.78, 14.0))
        baseline_y = y1 - (rect.height * 0.18)
        page.insert_text(
            fitz.Point(x0, baseline_y),
            overlay.fieldValue,
            fontsize=fontsize,
            color=(0, 0, 0),
        )

    out_bytes = pdf.tobytes()
    pdf.close()

    return Response(
        content=out_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="edited-document.pdf"'},
    )


@app.post("/extract")
def extract_document(req: ExtractRequest):
    try:
        resp = requests.get(req.fileUrl, timeout=30)
        resp.raise_for_status()
        file_bytes = resp.content
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download file: {e}")

    images = []
    if req.fileFormat.upper() == "PDF" or req.fileUrl.lower().endswith(".pdf") or file_bytes[:4] == b"%PDF":
        pdf = fitz.open(stream=file_bytes, filetype="pdf")
        for page in pdf:
            pix = page.get_pixmap(dpi=300)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            images.append(np.array(img))
        pdf.close()
    else:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB")
        images.append(np.array(img))

    extracted_pages = []
    token_map = {}
    next_id = 0

    for page_num, img_np in enumerate(images, start=1):
        img_h, img_w = img_np.shape[:2]
        results = ocr.predict(img_np)
        page_lines = []
        for res in results:
            rec_texts = res.get("rec_texts", []) if isinstance(res, dict) else getattr(res, "rec_texts", [])
            rec_boxes = res.get("rec_boxes", []) if isinstance(res, dict) else getattr(res, "rec_boxes", [])
            text_words = res.get("text_word", None) if isinstance(res, dict) else getattr(res, "text_word", None)
            text_word_boxes = (
                res.get("text_word_boxes", None)
                if isinstance(res, dict)
                else getattr(res, "text_word_boxes", None)
            )
            lines, tokens, next_id = collect_ocr_tokens(
                rec_texts,
                rec_boxes,
                page_num,
                img_w,
                img_h,
                next_id,
                text_words=text_words,
                text_word_boxes=text_word_boxes,
            )
            page_lines.extend(lines)
            for tok in tokens:
                token_map[tok["id"]] = tok

        if page_lines:
            extracted_pages.append(f"--- PAGE {page_num} ---\n" + "\n".join(page_lines))

    raw_text = "\n\n".join(extracted_pages)

    try:
        fields = map_fields_with_gemini(raw_text, token_map)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini extraction failed: {e}")

    return {
        "fields": fields,
        "totalPages": len(images),
        "rawText": raw_text,
    }