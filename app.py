"""
Advanced Table Recognition & JATS XML Generator
Detects table grid lines → crops cell interiors → OCR → JATS XML
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import base64
import html
import io
import os
import re
import shutil
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import logging
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from dotenv import load_dotenv
from PIL import Image
import pytesseract
from groq import Groq

APP_DIR = Path(__file__).parent
load_dotenv(APP_DIR / ".env")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _resolve_tesseract_candidate(candidate: Optional[str]) -> Optional[str]:
    """Resolve a Tesseract path from either an exe path or an install folder."""
    if not candidate:
        return None

    raw_value = str(candidate).strip().strip('"').strip("'")
    if not raw_value:
        return None

    path = Path(raw_value)
    if path.is_dir():
        path = path / ("tesseract.exe" if os.name == "nt" else "tesseract")

    return str(path) if path.exists() else None


def _configure_tesseract() -> Optional[str]:
    """Auto-detect the Tesseract executable on Windows/Linux/macOS."""
    candidates: List[str] = []

    env_cmd = os.getenv("TESSERACT_CMD")
    env_path = os.getenv("TESSERACT_PATH")
    if env_cmd:
        candidates.append(env_cmd)
    if env_path:
        candidates.append(env_path)

    which_cmd = shutil.which("tesseract")
    if which_cmd:
        candidates.append(which_cmd)

    if os.name == "nt":
        candidates.extend([
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ])

    for candidate in candidates:
        resolved = _resolve_tesseract_candidate(candidate)
        if resolved:
            pytesseract.pytesseract.tesseract_cmd = resolved
            return resolved

    return None


TESSERACT_CMD = _configure_tesseract()
GROQ_VISION_MODEL = os.getenv(
    "GROQ_VISION_MODEL",
    "meta-llama/llama-4-scout-17b-16e-instruct",
)


def ensure_tesseract_available() -> None:
    """Raise a clear API error instead of silently returning blank cells."""
    _configure_tesseract()
    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                "Local OCR requires Tesseract OCR, but it was not found on this system. "
                "Install Tesseract and set the TESSERACT_CMD/TESSERACT_PATH environment variable, "
                "or use Groq Vision with an API key."
            ),
        ) from exc


HEX_COLOR_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")
VALID_BORDER_SIDES = ("top", "right", "bottom", "left")


def normalize_text(value: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (value or "").strip())


def normalize_hex_color(value: Optional[str]) -> Optional[str]:
    """Normalize a hex color string to lowercase #rrggbb."""
    if not value:
        return None

    raw = str(value).strip()
    if not raw:
        return None

    if not raw.startswith("#"):
        raw = f"#{raw}"

    return raw.lower() if HEX_COLOR_RE.fullmatch(raw) else None


def normalize_border_sides(value: Optional[str]) -> List[str]:
    """Normalize a comma/space-separated border side list."""
    if not value:
        return []

    seen = set()
    normalized: List[str] = []
    for raw_item in re.split(r"[,\s]+", str(value).strip()):
        item = raw_item.strip().lower()
        item = item.replace("border-", "")
        if item in VALID_BORDER_SIDES and item not in seen:
            normalized.append(item)
            seen.add(item)

    return normalized


def detect_background_color(cell_img: np.ndarray) -> Tuple[Optional[str], float]:
    """Estimate the dominant non-white background color of a cell image."""
    if cell_img is None or cell_img.size == 0:
        return None, 0.0

    rgb = cv2.cvtColor(cell_img, cv2.COLOR_BGR2RGB) \
          if len(cell_img.shape) == 3 else cv2.cvtColor(cell_img, cv2.COLOR_GRAY2RGB)

    height, width = rgb.shape[:2]
    edge_pad_y = max(2, min(height // 6, 12))
    edge_pad_x = max(2, min(width // 8, 12))
    edge_pixels = np.concatenate([
        rgb[:edge_pad_y, :, :].reshape(-1, 3),
        rgb[max(height - edge_pad_y, 0):, :, :].reshape(-1, 3),
        rgb[:, :edge_pad_x, :].reshape(-1, 3),
        rgb[:, max(width - edge_pad_x, 0):, :].reshape(-1, 3),
    ]).astype(np.float32)

    pixels = edge_pixels if edge_pixels.size else rgb.reshape(-1, 3).astype(np.float32)
    brightness = np.mean(pixels, axis=1)
    bright_threshold = np.percentile(brightness, 70)
    background_pixels = pixels[brightness >= bright_threshold]
    if background_pixels.size == 0:
        background_pixels = pixels

    median_color = np.median(background_pixels, axis=0)
    distance_from_white = float(
        np.linalg.norm(median_color - np.array([255, 255, 255], dtype=np.float32))
    )
    clustered_fraction = float(
        np.mean(np.linalg.norm(background_pixels - median_color, axis=1) < 30.0)
    )

    hex_color = "#{:02x}{:02x}{:02x}".format(
        *np.clip(np.round(median_color), 0, 255).astype(int)
    )
    confidence = min(
        1.0,
        0.55 * clustered_fraction + 0.45 * min(distance_from_white / 80.0, 1.0),
    )

    if distance_from_white < 10.0 or clustered_fraction < 0.12:
        return None, confidence

    return hex_color, confidence


def summarize_detected_colors(cells: List[Dict]) -> List[Dict]:
    """Return unique detected fill colors and their frequency."""
    summary: Dict[str, int] = {}
    for cell in cells:
        color = normalize_hex_color(cell.get("bg_color"))
        if color:
            summary[color] = summary.get(color, 0) + 1

    return [
        {"color": color, "count": count}
        for color, count in sorted(summary.items(), key=lambda item: (-item[1], item[0]))
    ]


def detect_table_fill_colors(image_bytes: bytes) -> List[Dict]:
    """Best-effort detection of table fill colors directly from the uploaded image."""
    try:
        img_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        detector = LinePositionDetector()
        cells, _, _ = detector.detect(img_cv)
        if not cells:
            return []

        for cell in cells:
            bg_color, bg_confidence = detect_background_color(cell.get("image"))
            cell["bg_color"] = bg_color if bg_confidence >= 0.18 else None

        return summarize_detected_colors(cells)
    except Exception as exc:
        logger.warning("Could not auto-detect table fill colors: %s", exc)
        return []


def extract_xml_background_colors(xml: str) -> List[Dict]:
    """Read background-color hex codes already present in an XML string."""
    matches = re.findall(
        r"background-color\s*:\s*(#[0-9a-fA-F]{6})",
        xml or "",
        flags=re.IGNORECASE,
    )

    summary: Dict[str, int] = {}
    for color in matches:
        normalized = normalize_hex_color(color)
        if normalized:
            summary[normalized] = summary.get(normalized, 0) + 1

    return [
        {"color": color, "count": count}
        for color, count in sorted(summary.items(), key=lambda item: (-item[1], item[0]))
    ]


def _sanitize_xml_for_parser(xml: str) -> str:
    cleaned = (xml or "").replace("&nbsp;", " ")
    return re.sub(r"\bxlink:href\b", "xlink_href", cleaned)


def analyze_xml_table_shape(xml: str) -> Dict[str, object]:
    try:
        root = ET.fromstring(_sanitize_xml_for_parser(xml))
    except Exception:
        return {
            "thead_rows": 0,
            "tbody_rows": 0,
            "max_cols": 0,
            "first_col_values": [],
            "second_col_values": [],
            "third_col_values": [],
        }

    table = root.find("table")
    if table is None:
        return {
            "thead_rows": 0,
            "tbody_rows": 0,
            "max_cols": 0,
            "first_col_values": [],
            "second_col_values": [],
            "third_col_values": [],
        }

    def iter_rows(section_name: str) -> List[ET.Element]:
        section = table.find(section_name)
        return list(section.findall("tr")) if section is not None else []

    thead_rows = iter_rows("thead")
    tbody_rows = iter_rows("tbody")

    def row_cells(row: ET.Element) -> List[ET.Element]:
        return [cell for cell in list(row) if cell.tag in {"th", "td"}]

    max_cols = 0
    first_col_values: List[str] = []
    second_col_values: List[str] = []
    third_col_values: List[str] = []
    for row in tbody_rows:
        cells = row_cells(row)
        max_cols = max(max_cols, len(cells))
        if cells:
            first_col_values.append(normalize_text("".join(cells[0].itertext())))
        if len(cells) > 1:
            second_col_values.append(normalize_text("".join(cells[1].itertext())))
        if len(cells) > 2:
            third_col_values.append(normalize_text("".join(cells[2].itertext())))

    return {
        "thead_rows": len(thead_rows),
        "tbody_rows": len(tbody_rows),
        "max_cols": max_cols,
        "first_col_values": first_col_values,
        "second_col_values": second_col_values,
        "third_col_values": third_col_values,
    }


def detect_table_layout(image_bytes: bytes) -> Dict[str, int]:
    try:
        img_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        detector = LinePositionDetector()
        _, rows, cols = detector.detect(img_cv)
        return {"rows": int(rows), "cols": int(cols)}
    except Exception as exc:
        logger.warning("Could not detect table layout hints: %s", exc)
        return {"rows": 0, "cols": 0}


def should_repair_oversplit_xml(xml: str, layout_rows: int, layout_cols: int) -> bool:
    shape = analyze_xml_table_shape(xml)
    tbody_rows = int(shape.get("tbody_rows", 0) or 0)
    max_cols = int(shape.get("max_cols", 0) or 0)
    first_col_values = [item for item in shape.get("first_col_values", []) if item]

    if layout_cols and max_cols and max_cols != layout_cols:
        return True

    if layout_rows and tbody_rows > max(layout_rows + 1, int(layout_rows * 1.5)):
        return True

    duplicate_ratio = 0.0
    if first_col_values:
        duplicate_ratio = 1.0 - (len(set(first_col_values)) / max(len(first_col_values), 1))

    return tbody_rows >= 12 and duplicate_ratio >= 0.25


def should_repair_multiline_body(xml: str, layout_rows: int, layout_cols: int) -> bool:
    shape = analyze_xml_table_shape(xml)
    tbody_rows = int(shape.get("tbody_rows", 0) or 0)
    first_col_values = [item for item in shape.get("first_col_values", []) if item]
    third_col_values = [item for item in shape.get("third_col_values", []) if item]

    if layout_cols != 3 or layout_rows < 8:
        return False

    if tbody_rows != max(layout_rows - 1, 0):
        return False

    if not first_col_values or not third_col_values:
        return False

    id_like_rows = sum(1 for value in first_col_values if re.fullmatch(r"[A-Za-z]+\d+", value))
    numbered_statement_rows = sum(
        1 for value in third_col_values
        if len(re.findall(r"\b\d+-\d+\.", value)) >= 2
    )
    explicit_break_rows = sum(
        1 for value in third_col_values
        if "<break/>" in value.lower() or "<br/>" in value.lower()
    )

    return (
        id_like_rows >= max(3, int(len(first_col_values) * 0.7))
        and (numbered_statement_rows >= max(3, int(len(third_col_values) * 0.4)) or explicit_break_rows >= 1)
    )


def should_repair_first_row_spillover(xml: str, layout_rows: int, layout_cols: int) -> bool:
    if layout_cols != 3 or layout_rows < 8:
        return False

    shape = analyze_xml_table_shape(xml)
    third_col_values = [item for item in shape.get("third_col_values", []) if item]
    if len(third_col_values) < 2:
        return False

    first_count = len(re.findall(r"\b\d+-\d+\.", third_col_values[0]))
    second_count = len(re.findall(r"\b\d+-\d+\.", third_col_values[1]))

    return first_count <= 1 and second_count >= 3


def _replace_tag_preserve_attrs(fragment: str, old_tag: str, new_tag: str) -> str:
    """Rename XML tags while keeping their attributes unchanged."""
    fragment = re.sub(
        rf"<\s*{old_tag}(\b[^>]*)>",
        rf"<{new_tag}\1>",
        fragment,
        flags=re.IGNORECASE,
    )
    fragment = re.sub(
        rf"<\s*/\s*{old_tag}\s*>",
        f"</{new_tag}>",
        fragment,
        flags=re.IGNORECASE,
    )
    return fragment


def _compose_style_string(existing_style: str, updates: Dict[str, str]) -> str:
    """Merge CSS declarations while preserving existing order where possible."""
    style_map: Dict[str, str] = {}
    ordered_keys: List[str] = []

    for chunk in (existing_style or "").split(";"):
        if ":" not in chunk:
            continue
        key, value = chunk.split(":", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            continue
        if key not in style_map:
            ordered_keys.append(key)
        style_map[key] = value

    for key, value in updates.items():
        key = str(key).strip()
        value = str(value).strip()
        if not key or not value:
            continue
        if key not in style_map:
            ordered_keys.append(key)
        style_map[key] = value

    rendered = "; ".join(
        f"{key}:{style_map[key]}" for key in ordered_keys if style_map.get(key)
    )
    return f"{rendered};" if rendered else ""


def _merge_style_attribute(attrs: str, updates: Dict[str, str]) -> str:
    """Insert or update a style attribute with the given CSS declarations."""
    attrs = attrs or ""
    style_match = re.search(r'style\s*=\s*"([^"]*)"', attrs, flags=re.IGNORECASE)
    merged_style = _compose_style_string(
        style_match.group(1) if style_match else "",
        updates,
    )
    if not merged_style:
        return attrs

    if style_match:
        return re.sub(
            r'style\s*=\s*"([^"]*)"',
            f'style="{merged_style}"',
            attrs,
            count=1,
            flags=re.IGNORECASE,
        )

    trimmed = attrs.rstrip()
    if not trimmed:
        return f' style="{merged_style}"'

    if not trimmed.startswith(" "):
        trimmed = f" {trimmed.lstrip()}"

    return f'{trimmed} style="{merged_style}"'


def _build_border_style_updates(border_sides: Optional[str], border_style_value: str) -> Dict[str, str]:
    """Build CSS declarations for the requested table borders."""
    sides = normalize_border_sides(border_sides)
    style_value = (border_style_value or "solid windowtext 1.0pt").strip() or "solid windowtext 1.0pt"
    return {f"border-{side}": style_value for side in sides}


def _merge_background_style(attrs: str, color: str) -> str:
    """Insert or update a background-color declaration in an attribute string."""
    return _merge_style_attribute(attrs, {"background-color": color})


def _set_or_insert_tag_content(xml: str, tag: str, content: str, indent: str = "    ") -> str:
    escaped = html.escape(content or "")
    pattern = rf"<{tag}\b[^>]*>.*?</{tag}>"
    replacement = f"{indent}<{tag}>{escaped}</{tag}>"
    if re.search(pattern, xml, flags=re.IGNORECASE | re.DOTALL):
        return re.sub(pattern, replacement, xml, count=1, flags=re.IGNORECASE | re.DOTALL)

    insert_after = re.search(r"<table-wrap\b[^>]*>", xml, flags=re.IGNORECASE)
    if not insert_after:
        return xml
    return (
        xml[:insert_after.end()]
        + "\n"
        + replacement
        + xml[insert_after.end():]
    )


def _set_or_insert_caption_title(xml: str, caption: str, indent: str = "    ") -> str:
    escaped = html.escape(caption or "")
    caption_block = (
        f"{indent}<caption>\n"
        f"{indent}    <title>{escaped}</title>\n"
        f"{indent}</caption>"
    )
    pattern = r"<caption\b[^>]*>.*?</caption>"
    if re.search(pattern, xml, flags=re.IGNORECASE | re.DOTALL):
        return re.sub(pattern, caption_block, xml, count=1, flags=re.IGNORECASE | re.DOTALL)

    label_match = re.search(r"<label\b[^>]*>.*?</label>", xml, flags=re.IGNORECASE | re.DOTALL)
    if label_match:
        return xml[:label_match.end()] + "\n" + caption_block + xml[label_match.end():]

    insert_after = re.search(r"<table-wrap\b[^>]*>", xml, flags=re.IGNORECASE)
    if not insert_after:
        return xml
    return (
        xml[:insert_after.end()]
        + "\n"
        + caption_block
        + xml[insert_after.end():]
    )


def _normalize_table_wrap_tag(xml: str, table_num: Optional[int]) -> str:
    if table_num is None:
        return xml

    replacement = f'<table-wrap id="T{table_num}" position="float">'
    pattern = r"<table-wrap\b[^>]*>"
    if re.search(pattern, xml, flags=re.IGNORECASE):
        return re.sub(pattern, replacement, xml, count=1, flags=re.IGNORECASE)
    return xml


def _normalize_table_wrap_foot(xml: str, table_num: Optional[int]) -> str:
    if table_num is None:
        return xml

    default_block = (
        "    <table-wrap-foot>\n"
        f'        <fn id="T{table_num}FN1">\n'
        "            <p></p>\n"
        "        </fn>\n"
        "    </table-wrap-foot>"
    )

    foot_pattern = r"<table-wrap-foot\b.*?</table-wrap-foot>"
    fn_pattern = r"<fn\b[^>]*>.*?</fn>"

    def normalize_fn_block(match: re.Match) -> str:
        foot_block = match.group(0)
        fn_matches = re.findall(fn_pattern, foot_block, flags=re.IGNORECASE | re.DOTALL)
        if not fn_matches:
            return default_block

        normalized_fns: List[str] = []
        for index, fn_block in enumerate(fn_matches, start=1):
            normalized_fn = re.sub(
                r"<fn\b[^>]*>",
                f'<fn id="T{table_num}FN{index}">',
                fn_block,
                count=1,
                flags=re.IGNORECASE,
            )
            if not re.search(r"<p\b[^>]*>.*?</p>", normalized_fn, flags=re.IGNORECASE | re.DOTALL):
                inner = re.sub(r"^<fn\b[^>]*>|</fn>$", "", normalized_fn, flags=re.IGNORECASE | re.DOTALL).strip()
                normalized_fn = (
                    f'<fn id="T{table_num}FN{index}">\n'
                    f'            <p>{inner}</p>\n'
                    "        </fn>"
                )
            normalized_fns.append(normalized_fn)

        return "    <table-wrap-foot>\n        " + "\n        ".join(normalized_fns) + "\n    </table-wrap-foot>"

    if re.search(foot_pattern, xml, flags=re.IGNORECASE | re.DOTALL):
        return re.sub(
            foot_pattern,
            normalize_fn_block,
            xml,
            count=1,
            flags=re.IGNORECASE | re.DOTALL,
        )

    close_match = re.search(r"</table-wrap>\s*$", xml, flags=re.IGNORECASE)
    if not close_match:
        return xml
    return xml[:close_match.start()] + default_block + "\n" + xml[close_match.start():]


def normalize_generated_jats_xml(
    xml: str,
    include_styles: bool = False,
    style_target: str = "auto",
    override_bg_color: Optional[str] = None,
    fallback_colors: Optional[List[Dict]] = None,
    border_sides: Optional[str] = None,
    border_style_value: str = "solid windowtext 1.0pt",
    expected_label: Optional[str] = None,
    expected_caption: Optional[str] = None,
    expected_table_num: Optional[int] = None,
) -> str:
    """Normalize model output to strict JATS-like table tags and styling."""
    cleaned = (xml or "").replace("```xml", "").replace("```", "").strip()
    if not cleaned:
        return cleaned

    style_target = style_target if style_target in {"auto", "tr", "td"} else "auto"
    override_color = normalize_hex_color(override_bg_color)
    fallback_colors = fallback_colors or []
    border_updates = _build_border_style_updates(border_sides, border_style_value)

    def convert_section(match: re.Match, cell_tag: str) -> str:
        block = match.group(0)
        block = _replace_tag_preserve_attrs(block, "row", "tr")
        block = _replace_tag_preserve_attrs(block, "entry", cell_tag)
        if cell_tag == "th":
            block = _replace_tag_preserve_attrs(block, "td", "th")
        else:
            block = _replace_tag_preserve_attrs(block, "th", "td")
        return block

    cleaned = re.sub(
        r"<thead\b.*?</thead>",
        lambda m: convert_section(m, "th"),
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(
        r"<tbody\b.*?</tbody>",
        lambda m: convert_section(m, "td"),
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = _replace_tag_preserve_attrs(cleaned, "row", "tr")
    cleaned = _replace_tag_preserve_attrs(cleaned, "entry", "td")
    cleaned = _replace_tag_preserve_attrs(cleaned, "br", "break")
    cleaned = _normalize_table_wrap_tag(cleaned, expected_table_num)

    if re.search(r"<table(?!-)\b", cleaned, flags=re.IGNORECASE):
        cleaned = re.sub(
            r"<table(?!-)\b[^>]*>",
            '<table frame="hsides" rules="all" width="100%">',
            cleaned,
            count=1,
            flags=re.IGNORECASE,
        )

    preferred_color = override_color
    if not preferred_color:
        for item in fallback_colors:
            preferred_color = normalize_hex_color(item.get("color"))
            if preferred_color:
                break
    if not preferred_color:
        existing_colors = extract_xml_background_colors(cleaned)
        preferred_color = normalize_hex_color(existing_colors[0]["color"]) if existing_colors else None

    def style_first_tag(fragment: str, tag: str, style_updates: Dict[str, str]) -> Tuple[str, int]:
        return re.subn(
            rf"<{tag}\b([^>]*)>",
            lambda m: f"<{tag}{_merge_style_attribute(m.group(1), style_updates)}>",
            fragment,
            count=1,
            flags=re.IGNORECASE,
        )

    def style_all_tags(fragment: str, tag: str, style_updates: Dict[str, str]) -> Tuple[str, int]:
        return re.subn(
            rf"<{tag}\b([^>]*)>",
            lambda m: f"<{tag}{_merge_style_attribute(m.group(1), style_updates)}>",
            fragment,
            count=0,
            flags=re.IGNORECASE,
        )

    def style_tag_in_section(fragment: str, section_tag: str, target_tag: str, style_updates: Dict[str, str], apply_all: bool = False) -> Tuple[str, bool]:
        match = re.search(
            rf"<{section_tag}\b.*?</{section_tag}>",
            fragment,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not match:
            return fragment, False

        block = match.group(0)
        if apply_all:
            block, count = style_all_tags(block, target_tag, style_updates)
        else:
            block, count = style_first_tag(block, target_tag, style_updates)

        if count == 0:
            return fragment, False

        updated = fragment[:match.start()] + block + fragment[match.end():]
        return updated, True

    if include_styles and preferred_color:
        color_updates = {"background-color": preferred_color}
        if style_target in {"auto", "tr"}:
            cleaned, updated = style_tag_in_section(cleaned, "thead", "tr", color_updates)
            if not updated:
                cleaned, _ = style_first_tag(cleaned, "tr", color_updates)
        else:
            cleaned, updated = style_tag_in_section(cleaned, "thead", "th", color_updates, apply_all=True)
            if not updated:
                cleaned, cleaned_count = style_all_tags(cleaned, "th", color_updates)
                updated = cleaned_count > 0
            if not updated:
                cleaned, _ = style_tag_in_section(cleaned, "tbody", "td", color_updates, apply_all=True)

    if border_updates:
        cleaned, _ = style_all_tags(cleaned, "th", border_updates)
        cleaned, _ = style_all_tags(cleaned, "td", border_updates)

    if expected_label is not None:
        cleaned = _set_or_insert_tag_content(cleaned, "label", expected_label)
    if expected_caption:
        cleaned = _set_or_insert_caption_title(cleaned, expected_caption)
    cleaned = _normalize_table_wrap_foot(cleaned, expected_table_num)

    return cleaned


app = FastAPI(title="Advanced Table Generator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# HOME
# ============================================================================

@app.get("/")
def serve_home():
    fp = APP_DIR / "frontend.html"
    if not fp.exists():
        raise HTTPException(status_code=404, detail="frontend.html not found")
    return FileResponse(str(fp), media_type="text/html")


# ============================================================================
# LINE-POSITION TABLE DETECTOR
# ============================================================================

class LinePositionDetector:
    """
    Finds horizontal and vertical line POSITIONS in a table image,
    then crops each cell INTERIOR for OCR.

    This is the correct approach:
      h_lines = sorted list of Y coordinates of horizontal rules
      v_lines = sorted list of X coordinates of vertical rules
      cell[i][j] = image[h_lines[i]+pad : h_lines[i+1]-pad,
                         v_lines[j]+pad : v_lines[j+1]-pad]
    """

    def detect(self, image: np.ndarray) -> Tuple[List[Dict], int, int]:
        """
        Returns (cells, num_rows, num_cols).
        Each cell: {row_idx, col_idx, bbox, image}
        where 'image' is the cell INTERIOR (no border pixels).
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) \
               if len(image.shape) == 3 else image.copy()

        h, w = gray.shape
        logger.info(f"Input image: {w}x{h}")

        # ── 1. Binarise ───────────────────────────────────────────────────
        # Invert so lines are white on black background
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # ── 2. Extract horizontal lines ───────────────────────────────────
        # Kernel width = image_width / 8  →  catches lines spanning ≥12% of row
        hk_len = max(w // 8, 20)
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (hk_len, 1))
        h_img = cv2.morphologyEx(binary, cv2.MORPH_OPEN, hk, iterations=2)
        # Slightly dilate vertically so thin lines register clearly
        h_img = cv2.dilate(h_img,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)),
                           iterations=1)

        # ── 3. Extract vertical lines ─────────────────────────────────────
        vk_len = max(h // 8, 10)
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk_len))
        v_img = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vk, iterations=2)
        v_img = cv2.dilate(v_img,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)),
                           iterations=1)

        # ── 4. Row sums → Y positions of horizontal lines ────────────────
        h_proj = np.sum(h_img, axis=1).astype(np.float32)
        h_threshold = h_proj.max() * 0.25
        h_peaks = np.where(h_proj > h_threshold)[0]
        h_lines = self._group_peaks(h_peaks, gap=6)
        logger.info(f"Horizontal lines found at Y: {h_lines}")

        # ── 5. Col sums → X positions of vertical lines ──────────────────
        v_proj = np.sum(v_img, axis=0).astype(np.float32)
        v_threshold = v_proj.max() * 0.25 if v_proj.max() > 0 else 0
        v_peaks = np.where(v_proj > v_threshold)[0] if v_threshold > 0 else np.array([])
        v_lines = self._group_peaks(v_peaks, gap=6)
        logger.info(f"Vertical lines found at X: {v_lines}")

        # Some printed tables (like the sample image) have only horizontal rules.
        # In that case, infer column boundaries from vertical whitespace/text bands.
        if len(v_lines) < 3:
            inferred_v_lines = self._infer_columns_from_text(binary, h_img, v_img, w, h)
            if len(inferred_v_lines) >= 2:
                logger.info(f"Inferred column boundaries from text layout: {inferred_v_lines}")
                v_lines = inferred_v_lines

        # Fallback: use image edges if too few lines found
        if len(h_lines) < 2:
            logger.warning("Too few H lines, using image top/bottom")
            h_lines = [0, h - 1]
        if len(v_lines) < 2:
            logger.warning("Too few V lines, using image left/right")
            v_lines = [0, w - 1]

        num_rows = len(h_lines) - 1
        num_cols = len(v_lines) - 1
        logger.info(f"Grid: {num_rows} rows × {num_cols} cols")

        # ── 6. Crop cell interiors ────────────────────────────────────────
        pad = 4   # pixels to skip from each border line
        cells = []
        for i in range(num_rows):
            for j in range(num_cols):
                y1 = h_lines[i]  + pad
                y2 = h_lines[i+1] - pad
                x1 = v_lines[j]  + pad
                x2 = v_lines[j+1] - pad

                # Clamp to image bounds
                y1 = max(0, min(y1, h-1))
                y2 = max(0, min(y2, h))
                x1 = max(0, min(x1, w-1))
                x2 = max(0, min(x2, w))

                if y2 - y1 < 5 or x2 - x1 < 5:
                    continue

                cell_interior = image[y1:y2, x1:x2]
                cells.append({
                    "row_idx": i,
                    "col_idx": j,
                    "bbox": (x1, y1, x2, y2),
                    "image": cell_interior
                })

        return cells, num_rows, num_cols

    # ── helpers ──────────────────────────────────────────────────────────

    def _group_peaks(self, positions: np.ndarray, gap: int = 6) -> List[int]:
        """Merge consecutive peak positions into single representative values."""
        if len(positions) == 0:
            return []
        groups, current = [], [int(positions[0])]
        for p in positions[1:]:
            if int(p) - current[-1] <= gap:
                current.append(int(p))
            else:
                groups.append(int(np.mean(current)))
                current = [int(p)]
        groups.append(int(np.mean(current)))
        return groups

    def _group_ranges(self, positions: np.ndarray, gap: int = 12) -> List[Tuple[int, int]]:
        """Convert active positions into contiguous (start, end) ranges."""
        if len(positions) == 0:
            return []

        ranges: List[Tuple[int, int]] = []
        start = prev = int(positions[0])
        for p in positions[1:]:
            p = int(p)
            if p - prev <= gap:
                prev = p
            else:
                ranges.append((start, prev))
                start = prev = p
        ranges.append((start, prev))
        return ranges

    def _infer_columns_from_text(
        self,
        binary: np.ndarray,
        h_img: np.ndarray,
        v_img: np.ndarray,
        width: int,
        height: int,
    ) -> List[int]:
        """Infer column boundaries from text density when vertical rules are absent."""
        text_only = cv2.subtract(binary, h_img)
        text_only = cv2.subtract(text_only, v_img)
        if np.max(text_only) == 0:
            text_only = binary.copy()

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(width // 35, 18), max(height // 30, 6))
        )
        merged = cv2.dilate(text_only, kernel, iterations=1)

        col_proj = np.sum(merged > 0, axis=0).astype(np.float32)
        if col_proj.max() <= 0:
            return [0, width - 1]

        threshold = max(2.0, col_proj.max() * 0.18)
        active = np.where(col_proj > threshold)[0]
        bands = [
            band for band in self._group_ranges(active, gap=max(width // 120, 10))
            if (band[1] - band[0]) >= max(8, width // 100)
        ]

        if len(bands) < 1:
            return [0, width - 1]

        boundaries = [0]
        for left_band, right_band in zip(bands, bands[1:]):
            midpoint = int((left_band[1] + right_band[0]) / 2)
            if midpoint - boundaries[-1] > 10:
                boundaries.append(midpoint)
        boundaries.append(width - 1)

        boundaries = sorted(set(int(x) for x in boundaries))
        return boundaries if len(boundaries) >= 2 else [0, width - 1]


# ============================================================================
# OCR
# ============================================================================

def ocr_cell(cell_img: np.ndarray) -> Tuple[str, float]:
    """
    Run Tesseract on a single cell interior image.
    Returns (text, confidence).
    """
    if cell_img is None or cell_img.size == 0:
        return "", 0.0

    # Convert to grayscale
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY) \
           if len(cell_img.shape) == 3 else cell_img.copy()

    h, w = gray.shape

    # ── Upscale very small cells ──────────────────────────────────────────
    if h < 50 or w < 50:
        scale = max(2.0, 80.0 / max(min(h, w), 1))
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)

    # ── Denoise ───────────────────────────────────────────────────────────
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # ── CLAHE contrast enhancement ────────────────────────────────────────
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # ── Binarise (OTSU) ───────────────────────────────────────────────────
    _, binary = cv2.threshold(gray, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # ── White border padding so Tesseract doesn't clip edge glyphs ────────
    padded = cv2.copyMakeBorder(binary, 15, 15, 15, 15,
                                cv2.BORDER_CONSTANT, value=255)

    # ── Tesseract ─────────────────────────────────────────────────────────
    # Try a few page-segmentation modes and keep the strongest result.
    configs = [
        r'--oem 3 --psm 6 -c preserve_interword_spaces=1',
        r'--oem 3 --psm 7 -c preserve_interword_spaces=1',
        r'--oem 3 --psm 11 -c preserve_interword_spaces=1',
    ]

    best_text = ""
    best_conf = 0.0

    try:
        for cfg in configs:
            for lang in ('kor+eng', 'eng'):
                try:
                    candidate = pytesseract.image_to_string(
                        padded, lang=lang, config=cfg
                    ).strip()
                    data = pytesseract.image_to_data(
                        padded,
                        output_type=pytesseract.Output.DICT,
                        lang=lang,
                        config=cfg,
                    )
                    confs = []
                    for c in data.get('conf', []):
                        try:
                            value = float(c)
                        except Exception:
                            continue
                        if value >= 0:
                            confs.append(value)
                    candidate_conf = float(np.mean(confs)) if confs else (80.0 if candidate else 0.0)

                    if candidate:
                        new_score = (candidate_conf, len(candidate.replace(' ', '')))
                        old_score = (best_conf, len(best_text.replace(' ', '')))
                        if new_score > old_score:
                            best_text = candidate
                            best_conf = candidate_conf
                except Exception:
                    continue

        return best_text, best_conf

    except Exception as e:
        logger.warning(f"OCR error: {e}")
        return "", 0.0


# ============================================================================
# GRID BUILDER
# ============================================================================

class TableGridBuilder:
    """Place cells in a 2-D grid and infer rowspan/colspan."""

    def __init__(self, cells: List[Dict], rows: int, cols: int):
        self.cells = cells
        self.rows = rows
        self.cols = cols
        self.grid     = [[None] * cols for _ in range(rows)]
        self.rowspan  = [[1]    * cols for _ in range(rows)]
        self.colspan  = [[1]    * cols for _ in range(rows)]

    def build(self) -> Dict:
        # Place detected cells
        for cell in self.cells:
            r, c = cell["row_idx"], cell["col_idx"]
            if r < self.rows and c < self.cols and self.grid[r][c] is None:
                self.grid[r][c] = cell

        # Fill gaps
        for i in range(self.rows):
            for j in range(self.cols):
                if self.grid[i][j] is None:
                    self.grid[i][j] = {
                        "row_idx": i,
                        "col_idx": j,
                        "text": "",
                        "confidence": 0,
                        "has_image": False,
                        "bg_color": None,
                        "bg_confidence": 0.0,
                    }

        self._detect_merges()
        return {"grid": self.grid,
                "rowspan": self.rowspan,
                "colspan": self.colspan}

    def _detect_merges(self):
        visited = [[False] * self.cols for _ in range(self.rows)]

        for i in range(self.rows):
            for j in range(self.cols):
                if visited[i][j]:
                    continue
                cell = self.grid[i][j]
                text = (cell.get("text") or "").strip()
                if not text:
                    visited[i][j] = True
                    continue

                # Rowspan
                rs = 1
                for k in range(i + 1, self.rows):
                    nt = (self.grid[k][j].get("text") or "").strip() \
                         if self.grid[k][j] else ""
                    if not nt or nt == text:
                        rs += 1
                        visited[k][j] = True
                    else:
                        break

                # Colspan
                cs = 1
                for k in range(j + 1, self.cols):
                    nt = (self.grid[i][k].get("text") or "").strip() \
                         if self.grid[i][k] else ""
                    if not nt or nt == text:
                        cs += 1
                        visited[i][k] = True
                    else:
                        break

                self.rowspan[i][j] = rs
                self.colspan[i][j] = cs
                visited[i][j] = True


# ============================================================================
# JATS XML GENERATOR
# ============================================================================

class JATSGenerator:

    def __init__(
        self,
        table_data: Dict,
        prefix="ARTICLE",
        table_num=1,
        caption="",
        label="",
        include_styles: bool = False,
        style_target: str = "auto",
        override_bg_color: Optional[str] = None,
        border_sides: Optional[str] = None,
        border_style_value: str = "solid windowtext 1.0pt",
    ):
        self.data = table_data
        self.prefix = prefix
        self.num = table_num
        self.caption = caption
        self.label = label or f"Table {table_num}"
        self.include_styles = include_styles
        self.style_target = style_target if style_target in {"auto", "tr", "td"} else "auto"
        self.override_bg_color = normalize_hex_color(override_bg_color)
        self.border_styles = _build_border_style_updates(border_sides, border_style_value)
        self.gfx = 0

    def generate(self) -> str:
        xml = f'<table-wrap id="T{self.num}" position="float">\n'
        xml += f'    <label>{self._e(self.label)}</label>\n'
        if self.caption:
            xml += (
                f'    <caption>\n'
                f'        <title>{self._e(self.caption)}</title>\n'
                f'    </caption>\n'
            )
        xml += '    <table frame="hsides" rules="all" width="100%">\n'
        xml += self._body()
        xml += '    </table>\n'
        xml += '</table-wrap>\n'
        return xml

    def _body(self) -> str:
        grid = self.data["grid"]
        rs = self.data["rowspan"]
        cs = self.data["colspan"]

        if not grid:
            return '        <tbody>\n        </tbody>\n'

        nr, nc = len(grid), len(grid[0])
        visited = [[False] * nc for _ in range(nr)]
        row_styles = self._compute_row_styles(grid)
        xml = ""

        def cell_xml(i: int, j: int, tag: str) -> str:
            if visited[i][j]:
                return ""
            cell = grid[i][j]
            if not cell:
                return ""

            row_s = rs[i][j] if i < len(rs) and j < len(rs[i]) else 1
            col_s = cs[i][j] if i < len(cs) and j < len(cs[i]) else 1
            text = (cell.get("text") or "").strip()

            for di in range(row_s):
                for dj in range(col_s):
                    ri, rj = i + di, j + dj
                    if ri < nr and rj < nc:
                        visited[ri][rj] = True

            attrs = 'valign="middle" align="left"'
            if col_s > 1:
                attrs += f' colspan="{col_s}"'
            if row_s > 1:
                attrs += f' rowspan="{row_s}"'

            style_updates: Dict[str, str] = {}
            cell_style = None if row_styles[i] else self._resolve_cell_style(cell, i)
            if cell_style:
                style_updates["background-color"] = cell_style
            if self.border_styles:
                style_updates.update(self.border_styles)
            if style_updates:
                attrs = _merge_style_attribute(attrs, style_updates)

            if cell.get("has_image"):
                self.gfx += 1
                fn = f"{self.prefix}_T{self.num}-F{self.gfx}.tif"
                return f'                <{tag} {attrs}><graphic xlink:href="{fn}"/></{tag}>\n'
            return f'                <{tag} {attrs}>{self._e(text)}</{tag}>\n'

        head_row_style = f' style="background-color:{row_styles[0]}"' if row_styles and row_styles[0] else ""
        xml += f'        <thead>\n            <tr{head_row_style}>\n'
        for j in range(nc):
            xml += cell_xml(0, j, "th")
        xml += '            </tr>\n        </thead>\n'

        xml += '        <tbody>\n'
        for i in range(1, nr):
            row_style = f' style="background-color:{row_styles[i]}"' if i < len(row_styles) and row_styles[i] else ""
            xml += f'            <tr{row_style}>\n'
            for j in range(nc):
                xml += cell_xml(i, j, "td")
            xml += '            </tr>\n'
        xml += '        </tbody>\n'

        return xml

    def _compute_row_styles(self, grid: List[List[Dict]]) -> List[Optional[str]]:
        styles: List[Optional[str]] = [None] * len(grid)
        if not self.include_styles or not grid:
            return styles

        if self.style_target not in {"auto", "tr"}:
            return styles

        for i, row in enumerate(grid):
            color_counts: Dict[str, int] = {}
            for cell in row:
                color = normalize_hex_color((cell or {}).get("bg_color"))
                if color:
                    color_counts[color] = color_counts.get(color, 0) + 1

            if not color_counts:
                continue

            dominant_color, dominant_count = max(color_counts.items(), key=lambda item: item[1])
            required_matches = 1 if len(row) == 1 else max(2, int(np.ceil(len(row) * 0.6)))
            if dominant_count >= required_matches:
                styles[i] = self.override_bg_color or dominant_color

        if self.override_bg_color and not any(styles) and styles:
            styles[0] = self.override_bg_color

        return styles

    def _resolve_cell_style(self, cell: Dict, row_idx: int) -> Optional[str]:
        if not self.include_styles:
            return None

        detected_color = normalize_hex_color((cell or {}).get("bg_color"))

        if self.override_bg_color:
            if self.style_target == "td":
                return self.override_bg_color if detected_color or row_idx == 0 else None
            if self.style_target == "auto" and detected_color:
                return self.override_bg_color
            return None

        if self.style_target in {"auto", "td"} and detected_color:
            return detected_color

        return None

    @staticmethod
    def _e(t: str) -> str:
        return (
            str(t)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&apos;")
        )


# ============================================================================
# PIPELINES
# ============================================================================

def run_local_pipeline(
    image_bytes: bytes,
    prefix: str,
    table_num: int,
    caption: str,
    label: str = "",
    include_styles: bool = False,
    style_target: str = "auto",
    override_bg_color: Optional[str] = None,
    border_sides: Optional[str] = None,
    border_style_value: str = "solid windowtext 1.0pt",
) -> Dict:
    """Line-detection → interior crop → OCR → grid → JATS XML."""

    ensure_tesseract_available()

    img_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    logger.info(f"Image: {img_cv.shape[1]}w × {img_cv.shape[0]}h px")

    detector = LinePositionDetector()
    cells, num_rows, num_cols = detector.detect(img_cv)

    if not cells or num_rows == 0 or num_cols == 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not detect table structure. "
                "Provide a Groq API key for vision-based processing, "
                "or ensure the image has clear table borders."
            ),
        )

    logger.info(f"Detected {len(cells)} cells in {num_rows}×{num_cols} grid")

    for cell in cells:
        bg_color, bg_confidence = detect_background_color(cell["image"])
        text, conf = ocr_cell(cell["image"])
        cell["text"] = text
        cell["confidence"] = conf
        cell["has_image"] = False
        cell["bg_color"] = bg_color
        cell["bg_confidence"] = bg_confidence
        if text:
            logger.debug(f"  [{cell['row_idx']},{cell['col_idx']}] → {repr(text[:40])}")

    logger.info("OCR results:")
    for cell in cells:
        logger.info(
            f"  row={cell['row_idx']} col={cell['col_idx']} "
            f"text={repr(cell['text'][:30])} bg={cell.get('bg_color')}"
        )

    builder = TableGridBuilder(cells, num_rows, num_cols)
    grid_data = builder.build()

    generator = JATSGenerator(
        grid_data,
        prefix,
        table_num,
        caption,
        label,
        include_styles=include_styles,
        style_target=style_target,
        override_bg_color=override_bg_color,
        border_sides=border_sides,
        border_style_value=border_style_value,
    )
    detected_colors = summarize_detected_colors(cells)
    jats_xml = normalize_generated_jats_xml(
        generator.generate(),
        include_styles=include_styles,
        style_target=style_target,
        override_bg_color=override_bg_color,
        fallback_colors=detected_colors,
        border_sides=border_sides,
        border_style_value=border_style_value,
        expected_label=label or f"Table {table_num}",
        expected_caption=caption,
        expected_table_num=table_num,
    )

    override_color = normalize_hex_color(override_bg_color)
    if include_styles and override_color and not detected_colors:
        detected_colors = [{"color": override_color, "count": 1}]

    return {
        "success": True,
        "jats_xml": jats_xml,
        "grid_size": (num_rows, num_cols),
        "cell_count": len(cells),
        "method": "local_line_detection_ocr",
        "detected_fill_colors": detected_colors,
        "style_settings": {
            "enabled": include_styles,
            "target": style_target,
            "override_color": override_color,
            "border_sides": normalize_border_sides(border_sides),
            "border_style_value": (border_style_value or "solid windowtext 1.0pt").strip() or "solid windowtext 1.0pt",
        },
    }


async def run_groq_pipeline(
    file_bytes: bytes,
    api_key: str,
    prefix: str,
    table_num: int,
    caption: str,
    label: str = "",
    include_styles: bool = False,
    style_target: str = "auto",
    override_bg_color: Optional[str] = None,
    instructions: str = "",
    border_sides: Optional[str] = None,
    border_style_value: str = "solid windowtext 1.0pt",
) -> Dict:
    """Send image to Groq Vision → parse JATS XML response."""
    try:
        client = Groq(api_key=api_key)
        image_b64 = base64.b64encode(file_bytes).decode("utf-8")
        label_text = label or f"Table {table_num}"
        override_color = normalize_hex_color(override_bg_color)
        detected_colors = detect_table_fill_colors(file_bytes) if include_styles else []
        layout_hints = detect_table_layout(file_bytes)
        layout_rows = layout_hints.get("rows", 0)
        layout_cols = layout_hints.get("cols", 0)

        style_rule = (
            "- Use strict table tags only: <table>, <thead>, <tbody>, <tr>, <th>, <td>. Never use <row> or <entry>.\n"
            "- Write the opening table tag exactly as <table frame=\"hsides\" rules=\"all\" width=\"100%\">.\n"
            f"- For image-only cells, use <graphic xlink:href=\"{prefix}_T{table_num}-F1.tif\"/> and increment F numbers sequentially without repeats.\n"
            f"- If there is a footnote, significance note, or legend below the table, include it as <table-wrap-foot><fn id=\"T{table_num}FN1\"><p>...</p></fn></table-wrap-foot> after </table>.\n"
            "- If a cell contains multiple bullet points or stacked statements, keep them inside a single <td> using <break/> between lines instead of creating extra <tr> rows.\n"
            "- Do not split one study/article row into multiple table rows unless there is a clearly visible horizontal row boundary.\n"
        )
        if include_styles:
            placement_rule = {
                "tr": "Prefer placing a shared row fill on <tr>.",
                "td": "Prefer placing fill colors on individual <th>/<td> cells.",
                "auto": "Use <tr> for full-row shading and <th>/<td> for individual colored cells.",
            }.get(style_target, "Use <tr> for full-row shading and <th>/<td> for individual colored cells.")
            style_rule += (
                "- If a row or cell has a visible non-white background, add "
                "style=\"background-color:#RRGGBB\" with the closest hex color.\n"
                f"- {placement_rule}\n"
            )
            if override_color:
                style_rule += (
                    f"- If a manual background override is requested, use {override_color} "
                    "for the styled rows/cells.\n"
                )

        border_updates = _build_border_style_updates(border_sides, border_style_value)
        if border_updates:
            requested_border_styles = "; ".join(
                f"{key}:{value}" for key, value in border_updates.items()
            )
            style_rule += (
                "- Add the requested cell border styles to every <th>/<td> style attribute: "
                f"{requested_border_styles};\n"
            )

        system = (
            "You are an expert in academic table analysis and JATS XML formatting.\n\n"
            "Analyze the table image and produce COMPLETE, ACCURATE JATS XML.\n\n"
            "RULES:\n"
            "1. Extract ALL text from EVERY cell — never skip any cell\n"
            "2. Detect merged cells: add rowspan=\"N\" and/or colspan=\"N\" attributes\n"
            "3. First row(s) → <thead> with <th>; data rows → <tbody> with <td>\n"
            "4. Every <th>/<td>: include valign=\"middle\" align=\"left\" attributes\n"
            "5. Image-only cells: <graphic xlink:href=\"PREFIX_TN-FN.tif\"/>\n"
            f"{style_rule}"
            "6. Output ONLY raw XML starting with <table-wrap — no markdown, no explanation"
        )

        user = (
            f"Generate complete JATS XML for this table.\n"
            f"  id     : T{table_num}\n"
            f"  label  : {label_text}\n"
            f"  caption: {caption or 'not provided'}\n"
            f"  prefix : {prefix}\n\n"
            "Output the full <table-wrap> XML with EVERY row and EVERY cell filled in."
        )
        if layout_rows and layout_cols:
            user += (
                f"\nDetected layout hint from the image: approximately {layout_rows} total rows "
                f"(including header) and {layout_cols} columns."
            )
            if layout_rows > 1:
                user += (
                    f"\nExpected body rows are approximately {max(layout_rows - 1, 1)}. "
                    "If long content appears inside one wide cell, keep it in the same row with <break/>."
                )
        if instructions.strip():
            user += f"\n\nAdditional instructions: {instructions.strip()}"

        system += (
            f"\n7. If the image shows a note below the table, include "
            f"<table-wrap-foot><fn id=\"T{table_num}FN1\"><p>...</p></fn></table-wrap-foot> after </table>."
        )
        user += "\nInclude any footnote or significance note that appears below the table."

        resp = client.chat.completions.create(
            model=GROQ_VISION_MODEL,
            max_tokens=4096,
            messages=[
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                        },
                        {"type": "text", "text": user},
                    ],
                },
            ],
        )

        xml = resp.choices[0].message.content.strip()
        xml = xml.replace("```xml", "").replace("```", "").strip()
        start = xml.find("<table-wrap")
        if start != -1:
            xml = xml[start:]

        needs_multiline_repair = should_repair_oversplit_xml(xml, layout_rows, layout_cols) or should_repair_multiline_body(xml, layout_rows, layout_cols)
        if needs_multiline_repair:
            logger.info(
                "Detected suspicious tbody structure in Groq output; requesting a repair pass "
                "(layout_rows=%s, layout_cols=%s).",
                layout_rows,
                layout_cols,
            )
            repair_system = (
                "You are repairing JATS XML for a table image.\n"
                "Fix only structural mistakes while preserving the visible text from the image.\n"
                "Keep one logical table row per visible row.\n"
                "If a data cell contains multiple stacked lines or bullets, keep them in the same <td> "
                "and separate them with <break/> instead of creating extra rows.\n"
                "Use <break/> tags, not <br/> tags.\n"
                "Do not move bullet lines from one visible study row into the next visible study row.\n"
                "Preserve the visible first-column row ids and the matching second-column author/year values.\n"
                "Return only corrected XML."
            )
            repair_user = (
                f"The current XML appears to have tbody row-assignment issues.\n"
                f"Detected image layout hint: about {layout_rows} total rows and {layout_cols} columns.\n"
                f"Keep label as {label_text} and caption as {caption or 'not provided'}.\n\n"
                "Focus on fixing the tbody data only. Keep one visible row per study/article. "
                "In wide result cells, keep all numbered statements in the same third-column cell using <break/>.\n\n"
                "Current XML:\n"
                f"{xml}"
            )
            repaired = client.chat.completions.create(
                model=GROQ_VISION_MODEL,
                max_tokens=4096,
                messages=[
                    {"role": "system", "content": repair_system},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                            },
                            {"type": "text", "text": repair_user},
                        ],
                    },
                ],
            )
            repaired_xml = repaired.choices[0].message.content.strip().replace("```xml", "").replace("```", "").strip()
            repaired_start = repaired_xml.find("<table-wrap")
            if repaired_start != -1:
                repaired_xml = repaired_xml[repaired_start:]
            if repaired_xml:
                xml = repaired_xml

        if should_repair_first_row_spillover(xml, layout_rows, layout_cols):
            logger.info(
                "Detected possible first-row spillover in Groq output; requesting a focused repair pass "
                "(layout_rows=%s, layout_cols=%s).",
                layout_rows,
                layout_cols,
            )
            spillover_system = (
                "You are correcting tbody row ownership in JATS XML for a table image.\n"
                "Fix only the body rows.\n"
                "Each visible horizontal row band in the image must map to exactly one <tr> in <tbody>.\n"
                "If the first row or any row lost continuation lines into the next row, move those lines back.\n"
                "Keep numbered statements inside the same third-column <td> using <break/>.\n"
                "Do not change headers. Return only corrected XML."
            )
            spillover_user = (
                f"This is a 3-column table with about {max(layout_rows - 1, 1)} visible body rows.\n"
                "Pay special attention to the first two body rows: if the first row contains only one numbered item "
                "but the second row begins with an item that visually belongs to the first row, move it back.\n\n"
                "Current XML:\n"
                f"{xml}"
            )
            spillover_resp = client.chat.completions.create(
                model=GROQ_VISION_MODEL,
                max_tokens=4096,
                messages=[
                    {"role": "system", "content": spillover_system},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                            },
                            {"type": "text", "text": spillover_user},
                        ],
                    },
                ],
            )
            spillover_xml = spillover_resp.choices[0].message.content.strip().replace("```xml", "").replace("```", "").strip()
            spillover_start = spillover_xml.find("<table-wrap")
            if spillover_start != -1:
                spillover_xml = spillover_xml[spillover_start:]
            if spillover_xml:
                xml = spillover_xml

        xml = normalize_generated_jats_xml(
            xml,
            include_styles=include_styles,
            style_target=style_target,
            override_bg_color=override_bg_color,
            fallback_colors=detected_colors,
            border_sides=border_sides,
            border_style_value=border_style_value,
            expected_label=label_text,
            expected_caption=caption,
            expected_table_num=table_num,
        )
        xml_detected_colors = extract_xml_background_colors(xml)
        if xml_detected_colors:
            detected_colors = xml_detected_colors
        if include_styles and override_color and not detected_colors:
            detected_colors = [{"color": override_color, "count": 1}]

        return {
            "success": True,
            "jats_xml": xml,
            "method": "groq_vision",
            "detected_fill_colors": detected_colors,
            "style_settings": {
                "enabled": include_styles,
                "target": style_target,
                "override_color": override_color,
                "border_sides": normalize_border_sides(border_sides),
                "border_style_value": (border_style_value or "solid windowtext 1.0pt").strip() or "solid windowtext 1.0pt",
            },
        }

    except Exception as e:
        logger.error(f"Groq error: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=f"Groq API error: {str(e)}")


# ============================================================================
# API ENDPOINTS  (all before the catchall)
# ============================================================================

@app.post("/api/analyze-table")
async def analyze_table(
    file: UploadFile = File(...),
    api_key: Optional[str] = Form(None),
    prefix: str = Form("ARTICLE"),
    table_num: int = Form(1),
    caption: str = Form(""),
    label: str = Form(""),
    instructions: str = Form(""),
    use_vision: bool = Form(True),
    apply_background_style: bool = Form(False),
    style_target: str = Form("auto"),
    override_bg_color: str = Form(""),
    border_sides: str = Form(""),
    border_style_value: str = Form("solid windowtext 1.0pt"),
):
    """
    Analyze table image → JATS XML.
    If api_key + use_vision=True  → Groq Vision (most accurate).
    Otherwise                     → local line-detection + OCR.
    """
    try:
        contents = await file.read()
        resolved_api_key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
        style_target = (style_target or "auto").strip().lower()
        border_style_value = (border_style_value or "solid windowtext 1.0pt").strip() or "solid windowtext 1.0pt"
        if style_target not in {"auto", "tr", "td"}:
            style_target = "auto"

        if use_vision and resolved_api_key:
            logger.info("Using Groq Vision API")
            return await run_groq_pipeline(
                contents,
                resolved_api_key,
                prefix,
                table_num,
                caption,
                label=label,
                include_styles=apply_background_style,
                style_target=style_target,
                override_bg_color=override_bg_color,
                instructions=instructions,
                border_sides=border_sides,
                border_style_value=border_style_value,
            )

        logger.info("Using local line-detection + OCR pipeline")
        return run_local_pipeline(
            contents,
            prefix,
            table_num,
            caption,
            label=label,
            include_styles=apply_background_style,
            style_target=style_target,
            override_bg_color=override_bg_color,
            border_sides=border_sides,
            border_style_value=border_style_value,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "Advanced Table Generator"}


# ============================================================================
# STATIC CATCHALL  — MUST be last
# ============================================================================

@app.get("/{path:path}")
def serve_static(path: str):
    if path.startswith("api/") or path in ("docs", "redoc", "openapi.json"):
        raise HTTPException(status_code=404)
    fp = APP_DIR / path
    if fp.exists() and fp.is_file():
        return FileResponse(str(fp))
    return FileResponse(str(APP_DIR / "frontend.html"), media_type="text/html")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import socket
    import uvicorn

    def port_is_in_use(host: str, port: int) -> bool:
        probe_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.25)
            return sock.connect_ex((probe_host, port)) == 0

    def find_available_port(host: str, preferred_port: int, max_attempts: int = 20) -> int:
        for port in range(preferred_port, preferred_port + max_attempts):
            if not port_is_in_use(host, port):
                return port
        raise RuntimeError(
            f"Could not find an available port between {preferred_port} and {preferred_port + max_attempts - 1}"
        )

    host = os.getenv("HOST", "0.0.0.0")
    preferred_port = int(os.getenv("PORT", "8000"))
    port = find_available_port(host, preferred_port)

    if port != preferred_port:
        logger.warning(
            "Port %s is busy; starting server on port %s instead. "
            "Set PORT to choose a specific port.",
            preferred_port,
            port,
        )

    uvicorn.run(app, host=host, port=port, reload=False)
