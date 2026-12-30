#!/usr/bin/env python3
"""CPU-friendly anime sign detection, frame-accurate tracking, and Arabic translation worker.

Pairs with `sign_hunter.lua` (Aegisub Automation 4) or runs standalone from the CLI.
"""

from __future__ import annotations

import argparse
import base64
import difflib
import io
import json
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

VERSION = "1.0.0"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEPRECATED_MODEL_PREFIXES = ("gemini-2.5-", "gemini-2.0-", "gemini-1.5-")
FALLBACK_MODEL = "gemini-helium"

GEMINI_BATCH_SIZE = 40
MAX_OCR_WIDTH = 1280
MIN_OCR_CONFIDENCE = 0.45
MIN_BOX_SIZE_PX = 8
MIN_EVENT_FRAMES = 3
THUMBNAIL_MAX_DIM = 384
THUMBNAIL_JPEG_QUALITY = 80

SYSTEM_PROMPT = (
    "You are an expert anime fansubbing translator (Japanese/English to natural Modern Standard Arabic) "
    "and OCR proofreader. For each detected on-screen sign entry (with raw OCR text and an optional cropped "
    "image thumbnail of the sign from the anime episode):\n"
    "1. Determine whether it is a real on-screen sign, title card, label, caption, location/date stamp, "
    "newspaper/phone/book text, or episode title that should be subtitled. Set is_valid_sign=false for OCR "
    "hallucinations, background textures, stray punctuation, single garbled symbols, or meaningless artifacts.\n"
    "2. If valid, correct any OCR typos in cleaned_original using the visual thumbnail context.\n"
    "3. Translate it into concise, natural Arabic suitable for anime typesetting in arabic_translation. "
    "Preserve intentional multi-line breaks with '\\n'. Avoid literal awkward phrasing or explanations.\n"
    "4. Always return exactly one output entry per input Sign ID, preserving the exact integer id."
)

RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "signs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "is_valid_sign": {"type": "boolean"},
                    "cleaned_original": {"type": "string"},
                    "arabic_translation": {"type": "string"},
                },
                "required": ["id", "is_valid_sign", "cleaned_original", "arabic_translation"],
            },
        }
    },
    "required": ["signs"],
}

# =============================================================================
# Progress & Logging Helpers
# =============================================================================


def emit_progress(percent: int, message: str) -> None:
    """Emit a single flushed JSONL progress line on stdout for Aegisub."""
    clamped = max(0, min(100, int(round(percent))))
    payload = {"type": "progress", "percent": clamped, "message": str(message)}
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def log_stderr(message: str) -> None:
    """Write diagnostic output to stderr so stdout stays pure JSONL."""
    sys.stderr.write(str(message) + "\n")
    sys.stderr.flush()


# =============================================================================
# RapidOCR Initialization (Bundled PP-OCRv6 Japanese/English ONNX)
# =============================================================================


def _resolve_bundled_model_dir() -> Optional[Path]:
    """Locate rapidocr/models inside normal installs or PyInstaller --onefile bundles."""
    candidates: List[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "rapidocr" / "models")
    try:
        import rapidocr

        candidates.append(Path(rapidocr.__file__).parent / "models")
    except Exception:
        pass

    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def create_ocr_engine() -> Any:
    """Initialize RapidOCR with CPU ONNX Runtime and Japanese/English PP-OCRv6 models."""
    warnings.filterwarnings("ignore")
    from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

    model_dir = _resolve_bundled_model_dir()
    params: Dict[str, Any] = {
        "Global.use_det": True,
        "Global.use_cls": False,
        "Global.use_rec": True,
        "Global.log_level": "warning",
        "Det.engine_type": EngineType.ONNXRUNTIME,
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Det.model_type": ModelType.SMALL,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.lang_type": LangRec.JAPAN,
        "Rec.model_type": ModelType.SMALL,
    }

    if model_dir is not None:
        det_file = model_dir / "PP-OCRv6_det_small.onnx"
        rec_file = model_dir / "PP-OCRv6_rec_small.onnx"
        if det_file.is_file():
            params["Det.model_path"] = str(det_file)
        if rec_file.is_file():
            params["Rec.model_path"] = str(rec_file)

    return RapidOCR(params=params)


def run_ocr(engine: Any, image_bgr: np.ndarray) -> List[Tuple[Tuple[float, float, float, float], str, float]]:
    """Run RapidOCR on a BGR image and return filtered (bbox, text, confidence) tuples."""
    if image_bgr is None or image_bgr.size == 0:
        return []
    result = engine(image_bgr)
    boxes = getattr(result, "boxes", None)
    txts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    if boxes is None or txts is None or scores is None:
        return []

    detections: List[Tuple[Tuple[float, float, float, float], str, float]] = []
    for box, text, score in zip(boxes, txts, scores):
        cleaned = str(text).strip()
        conf = float(score) if score is not None else 0.0
        if not cleaned or conf < MIN_OCR_CONFIDENCE:
            continue
        pts = np.asarray(box, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 4:
            continue
        x1 = float(np.min(pts[:, 0]))
        y1 = float(np.min(pts[:, 1]))
        x2 = float(np.max(pts[:, 0]))
        y2 = float(np.max(pts[:, 1]))
        if (x2 - x1) < MIN_BOX_SIZE_PX or (y2 - y1) < MIN_BOX_SIZE_PX:
            continue
        detections.append(((x1, y1, x2, y2), cleaned, conf))
    return detections


# =============================================================================
# Data Structures & Geometry / Text Utilities
# =============================================================================


@dataclass
class Detection:
    bbox: Tuple[float, float, float, float]
    text: str
    confidence: float
    line_height: float


@dataclass
class SignTrack:
    track_id: int
    first_frame: int
    last_frame: int
    bbox: Tuple[float, float, float, float]
    best_frame: int
    best_confidence: float
    best_line_height: float
    best_color: str = "#FFFFFF"
    best_thumbnail_jpeg: Optional[bytes] = None
    best_ref_patch: Optional[Tuple[np.ndarray, np.ndarray]] = None
    observations: List[Tuple[int, Tuple[float, float, float, float], str, float, float]] = field(default_factory=list)
    text_votes: Dict[str, Tuple[int, float]] = field(default_factory=dict)

    def add_observation(
        self,
        frame_idx: int,
        det: Detection,
        frame_bgr: Optional[np.ndarray] = None,
        video_w: int = 0,
        video_h: int = 0,
    ) -> None:
        self.observations.append((frame_idx, det.bbox, det.text, det.confidence, det.line_height))
        self.last_frame = frame_idx

        count, total_conf = self.text_votes.get(det.text, (0, 0.0))
        self.text_votes[det.text] = (count + 1, total_conf + det.confidence)

        # Running median-like smooth bbox weighted toward higher confidence
        alpha = 0.35 if det.confidence >= self.best_confidence * 0.85 else 0.15
        self.bbox = tuple(
            self.bbox[i] * (1.0 - alpha) + det.bbox[i] * alpha for i in range(4)
        )  # type: ignore[assignment]

        if det.confidence >= self.best_confidence:
            self.best_confidence = det.confidence
            self.best_frame = frame_idx
            self.best_line_height = det.line_height
            if frame_bgr is not None and video_w > 0 and video_h > 0:
                self.best_color = estimate_foreground_color(frame_bgr, det.bbox)
                self.best_thumbnail_jpeg = crop_thumbnail_jpeg(frame_bgr, det.bbox)
                self.best_ref_patch = extract_reference_patch(frame_bgr, det.bbox)

    def consensus_text(self) -> str:
        best_text = ""
        best_score = -1.0
        for text, (count, total_conf) in self.text_votes.items():
            # Favor recurring high-confidence readings; break ties with longer text
            score = count * (total_conf / max(1, count)) + len(text) * 1e-4
            if score > best_score:
                best_score = score
                best_text = text
        return best_text

    def mean_confidence(self) -> float:
        if not self.observations:
            return 0.0
        return sum(obs[3] for obs in self.observations) / len(self.observations)

    def average_line_height(self) -> float:
        if not self.observations:
            return max(12.0, self.bbox[3] - self.bbox[1])
        return sum(obs[4] for obs in self.observations) / len(self.observations)

    def center(self) -> Tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) * 0.5, (self.bbox[1] + self.bbox[3]) * 0.5)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def text_similarity(a: str, b: str) -> float:
    na = normalize_text(a)
    nb = normalize_text(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def clamp_bbox(
    bbox: Sequence[float], width: int, height: int, pad: int = 0
) -> Tuple[int, int, int, int]:
    x1 = max(0, int(round(bbox[0])) - pad)
    y1 = max(0, int(round(bbox[1])) - pad)
    x2 = min(width, int(round(bbox[2])) + pad)
    y2 = min(height, int(round(bbox[3])) + pad)
    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)
    return (x1, y1, x2, y2)


# =============================================================================
# Styling Hints & Image Patch Utilities
# =============================================================================


def estimate_foreground_color(frame_bgr: np.ndarray, bbox: Sequence[float]) -> str:
    """Estimate dominant foreground glyph color by contrasting against border median."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(bbox, w, h, pad=4)
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return "#FFFFFF"

    top = crop[:2, :].reshape(-1, 3)
    bottom = crop[-2:, :].reshape(-1, 3)
    left = crop[:, :2].reshape(-1, 3)
    right = crop[:, -2:].reshape(-1, 3)
    border = np.concatenate([top, bottom, left, right], axis=0)
    bg_bgr = np.median(border, axis=0)

    inner = crop.reshape(-1, 3).astype(np.float32)
    dist = np.linalg.norm(inner - bg_bgr.astype(np.float32), axis=1)
    threshold = float(np.percentile(dist, 75))
    fg_pixels = inner[dist >= threshold]
    if fg_pixels.size == 0:
        return "#FFFFFF"
    fg_bgr = np.median(fg_pixels, axis=0)
    b, g, r = (int(max(0, min(255, round(v)))) for v in fg_bgr)
    return f"#{r:02X}{g:02X}{b:02X}"


def crop_thumbnail_jpeg(frame_bgr: np.ndarray, bbox: Sequence[float]) -> Optional[bytes]:
    """Encode a padded sign crop as a compact JPEG thumbnail for Gemini context."""
    h, w = frame_bgr.shape[:2]
    bh = max(1.0, bbox[3] - bbox[1])
    pad = int(max(8, min(32, bh * 0.35)))
    x1, y1, x2, y2 = clamp_bbox(bbox, w, h, pad=pad)
    crop_bgr = frame_bgr[y1:y2, x1:x2]
    if crop_bgr.size == 0:
        return None
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)
    if max(pil_img.size) > THUMBNAIL_MAX_DIM:
        pil_img.thumbnail((THUMBNAIL_MAX_DIM, THUMBNAIL_MAX_DIM), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=THUMBNAIL_JPEG_QUALITY)
    return buf.getvalue()


def extract_reference_patch(
    frame_bgr: np.ndarray, bbox: Sequence[float]
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract normalized grayscale intensity & Sobel edge map for edge refinement."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(bbox, w, h, pad=3)
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edges = np.hypot(gx, gy)
    return (gray, edges)


def patch_similarity(
    frame_bgr: np.ndarray,
    bbox: Sequence[float],
    ref_patch: Tuple[np.ndarray, np.ndarray],
) -> float:
    """Compute combined intensity correlation and edge correlation against a reference sign."""
    ref_gray, ref_edges = ref_patch
    cand = extract_reference_patch(frame_bgr, bbox)
    if cand is None:
        return 0.0
    cand_gray, cand_edges = cand
    if cand_gray.shape != ref_gray.shape:
        cand_gray = cv2.resize(cand_gray, (ref_gray.shape[1], ref_gray.shape[0]))
        cand_edges = cv2.resize(cand_edges, (ref_edges.shape[1], ref_edges.shape[0]))

    def _cosine_centered(a: np.ndarray, b: np.ndarray) -> float:
        am = a - float(np.mean(a))
        bm = b - float(np.mean(b))
        denom = float(np.linalg.norm(am) * np.linalg.norm(bm))
        if denom < 1e-6:
            return 0.0
        return max(0.0, float(np.sum(am * bm) / denom))

    gray_sim = _cosine_centered(cand_gray, ref_gray)
    edge_sim = _cosine_centered(cand_edges, ref_edges)
    # Also penalize frames where edge energy collapses during fade-out
    ref_energy = float(np.mean(ref_edges))
    cand_energy = float(np.mean(cand_edges))
    energy_ratio = min(1.0, cand_energy / ref_energy) if ref_energy > 1e-4 else 0.0
    return 0.35 * gray_sim + 0.50 * edge_sim + 0.15 * min(edge_sim, energy_ratio)


# =============================================================================
# Intra-Frame Multi-Line Sign Grouping
# =============================================================================


def _should_merge_pair(a: Detection, b: Detection) -> Optional[str]:
    """Return 'horizontal' or 'vertical' if two boxes belong to the same multi-line sign."""
    ax1, ay1, ax2, ay2 = a.bbox
    bx1, by1, bx2, by2 = b.bbox
    aw, ah = max(1.0, ax2 - ax1), max(1.0, ay2 - ay1)
    bw, bh = max(1.0, bx2 - bx1), max(1.0, by2 - by1)

    a_vertical = ah > aw * 1.45
    b_vertical = bh > bw * 1.45

    if not a_vertical and not b_vertical:
        # Horizontal multi-line block (stacked rows)
        h_ratio = min(ah, bh) / max(ah, bh)
        if h_ratio < 0.55:
            return None
        v_gap = max(by1 - ay2, ay1 - by2)
        if v_gap > 0.9 * max(ah, bh) or v_gap < -0.5 * min(ah, bh):
            return None
        h_overlap = min(ax2, bx2) - max(ax1, bx1)
        min_w = min(aw, bw)
        center_dx = abs(((ax1 + ax2) - (bx1 + bx2)) * 0.5)
        if h_overlap >= 0.30 * min_w or center_dx <= 0.45 * max(aw, bw):
            return "horizontal"
        return None

    if a_vertical and b_vertical:
        # Vertical Japanese columns (side-by-side, read right-to-left)
        w_ratio = min(aw, bw) / max(aw, bw)
        if w_ratio < 0.55:
            return None
        h_gap = max(bx1 - ax2, ax1 - bx2)
        if h_gap > 0.9 * max(aw, bw) or h_gap < -0.5 * min(aw, bw):
            return None
        v_overlap = min(ay2, by2) - max(ay1, by1)
        min_h = min(ah, bh)
        center_dy = abs(((ay1 + ay2) - (by1 + by2)) * 0.5)
        if v_overlap >= 0.30 * min_h or center_dy <= 0.45 * max(ah, bh):
            return "vertical"
        return None

    return None


def merge_multiline_detections(detections: List[Detection]) -> List[Detection]:
    """Merge adjacent horizontal rows or vertical Japanese columns into unified sign blocks."""
    n = len(detections)
    if n <= 1:
        return detections

    parent = list(range(n))
    group_orient: Dict[int, str] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int, orient: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx
            group_orient[rx] = orient

    for i in range(n):
        for j in range(i + 1, n):
            orient = _should_merge_pair(detections[i], detections[j])
            if orient is not None:
                union(i, j, orient)

    clusters: Dict[int, List[Detection]] = {}
    for i, det in enumerate(detections):
        root = find(i)
        clusters.setdefault(root, []).append(det)

    merged: List[Detection] = []
    for root, items in clusters.items():
        if len(items) == 1:
            merged.append(items[0])
            continue
        orient = group_orient.get(root, "horizontal")
        if orient == "vertical":
            # Japanese vertical reading order: right column to left column
            items.sort(key=lambda d: (-(d.bbox[0] + d.bbox[2]) * 0.5, d.bbox[1]))
        else:
            # Horizontal reading order: top row to bottom row, left to right
            items.sort(key=lambda d: (d.bbox[1], d.bbox[0]))

        x1 = min(d.bbox[0] for d in items)
        y1 = min(d.bbox[1] for d in items)
        x2 = max(d.bbox[2] for d in items)
        y2 = max(d.bbox[3] for d in items)
        text = "\n".join(d.text for d in items)
        avg_conf = sum(d.confidence for d in items) / len(items)
        avg_lh = sum(d.line_height for d in items) / len(items)
        merged.append(Detection(bbox=(x1, y1, x2, y2), text=text, confidence=avg_conf, line_height=avg_lh))
    return merged


# =============================================================================
# Temporal Grouping, Watermark Filtering & Frame-Accurate Edge Refinement
# =============================================================================


def _match_track(det: Detection, track: SignTrack) -> float:
    """Return match score (> 0 if matching) between a detection and an open track."""
    iou = compute_iou(det.bbox, track.bbox)
    if iou <= 0.15:
        return 0.0
    consensus = track.consensus_text()
    tsim = text_similarity(det.text, consensus)
    short_pair = len(normalize_text(det.text)) <= 3 and len(normalize_text(consensus)) <= 3

    if iou > 0.50 and tsim >= 0.50:
        return iou + tsim
    if iou > 0.35 and tsim >= 0.70:
        return iou + tsim
    if short_pair and iou > 0.65:
        return iou + 0.5
    return 0.0


def filter_watermarks(
    tracks: List[SignTrack],
    video_w: int,
    video_h: int,
    scanned_frames: int,
) -> List[SignTrack]:
    """Drop persistent TV logos/corner watermarks spanning >60% of the scan."""
    kept: List[SignTrack] = []
    for tr in tracks:
        span = tr.last_frame - tr.first_frame + 1
        frac = span / max(1, scanned_frames)
        cx, cy = tr.center()
        in_corner_or_edge = (
            cx < video_w * 0.22 or cx > video_w * 0.78 or cy < video_h * 0.18
        )
        if scanned_frames >= 30 and frac > 0.60 and in_corner_or_edge:
            continue
        if scanned_frames >= 60 and frac > 0.85:
            continue
        kept.append(tr)
    return kept


def scan_video_for_tracks(
    video_path: str,
    ocr_engine: Any,
    frame_step: int,
    ignore_bottom_pct: int,
    start_frame_opt: Optional[int],
    end_frame_opt: Optional[int],
) -> Tuple[List[SignTrack], int, int, float, int, int]:
    """Sequentially sample video frames and build continuous sign tracks."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if video_fps <= 0.0:
        video_fps = 23.976

    if total_frames <= 0:
        # Fallback if container metadata omits frame count
        total_frames = 0

    scan_start = max(0, int(start_frame_opt)) if start_frame_opt is not None else 0
    if end_frame_opt is not None:
        scan_end = int(end_frame_opt)
        if total_frames > 0:
            scan_end = min(total_frames - 1, scan_end)
    else:
        scan_end = total_frames - 1 if total_frames > 0 else 10**9

    crop_h = max(1, int(round(video_h * (100.0 - max(0, min(90, ignore_bottom_pct))) / 100.0)))
    step = max(1, int(frame_step))
    scale = (MAX_OCR_WIDTH / float(video_w)) if video_w > MAX_OCR_WIDTH else 1.0
    inv_scale = 1.0 / scale

    if scan_start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, scan_start)

    open_tracks: List[SignTrack] = []
    closed_tracks: List[SignTrack] = []
    next_id = 1
    frame_idx = scan_start
    last_reported_pct = -1
    scanned_frames = max(1, (scan_end - scan_start + 1)) if scan_end < 10**8 else 0

    emit_progress(5, "Scanning video frames for signs...")

    while frame_idx <= scan_end:
        is_sample = ((frame_idx - scan_start) % step == 0)
        if not is_sample:
            ok = cap.grab()
            if not ok:
                break
            frame_idx += 1
            continue

        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            break

        cropped = frame_bgr[:crop_h, :]
        if scale < 1.0:
            ocr_img = cv2.resize(
                cropped,
                (max(1, int(round(cropped.shape[1] * scale))), max(1, int(round(cropped.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            ocr_img = cropped

        raw_dets = run_ocr(ocr_engine, ocr_img)
        detections: List[Detection] = []
        for (x1, y1, x2, y2), text, conf in raw_dets:
            bx1, by1, bx2, by2 = x1 * inv_scale, y1 * inv_scale, x2 * inv_scale, y2 * inv_scale
            detections.append(
                Detection(bbox=(bx1, by1, bx2, by2), text=text, confidence=conf, line_height=max(1.0, by2 - by1))
            )

        merged_dets = merge_multiline_detections(detections)

        # Close tracks that exceeded 1-sample gap tolerance
        still_open: List[SignTrack] = []
        for tr in open_tracks:
            if frame_idx - tr.last_frame > step * 2:
                closed_tracks.append(tr)
            else:
                still_open.append(tr)
        open_tracks = still_open

        # Greedy best-score association between detections and open tracks
        used_tracks = set()
        used_dets = set()
        pairs: List[Tuple[float, int, int]] = []
        for di, det in enumerate(merged_dets):
            for ti, tr in enumerate(open_tracks):
                score = _match_track(det, tr)
                if score > 0.0:
                    pairs.append((score, di, ti))
        pairs.sort(reverse=True, key=lambda p: p[0])

        for _, di, ti in pairs:
            if di in used_dets or ti in used_tracks:
                continue
            used_dets.add(di)
            used_tracks.add(ti)
            open_tracks[ti].add_observation(frame_idx, merged_dets[di], frame_bgr, video_w, video_h)

        for di, det in enumerate(merged_dets):
            if di in used_dets:
                continue
            tr = SignTrack(
                track_id=next_id,
                first_frame=frame_idx,
                last_frame=frame_idx,
                bbox=det.bbox,
                best_frame=frame_idx,
                best_confidence=-1.0,
                best_line_height=det.line_height,
            )
            next_id += 1
            tr.add_observation(frame_idx, det, frame_bgr, video_w, video_h)
            open_tracks.append(tr)

        if scan_end < 10**8:
            pct = 5 + int(55.0 * (frame_idx - scan_start) / max(1, scan_end - scan_start))
            if pct >= last_reported_pct + 2:
                last_reported_pct = pct
                emit_progress(pct, f"Scanning frame {frame_idx}/{scan_end} ({len(open_tracks) + len(closed_tracks)} tracks)...")

        frame_idx += 1

    cap.release()
    all_tracks = closed_tracks + open_tracks
    actual_end = max(scan_start, frame_idx - 1)
    if scanned_frames == 0:
        scanned_frames = max(1, actual_end - scan_start + 1)

    filtered = filter_watermarks(all_tracks, video_w, video_h, scanned_frames)
    return filtered, video_w, video_h, video_fps, scan_start, actual_end


def refine_track_boundaries(
    video_path: str,
    tracks: List[SignTrack],
    frame_step: int,
    scan_start: int,
    scan_end: int,
) -> List[SignTrack]:
    """Step frame-by-frame inside a tight local window around each track's edges."""
    if not tracks:
        return []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return tracks

    margin = max(2, frame_step * 2)
    threshold = 0.45
    refined: List[SignTrack] = []
    total = len(tracks)

    for idx, tr in enumerate(tracks):
        pct = 60 + int(20.0 * idx / max(1, total))
        emit_progress(pct, f"Refining boundaries ({idx + 1}/{total})...")

        if tr.best_ref_patch is None:
            if (tr.last_frame - tr.first_frame + 1) >= MIN_EVENT_FRAMES:
                refined.append(tr)
            continue

        # Refine start frame sequentially forward over [win_start, first_frame]
        win_start = max(scan_start, tr.first_frame - margin)
        start_scores: Dict[int, float] = {}
        cap.set(cv2.CAP_PROP_POS_FRAMES, win_start)
        f = win_start
        while f <= tr.first_frame:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            start_scores[f] = patch_similarity(frame_bgr, tr.bbox, tr.best_ref_patch)
            f += 1

        exact_start = tr.first_frame
        for f in range(tr.first_frame, win_start - 1, -1):
            if start_scores.get(f, 0.0) >= threshold:
                exact_start = f
            else:
                break

        # Refine end frame sequentially forward over [last_frame, win_end]
        win_end = min(scan_end, tr.last_frame + margin)
        end_scores: Dict[int, float] = {}
        cap.set(cv2.CAP_PROP_POS_FRAMES, tr.last_frame)
        f = tr.last_frame
        while f <= win_end:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            end_scores[f] = patch_similarity(frame_bgr, tr.bbox, tr.best_ref_patch)
            f += 1

        exact_end = tr.last_frame
        for f in range(tr.last_frame, win_end + 1):
            if end_scores.get(f, 0.0) >= threshold:
                exact_end = f
            else:
                break

        tr.first_frame = exact_start
        tr.last_frame = exact_end

        if (tr.last_frame - tr.first_frame + 1) >= MIN_EVENT_FRAMES:
            refined.append(tr)

    cap.release()
    return refined


# =============================================================================
# Batched Multimodal Gemini Arabic Translation
# =============================================================================


def resolve_gemini_model(requested_model: str) -> str:
    model = (requested_model or "").strip() or DEFAULT_MODEL
    if model.startswith(DEPRECATED_MODEL_PREFIXES):
        log_stderr(f"Warning: model '{model}' is deprecated; substituting '{FALLBACK_MODEL}'.")
        return FALLBACK_MODEL
    return model


def _build_gemini_batch_input(
    batch_items: List[Tuple[int, str, Optional[bytes]]],
    send_thumbnails: bool,
) -> List[Dict[str, Any]]:
    lead = (
        f"Process the following {len(batch_items)} detected anime on-screen sign(s). "
        "For each Sign ID, validate whether it is a real sign (not OCR noise), fix OCR errors "
        "in cleaned_original, and translate it into concise, natural Arabic in arabic_translation."
    )
    parts: List[Dict[str, Any]] = [{"type": "text", "text": lead}]
    for sign_id, raw_text, thumb_jpeg in batch_items:
        parts.append({"type": "text", "text": f"Sign ID {sign_id} | Raw OCR: {raw_text}"})
        if send_thumbnails and thumb_jpeg:
            parts.append(
                {
                    "type": "image",
                    "data": base64.b64encode(thumb_jpeg).decode("ascii"),
                    "mime_type": "image/jpeg",
                }
            )
    return parts


def translate_tracks_with_gemini(
    tracks: List[SignTrack],
    api_key: str,
    model_name: str,
    send_thumbnails: bool,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Deduplicate tracks and translate all unique signs via batched Gemini requests."""
    if not tracks:
        return [], False

    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        emit_progress(85, "No Gemini API key provided; using raw OCR text as placeholders.")
        results: List[Dict[str, Any]] = []
        for tr in tracks:
            orig = tr.consensus_text()
            results.append({"track": tr, "original_text": orig, "arabic_text": orig})
        return results, False

    from google import genai

    effective_model = resolve_gemini_model(model_name)
    client = genai.Client(api_key=cleaned_key)

    # Deduplicate recurring identical signs
    unique_map: Dict[str, int] = {}
    unique_items: List[Tuple[int, str, Optional[bytes]]] = []
    track_to_sign_id: List[int] = []

    for tr in tracks:
        raw_text = tr.consensus_text()
        norm_key = normalize_text(raw_text)
        if norm_key not in unique_map:
            sid = len(unique_items)
            unique_map[norm_key] = sid
            unique_items.append((sid, raw_text, tr.best_thumbnail_jpeg))
        track_to_sign_id.append(unique_map[norm_key])

    decisions: Dict[int, Dict[str, Any]] = {}
    num_batches = (len(unique_items) + GEMINI_BATCH_SIZE - 1) // GEMINI_BATCH_SIZE

    for b_idx in range(num_batches):
        start = b_idx * GEMINI_BATCH_SIZE
        end = min(len(unique_items), start + GEMINI_BATCH_SIZE)
        batch = unique_items[start:end]
        pct = 82 + int(15.0 * b_idx / max(1, num_batches))
        emit_progress(pct, f"Translating {len(batch)} unique sign(s) with {effective_model}...")

        input_parts = _build_gemini_batch_input(batch, send_thumbnails)
        interaction = client.interactions.create(
            model=effective_model,
            system_instruction=SYSTEM_PROMPT,
            input=input_parts,
            store=False,
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": RESPONSE_SCHEMA,
            },
        )
        raw_json = getattr(interaction, "output_text", None) or ""
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Gemini returned invalid JSON: {exc}\nRaw output: {raw_json[:300]}") from exc

        for entry in parsed.get("signs", []):
            if isinstance(entry, dict) and "id" in entry:
                decisions[int(entry["id"])] = entry

    translated_results: List[Dict[str, Any]] = []
    for tr, sid in zip(tracks, track_to_sign_id):
        raw_text = tr.consensus_text()
        entry = decisions.get(sid)
        if entry is not None:
            if not entry.get("is_valid_sign", True):
                continue
            cleaned_orig = str(entry.get("cleaned_original") or raw_text).strip()
            arabic_text = str(entry.get("arabic_translation") or cleaned_orig).strip()
        else:
            cleaned_orig = raw_text
            arabic_text = raw_text
        translated_results.append(
            {"track": tr, "original_text": cleaned_orig, "arabic_text": arabic_text}
        )

    return translated_results, True


# =============================================================================
# Pipeline Orchestration & Output Assembly
# =============================================================================


def build_output_events(
    translated_items: List[Dict[str, Any]],
    video_w: int,
    video_h: int,
    play_res_x: int,
    play_res_y: int,
    fps: float,
) -> List[Dict[str, Any]]:
    sx = play_res_x / float(max(1, video_w))
    sy = play_res_y / float(max(1, video_h))
    events: List[Dict[str, Any]] = []

    for item in translated_items:
        tr: SignTrack = item["track"]
        cx, cy = tr.center()
        start_ms = int(round((tr.first_frame / fps) * 1000.0))
        end_ms = int(round(((tr.last_frame + 1) / fps) * 1000.0))
        if end_ms <= start_ms:
            end_ms = start_ms + max(1, int(round(1000.0 / fps)))

        est_fs = max(12, int(round(tr.average_line_height() * sy * 1.05)))
        events.append(
            {
                "start_frame": int(tr.first_frame),
                "end_frame": int(tr.last_frame),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "center_x": int(round(cx * sx)),
                "center_y": int(round(cy * sy)),
                "arabic_text": item["arabic_text"],
                "original_text": item["original_text"],
                "estimated_fs": est_fs,
                "estimated_color": tr.best_color,
                "confidence": round(tr.mean_confidence(), 4),
            }
        )

    events.sort(key=lambda e: (e["start_frame"], e["center_y"], e["center_x"]))
    return events


def run_self_test() -> int:
    """Verify runtime imports, bundled RapidOCR ONNX models, and offline inference."""
    import onnxruntime
    from google import genai  # noqa: F401

    engine = create_ocr_engine()
    img = Image.new("RGB", (320, 120), (16, 16, 32))
    draw = ImageDraw.Draw(img)
    draw.text((40, 45), "SIGN TEST", fill=(255, 255, 255))
    arr_bgr = np.array(img)[:, :, ::-1]
    dets = run_ocr(engine, arr_bgr)
    recognized = " ".join(t for _, t, _ in dets)
    log_stderr(f"aegisub-sign-hunter v{VERSION} self-test OK")
    log_stderr(f"  onnxruntime: {onnxruntime.__version__}")
    log_stderr(f"  cv2: {cv2.__version__}")
    log_stderr(f"  ocr_model_dir: {_resolve_bundled_model_dir()}")
    log_stderr(f"  synthetic_ocr: {recognized!r}")
    if not dets:
        log_stderr("ERROR: OCR returned no detections on synthetic self-test image.")
        return 1
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan anime video frames for Japanese/English signs and translate them to Arabic."
    )
    parser.add_argument("--job", help="Path to JSON job config file (preferred when launched from Aegisub).")
    parser.add_argument("--video", help="Path to input video file.")
    parser.add_argument("--output", help="Path to write structured JSON results.")
    parser.add_argument("--api-key", default="", help="Gemini API key (or set GEMINI_API_KEY env var).")
    parser.add_argument("--model", default="", help=f"Gemini model (default: {DEFAULT_MODEL}).")
    parser.add_argument("--frame-step", type=int, default=None, help="Sample every Nth frame (default: 6).")
    parser.add_argument(
        "--ignore-bottom-pct",
        type=int,
        default=None,
        help="Ignore bottom percentage of frame for spoken dialogue (default: 22).",
    )
    parser.add_argument("--play-res-x", type=int, default=None, help="ASS PlayResX (default: video width).")
    parser.add_argument("--play-res-y", type=int, default=None, help="ASS PlayResY (default: video height).")
    parser.add_argument("--fps", type=float, default=None, help="Override video FPS.")
    parser.add_argument("--start-frame", type=int, default=None, help="Optional start frame index.")
    parser.add_argument("--end-frame", type=int, default=None, help="Optional end frame index.")
    parser.add_argument("--no-thumbnails", action="store_true", help="Do not send cropped thumbnails to Gemini.")
    parser.add_argument("--prefetch-models", action="store_true", help="Initialize/verify bundled OCR models and exit.")
    parser.add_argument("--self-test", action="store_true", help="Run offline self-test and exit.")
    parser.add_argument("--version", action="store_true", help="Print worker version and exit.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.version:
        print(VERSION)
        return 0

    if args.prefetch_models:
        create_ocr_engine()
        model_dir = _resolve_bundled_model_dir()
        log_stderr(f"RapidOCR models ready at: {model_dir}")
        if model_dir and model_dir.is_dir():
            for p in sorted(model_dir.glob("*.onnx")):
                log_stderr(f"  - {p.name} ({p.stat().st_size} bytes)")
        return 0

    if args.self_test:
        return run_self_test()

    job: Dict[str, Any] = {}
    if args.job:
        with open(args.job, "r", encoding="utf-8") as fh:
            job = json.load(fh)

    video_path = args.video or job.get("video", "")
    if not video_path:
        log_stderr("ERROR: No input video path specified (--video or job['video']).")
        return 1

    api_key = args.api_key or job.get("api_key", "") or os.environ.get("GEMINI_API_KEY", "")
    model_name = args.model or job.get("model", "") or DEFAULT_MODEL
    frame_step = args.frame_step if args.frame_step is not None else int(job.get("frame_step", 6))
    ignore_bottom_pct = (
        args.ignore_bottom_pct if args.ignore_bottom_pct is not None else int(job.get("ignore_bottom_pct", 22))
    )
    play_res_x_opt = args.play_res_x if args.play_res_x is not None else int(job.get("play_res_x", 0) or 0)
    play_res_y_opt = args.play_res_y if args.play_res_y is not None else int(job.get("play_res_y", 0) or 0)
    fps_opt = args.fps if args.fps is not None else float(job.get("fps", 0.0) or 0.0)
    start_frame_opt = args.start_frame if args.start_frame is not None else job.get("start_frame")
    end_frame_opt = args.end_frame if args.end_frame is not None else job.get("end_frame")
    send_thumbnails = (not args.no_thumbnails) and bool(job.get("send_thumbnails", True))

    try:
        emit_progress(2, "Initializing OCR engine...")
        ocr_engine = create_ocr_engine()

        tracks, video_w, video_h, video_fps, scan_start, scan_end = scan_video_for_tracks(
            video_path=video_path,
            ocr_engine=ocr_engine,
            frame_step=frame_step,
            ignore_bottom_pct=ignore_bottom_pct,
            start_frame_opt=start_frame_opt,
            end_frame_opt=end_frame_opt,
        )

        refined_tracks = refine_track_boundaries(
            video_path=video_path,
            tracks=tracks,
            frame_step=frame_step,
            scan_start=scan_start,
            scan_end=scan_end,
        )

        translated_items, was_translated = translate_tracks_with_gemini(
            tracks=refined_tracks,
            api_key=api_key,
            model_name=model_name,
            send_thumbnails=send_thumbnails,
        )

        play_res_x = play_res_x_opt if play_res_x_opt > 0 else video_w
        play_res_y = play_res_y_opt if play_res_y_opt > 0 else video_h
        effective_fps = fps_opt if fps_opt > 0.0 else video_fps

        events = build_output_events(
            translated_items=translated_items,
            video_w=video_w,
            video_h=video_h,
            play_res_x=play_res_x,
            play_res_y=play_res_y,
            fps=effective_fps,
        )

        payload = {
            "version": VERSION,
            "video": video_path,
            "fps": round(effective_fps, 6),
            "play_res_x": play_res_x,
            "play_res_y": play_res_y,
            "translated": was_translated,
            "events": events,
        }

        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            emit_progress(100, f"Done. Found {len(events)} sign(s).")
            sys.stdout.write(json.dumps({"type": "done", "count": len(events)}) + "\n")
            sys.stdout.flush()
        else:
            sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        return 0
    except Exception as exc:
        log_stderr(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
