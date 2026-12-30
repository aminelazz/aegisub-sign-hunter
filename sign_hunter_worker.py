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
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

VERSION = "1.0.0"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEPRECATED_MODEL_PREFIXES = ("gemini-2.5-", "gemini-2.0-", "gemini-1.5-")
FALLBACK_MODEL = "gemini-helium"

GEMINI_BATCH_SIZE = 40
MAX_OCR_WIDTH = 960
STATIC_FRAME_MAD_THRESHOLD = 1.8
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


class ScanCancelledError(Exception):
    """Raised when the user cancels a running sign hunt scan from the GUI."""


def emit_progress(percent: int, message: str) -> None:
    """Emit a single flushed JSONL progress line on stdout for Aegisub."""
    if sys.stdout is None:
        return
    clamped = max(0, min(100, int(round(percent))))
    payload = {"type": "progress", "percent": clamped, "message": str(message)}
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def log_stderr(message: str) -> None:
    """Write diagnostic output to stderr so stdout stays pure JSONL."""
    if sys.stderr is None:
        return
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
        "Det.limit_type": "max",
        "Det.limit_side_len": 736,
        "Rec.engine_type": EngineType.ONNXRUNTIME,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Rec.lang_type": LangRec.JAPAN,
        "Rec.model_type": ModelType.SMALL,
        "EngineConfig.onnxruntime.enable_cpu_mem_arena": True,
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
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[List[SignTrack], int, int, float, int, int]:
    """Sequentially sample video frames and build continuous sign tracks."""
    progress_fn = progress_cb or emit_progress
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
    samples_seen = 0
    samples_reused = 0
    prev_gray_thumb: Optional[np.ndarray] = None
    prev_merged_dets: List[Detection] = []
    scanned_frames = max(1, (scan_end - scan_start + 1)) if scan_end < 10**8 else 0

    progress_fn(5, "Scanning video frames for signs...")

    while frame_idx <= scan_end:
        if cancel_event is not None and cancel_event.is_set():
            cap.release()
            raise ScanCancelledError("Scan cancelled by user.")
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

        samples_seen += 1
        cropped = frame_bgr[:crop_h, :]
        # Tiny 160x90 grayscale thumbnail to skip redundant OCR on static anime holds
        gray_thumb = cv2.cvtColor(
            cv2.resize(cropped, (160, 90), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        is_static = False
        if prev_gray_thumb is not None:
            diff = cv2.absdiff(gray_thumb, prev_gray_thumb)
            mad = float(cv2.mean(diff)[0])
            if mad < STATIC_FRAME_MAD_THRESHOLD and float(np.percentile(diff, 99)) < 30.0:
                is_static = True

        if is_static:
            samples_reused += 1
            merged_dets = prev_merged_dets
        else:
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
            prev_gray_thumb = gray_thumb
            prev_merged_dets = merged_dets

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
            if pct >= last_reported_pct + 1 or samples_seen % 10 == 0:
                last_reported_pct = pct
                reuse_pct = int(round(100.0 * samples_reused / max(1, samples_seen)))
                progress_fn(
                    pct,
                    f"Frame {frame_idx}/{scan_end} ({len(open_tracks) + len(closed_tracks)} tracks, {reuse_pct}% skipped)",
                )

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
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> List[SignTrack]:
    """Step frame-by-frame inside a tight local window around each track's edges."""
    if not tracks:
        return []

    progress_fn = progress_cb or emit_progress
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return tracks

    margin = max(2, frame_step * 2)
    threshold = 0.45
    refined: List[SignTrack] = []
    total = len(tracks)

    for idx, tr in enumerate(tracks):
        if cancel_event is not None and cancel_event.is_set():
            cap.release()
            raise ScanCancelledError("Scan cancelled by user.")
        pct = 60 + int(20.0 * idx / max(1, total))
        progress_fn(pct, f"Refining boundaries ({idx + 1}/{total})...")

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
    progress_cb: Optional[Callable[[int, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Deduplicate tracks and translate all unique signs via batched Gemini requests."""
    if not tracks:
        return [], False

    progress_fn = progress_cb or emit_progress
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        progress_fn(85, "No Gemini API key provided; using raw OCR text as placeholders.")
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
        if cancel_event is not None and cancel_event.is_set():
            raise ScanCancelledError("Scan cancelled by user.")
        start = b_idx * GEMINI_BATCH_SIZE
        end = min(len(unique_items), start + GEMINI_BATCH_SIZE)
        batch = unique_items[start:end]
        pct = 82 + int(15.0 * b_idx / max(1, num_batches))
        progress_fn(pct, f"Translating {len(batch)} unique sign(s) with {effective_model}...")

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


# =============================================================================
# Cross-Platform Config Persistence, Timestamp & ASS Export Helpers
# =============================================================================

DEFAULT_USER_CONFIG: Dict[str, Any] = {
    "worker_path": "",
    "gemini_api_key": "",
    "gemini_model": DEFAULT_MODEL,
    "frame_step": 6,
    "ignore_bottom_pct": 22,
    "target_style": "Sign_AR",
    "send_thumbnails": True,
}


def get_config_path() -> Path:
    """Return cross-platform path to aegisub-sign-hunter.json shared with sign_hunter.lua."""
    if os.name == "nt":
        base = os.environ.get("APPDATA") or os.environ.get("USERPROFILE") or "."
        return Path(base) / "aegisub" / "config" / "aegisub-sign-hunter.json"
    home = os.environ.get("HOME") or str(Path.home())
    return Path(home) / ".config" / "aegisub" / "config" / "aegisub-sign-hunter.json"


def load_user_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load persisted JSON settings merged with defaults."""
    path = Path(config_path) if config_path is not None else get_config_path()
    cfg = dict(DEFAULT_USER_CONFIG)
    if not path.is_file():
        return cfg
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return cfg
    if isinstance(loaded, dict):
        for key, default_val in DEFAULT_USER_CONFIG.items():
            if key in loaded and loaded[key] is not None:
                if isinstance(default_val, bool) and isinstance(loaded[key], bool):
                    cfg[key] = loaded[key]
                elif isinstance(default_val, int) and not isinstance(default_val, bool):
                    try:
                        cfg[key] = int(loaded[key])
                    except (TypeError, ValueError):
                        pass
                elif isinstance(default_val, str):
                    cfg[key] = str(loaded[key])
    return cfg


def save_user_config(updates: Dict[str, Any], config_path: Optional[Path] = None) -> None:
    """Persist settings while preserving unrelated keys (such as worker_path from Lua)."""
    path = Path(config_path) if config_path is not None else get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    merged: Dict[str, Any] = dict(DEFAULT_USER_CONFIG)
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                merged.update(existing)
        except Exception:
            pass
    merged.update(updates)
    path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")


def ms_to_timestamp(ms: int) -> str:
    """Format milliseconds as HH:MM:SS.cc (e.g. 00:02:00.00)."""
    total_cs = max(0, int(round(ms / 10.0)))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    seconds, cs = divmod(rem, 100)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{cs:02d}"


def ms_to_ass_time(ms: int) -> str:
    """Format milliseconds as ASS Dialogue timestamp H:MM:SS.cc."""
    total_cs = max(0, int(round(ms / 10.0)))
    hours, rem = divmod(total_cs, 360000)
    minutes, rem = divmod(rem, 6000)
    seconds, cs = divmod(rem, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{cs:02d}"


def timestamp_to_ms(text: str) -> int:
    """Parse HH:MM:SS.cc, MM:SS.cc, MM:SS, or seconds into integer milliseconds."""
    raw = str(text or "").strip()
    if not raw:
        raise ValueError("Timestamp cannot be empty.")
    parts = raw.split(":")
    if len(parts) == 3:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
    elif len(parts) == 2:
        hours = 0
        minutes = int(parts[0])
        seconds = float(parts[1])
    elif len(parts) == 1:
        hours = 0
        minutes = 0
        seconds = float(parts[0])
    else:
        raise ValueError(f"Invalid timestamp format: {raw!r}")
    if hours < 0 or minutes < 0 or seconds < 0:
        raise ValueError(f"Timestamp must be non-negative: {raw!r}")
    return int(round((hours * 3600.0 + minutes * 60.0 + seconds) * 1000.0))


def export_events_to_ass(
    events: Sequence[Dict[str, Any]],
    ass_path: str | Path,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    target_style: str = "Sign_AR",
) -> None:
    """Write reviewed sign events to a standalone UTF-8 .ass subtitle file."""
    style = (target_style or "Sign_AR").strip() or "Sign_AR"
    rx = max(1, int(play_res_x or 1920))
    ry = max(1, int(play_res_y or 1080))
    fontsize = max(24, int(round(ry * 0.045)))

    lines: List[str] = [
        "[Script Info]",
        "; Script generated by aegisub-sign-hunter",
        "ScriptType: v4.00+",
        f"PlayResX: {rx}",
        f"PlayResY: {ry}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: {style},Arial,{fontsize},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,"
        "-1,0,0,0,100,100,0,0,1,2,1,5,20,20,20,-1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for ev in events:
        start_ms = int(ev.get("start_ms", 0))
        end_ms = max(start_ms + 100, int(ev.get("end_ms", start_ms + 1000)))
        cx = int(round(float(ev.get("center_x", 0))))
        cy = int(round(float(ev.get("center_y", 0))))
        arabic_raw = str(ev.get("arabic_text") or ev.get("original_text") or "")
        arabic_ass = arabic_raw.replace("\r\n", "\\N").replace("\n", "\\N").replace("\r", "")
        orig_raw = str(ev.get("original_text") or "")
        orig_clean = re.sub(r"[\r\n]+", " ", orig_raw).strip()
        est_fs = int(round(float(ev.get("estimated_fs", 0) or 0)))
        est_color = str(ev.get("estimated_color") or "#FFFFFF")
        effect = f"orig:{orig_clean} | fs:{est_fs} | color:{est_color}"
        text = f"{{\\an5\\pos({cx},{cy})}}{arabic_ass}"
        lines.append(
            f"Dialogue: 0,{ms_to_ass_time(start_ms)},{ms_to_ass_time(end_ms)},{style},,0,0,0,{effect},{text}"
        )

    Path(ass_path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# Dual-Mode Tkinter Studio GUI (Aegisub Bridge & Standalone Mode)
# =============================================================================

PREVIEW_WIDTH = 320
PREVIEW_HEIGHT = 180


class SignHunterStudioApp:
    """Dual-mode Tkinter GUI wrapper around the existing OCR + Gemini sign pipeline."""

    def __init__(
        self,
        root: Any,
        aegisub_payload: Optional[Dict[str, Any]] = None,
        config_path: Optional[Path] = None,
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.root = root
        self.aegisub_payload = aegisub_payload
        self.aegisub_mode = aegisub_payload is not None
        self.config_path = config_path

        self.cfg = load_user_config(config_path)
        self.events: List[Dict[str, Any]] = []
        self.last_meta: Dict[str, Any] = {
            "fps": float((aegisub_payload or {}).get("fps") or 23.976),
            "play_res_x": int((aegisub_payload or {}).get("play_res_x") or 1920),
            "play_res_y": int((aegisub_payload or {}).get("play_res_y") or 1080),
            "translated": False,
        }
        self._cancel_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._preview_base_rgb: Optional[Image.Image] = None
        self._preview_photo: Any = None
        self._preview_canvas_img_id: Optional[int] = None

        mode_label = "Aegisub Bridge" if self.aegisub_mode else "Standalone"
        self.root.title(f"Sign Hunter Studio v{VERSION} ({mode_label})")
        self.root.geometry("980x700")
        self.root.minsize(820, 600)

        # Variables
        initial_video = str((aegisub_payload or {}).get("video") or "")
        self.video_var = tk.StringVar(value=initial_video)

        payload_start_ms = (aegisub_payload or {}).get("start_ms")
        payload_end_ms = (aegisub_payload or {}).get("end_ms")
        default_start = ms_to_timestamp(int(payload_start_ms)) if payload_start_ms is not None else "00:00:00.00"
        default_end = ms_to_timestamp(int(payload_end_ms)) if payload_end_ms is not None else "00:02:00.00"
        self.limit_range_var = tk.BooleanVar(value=bool((aegisub_payload or {}).get("limit_to_range", False)))
        self.start_time_var = tk.StringVar(value=default_start)
        self.end_time_var = tk.StringVar(value=default_end)

        self.api_key_var = tk.StringVar(value=str(self.cfg.get("gemini_api_key", "")))
        self.model_var = tk.StringVar(value=str(self.cfg.get("gemini_model", DEFAULT_MODEL)))
        self.target_style_var = tk.StringVar(value=str(self.cfg.get("target_style", "Sign_AR")))
        self.scan_step_var = tk.StringVar(value=str(self.cfg.get("frame_step", 6)))
        self.ignore_bottom_var = tk.StringVar(value=str(self.cfg.get("ignore_bottom_pct", 22)))
        self.send_thumbnails_var = tk.BooleanVar(value=bool(self.cfg.get("send_thumbnails", True)))

        self.progress_var = tk.DoubleVar(value=0.0)
        self.status_var = tk.StringVar(value="Ready.")

        self._build_ui()
        self._toggle_time_range_fields()
        self.ignore_bottom_var.trace_add("write", lambda *_: self._refresh_preview_overlay())

        if initial_video and Path(initial_video).is_file():
            self._load_preview_frame(initial_video)
        else:
            self._refresh_preview_overlay()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        tk = self.tk
        ttk = self.ttk

        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        # 1. Video File Picker
        video_frame = ttk.LabelFrame(outer, text="Video Source", padding=8)
        video_frame.pack(fill=tk.X, pady=(0, 8))
        video_frame.columnconfigure(0, weight=1)

        self.video_entry = ttk.Entry(video_frame, textvariable=self.video_var)
        self.video_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.browse_video_btn = ttk.Button(video_frame, text="Browse Video...", command=self._browse_video)
        self.browse_video_btn.grid(row=0, column=1)

        # Optional Time Range Filter
        range_frame = ttk.Frame(video_frame)
        range_frame.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.limit_range_cb = ttk.Checkbutton(
            range_frame,
            text="Limit to Time Range",
            variable=self.limit_range_var,
            command=self._toggle_time_range_fields,
        )
        self.limit_range_cb.pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(range_frame, text="Start Time:").pack(side=tk.LEFT)
        self.start_time_entry = ttk.Entry(range_frame, textvariable=self.start_time_var, width=14)
        self.start_time_entry.pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(range_frame, text="End Time:").pack(side=tk.LEFT)
        self.end_time_entry = ttk.Entry(range_frame, textvariable=self.end_time_var, width=14)
        self.end_time_entry.pack(side=tk.LEFT, padx=(4, 0))

        # 2. Settings + Frame Preview
        mid_frame = ttk.Frame(outer)
        mid_frame.pack(fill=tk.X, pady=(0, 8))
        mid_frame.columnconfigure(0, weight=1)

        settings_frame = ttk.LabelFrame(mid_frame, text="Detection & Translation Settings", padding=8)
        settings_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        settings_frame.columnconfigure(1, weight=1)
        settings_frame.columnconfigure(3, weight=1)

        ttk.Label(settings_frame, text="Gemini API Key:").grid(row=0, column=0, sticky="w", pady=2)
        self.api_key_entry = ttk.Entry(settings_frame, textvariable=self.api_key_var, show="*")
        self.api_key_entry.grid(row=0, column=1, columnspan=3, sticky="ew", padx=(6, 0), pady=2)

        ttk.Label(settings_frame, text="Gemini Model:").grid(row=1, column=0, sticky="w", pady=2)
        self.model_entry = ttk.Entry(settings_frame, textvariable=self.model_var)
        self.model_entry.grid(row=1, column=1, sticky="ew", padx=(6, 12), pady=2)

        ttk.Label(settings_frame, text="Target Style:").grid(row=1, column=2, sticky="w", pady=2)
        self.target_style_entry = ttk.Entry(settings_frame, textvariable=self.target_style_var)
        self.target_style_entry.grid(row=1, column=3, sticky="ew", padx=(6, 0), pady=2)

        ttk.Label(settings_frame, text="Scan Step:").grid(row=2, column=0, sticky="w", pady=2)
        self.scan_step_spin = ttk.Spinbox(settings_frame, from_=1, to=120, textvariable=self.scan_step_var, width=8)
        self.scan_step_spin.grid(row=2, column=1, sticky="w", padx=(6, 12), pady=2)

        ttk.Label(settings_frame, text="Ignore Bottom Dialogue Zone (%):").grid(row=2, column=2, sticky="w", pady=2)
        self.ignore_bottom_spin = ttk.Spinbox(
            settings_frame, from_=0, to=80, textvariable=self.ignore_bottom_var, width=8
        )
        self.ignore_bottom_spin.grid(row=2, column=3, sticky="w", padx=(6, 0), pady=2)

        self.send_thumbs_cb = ttk.Checkbutton(
            settings_frame,
            text="Send cropped sign thumbnails to Gemini",
            variable=self.send_thumbnails_var,
        )
        self.send_thumbs_cb.grid(row=3, column=0, columnspan=4, sticky="w", pady=(6, 0))

        preview_frame = ttk.LabelFrame(mid_frame, text="Ignored Bottom Zone Preview", padding=6)
        preview_frame.grid(row=0, column=1, sticky="n")
        self.preview_canvas = tk.Canvas(
            preview_frame,
            width=PREVIEW_WIDTH,
            height=PREVIEW_HEIGHT,
            bg="#141824",
            highlightthickness=1,
            highlightbackground="#444",
        )
        self.preview_canvas.pack()

        # 3. Background Scan Controls
        ctrl_frame = ttk.Frame(outer)
        ctrl_frame.pack(fill=tk.X, pady=(0, 8))
        self.start_btn = ttk.Button(ctrl_frame, text="Start Sign Hunt", command=self._start_scan)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.cancel_btn = ttk.Button(ctrl_frame, text="Cancel", command=self._cancel_scan, state=tk.DISABLED)
        self.cancel_btn.pack(side=tk.LEFT, padx=(0, 12))
        self.progress_bar = ttk.Progressbar(ctrl_frame, variable=self.progress_var, maximum=100.0)
        self.progress_bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        self.status_label = ttk.Label(ctrl_frame, textvariable=self.status_var, width=36, anchor="w")
        self.status_label.pack(side=tk.LEFT)

        # 4. Interactive Results Review Table
        table_frame = ttk.LabelFrame(outer, text="Detected Signs Review (double-click row to edit Arabic, Delete to remove)", padding=6)
        table_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        columns = ("num", "start", "end", "pos", "original", "arabic")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="extended")
        self.tree.heading("num", text="#")
        self.tree.heading("start", text="Start")
        self.tree.heading("end", text="End")
        self.tree.heading("pos", text="Pos (X, Y)")
        self.tree.heading("original", text="Original OCR")
        self.tree.heading("arabic", text="Arabic Translation")

        self.tree.column("num", width=42, anchor="center", stretch=False)
        self.tree.column("start", width=98, anchor="center", stretch=False)
        self.tree.column("end", width=98, anchor="center", stretch=False)
        self.tree.column("pos", width=96, anchor="center", stretch=False)
        self.tree.column("original", width=260, anchor="w")
        self.tree.column("arabic", width=310, anchor="e")

        scrollbar = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")

        self.tree.bind("<Double-1>", self._on_row_double_click)
        self.tree.bind("<Delete>", self._on_delete_selected)
        self.tree.bind("<BackSpace>", self._on_delete_selected)

        row_actions = ttk.Frame(table_frame)
        row_actions.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Button(row_actions, text="Edit Selected", command=self._edit_selected_row).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(row_actions, text="Delete Selected", command=self._on_delete_selected).pack(side=tk.LEFT)

        # 5. Bottom Action Bar
        bottom_frame = ttk.Frame(outer)
        bottom_frame.pack(fill=tk.X)

        if self.aegisub_mode:
            self.primary_action_btn = ttk.Button(
                bottom_frame, text="Insert into Aegisub", command=self._on_insert_into_aegisub
            )
        else:
            self.primary_action_btn = ttk.Button(
                bottom_frame, text="Export .ass File...", command=self._on_export_ass
            )
        self.primary_action_btn.pack(side=tk.RIGHT, padx=(6, 0))
        self.close_btn = ttk.Button(bottom_frame, text="Close", command=self._on_close)
        self.close_btn.pack(side=tk.RIGHT)

    def _toggle_time_range_fields(self) -> None:
        state = self.tk.NORMAL if self.limit_range_var.get() else self.tk.DISABLED
        self.start_time_entry.configure(state=state)
        self.end_time_entry.configure(state=state)

    def _collect_settings(self) -> Dict[str, Any]:
        try:
            frame_step = max(1, min(120, int(self.scan_step_var.get().strip() or 6)))
        except ValueError:
            frame_step = 6
        try:
            ignore_pct = max(0, min(80, int(self.ignore_bottom_var.get().strip() or 22)))
        except ValueError:
            ignore_pct = 22
        return {
            "gemini_api_key": self.api_key_var.get().strip(),
            "gemini_model": self.model_var.get().strip() or DEFAULT_MODEL,
            "frame_step": frame_step,
            "ignore_bottom_pct": ignore_pct,
            "target_style": self.target_style_var.get().strip() or "Sign_AR",
            "send_thumbnails": bool(self.send_thumbnails_var.get()),
        }

    def _persist_settings(self) -> Dict[str, Any]:
        settings = self._collect_settings()
        save_user_config(settings, self.config_path)
        return settings

    def _browse_video(self) -> None:
        from tkinter import filedialog

        initial_dir = str(Path(self.video_var.get()).parent) if self.video_var.get() else ""
        chosen = filedialog.askopenfilename(
            parent=self.root,
            title="Select Video File",
            initialdir=initial_dir or None,
            filetypes=[("Video Files", "*.mp4 *.mkv *.avi *.mov"), ("All Files", "*.*")],
        )
        if chosen:
            self.video_var.set(chosen)
            self._load_preview_frame(chosen)

    def _load_preview_frame(self, video_path: str) -> None:
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                self._preview_base_rgb = None
                self._refresh_preview_overlay()
                return
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            target_frame = min(max(0, total // 10), max(0, total - 1)) if total > 0 else 0
            if target_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame_bgr = cap.read()
            cap.release()
            if ok and frame_bgr is not None:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                pil_img.thumbnail((PREVIEW_WIDTH, PREVIEW_HEIGHT), Image.Resampling.LANCZOS)
                canvas_img = Image.new("RGB", (PREVIEW_WIDTH, PREVIEW_HEIGHT), (18, 22, 34))
                ox = (PREVIEW_WIDTH - pil_img.width) // 2
                oy = (PREVIEW_HEIGHT - pil_img.height) // 2
                canvas_img.paste(pil_img, (ox, oy))
                self._preview_base_rgb = canvas_img
            else:
                self._preview_base_rgb = None
        except Exception:
            self._preview_base_rgb = None
        self._refresh_preview_overlay()

    def _refresh_preview_overlay(self) -> None:
        from PIL import ImageTk

        try:
            pct = max(0, min(80, int(self.ignore_bottom_var.get().strip() or 0)))
        except ValueError:
            pct = 22

        if self._preview_base_rgb is not None:
            base = self._preview_base_rgb.convert("RGBA")
        else:
            base = Image.new("RGBA", (PREVIEW_WIDTH, PREVIEW_HEIGHT), (20, 24, 36, 255))
            d_bg = ImageDraw.Draw(base)
            d_bg.text((100, 72), "No Video Loaded", fill=(160, 170, 190, 255))

        overlay = Image.new("RGBA", (PREVIEW_WIDTH, PREVIEW_HEIGHT), (0, 0, 0, 0))
        if pct > 0:
            cut_y = max(0, min(PREVIEW_HEIGHT, int(round(PREVIEW_HEIGHT * (100.0 - pct) / 100.0))))
            draw = ImageDraw.Draw(overlay)
            draw.rectangle((0, cut_y, PREVIEW_WIDTH, PREVIEW_HEIGHT), fill=(220, 40, 40, 115))
            draw.line((0, cut_y, PREVIEW_WIDTH, cut_y), fill=(255, 80, 80, 230), width=2)
            draw.text((8, min(PREVIEW_HEIGHT - 16, cut_y + 4)), f"Ignored: {pct}%", fill=(255, 240, 240, 255))

        composited = Image.alpha_composite(base, overlay).convert("RGB")
        self._preview_photo = ImageTk.PhotoImage(composited)
        if self._preview_canvas_img_id is None:
            self._preview_canvas_img_id = self.preview_canvas.create_image(0, 0, anchor="nw", image=self._preview_photo)
        else:
            self.preview_canvas.itemconfigure(self._preview_canvas_img_id, image=self._preview_photo)

    def _refresh_table(self) -> None:
        for item_id in self.tree.get_children():
            self.tree.delete(item_id)
        for idx, ev in enumerate(self.events):
            orig_one_line = str(ev.get("original_text", "")).replace("\n", " / ")
            ar_one_line = str(ev.get("arabic_text", "")).replace("\n", " / ")
            self.tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(
                    idx + 1,
                    ms_to_timestamp(int(ev.get("start_ms", 0))),
                    ms_to_timestamp(int(ev.get("end_ms", 0))),
                    f"({int(ev.get('center_x', 0))}, {int(ev.get('center_y', 0))})",
                    orig_one_line,
                    ar_one_line,
                ),
            )

    def _on_row_double_click(self, _event: Any = None) -> None:
        self._edit_selected_row()

    def _edit_selected_row(self) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        idx = int(selected[0])
        if idx < 0 or idx >= len(self.events):
            return
        ev = self.events[idx]
        tk = self.tk
        ttk = self.ttk

        dlg = tk.Toplevel(self.root)
        dlg.title(f"Edit Sign #{idx + 1}")
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.resizable(True, False)

        body = ttk.Frame(dlg, padding=12)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=1)

        ttk.Label(body, text="Original OCR:").grid(row=0, column=0, sticky="w")
        orig_lbl = ttk.Label(body, text=str(ev.get("original_text", "")), wraplength=420)
        orig_lbl.grid(row=1, column=0, sticky="w", pady=(2, 8))

        ttk.Label(body, text="Arabic Translation:").grid(row=2, column=0, sticky="w")
        text_box = tk.Text(body, height=3, width=52)
        text_box.insert("1.0", str(ev.get("arabic_text", "")))
        text_box.grid(row=3, column=0, sticky="ew", pady=(2, 10))
        text_box.focus_set()

        btns = ttk.Frame(body)
        btns.grid(row=4, column=0, sticky="e")

        def _save_edit() -> None:
            self.events[idx]["arabic_text"] = text_box.get("1.0", "end-1c").strip()
            self._refresh_table()
            dlg.destroy()

        ttk.Button(btns, text="Cancel", command=dlg.destroy).pack(side=tk.RIGHT, padx=(6, 0))
        ttk.Button(btns, text="Save", command=_save_edit).pack(side=tk.RIGHT)

    def _on_delete_selected(self, _event: Any = None) -> None:
        selected = self.tree.selection()
        if not selected:
            return
        indices = sorted((int(iid) for iid in selected), reverse=True)
        for idx in indices:
            if 0 <= idx < len(self.events):
                del self.events[idx]
        self._refresh_table()
        self.status_var.set(f"Removed {len(indices)} row(s). {len(self.events)} sign(s) remaining.")

    def _start_scan(self) -> None:
        from tkinter import messagebox

        if self._worker_thread is not None and self._worker_thread.is_alive():
            return

        video_path = self.video_var.get().strip()
        if not video_path or not Path(video_path).is_file():
            messagebox.showwarning("Sign Hunter Studio", "Please select a valid video file first.", parent=self.root)
            return

        settings = self._persist_settings()

        start_ms_opt: Optional[int] = None
        end_ms_opt: Optional[int] = None
        if self.limit_range_var.get():
            try:
                start_ms_opt = timestamp_to_ms(self.start_time_var.get())
                end_ms_opt = timestamp_to_ms(self.end_time_var.get())
            except ValueError as exc:
                messagebox.showerror("Invalid Time Range", str(exc), parent=self.root)
                return
            if end_ms_opt <= start_ms_opt:
                messagebox.showerror(
                    "Invalid Time Range", "End Time must be greater than Start Time.", parent=self.root
                )
                return

        self._cancel_event.clear()
        self.start_btn.configure(state=self.tk.DISABLED)
        self.cancel_btn.configure(state=self.tk.NORMAL)
        self.progress_var.set(0.0)
        self.status_var.set("Initializing OCR engine...")

        payload_fps = float((self.aegisub_payload or {}).get("fps") or 0.0)
        payload_rx = int((self.aegisub_payload or {}).get("play_res_x") or 0)
        payload_ry = int((self.aegisub_payload or {}).get("play_res_y") or 0)

        def _ui_progress(percent: int, message: str) -> None:
            self.root.after(0, lambda p=percent, m=message: self._apply_progress(p, m))

        def _run_job() -> None:
            try:
                start_frame_opt: Optional[int] = None
                end_frame_opt: Optional[int] = None
                if start_ms_opt is not None and end_ms_opt is not None:
                    probe_fps = payload_fps
                    if probe_fps <= 0.0:
                        cap = cv2.VideoCapture(video_path)
                        probe_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) if cap.isOpened() else 0.0
                        cap.release()
                    if probe_fps <= 0.0:
                        probe_fps = 23.976
                    start_frame_opt = max(0, int(round((start_ms_opt / 1000.0) * probe_fps)))
                    end_frame_opt = max(start_frame_opt, int(round((end_ms_opt / 1000.0) * probe_fps)))

                ocr_engine = create_ocr_engine()
                tracks, video_w, video_h, video_fps, scan_start, scan_end = scan_video_for_tracks(
                    video_path=video_path,
                    ocr_engine=ocr_engine,
                    frame_step=settings["frame_step"],
                    ignore_bottom_pct=settings["ignore_bottom_pct"],
                    start_frame_opt=start_frame_opt,
                    end_frame_opt=end_frame_opt,
                    progress_cb=_ui_progress,
                    cancel_event=self._cancel_event,
                )
                refined_tracks = refine_track_boundaries(
                    video_path=video_path,
                    tracks=tracks,
                    frame_step=settings["frame_step"],
                    scan_start=scan_start,
                    scan_end=scan_end,
                    progress_cb=_ui_progress,
                    cancel_event=self._cancel_event,
                )
                translated_items, was_translated = translate_tracks_with_gemini(
                    tracks=refined_tracks,
                    api_key=settings["gemini_api_key"],
                    model_name=settings["gemini_model"],
                    send_thumbnails=settings["send_thumbnails"],
                    progress_cb=_ui_progress,
                    cancel_event=self._cancel_event,
                )

                play_res_x = payload_rx if payload_rx > 0 else video_w
                play_res_y = payload_ry if payload_ry > 0 else video_h
                effective_fps = payload_fps if payload_fps > 0.0 else video_fps
                events = build_output_events(
                    translated_items=translated_items,
                    video_w=video_w,
                    video_h=video_h,
                    play_res_x=play_res_x,
                    play_res_y=play_res_y,
                    fps=effective_fps,
                )
                meta = {
                    "fps": round(effective_fps, 6),
                    "play_res_x": play_res_x,
                    "play_res_y": play_res_y,
                    "translated": was_translated,
                }
                self.root.after(0, lambda: self._on_scan_complete(events, meta))
            except ScanCancelledError:
                self.root.after(0, self._on_scan_cancelled)
            except Exception as exc:
                self.root.after(0, lambda e=str(exc): self._on_scan_error(e))

        self._worker_thread = threading.Thread(target=_run_job, daemon=True)
        self._worker_thread.start()

    def _apply_progress(self, percent: int, message: str) -> None:
        self.progress_var.set(float(max(0, min(100, percent))))
        self.status_var.set(message)

    def _reset_scan_buttons(self) -> None:
        self.start_btn.configure(state=self.tk.NORMAL)
        self.cancel_btn.configure(state=self.tk.DISABLED)

    def _on_scan_complete(self, events: List[Dict[str, Any]], meta: Dict[str, Any]) -> None:
        self.events = events
        self.last_meta = meta
        self._refresh_table()
        self.progress_var.set(100.0)
        self.status_var.set(f"Done. Found {len(events)} sign(s).")
        self._reset_scan_buttons()

    def _on_scan_cancelled(self) -> None:
        self.status_var.set("Scan cancelled.")
        self._reset_scan_buttons()

    def _on_scan_error(self, error_text: str) -> None:
        from tkinter import messagebox

        self.status_var.set("Scan failed.")
        self._reset_scan_buttons()
        messagebox.showerror("Sign Hunter Error", error_text, parent=self.root)

    def _cancel_scan(self) -> None:
        self._cancel_event.set()
        self.status_var.set("Cancelling...")

    def _on_insert_into_aegisub(self) -> None:
        settings = self._persist_settings()
        out_path_str = str((self.aegisub_payload or {}).get("output") or "")
        if out_path_str:
            out_path = Path(out_path_str)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": VERSION,
                "video": self.video_var.get().strip(),
                "fps": self.last_meta.get("fps", 23.976),
                "play_res_x": self.last_meta.get("play_res_x", 1920),
                "play_res_y": self.last_meta.get("play_res_y", 1080),
                "target_style": settings["target_style"],
                "translated": bool(self.last_meta.get("translated", False)),
                "events": self.events,
            }
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self._cancel_event.set()
        self.root.destroy()

    def _on_export_ass(self) -> None:
        from tkinter import filedialog, messagebox

        settings = self._persist_settings()
        if not self.events:
            messagebox.showinfo("Export .ass", "No detected signs to export yet.", parent=self.root)
            return
        initial_name = "signs.ass"
        video_val = self.video_var.get().strip()
        if video_val:
            initial_name = Path(video_val).with_suffix(".signs.ass").name
        chosen = filedialog.asksaveasfilename(
            parent=self.root,
            title="Export Arabic Signs to .ass",
            defaultextension=".ass",
            initialfile=initial_name,
            filetypes=[("ASS Subtitle Files", "*.ass"), ("All Files", "*.*")],
        )
        if not chosen:
            return
        export_events_to_ass(
            events=self.events,
            ass_path=chosen,
            play_res_x=int(self.last_meta.get("play_res_x", 1920)),
            play_res_y=int(self.last_meta.get("play_res_y", 1080)),
            target_style=settings["target_style"],
        )
        self.status_var.set(f"Exported {len(self.events)} sign(s) to {Path(chosen).name}")
        messagebox.showinfo("Export Complete", f"Saved {len(self.events)} sign(s) to:\n{chosen}", parent=self.root)

    def _on_close(self) -> None:
        self._persist_settings()
        self._cancel_event.set()
        self.root.destroy()


def launch_gui(aegisub_payload: Optional[Dict[str, Any]] = None) -> int:
    """Launch Sign Hunter Studio Tkinter GUI in Aegisub Bridge or Standalone mode."""
    import tkinter as tk

    root = tk.Tk()
    SignHunterStudioApp(root, aegisub_payload=aegisub_payload)
    root.mainloop()
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan anime video frames for Japanese/English signs and translate them to Arabic."
    )
    parser.add_argument(
        "--aegisub",
        help="Launch Tkinter GUI in Aegisub Bridge Mode using the specified JSON payload file.",
    )
    parser.add_argument("--job", help="Path to JSON job config file (preferred for headless CLI runs).")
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

    if args.aegisub:
        try:
            with open(args.aegisub, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception as exc:
            log_stderr(f"ERROR: Failed to read --aegisub payload: {exc}")
            return 1
        return launch_gui(aegisub_payload=payload)

    if not args.job and not args.video:
        return launch_gui(aegisub_payload=None)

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
            if sys.stdout is not None:
                sys.stdout.write(json.dumps({"type": "done", "count": len(events)}) + "\n")
                sys.stdout.flush()
        else:
            if sys.stdout is not None:
                sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
                sys.stdout.flush()
        return 0
    except Exception as exc:
        log_stderr(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
