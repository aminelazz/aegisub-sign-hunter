from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import sign_hunter_worker as worker  # noqa: E402


def _load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _make_synthetic_video(out_path: Path, num_frames: int = 90) -> None:
    """Create a 640x360 @ 24fps test MP4 with:
    - Upper-frame sign 'CHAPTER 1' on exact frames [15..60]
    - Bottom-zone dialogue subtitle 'SPEECH SUB' (inside bottom 22%, y >= 281)
    - Persistent top-right corner watermark 'TV1' on frames [0..84] (> 80% duration)
    - 1-frame blip 'BLIP' on frame 72 only
    """
    w, h, fps = 640, 360, 24.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    assert writer.isOpened(), "Failed to open cv2.VideoWriter"

    font_sign = _load_font(38)
    font_sub = _load_font(28)
    font_wm = _load_font(20)

    for idx in range(num_frames):
        # Smoothly shifting subtle dark background so frames aren't identical
        bg_val = 20 + (idx % 10)
        img = Image.new("RGB", (w, h), (bg_val, bg_val + 4, bg_val + 16))
        draw = ImageDraw.Draw(img)

        # Persistent corner watermark (frames 0..84)
        if idx <= 84:
            draw.text((w - 65, 14), "TV1", font=font_wm, fill=(210, 210, 210))

        # Main on-screen sign (exact frames 15..60)
        if 15 <= idx <= 60:
            draw.rectangle((180, 90, 460, 155), fill=(15, 20, 45), outline=(255, 220, 120), width=2)
            draw.text((205, 102), "CHAPTER 1", font=font_sign, fill=(255, 230, 140))

        # Bottom dialogue subtitle (inside bottom 22%: y=300..340 out of 360)
        if 10 <= idx <= 50:
            draw.text((220, 305), "SPEECH SUB", font=font_sub, fill=(255, 255, 255))

        # Ultra-short 1-frame blip
        if idx == 72:
            draw.text((250, 180), "BLIP", font=font_sign, fill=(255, 255, 255))

        frame_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        writer.write(frame_bgr)

    writer.release()


def test_merge_multiline_horizontal_and_vertical() -> None:
    # Horizontal stacked sign
    h_dets = [
        worker.Detection(bbox=(100, 100, 300, 140), text="EPISODE 1", confidence=0.95, line_height=40),
        worker.Detection(bbox=(110, 148, 290, 188), text="BEGINNING", confidence=0.92, line_height=40),
        worker.Detection(bbox=(500, 20, 580, 45), text="OTHER", confidence=0.90, line_height=25),
    ]
    merged_h = worker.merge_multiline_detections(h_dets)
    assert len(merged_h) == 2
    texts = {d.text for d in merged_h}
    assert "EPISODE 1\nBEGINNING" in texts
    assert "OTHER" in texts

    # Vertical Japanese columns (right-to-left reading order)
    v_dets = [
        worker.Detection(bbox=(100, 50, 140, 250), text="冒険", confidence=0.93, line_height=200),
        worker.Detection(bbox=(155, 50, 195, 250), text="第一話", confidence=0.94, line_height=200),
    ]
    merged_v = worker.merge_multiline_detections(v_dets)
    assert len(merged_v) == 1
    assert merged_v[0].text == "第一話\n冒険"


def test_estimate_foreground_color() -> None:
    frame = np.full((100, 200, 3), (20, 20, 20), dtype=np.uint8)
    # Draw bright yellow text-like block in BGR (0, 240, 255) -> RGB #FFF000
    cv2.rectangle(frame, (40, 30), (160, 70), (0, 240, 255), thickness=-1)
    color_hex = worker.estimate_foreground_color(frame, (30, 20, 170, 80))
    assert color_hex.startswith("#") and len(color_hex) == 7
    r = int(color_hex[1:3], 16)
    g = int(color_hex[3:5], 16)
    b = int(color_hex[5:7], 16)
    assert r > 200 and g > 200 and b < 60


def test_end_to_end_synthetic_video_offline(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic_ep01.mp4"
    job_path = tmp_path / "job.json"
    out_path = tmp_path / "out.json"
    _make_synthetic_video(video_path, num_frames=90)

    job_path.write_text(
        json.dumps(
            {
                "video": str(video_path),
                "api_key": "",
                "frame_step": 6,
                "ignore_bottom_pct": 22,
                "play_res_x": 1920,
                "play_res_y": 1080,
                "fps": 24.0,
                "send_thumbnails": True,
            }
        ),
        encoding="utf-8",
    )

    rc = worker.main(["--job", str(job_path), "--output", str(out_path)])
    assert rc == 0
    assert out_path.is_file()

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["translated"] is False
    assert payload["play_res_x"] == 1920
    assert payload["play_res_y"] == 1080

    events = payload["events"]
    assert len(events) == 1, f"Expected only CHAPTER 1 sign, got: {events}"
    ev = events[0]
    assert "CHAPTER" in ev["original_text"].upper()
    assert ev["arabic_text"] == ev["original_text"]
    # Exact boundaries [15..60] within ±2 frames
    assert 13 <= ev["start_frame"] <= 17, f"Unexpected start_frame: {ev['start_frame']}"
    assert 58 <= ev["end_frame"] <= 62, f"Unexpected end_frame: {ev['end_frame']}"
    # Center scaled from 640x360 to 1920x1080 (sign box roughly x=205..435 -> 615..1305, y=102..140 -> 306..420)
    assert 700 <= ev["center_x"] <= 1220
    assert 220 <= ev["center_y"] <= 500
    assert ev["estimated_fs"] >= 12
    assert ev["estimated_color"].startswith("#")


def test_gemini_batch_translation_and_noise_filter() -> None:
    dummy_img = b"\xff\xd8\xff\xe0dummyjpeg"
    valid_track = worker.SignTrack(
        track_id=1,
        first_frame=24,
        last_frame=72,
        bbox=(100.0, 50.0, 300.0, 100.0),
        best_frame=48,
        best_confidence=0.95,
        best_line_height=50.0,
        best_thumbnail_jpeg=dummy_img,
    )
    valid_track.add_observation(
        48, worker.Detection((100.0, 50.0, 300.0, 100.0), "第一話\n旅の始まり", 0.95, 50.0)
    )

    noise_track = worker.SignTrack(
        track_id=2,
        first_frame=90,
        last_frame=105,
        bbox=(400.0, 80.0, 440.0, 110.0),
        best_frame=96,
        best_confidence=0.60,
        best_line_height=30.0,
        best_thumbnail_jpeg=dummy_img,
    )
    noise_track.add_observation(
        96, worker.Detection((400.0, 80.0, 440.0, 110.0), ";;;", 0.60, 30.0)
    )

    fake_response_json = json.dumps(
        {
            "signs": [
                {
                    "id": 0,
                    "is_valid_sign": True,
                    "cleaned_original": "第一話\n旅の始まり",
                    "arabic_translation": "الحلقة الأولى\nبداية الرحلة",
                },
                {
                    "id": 1,
                    "is_valid_sign": False,
                    "cleaned_original": ";;;",
                    "arabic_translation": "",
                },
            ]
        },
        ensure_ascii=False,
    )

    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(output_text=fake_response_json)

    with patch("google.genai.Client", return_value=mock_client) as mock_ctor:
        items, was_translated = worker.translate_tracks_with_gemini(
            tracks=[valid_track, noise_track],
            api_key="test-key-123",
            model_name="gemini-2.5-flash-lite",  # Should auto-upgrade from deprecated model
            send_thumbnails=True,
        )

    assert was_translated is True
    mock_ctor.assert_called_once_with(api_key="test-key-123")
    call_kwargs = mock_client.interactions.create.call_args.kwargs
    assert call_kwargs["model"] == "gemini-helium"
    assert call_kwargs["store"] is False
    assert call_kwargs["response_format"]["type"] == "text"
    assert call_kwargs["response_format"]["mime_type"] == "application/json"
    assert "schema" in call_kwargs["response_format"]

    # Confirm base64 thumbnail was sent
    image_parts = [p for p in call_kwargs["input"] if p.get("type") == "image"]
    assert len(image_parts) == 2
    assert image_parts[0]["mime_type"] == "image/jpeg"
    assert base64.b64decode(image_parts[0]["data"]) == dummy_img

    # Noise track must be dropped
    assert len(items) == 1
    assert items[0]["original_text"] == "第一話\n旅の始まり"
    assert items[0]["arabic_text"] == "الحلقة الأولى\nبداية الرحلة"


def test_filter_watermarks() -> None:
    wm = worker.SignTrack(
        track_id=1, first_frame=0, last_frame=80, bbox=(580, 10, 630, 40), best_frame=20, best_confidence=0.9, best_line_height=30
    )
    sign = worker.SignTrack(
        track_id=2, first_frame=20, last_frame=55, bbox=(200, 100, 440, 160), best_frame=30, best_confidence=0.95, best_line_height=60
    )
    kept = worker.filter_watermarks([wm, sign], video_w=640, video_h=360, scanned_frames=100)
    assert [t.track_id for t in kept] == [2]


def test_user_config_preserves_existing_keys(tmp_path: Path) -> None:
    cfg_path = tmp_path / "aegisub" / "config" / "aegisub-sign-hunter.json"
    cfg_path.parent.mkdir(parents=True)
    cfg_path.write_text(json.dumps({"worker_path": "/opt/sign_hunter_worker", "frame_step": 6}), encoding="utf-8")

    worker.save_user_config(
        {"gemini_api_key": "abc-123", "frame_step": 4, "ignore_bottom_pct": 18, "target_style": "Sign_AR_2"},
        config_path=cfg_path,
    )
    loaded = worker.load_user_config(cfg_path)
    assert loaded["worker_path"] == "/opt/sign_hunter_worker"
    assert loaded["gemini_api_key"] == "abc-123"
    assert loaded["frame_step"] == 4
    assert loaded["ignore_bottom_pct"] == 18
    assert loaded["target_style"] == "Sign_AR_2"


def test_timestamp_helpers_and_ass_export(tmp_path: Path) -> None:
    assert worker.ms_to_timestamp(0) == "00:00:00.00"
    assert worker.ms_to_timestamp(120000) == "00:02:00.00"
    assert worker.timestamp_to_ms("00:02:00.00") == 120000
    assert worker.timestamp_to_ms("01:30.50") == 90500
    assert worker.timestamp_to_ms("12.25") == 12250
    assert worker.ms_to_ass_time(5005) == "0:00:05.00"

    ass_file = tmp_path / "exported.ass"
    events = [
        {
            "start_frame": 24,
            "end_frame": 71,
            "start_ms": 1000,
            "end_ms": 3000,
            "center_x": 960,
            "center_y": 240,
            "arabic_text": "الفصل الأول\nبداية الرحلة",
            "original_text": "第一話\n旅の始まり",
            "estimated_fs": 64,
            "estimated_color": "#FFFFFF",
        }
    ]
    worker.export_events_to_ass(events, ass_file, play_res_x=1920, play_res_y=1080, target_style="Sign_AR")
    content = ass_file.read_text(encoding="utf-8")
    assert "PlayResX: 1920" in content
    assert "Style: Sign_AR,Arial," in content
    assert ",-1\n" in content
    assert "Dialogue: 0,0:00:01.00,0:00:03.00,Sign_AR,,0,0,0,orig:第一話 旅の始まり | fs:64 | color:#FFFFFF,{\\an5\\pos(960,240)}الفصل الأول\\Nبداية الرحلة" in content


def test_gui_dual_mode_standalone_and_aegisub_bridge(tmp_path: Path) -> None:
    import tkinter as tk

    cfg_path = tmp_path / "cfg.json"
    out_path = tmp_path / "bridge_out.json"
    video_path = tmp_path / "preview.mp4"
    _make_synthetic_video(video_path, num_frames=20)

    # 1. Standalone mode
    root_sa = tk.Tk()
    root_sa.withdraw()
    app_sa = worker.SignHunterStudioApp(root_sa, aegisub_payload=None, config_path=cfg_path)
    assert app_sa.aegisub_mode is False
    assert app_sa.primary_action_btn.cget("text") == "Export .ass File..."
    assert str(app_sa.start_time_entry.cget("state")) == "disabled"
    app_sa.limit_range_var.set(True)
    app_sa._toggle_time_range_fields()
    assert str(app_sa.start_time_entry.cget("state")) == "normal"
    root_sa.destroy()

    # 2. Aegisub bridge mode
    root_br = tk.Tk()
    root_br.withdraw()
    payload = {
        "video": str(video_path),
        "output": str(out_path),
        "play_res_x": 1920,
        "play_res_y": 1080,
        "fps": 24.0,
        "start_ms": 1000,
        "end_ms": 5000,
    }
    app_br = worker.SignHunterStudioApp(root_br, aegisub_payload=payload, config_path=cfg_path)
    assert app_br.aegisub_mode is True
    assert app_br.primary_action_btn.cget("text") == "Insert into Aegisub"
    assert app_br.video_var.get() == str(video_path)
    assert app_br.start_time_var.get() == "00:00:01.00"
    assert app_br.end_time_var.get() == "00:00:05.00"

    # Populate review table, update overlay, delete second row, edit first row, insert into Aegisub
    app_br.events = [
        {
            "start_frame": 24,
            "end_frame": 48,
            "start_ms": 1000,
            "end_ms": 2000,
            "center_x": 960,
            "center_y": 240,
            "original_text": "CHAPTER 1",
            "arabic_text": "الفصل ١",
            "estimated_fs": 50,
            "estimated_color": "#FFFFFF",
        },
        {
            "start_frame": 60,
            "end_frame": 80,
            "start_ms": 2500,
            "end_ms": 3333,
            "center_x": 400,
            "center_y": 150,
            "original_text": "DELETE ME",
            "arabic_text": "احذفني",
            "estimated_fs": 40,
            "estimated_color": "#FFFFFF",
        },
    ]
    app_br._refresh_table()
    assert len(app_br.tree.get_children()) == 2
    app_br.tree.selection_set("1")
    app_br._on_delete_selected()
    assert len(app_br.events) == 1
    assert app_br.events[0]["original_text"] == "CHAPTER 1"
    app_br.events[0]["arabic_text"] = "الفصل الأول"
    app_br._refresh_table()
    app_br.ignore_bottom_var.set("30")
    app_br.target_style_var.set("Sign_AR_Studio")
    app_br._on_insert_into_aegisub()

    assert out_path.is_file()
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["target_style"] == "Sign_AR_Studio"
    assert len(written["events"]) == 1
    assert written["events"][0]["arabic_text"] == "الفصل الأول"

