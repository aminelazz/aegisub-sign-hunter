# aegisub-sign-hunter

An **Aegisub Automation 4** Lua macro (`sign_hunter.lua`) paired with a CPU-friendly **Python CLI worker** (`sign_hunter_worker.py`) that scans anime episode videos for on-screen Japanese/English signs (ignoring the bottom spoken-dialogue area), refines their exact frame-in/frame-out boundaries, translates them into natural Arabic via Gemini in a single batched multimodal request, and inserts pre-timed, pre-positioned (`{\an5\pos(x,y)}`) guide lines straight into your Aegisub subtitle grid.

## Features

- **Dual-Mode Tkinter GUI (`Sign Hunter Studio` in `sign_hunter_worker.py`)**
  - **Aegisub Bridge Mode (`--aegisub <payload.json>`)**: Launched from Aegisub with the active video path and optional selected-line time range pre-filled; click **Insert into Aegisub** after reviewing/editing detected signs.
  - **Standalone Mode (no CLI args)**: Double-click the executable or run `python sign_hunter_worker.py` to pick any video (`*.mp4;*.mkv;*.avi;*.mov`) and click **Export .ass File...**.
  - Optional **Limit to Time Range** (`Start Time` / `End Time`), live **Ignored Bottom Zone Preview** canvas with shaded red overlay, background scan thread with **Start Sign Hunt** / **Cancel** + progress bar, and an interactive **Results Review Table** (`ttk.Treeview`) supporting double-click Arabic editing and row deletion.
- **Simplified Aegisub Launcher (`sign_hunter.lua`)**
  - Pure Lua 5.1 with zero external Lua dependencies (embedded UTF-8 JSON codec).
  - Persistent config saved automatically to:
    - **Windows:** `%APPDATA%\aegisub\config\aegisub-sign-hunter.json`
    - **Linux / macOS:** `~/.config/aegisub/config/aegisub-sign-hunter.json`
  - **Worker Path** + **Browse...** (`*.py;*.exe;*`) and **Launch Sign Hunter Studio** button.
  - Auto-creates the target style (`Encoding = -1`, Arabic-friendly defaults) if missing.
  - VFR-safe timing via `aegisub.ms_from_frame()` on frame-accurate boundaries.
  - Preserves all existing lines and inserts new guide lines chronologically with `orig:<text> | fs:<size> | color:<hex>` in the `Effect` field.

- **Fast CPU Sign Detection & Translation Worker (`sign_hunter_worker.py`)**
  - Sequential OpenCV frame sampling (`grab()`/`retrieve()`) ignoring the bottom dialogue zone.
  - Offline **RapidOCR (ONNX Runtime)** Japanese + English sign detection (bundled into release binaries).
  - Intra-frame multi-line sign grouping (horizontal top-to-bottom and vertical Japanese right-to-left).
  - Temporal IoU + text-similarity tracking with persistent corner watermark and ultra-short blip filtering.
  - Frame-by-frame boundary refinement around sign fade-ins/cut-outs.
  - Single batched multimodal **`google-genai`** request (`interactions.create` with structured JSON schema) that cleans OCR typos, removes non-sign noise, and translates signs into concise, natural Arabic.
  - Works offline with a blank Gemini API key (inserts raw OCR placeholders).

## Installation

### Option A: Prebuilt Release Binaries (Recommended)

1. Download the archive for your OS from **GitHub Releases**:
   - `aegisub-sign-hunter-windows.zip` (Windows)
   - `aegisub-sign-hunter-linux.zip` (Linux)
2. Extract the archive to a permanent folder (e.g. `C:\Tools\aegisub-sign-hunter\` or `~/tools/aegisub-sign-hunter/`).
3. On Linux, ensure the binary is executable:
   ```bash
   chmod +x sign_hunter_worker
   ```
4. Copy `sign_hunter.lua` into Aegisub's `automation/autoload/` directory (or load it via **Automation → Automation... → Add**).
5. In Aegisub, open your video + `.ass` script, go to **Automation → Sign Hunter (Arabic)**, click **Browse...** to select `sign_hunter_worker.exe` (or `sign_hunter_worker`), enter your Gemini API key, and click **Run**.

### Option B: Run from Source (Python 3.10+)

```bash
pip install -r requirements.txt
python sign_hunter_worker.py --prefetch-models
```

Then point **Worker Path** in the Aegisub dialog to `sign_hunter_worker.py`.

## Standalone CLI Usage

```bash
# Scan with Gemini translation
python sign_hunter_worker.py \
  --video episode01.mkv \
  --output signs.json \
  --api-key "$GEMINI_API_KEY" \
  --frame-step 6 \
  --ignore-bottom-pct 22

# Offline OCR-only scan (no API key)
python sign_hunter_worker.py --video episode01.mkv --output signs.json

# Pre-download bundled ONNX OCR models
python sign_hunter_worker.py --prefetch-models

# Verify runtime & bundled OCR models offline
python sign_hunter_worker.py --self-test
```

## Releases

Pushing a tag matching `v*.*.*` or `X.Y.Z` triggers `.github/workflows/release.yml`, which compiles standalone `--onefile` binaries via PyInstaller on `windows-latest` and `ubuntu-latest` (with Japanese/English ONNX models bundled inside), runs `--self-test` offline, and publishes `aegisub-sign-hunter-windows.zip` and `aegisub-sign-hunter-linux.zip` under the release title `aegisub-sign-hunter v{tag_version}`.

## License

MIT — see [LICENSE](LICENSE).
