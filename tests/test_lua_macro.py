from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LUA_SCRIPT = REPO_ROOT / "sign_hunter.lua"


def _run_lua(code: str) -> str:
    proc = subprocess.run(
        ["lua5.1", "-e", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lua failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc.stdout


def test_lua_syntax_compiles_under_5_1() -> None:
    out = _run_lua('assert(loadfile("sign_hunter.lua")); print("OK")')
    assert "OK" in out


def test_lua_json_utf8_roundtrip_and_surrogates() -> None:
    code = r'''
    local mod = dofile("sign_hunter.lua")
    local sample = {
        arabic = "الحلقة الأولى\nبداية الرحلة",
        japanese = "第一話 \"冒険\"",
        num = 42,
        flt = 23.976,
        flag = true,
        off = false,
        arr = {1, 2, "ثلاثة"},
    }
    local enc = mod.json.encode(sample)
    local dec = mod.json.decode(enc)
    assert(dec.arabic == sample.arabic, "Arabic mismatch")
    assert(dec.japanese == sample.japanese, "Japanese/quote mismatch")
    assert(dec.num == 42)
    assert(math.abs(dec.flt - 23.976) < 1e-6)
    assert(dec.flag == true and dec.off == false)
    assert(#dec.arr == 3 and dec.arr[3] == "ثلاثة")

    -- Test \uXXXX decoding including ASCII and Arabic
    local u = mod.json.decode('{"hi":"\\u0645\\u0631\\u062d\\u0628\\u0627"}')
    assert(u.hi == "مرحبا", "Unicode escape mismatch: " .. tostring(u.hi))
    print("JSON_OK")
    '''
    assert "JSON_OK" in _run_lua(code)


def test_lua_config_paths_and_persistence(tmp_path: Path) -> None:
    cfg_file = tmp_path / "nested" / "config" / "aegisub-sign-hunter.json"
    code = f'''
    local mod = dofile("sign_hunter.lua")
    local win_path = mod.get_config_path(true)
    local lin_path = mod.get_config_path(false)
    assert(win_path:find("aegisub\\\\config\\\\aegisub%-sign%-hunter%.json$"), "Bad win path: " .. win_path)
    assert(lin_path:find("/%.config/aegisub/config/aegisub%-sign%-hunter%.json$"), "Bad linux path: " .. lin_path)

    local target = "{cfg_file.as_posix()}"
    local ok = mod.save_config({{
        worker_path = "/opt/bin/sign_hunter_worker",
        gemini_api_key = "sk-test-123",
        gemini_model = "gemini-3.5-flash-lite",
        frame_step = 4,
        ignore_bottom_pct = 20,
        target_style = "Sign_AR_Custom",
        send_thumbnails = false,
        scan_selected_only = true,
    }}, target)
    assert(ok == true, "save_config failed")

    local loaded = mod.load_config(target)
    assert(loaded.worker_path == "/opt/bin/sign_hunter_worker")
    assert(loaded.gemini_api_key == "sk-test-123")
    assert(loaded.frame_step == 4)
    assert(loaded.ignore_bottom_pct == 20)
    assert(loaded.target_style == "Sign_AR_Custom")
    assert(loaded.send_thumbnails == false)
    assert(loaded.scan_selected_only == true)
    print("CONFIG_OK")
    '''
    assert "CONFIG_OK" in _run_lua(code)
    assert cfg_file.is_file()


def test_lua_style_autocreation_and_chronological_insertion() -> None:
    code = r'''
    -- Minimal mock Aegisub environment
    local undo_called = nil
    aegisub = {
        register_macro = function() end,
        ms_from_frame = function(f) return math.floor(f * 1000 / 24 + 0.5) end,
        set_undo_point = function(name) undo_called = name end,
    }
    local mod = dofile("sign_hunter.lua")

    local subs = {
        { class = "info", key = "PlayResX", value = "1920" },
        { class = "info", key = "PlayResY", value = "1080" },
        { class = "style", name = "Default", fontname = "Arial", fontsize = 48, encoding = 1 },
        { class = "dialogue", start_time = 1000, end_time = 2000, style = "Default", text = "First line" },
        { class = "dialogue", start_time = 8000, end_time = 9000, style = "Default", text = "Last line" },
    }
    subs.insert = function(idx, line) table.insert(subs, idx, line) end
    subs.append = function(line) table.insert(subs, line) end

    local created = mod.ensure_style(subs, "Sign_AR", 1080)
    assert(created == true, "Expected Sign_AR to be created")
    -- Second call must not duplicate
    local created_again = mod.ensure_style(subs, "Sign_AR", 1080)
    assert(created_again == false, "Expected Sign_AR not to be duplicated")

    local found_style = nil
    for _, line in ipairs(subs) do
        if line.class == "style" and line.name == "Sign_AR" then
            found_style = line
        end
    end
    assert(found_style ~= nil and found_style.encoding == -1, "Sign_AR must have encoding = -1")

    local events = {
        {
            start_frame = 48, -- 2000 ms
            end_frame = 95,   -- end frame+1 = 96 -> 4000 ms
            start_ms = 9999,  -- should prefer ms_from_frame over worker start_ms
            end_ms = 10999,
            center_x = 960,
            center_y = 240,
            arabic_text = "الفصل الأول\nبداية الرحلة",
            original_text = "第一話\n旅の始まり",
            estimated_fs = 64,
            estimated_color = "#FFE68C",
        },
        {
            start_frame = 12, -- 500 ms (before existing first line)
            end_frame = 23,   -- 1000 ms
            center_x = 300,
            center_y = 120,
            arabic_text = "طوكيو",
            original_text = "東京",
            estimated_fs = 48,
            estimated_color = "#FFFFFF",
        },
    }

    local new_sel = mod.insert_sign_events(subs, events, "Sign_AR")
    assert(#new_sel == 2)

    local dialogues = {}
    for _, line in ipairs(subs) do
        if line.class == "dialogue" then
            dialogues[#dialogues + 1] = line
        end
    end
    assert(#dialogues == 4, "Expected 4 dialogue lines total")
    -- Chronological order: 500ms (طوكيو), 1000ms (First line), 2000ms (الفصل الأول), 8000ms (Last line)
    assert(dialogues[1].start_time == 500 and dialogues[1].style == "Sign_AR")
    assert(dialogues[1].text == "{\\an5\\pos(300,120)}طوكيو")
    assert(dialogues[1].effect == "orig:東京 | fs:48 | color:#FFFFFF")

    assert(dialogues[2].start_time == 1000 and dialogues[2].text == "First line")

    assert(dialogues[3].start_time == 2000 and dialogues[3].end_time == 4000)
    assert(dialogues[3].text == "{\\an5\\pos(960,240)}الفصل الأول\\Nبداية الرحلة")
    assert(dialogues[3].effect == "orig:第一話 旅の始まり | fs:64 | color:#FFE68C")

    assert(dialogues[4].start_time == 8000 and dialogues[4].text == "Last line")
    print("INSERT_OK")
    '''
    assert "INSERT_OK" in _run_lua(code)
