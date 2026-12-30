script_name = "Sign Hunter (Arabic)"
script_description = "Scan anime video for on-screen Japanese/English signs, translate to natural Arabic via Gemini, and insert pre-timed, pre-positioned guide lines."
script_author = "aegisub-sign-hunter"
script_version = "1.0.0"

local is_windows = (package.config:sub(1, 1) == "\\")
local path_sep = is_windows and "\\" or "/"

-- =============================================================================
-- Pure Lua 5.1 UTF-8 JSON Encoder / Decoder (zero external dependencies)
-- =============================================================================

local json = {}

local function codepoint_to_utf8(cp)
    if cp <= 0x7F then
        return string.char(cp)
    elseif cp <= 0x7FF then
        return string.char(
            0xC0 + math.floor(cp / 0x40),
            0x80 + (cp % 0x40)
        )
    elseif cp <= 0xFFFF then
        return string.char(
            0xE0 + math.floor(cp / 0x1000),
            0x80 + (math.floor(cp / 0x40) % 0x40),
            0x80 + (cp % 0x40)
        )
    elseif cp <= 0x10FFFF then
        return string.char(
            0xF0 + math.floor(cp / 0x40000),
            0x80 + (math.floor(cp / 0x1000) % 0x40),
            0x80 + (math.floor(cp / 0x40) % 0x40),
            0x80 + (cp % 0x40)
        )
    else
        error("Invalid Unicode codepoint: " .. tostring(cp))
    end
end

local escape_char_map = {
    ["\\"] = "\\\\",
    ['"']  = '\\"',
    ["\b"] = "\\b",
    ["\f"] = "\\f",
    ["\n"] = "\\n",
    ["\r"] = "\\r",
    ["\t"] = "\\t",
}

local function encode_string(str)
    local out = str:gsub('[\\"\b\f\n\r\t]', escape_char_map)
    out = out:gsub("[%z\1-\31]", function(c)
        return string.format("\\u%04x", string.byte(c))
    end)
    return '"' .. out .. '"'
end

local function is_array(tbl)
    local count = 0
    local max_idx = 0
    for k, _ in pairs(tbl) do
        if type(k) ~= "number" or k < 1 or k ~= math.floor(k) then
            return false, 0
        end
        count = count + 1
        if k > max_idx then
            max_idx = k
        end
    end
    if count == 0 then
        return false, 0
    end
    return max_idx == count, max_idx
end

local function encode_value(val, stack)
    local t = type(val)
    if val == nil then
        return "null"
    elseif t == "boolean" then
        return val and "true" or "false"
    elseif t == "number" then
        if val ~= val or val == math.huge or val == -math.huge then
            return "null"
        end
        if val == math.floor(val) and math.abs(val) < 1e15 then
            return string.format("%.0f", val)
        end
        return tostring(val)
    elseif t == "string" then
        return encode_string(val)
    elseif t == "table" then
        if stack[val] then
            error("Circular reference in JSON encode")
        end
        stack[val] = true
        local arr, arr_len = is_array(val)
        local parts = {}
        if arr then
            for i = 1, arr_len do
                parts[i] = encode_value(val[i], stack)
            end
            stack[val] = nil
            return "[" .. table.concat(parts, ",") .. "]"
        else
            local keys = {}
            for k, _ in pairs(val) do
                if type(k) == "string" then
                    keys[#keys + 1] = k
                end
            end
            table.sort(keys)
            for i = 1, #keys do
                local k = keys[i]
                parts[i] = encode_string(k) .. ":" .. encode_value(val[k], stack)
            end
            stack[val] = nil
            return "{" .. table.concat(parts, ",") .. "}"
        end
    else
        error("Unsupported JSON type: " .. t)
    end
end

function json.encode(val)
    return encode_value(val, {})
end

function json.decode(str)
    if type(str) ~= "string" then
        error("Expected string for JSON decode")
    end
    -- Strip UTF-8 BOM if present
    if str:sub(1, 3) == "\239\187\191" then
        str = str:sub(4)
    end
    local pos = 1
    local len = #str

    local function skip_ws()
        while pos <= len do
            local b = str:byte(pos)
            if b == 32 or b == 9 or b == 10 or b == 13 then
                pos = pos + 1
            else
                break
            end
        end
    end

    local parse_value

    local function parse_hex4(idx)
        local hex = str:sub(idx, idx + 3)
        if #hex < 4 or not hex:match("^[0-9a-fA-F][0-9a-fA-F][0-9a-fA-F][0-9a-fA-F]$") then
            error("Invalid \\u escape at position " .. tostring(idx))
        end
        return tonumber(hex, 16)
    end

    local function parse_string()
        pos = pos + 1 -- skip opening quote
        local chunks = {}
        local start = pos
        while pos <= len do
            local b = str:byte(pos)
            if b == 34 then -- '"'
                chunks[#chunks + 1] = str:sub(start, pos - 1)
                pos = pos + 1
                return table.concat(chunks)
            elseif b == 92 then -- '\'
                chunks[#chunks + 1] = str:sub(start, pos - 1)
                pos = pos + 1
                local esc = str:sub(pos, pos)
                if esc == '"' then chunks[#chunks + 1] = '"'
                elseif esc == "\\" then chunks[#chunks + 1] = "\\"
                elseif esc == "/" then chunks[#chunks + 1] = "/"
                elseif esc == "b" then chunks[#chunks + 1] = "\b"
                elseif esc == "f" then chunks[#chunks + 1] = "\f"
                elseif esc == "n" then chunks[#chunks + 1] = "\n"
                elseif esc == "r" then chunks[#chunks + 1] = "\r"
                elseif esc == "t" then chunks[#chunks + 1] = "\t"
                elseif esc == "u" then
                    local cp = parse_hex4(pos + 1)
                    pos = pos + 4
                    -- Handle UTF-16 surrogate pairs
                    if cp >= 0xD800 and cp <= 0xDBFF and str:sub(pos + 1, pos + 2) == "\\u" then
                        local low = parse_hex4(pos + 3)
                        if low >= 0xDC00 and low <= 0xDFFF then
                            pos = pos + 6
                            cp = 0x10000 + (cp - 0xD800) * 0x400 + (low - 0xDC00)
                        end
                    end
                    chunks[#chunks + 1] = codepoint_to_utf8(cp)
                else
                    error("Invalid escape sequence '\\" .. esc .. "' at position " .. tostring(pos))
                end
                pos = pos + 1
                start = pos
            elseif b < 32 then
                error("Unescaped control character in string at position " .. tostring(pos))
            else
                pos = pos + 1
            end
        end
        error("Unterminated JSON string")
    end

    local function parse_number()
        local num_str = str:match("^-?%d+%.?%d*[eE]?[+-]?%d*", pos)
        if not num_str or num_str == "" then
            error("Invalid number at position " .. tostring(pos))
        end
        local n = tonumber(num_str)
        if n == nil then
            error("Failed to parse number '" .. num_str .. "' at position " .. tostring(pos))
        end
        pos = pos + #num_str
        return n
    end

    local function parse_array()
        pos = pos + 1 -- skip '['
        local arr = {}
        skip_ws()
        if str:sub(pos, pos) == "]" then
            pos = pos + 1
            return arr
        end
        local idx = 1
        while pos <= len do
            skip_ws()
            arr[idx] = parse_value()
            idx = idx + 1
            skip_ws()
            local c = str:sub(pos, pos)
            if c == "]" then
                pos = pos + 1
                return arr
            elseif c == "," then
                pos = pos + 1
            else
                error("Expected ',' or ']' in array at position " .. tostring(pos))
            end
        end
        error("Unterminated JSON array")
    end

    local function parse_object()
        pos = pos + 1 -- skip '{'
        local obj = {}
        skip_ws()
        if str:sub(pos, pos) == "}" then
            pos = pos + 1
            return obj
        end
        while pos <= len do
            skip_ws()
            if str:sub(pos, pos) ~= '"' then
                error("Expected string key in object at position " .. tostring(pos))
            end
            local key = parse_string()
            skip_ws()
            if str:sub(pos, pos) ~= ":" then
                error("Expected ':' after key in object at position " .. tostring(pos))
            end
            pos = pos + 1
            skip_ws()
            obj[key] = parse_value()
            skip_ws()
            local c = str:sub(pos, pos)
            if c == "}" then
                pos = pos + 1
                return obj
            elseif c == "," then
                pos = pos + 1
            else
                error("Expected ',' or '}' in object at position " .. tostring(pos))
            end
        end
        error("Unterminated JSON object")
    end

    parse_value = function()
        skip_ws()
        local c = str:sub(pos, pos)
        if c == '"' then
            return parse_string()
        elseif c == "{" then
            return parse_object()
        elseif c == "[" then
            return parse_array()
        elseif c == "t" and str:sub(pos, pos + 3) == "true" then
            pos = pos + 4
            return true
        elseif c == "f" and str:sub(pos, pos + 4) == "false" then
            pos = pos + 5
            return false
        elseif c == "n" and str:sub(pos, pos + 3) == "null" then
            pos = pos + 4
            return nil
        elseif c == "-" or c:match("%d") then
            return parse_number()
        else
            error("Unexpected character '" .. c .. "' at position " .. tostring(pos))
        end
    end

    local val = parse_value()
    skip_ws()
    if pos <= len then
        error("Trailing characters at position " .. tostring(pos))
    end
    return val
end

-- =============================================================================
-- Cross-Platform Paths, Directory Creation & JSON Config Persistence
-- =============================================================================

local DEFAULT_CONFIG = {
    worker_path = "",
    gemini_api_key = "",
    gemini_model = "gemini-3.5-flash-lite",
    frame_step = 6,
    ignore_bottom_pct = 22,
    target_style = "Sign_AR",
    send_thumbnails = true,
    scan_selected_only = false,
}

local function copy_defaults()
    local cfg = {}
    for k, v in pairs(DEFAULT_CONFIG) do
        cfg[k] = v
    end
    return cfg
end

local function merge_config(loaded)
    local cfg = copy_defaults()
    if type(loaded) == "table" then
        for k, default_val in pairs(DEFAULT_CONFIG) do
            if loaded[k] ~= nil and type(loaded[k]) == type(default_val) then
                cfg[k] = loaded[k]
            end
        end
    end
    return cfg
end

local function get_config_dir(windows_flag)
    if windows_flag == nil then
        windows_flag = is_windows
    end
    if windows_flag then
        local appdata = os.getenv("APPDATA") or os.getenv("USERPROFILE") or "."
        return appdata:gsub("[\\/]+$", "") .. "\\aegisub\\config"
    else
        local home = os.getenv("HOME") or "."
        return home:gsub("/+$", "") .. "/.config/aegisub/config"
    end
end

local function get_config_path(windows_flag)
    if windows_flag == nil then
        windows_flag = is_windows
    end
    local sep = windows_flag and "\\" or "/"
    return get_config_dir(windows_flag) .. sep .. "aegisub-sign-hunter.json"
end

local function ensure_dir(dir_path)
    if not dir_path or dir_path == "" then
        return false
    end
    local ok_lfs, lfs = pcall(require, "lfs")
    if ok_lfs and lfs and lfs.mkdir then
        local normalized = dir_path:gsub("\\", "/")
        local prefix = ""
        if is_windows and normalized:match("^%a:/") then
            prefix = normalized:sub(1, 3)
            normalized = normalized:sub(4)
        elseif normalized:sub(1, 1) == "/" then
            prefix = "/"
            normalized = normalized:sub(2)
        end
        local current = prefix
        for part in normalized:gmatch("[^/]+") do
            if current == "" or current:sub(-1) == "/" then
                current = current .. part
            else
                current = current .. "/" .. part
            end
            lfs.mkdir(current)
        end
        return true
    end

    if is_windows then
        local win_path = dir_path:gsub("/", "\\"):gsub('"', "")
        os.execute('mkdir "' .. win_path .. '" 2>NUL')
    else
        local safe = dir_path:gsub("'", "'\\''")
        os.execute("mkdir -p '" .. safe .. "' 2>/dev/null")
    end
    return true
end

local function load_config(custom_path)
    local path = custom_path or get_config_path()
    local f = io.open(path, "rb")
    if not f then
        return copy_defaults()
    end
    local content = f:read("*a")
    f:close()
    if not content or content == "" then
        return copy_defaults()
    end
    local ok, decoded = pcall(json.decode, content)
    if not ok or type(decoded) ~= "table" then
        return copy_defaults()
    end
    return merge_config(decoded)
end

local function save_config(cfg, custom_path)
    local path = custom_path or get_config_path()
    local dir = path:match("^(.*)[\\/][^\\/]+$")
    if dir and dir ~= "" then
        ensure_dir(dir)
    end
    local merged = merge_config(cfg)
    local encoded = json.encode(merged)
    local f, err = io.open(path, "wb")
    if not f then
        return false, err
    end
    f:write(encoded)
    f:close()
    return true
end

-- =============================================================================
-- File & Subprocess Helpers
-- =============================================================================

local function dirname(filepath)
    if not filepath or filepath == "" then
        return ""
    end
    return filepath:match("^(.*)[\\/][^\\/]+$") or ""
end

local function get_temp_dir()
    if is_windows then
        return (os.getenv("TEMP") or os.getenv("TMP") or "."):gsub("[\\/]+$", "")
    end
    return (os.getenv("TMPDIR") or "/tmp"):gsub("/+$", "")
end

local function make_temp_stem()
    local rand_part = tostring(math.random(100000, 999999))
    local ts = tostring(os.time())
    return get_temp_dir() .. path_sep .. "aegisub_sign_hunter_" .. ts .. "_" .. rand_part
end

local function quote_arg(arg)
    if is_windows then
        return '"' .. tostring(arg):gsub('"', '\\"') .. '"'
    else
        return "'" .. tostring(arg):gsub("'", "'\\''") .. "'"
    end
end

local function write_file(path, content)
    local f, err = io.open(path, "wb")
    if not f then
        return false, err
    end
    f:write(content)
    f:close()
    return true
end

local function read_file(path)
    local f = io.open(path, "rb")
    if not f then
        return nil
    end
    local content = f:read("*a")
    f:close()
    return content
end

local function build_worker_command(worker_path, job_path, output_path, err_path)
    local parts = {}
    if worker_path:lower():match("%.py$") then
        parts[#parts + 1] = is_windows and "python" or "python3"
    end
    parts[#parts + 1] = quote_arg(worker_path)
    parts[#parts + 1] = "--job"
    parts[#parts + 1] = quote_arg(job_path)
    parts[#parts + 1] = "--output"
    parts[#parts + 1] = quote_arg(output_path)

    local cmd = table.concat(parts, " ") .. " 2>" .. quote_arg(err_path)
    if is_windows then
        -- cmd.exe strips the outermost pair of quotes when multiple quoted args exist
        cmd = '"' .. cmd .. '"'
    end
    return cmd
end

local function file_exists(path)
    if not path or path == "" then
        return false
    end
    local f = io.open(path, "rb")
    if f then
        f:close()
        return true
    end
    return false
end

-- =============================================================================
-- Subtitle / Video Metadata Helpers
-- =============================================================================

local function get_script_info_value(subtitles, key)
    local target = key:lower()
    for i = 1, #subtitles do
        local line = subtitles[i]
        if line.class == "info" and type(line.key) == "string" and line.key:lower() == target then
            return line.value
        end
    end
    return nil
end

local function get_play_res(subtitles)
    local rx = tonumber(get_script_info_value(subtitles, "PlayResX"))
    local ry = tonumber(get_script_info_value(subtitles, "PlayResY"))
    if (not rx or rx <= 0 or not ry or ry <= 0) and aegisub and aegisub.video_size then
        local vw, vh = aegisub.video_size()
        if vw and vw > 0 and vh and vh > 0 then
            rx = rx or vw
            ry = ry or vh
        end
    end
    return rx or 1920, ry or 1080
end

local function get_video_path(subtitles)
    local vpath = ""
    if aegisub and aegisub.project_properties then
        local ok, props = pcall(aegisub.project_properties)
        if ok and type(props) == "table" and props.video_file and props.video_file ~= "" then
            vpath = props.video_file
        end
    end
    if vpath == "" then
        local fallback = get_script_info_value(subtitles, "Video File")
        if type(fallback) == "string" and fallback ~= "" then
            vpath = fallback
        end
    end
    if vpath ~= "" and not vpath:match("^/") and not vpath:match("^%a:[\\/]") then
        if aegisub and aegisub.decode_path then
            local ok, decoded = pcall(aegisub.decode_path, "?script/" .. vpath)
            if ok and decoded and file_exists(decoded) then
                vpath = decoded
            end
        end
    end
    return vpath
end

local function estimate_fps()
    if aegisub and aegisub.ms_from_frame then
        local ok, ms = pcall(aegisub.ms_from_frame, 1000)
        if ok and ms and ms > 0 then
            return 1000000.0 / ms
        end
    end
    return 0
end

local function get_selected_frame_range(subtitles, sel)
    if not sel or #sel == 0 then
        return nil, nil
    end
    local min_ms = nil
    local max_ms = nil
    for i = 1, #sel do
        local line = subtitles[sel[i]]
        if line and line.class == "dialogue" then
            if min_ms == nil or line.start_time < min_ms then
                min_ms = line.start_time
            end
            if max_ms == nil or line.end_time > max_ms then
                max_ms = line.end_time
            end
        end
    end
    if min_ms == nil or max_ms == nil then
        return nil, nil
    end
    if aegisub and aegisub.frame_from_ms then
        local sf = aegisub.frame_from_ms(min_ms)
        local ef = aegisub.frame_from_ms(max_ms)
        if sf and ef and ef >= sf then
            return sf, ef
        end
    end
    return nil, nil
end

-- =============================================================================
-- Style Auto-Creation & Chronological Subtitle Insertion
-- =============================================================================

local function ensure_style(subtitles, style_name, play_res_y)
    local last_style_idx = nil
    local template = nil
    for i = 1, #subtitles do
        local line = subtitles[i]
        if line.class == "style" then
            last_style_idx = i
            if not template then
                template = line
            end
            if line.name == style_name then
                return false
            end
        end
    end

    local fontsize = math.max(24, math.floor((play_res_y or 1080) * 0.045 + 0.5))
    local new_style
    if template then
        new_style = {}
        for k, v in pairs(template) do
            new_style[k] = v
        end
    else
        new_style = {
            class = "style",
            section = "[V4+ Styles]",
            color2 = "&H000000FF&",
            color4 = "&H00000000&",
            italic = false,
            underline = false,
            strikeout = false,
            scale_x = 100,
            scale_y = 100,
            spacing = 0,
            angle = 0,
            borderstyle = 1,
            margin_l = 20,
            margin_r = 20,
            margin_t = 20,
            margin_b = 20,
            relative_to = 2,
        }
    end

    new_style.class = "style"
    new_style.section = "[V4+ Styles]"
    new_style.name = style_name
    new_style.fontname = "Arial"
    new_style.fontsize = fontsize
    new_style.color1 = "&H00FFFFFF&"
    new_style.color3 = "&H00000000&"
    new_style.bold = true
    new_style.outline = 2
    new_style.shadow = 1
    new_style.align = 5
    new_style.encoding = -1

    if last_style_idx then
        subtitles.insert(last_style_idx + 1, new_style)
    else
        subtitles.append(new_style)
    end
    return true
end

local function make_dialogue_template(subtitles)
    for i = 1, #subtitles do
        local line = subtitles[i]
        if line.class == "dialogue" then
            local copy = {}
            for k, v in pairs(line) do
                copy[k] = v
            end
            return copy
        end
    end
    return {
        class = "dialogue",
        section = "[Events]",
        comment = false,
        layer = 0,
        start_time = 0,
        end_time = 0,
        style = "Default",
        actor = "",
        margin_l = 0,
        margin_r = 0,
        margin_t = 0,
        margin_b = 0,
        effect = "",
        text = "",
    }
end

local function resolve_event_times(ev)
    local start_ms = nil
    local end_ms = nil
    if aegisub and aegisub.ms_from_frame then
        if ev.start_frame ~= nil then
            local ok, v = pcall(aegisub.ms_from_frame, ev.start_frame)
            if ok and v ~= nil then
                start_ms = v
            end
        end
        if ev.end_frame ~= nil then
            local ok, v = pcall(aegisub.ms_from_frame, ev.end_frame + 1)
            if ok and v ~= nil then
                end_ms = v
            end
        end
    end
    if start_ms == nil then
        start_ms = tonumber(ev.start_ms) or 0
    end
    if end_ms == nil then
        end_ms = tonumber(ev.end_ms) or (start_ms + 1000)
    end
    if end_ms <= start_ms then
        end_ms = start_ms + 100
    end
    return math.floor(start_ms + 0.5), math.floor(end_ms + 0.5)
end

local function insert_sign_events(subtitles, events, style_name)
    local base_line = make_dialogue_template(subtitles)
    local inserted_indices = {}

    for i = 1, #events do
        local ev = events[i]
        local start_ms, end_ms = resolve_event_times(ev)
        local cx = math.floor((tonumber(ev.center_x) or 0) + 0.5)
        local cy = math.floor((tonumber(ev.center_y) or 0) + 0.5)
        local arabic_raw = tostring(ev.arabic_text or ev.original_text or "")
        local arabic_ass = arabic_raw:gsub("\r\n", "\\N"):gsub("\n", "\\N"):gsub("\r", "")
        local orig_raw = tostring(ev.original_text or "")
        local orig_clean = orig_raw:gsub("\r\n", " "):gsub("[\r\n]+", " "):gsub("^%s+", ""):gsub("%s+$", "")
        local est_fs = math.floor((tonumber(ev.estimated_fs) or 0) + 0.5)
        local est_color = tostring(ev.estimated_color or "#FFFFFF")

        local line = {}
        for k, v in pairs(base_line) do
            line[k] = v
        end
        line.class = "dialogue"
        line.section = "[Events]"
        line.comment = false
        line.layer = 0
        line.start_time = start_ms
        line.end_time = end_ms
        line.style = style_name
        line.actor = ""
        line.margin_l = 0
        line.margin_r = 0
        line.margin_t = 0
        line.margin_b = 0
        line.effect = string.format("orig:%s | fs:%d | color:%s", orig_clean, est_fs, est_color)
        line.text = string.format("{\\an5\\pos(%d,%d)}%s", cx, cy, arabic_ass)

        -- Find chronological insertion slot among dialogue lines
        local insert_at = #subtitles + 1
        local last_dialogue_idx = nil
        for idx = 1, #subtitles do
            local existing = subtitles[idx]
            if existing.class == "dialogue" then
                last_dialogue_idx = idx
                if existing.start_time > start_ms then
                    insert_at = idx
                    break
                end
            end
        end
        if insert_at > #subtitles and last_dialogue_idx then
            insert_at = last_dialogue_idx + 1
        end

        if insert_at <= #subtitles then
            subtitles.insert(insert_at, line)
            -- Shift previously recorded indices that moved down
            for j = 1, #inserted_indices do
                if inserted_indices[j] >= insert_at then
                    inserted_indices[j] = inserted_indices[j] + 1
                end
            end
        else
            subtitles.append(line)
            insert_at = #subtitles
        end
        inserted_indices[#inserted_indices + 1] = insert_at
    end

    return inserted_indices
end

-- =============================================================================
-- Dialog UI & Main Macro Execution
-- =============================================================================

local function build_dialog_config(cfg)
    return {
        { class = "label", x = 0, y = 0, width = 1, height = 1, label = "Worker Path (.py / .exe / bin):" },
        { class = "edit",  x = 1, y = 0, width = 3, height = 1, name = "worker_path", value = cfg.worker_path },

        { class = "label", x = 0, y = 1, width = 1, height = 1, label = "Gemini API Key:" },
        { class = "edit",  x = 1, y = 1, width = 3, height = 1, name = "gemini_api_key", value = cfg.gemini_api_key },

        { class = "label", x = 0, y = 2, width = 1, height = 1, label = "Gemini Model:" },
        { class = "edit",  x = 1, y = 2, width = 3, height = 1, name = "gemini_model", value = cfg.gemini_model },

        { class = "label",   x = 0, y = 3, width = 1, height = 1, label = "Frame Scan Step:" },
        { class = "intedit", x = 1, y = 3, width = 1, height = 1, name = "frame_step", min = 1, max = 120, value = cfg.frame_step },

        { class = "label",   x = 2, y = 3, width = 1, height = 1, label = "Ignore Bottom Zone (%):" },
        { class = "intedit", x = 3, y = 3, width = 1, height = 1, name = "ignore_bottom_pct", min = 0, max = 80, value = cfg.ignore_bottom_pct },

        { class = "label", x = 0, y = 4, width = 1, height = 1, label = "Target Arabic Style Name:" },
        { class = "edit",  x = 1, y = 4, width = 3, height = 1, name = "target_style", value = cfg.target_style },

        { class = "checkbox", x = 0, y = 5, width = 2, height = 1, name = "send_thumbnails", label = "Send cropped sign thumbnails to Gemini", value = cfg.send_thumbnails },
        { class = "checkbox", x = 2, y = 5, width = 2, height = 1, name = "scan_selected_only", label = "Scan selected lines range only", value = cfg.scan_selected_only },
    }
end

local function apply_dialog_results(cfg, res)
    if type(res) ~= "table" then
        return cfg
    end
    cfg.worker_path = tostring(res.worker_path or ""):gsub("^%s+", ""):gsub("%s+$", "")
    cfg.gemini_api_key = tostring(res.gemini_api_key or ""):gsub("^%s+", ""):gsub("%s+$", "")
    local model = tostring(res.gemini_model or ""):gsub("^%s+", ""):gsub("%s+$", "")
    cfg.gemini_model = (model ~= "") and model or DEFAULT_CONFIG.gemini_model
    cfg.frame_step = math.max(1, math.min(120, math.floor(tonumber(res.frame_step) or DEFAULT_CONFIG.frame_step)))
    cfg.ignore_bottom_pct = math.max(0, math.min(80, math.floor(tonumber(res.ignore_bottom_pct) or DEFAULT_CONFIG.ignore_bottom_pct)))
    local style = tostring(res.target_style or ""):gsub("^%s+", ""):gsub("%s+$", "")
    cfg.target_style = (style ~= "") and style or DEFAULT_CONFIG.target_style
    cfg.send_thumbnails = (res.send_thumbnails == true)
    cfg.scan_selected_only = (res.scan_selected_only == true)
    return cfg
end

local function show_message(title, message)
    if aegisub and aegisub.dialog and aegisub.dialog.display then
        aegisub.dialog.display(
            { { class = "label", x = 0, y = 0, width = 1, height = 1, label = message } },
            { "OK" },
            { ok = "OK", cancel = "OK" }
        )
    elseif aegisub and aegisub.log then
        aegisub.log("[%s] %s\n", title, message)
    end
end

local function run_sign_hunter(subtitles, sel)
    math.randomseed(os.time())
    local cfg = load_config()
    local buttons = { "Run", "Browse...", "Save & Close", "Cancel" }
    local button_ids = { ok = "Run", cancel = "Cancel" }

    while true do
        local btn, res = aegisub.dialog.display(build_dialog_config(cfg), buttons, button_ids)
        if not btn or btn == "Cancel" then
            aegisub.cancel()
            return
        end

        apply_dialog_results(cfg, res)

        if btn == "Browse..." then
            local default_dir = dirname(cfg.worker_path)
            local chosen = aegisub.dialog.open(
                "Select Sign Hunter Worker",
                default_dir,
                "",
                "Worker (*.py;*.exe;*)|*.py;*.exe;*|All Files (*)|*",
                false,
                true
            )
            if chosen and chosen ~= "" then
                cfg.worker_path = chosen
            end
            save_config(cfg)
        elseif btn == "Save & Close" then
            save_config(cfg)
            return
        elseif btn == "Run" then
            save_config(cfg)
            if cfg.worker_path == "" then
                show_message("Sign Hunter", "Please specify or browse to sign_hunter_worker.py (or compiled executable).")
            else
                break
            end
        end
    end

    local video_path = get_video_path(subtitles)
    if not video_path or video_path == "" then
        show_message("Sign Hunter", "No video is currently loaded in Aegisub.\nPlease open a video file and try again.")
        return
    end

    local play_res_x, play_res_y = get_play_res(subtitles)
    local fps = estimate_fps()
    local start_frame, end_frame = nil, nil
    if cfg.scan_selected_only then
        start_frame, end_frame = get_selected_frame_range(subtitles, sel)
    end

    local stem = make_temp_stem()
    local job_path = stem .. "_job.json"
    local output_path = stem .. "_out.json"
    local err_path = stem .. "_err.log"

    local job_payload = {
        video = video_path,
        api_key = cfg.gemini_api_key,
        model = cfg.gemini_model,
        frame_step = cfg.frame_step,
        ignore_bottom_pct = cfg.ignore_bottom_pct,
        play_res_x = play_res_x,
        play_res_y = play_res_y,
        fps = fps,
        send_thumbnails = cfg.send_thumbnails,
    }
    if start_frame ~= nil and end_frame ~= nil then
        job_payload.start_frame = start_frame
        job_payload.end_frame = end_frame
    end

    local wrote, write_err = write_file(job_path, json.encode(job_payload))
    if not wrote then
        show_message("Sign Hunter", "Failed to write temporary job file:\n" .. tostring(write_err))
        return
    end

    local cmd = build_worker_command(cfg.worker_path, job_path, output_path, err_path)
    if aegisub.progress then
        aegisub.progress.title("Sign Hunter (Arabic)")
        aegisub.progress.task("Starting sign detection worker...")
        aegisub.progress.set(0)
    end

    local pipe, popen_err = io.popen(cmd, "r")
    if not pipe then
        os.remove(job_path)
        os.remove(output_path)
        os.remove(err_path)
        show_message("Sign Hunter", "Failed to launch worker:\n" .. tostring(popen_err))
        return
    end

    local cancelled = false
    for line in pipe:lines() do
        if aegisub.progress and aegisub.progress.is_cancelled() then
            cancelled = true
            break
        end
        if line:sub(1, 1) == "{" then
            local ok, msg = pcall(json.decode, line)
            if ok and type(msg) == "table" and msg.type == "progress" then
                if aegisub.progress then
                    if type(msg.percent) == "number" then
                        aegisub.progress.set(math.max(0, math.min(100, msg.percent)))
                    end
                    if type(msg.message) == "string" then
                        aegisub.progress.task(msg.message)
                    end
                end
            end
        end
    end

    pipe:close()

    local out_raw = read_file(output_path)
    local err_raw = read_file(err_path) or ""

    os.remove(job_path)
    os.remove(output_path)
    os.remove(err_path)

    if cancelled then
        aegisub.cancel()
        return
    end

    if not out_raw or out_raw == "" then
        local detail = (err_raw ~= "") and err_raw or "Worker exited without producing output."
        show_message("Sign Hunter Error", "Sign Hunter worker failed:\n\n" .. detail)
        return
    end

    local ok, result = pcall(json.decode, out_raw)
    if not ok or type(result) ~= "table" or type(result.events) ~= "table" then
        show_message("Sign Hunter Error", "Failed to parse worker output JSON:\n\n" .. tostring(result))
        return
    end

    local events = result.events
    if #events == 0 then
        show_message("Sign Hunter", "Scan complete. No on-screen signs were detected.")
        return
    end

    ensure_style(subtitles, cfg.target_style, play_res_y)
    local new_sel = insert_sign_events(subtitles, events, cfg.target_style)
    aegisub.set_undo_point("Sign Hunter (Arabic)")

    return new_sel
end

if aegisub and aegisub.register_macro then
    aegisub.register_macro(script_name, script_description, run_sign_hunter)
end

-- Expose internals for automated Lua 5.1 unit tests
return {
    json = json,
    get_config_dir = get_config_dir,
    get_config_path = get_config_path,
    load_config = load_config,
    save_config = save_config,
    ensure_style = ensure_style,
    insert_sign_events = insert_sign_events,
    build_worker_command = build_worker_command,
    resolve_event_times = resolve_event_times,
    run_sign_hunter = run_sign_hunter,
}
