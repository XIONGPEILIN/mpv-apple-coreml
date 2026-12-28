-- Optional Ctrl+1/2/3 presets for the apple-sr filter. See DOCS/apple-sr.md.
local mp = require "mp"
local utils = require "mp.utils"
local supported = false
for _, name in ipairs(mp.get_property_native("option-info/vf/choices", {})) do
    if name == "apple-sr" then supported = true end
end
if not supported then return end

local root = mp.command_native({"expand-path", "~~/apple-sr/models/"})
local manifest = io.open(root .. "manifest.json", "r")
if not manifest then
    mp.msg.warn("Missing Apple SR model list, using input.conf")
    return
end
local files = utils.parse_json(manifest:read("*a"))
manifest:close()
if type(files) ~= "table" then return end

local presets = {
    {id="fsrcnnx", glsl="FSRCNNX_x2_8-0-4-1", limit=1.30, repeats=4},
    {id="ani4k", glsl="Ani4Kv2_ArtCNN_C4F32_i2", limit=1.20, repeats=1},
    {id="anisd", glsl="AniSD_ArtCNN_C4F32_i4", limit=1.20, repeats=1},
}
local formats = {nv12=true, yuv420p=true, yuv420p10=true, p010=true}
local label = "apple_sr"
local owned_model, owned_format
local selected, current, failed, ready
local monitor, notify

local function model_for(preset, w, h)
    local best, minimum
    for _, file in ipairs(files) do
        local entry = type(file) == "string" and file or ""
        local name, tw, th = entry:match("^(%w+)%-(%d+)x(%d+)%.mlmodelc$")
        tw, th = tonumber(tw), tonumber(th)
        if name == preset.id and tw >= 15 and th >= 15 and tw <= w and th <= h then
            local nx = math.ceil((w - 14) / (tw - 14))
            local ny = math.ceil((h - 14) / (th - 14))
            local cost = nx * ny * (tw * th + 20000)
            if nx * ny <= 512 and (not minimum or cost < minimum) then
                best, minimum = file, cost
            end
        end
    end
    if best and utils.file_info(root .. best) then return root .. best end
end

-- Both attaching and detaching a 2x vf change the VO's input size. Let the
-- user keep the chosen window size across these two reconfigurations.
local held_resize = false
local function restore_auto_resize()
    if held_resize then mp.set_property_bool("auto-window-resize", true) end
    held_resize = false
end
local release_resize = mp.add_timeout(1, restore_auto_resize)
release_resize:kill()

-- Apply the preview hint to this seek only. Never save a playback timestamp in vf.
local preview
mp.register_event("seek", function()
    local target = preview
    preview = nil
    if target and target > 0 and mp.get_property_bool("pause") then
        local t = mp.get_property_number("time-pos")
        if t and math.abs(t - target) < 0.005 then
            mp.commandv("vf-command", label, "preview", string.format("%.9f", t))
        end
    end
end)

local function set_model(path, rgb, high)
    local list = mp.get_property_native("vf", {})
    local removed, used = false, {}
    for i = #list, 1, -1 do
        local vf = list[i]
        local params = vf.params or {}
        if (owned_model and vf.label == label and vf.name == "apple-sr"
            and params.model == owned_model) or
           (owned_format and vf.label == label .. "_format" and vf.name == "format"
            and params.fmt == owned_format) then
            table.remove(list, i)
            removed = true
        elseif vf.label then
            used[vf.label] = true
        end
    end
    local next_label = "apple_sr"
    while used[next_label] or used[next_label .. "_format"] do
        next_label = next_label .. "_"
    end
    local fmt = rgb and (high and "yuv444p10" or "yuv420p")
    preview = nil
    if path then
        -- Run once per source frame, before any fps filter.
        local params = {model=path}
        if high then params["high-depth"] = "yes" end
        if #list == 0 and not rgb and mp.get_property_bool("pause") and mp.get_property_bool("seekable")
           and not mp.get_property_bool("seeking") and mp.get_property("play-direction") == "forward" then
            preview = mp.get_property_number("time-pos")
        end
        table.insert(list, 1, {name="apple-sr", label=next_label, params=params})
    end
    if rgb then
        table.insert(list, 1, {name="format", label=next_label .. "_format",
            params={fmt=fmt, colormatrix="bt.709",
                    colorlevels="limited", convert="yes", gamma="bt.1886"}})
    end
    if path or rgb or removed then
        release_resize:kill()
        if mp.get_property_bool("auto-window-resize", false) then
            held_resize = mp.set_property_bool("auto-window-resize", false)
        end
        local ok, err = mp.set_property_native("vf", list)
        if ok then
            label, owned_model, owned_format = next_label, path, fmt
        end
        if ok and path then
            local meta = mp.get_property_native("vf-metadata/" .. label)
            if not meta or meta.model ~= path then
                ok, err = false, "the requested model did not load"
            end
        end
        if not path or not ok then release_resize:resume() end
        return ok, err
    end
    return true
end

-- Own only the entries appended by these presets. Keep unrelated shaders.
local managed, copies_added = nil, 0
local function shaders(preset, count)
    if not managed and count == 0 then return end
    local list = mp.get_property_native("glsl-shaders", {})
    for i = #list, 1, -1 do
        if list[i] == managed and copies_added > 0 then
            table.remove(list, i)
            copies_added = copies_added - 1
        end
    end
    managed = count > 0 and ("~~/shaders/" .. preset.glsl .. ".glsl") or nil
    copies_added = count
    for _ = 1, count do list[#list + 1] = managed end
    mp.set_property_native("glsl-shaders", list)
end

local function apply(announce)
    if not selected or not ready then return end
    local p = mp.get_property_native("video-params")
    -- Reading a screenshot can temporarily change osd-dimensions to the source size.
    local d = mp.get_property_native("video-target-params")
              or mp.get_property_native("osd-dimensions")
    if not p or not p.w or not p.h or not d or not d.w or not d.h then return end
    local w = d.w - (d.ml or 0) - (d.mr or 0)
    local h = d.h - (d.mt or 0) - (d.mb or 0)
    if w <= 0 or h <= 0 then return end
    local preset = presets[selected]
    local path
    local hdr = (p["sig-peak"] or 1) > 1 or p.gamma == "pq" or p.gamma == "hlg"
    local active = w > p.w * preset.limit and h > p.h * preset.limit
    local high = mp.get_property("current-vo") == "gpu-next"
    local rgb = active and not hdr and (p.pixelformat == "rgb24" or p.pixelformat == "bgr24")
                and mp.get_property_bool("current-tracks/video/image", false)
    local supported_input = formats[p.pixelformat] or p.pixelformat == "yuv444p10"
    if active and not hdr and not failed and (rgb or supported_input) and
       (p.rotate or 0) == 0 and p.w <= 4096 and p.h <= 2160 then
        path = model_for(preset, p.w, p.h)
    end
    local copies = 0
    -- Additional FSRCNNX stages only fire when the display still needs enlargement.
    local first = path and 1 or 0
    if not hdr then
        for stage = first, preset.repeats - 1 do
            local threshold = preset.limit * 2^stage
            if w > p.w * threshold and h > p.h * threshold then copies = copies + 1 end
        end
    end
    local state = (path or preset.id) .. "/" .. copies .. (rgb and "/rgb" or "")
    if high and (path or rgb) then state = state .. "/prefer-fp16" end
    if state ~= current then
        local ok, err = set_model(path, rgb, high)
        if not ok then
            mp.msg.error("Cannot change apple-sr filter: " .. tostring(err))
            failed = true
            current = nil
            if path then return apply(true) end
            monitor:kill()
            mp.osd_message("超分滤镜切换失败", 1.5)
            return
        end
        current, notify = state, nil
        shaders(preset, copies)
        if path then monitor:resume() else monitor:kill() end
        mp.msg.info("Apple SR " .. state)
    end
    if announce and mp.get_property_number("osd-level", 1) > 0 then
        local status = failed and "已回退到 GLSL" or "GLSL"
        if path then
            notify = {name=preset.id, model=path, w=p.w*2, h=p.h*2, time=mp.get_time()}
            status = "Core ML 切换中"
        elseif hdr then
            status = "HDR · 关闭"
        elseif not active then
            status = string.format("等待放大 · 需超过 %.2f×", preset.limit)
        end
        mp.osd_message(preset.id .. "  " .. status, 1.2)
    end
end

monitor = mp.add_periodic_timer(0.5, function()
    local metadata = mp.get_property_native("vf-metadata/" .. label)
    if metadata and metadata.failed == "yes" then
        failed = true
        apply(true)
    elseif notify and metadata and metadata.model == notify.model
           and (tonumber(metadata.frames) or 0) > 0 and not mp.get_property_bool("seeking")
           and mp.get_property_number("video-out-params/w") == notify.w
           and mp.get_property_number("video-out-params/h") == notify.h then
        mp.osd_message(string.format("%s  Core ML · %d×%d", notify.name, notify.w, notify.h), 1.2)
        notify = nil
    elseif notify and mp.get_time() - notify.time > 3 then
        mp.osd_message(notify.name .. "  暂未确认超分输出", 1.5)
        notify = nil
    end
end)
monitor:kill()

local resize = mp.add_timeout(0.18, function() apply(false) end)
resize:kill()
local function refresh()
    if not selected or not ready then return end
    resize:kill()
    resize:resume()
end

for number = 1, 3 do
    mp.add_forced_key_binding("Ctrl+" .. number, "select-" .. number, function()
        selected, failed = number, false
        apply(true)
    end)
end
mp.add_forced_key_binding("Ctrl+`", "clear", function()
    if not selected then return end
    selected, current, failed, notify = nil, nil, false, nil
    resize:kill()
    monitor:kill()
    set_model(nil)
    shaders(nil, 0)
    mp.osd_message("超分已关闭", 1)
end)
mp.register_event("file-loaded", function()
    ready, failed = true, false
    refresh()
end)
mp.register_event("end-file", function()
    ready, current, preview, notify = false, nil, nil, nil
    resize:kill()
    monitor:kill()
    if selected then
        set_model(nil)
        shaders(nil, 0)
    end
    release_resize:kill()
    restore_auto_resize()
end)
mp.observe_property("video-target-params", "native", refresh)
mp.observe_property("osd-dimensions", "native", refresh)
mp.observe_property("video-params", "native", refresh)
mp.observe_property("current-vo", "string", refresh)
