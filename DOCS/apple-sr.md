# mpv with Apple Core ML

This fork adds an optional `apple-sr` filter for 2× luma upscaling on Apple
Silicon. The filter runs on decoded source frames before any later `fps`
filter. Core ML can use the CPU and Neural Engine. The default build leaves
the feature disabled. Report fork-specific issues here.

## Build

Use the [macOS build dependencies](../README.md#compilation) for mpv. The
filter needs an arm64 build with a macOS 13 or newer SDK and deployment target.
The supplied exporter targets macOS 15 or newer. Enable Lua for the controls.

```sh
meson setup build -Dapple-sr=enabled -Dlua=luajit -Dtests=true
meson compile -C build
meson test -C build --print-errorlogs
build/mpv --no-config --vf=help | grep apple-sr
```

For a local app bundle, run
`python3 TOOLS/osxbundle.py build/mpv .` from this checkout and use
`build/mpv.app`. The app and the model directory are separate.

## Set up Ctrl+1, Ctrl+2 and Ctrl+3

| Key | Original GLSL | Model prefix | Minimum display scale on both axes |
| --- | --- | --- | --- |
| Ctrl+1 | [FSRCNNX 8-0-4-1](https://github.com/igv/FSRCNN-TensorFlow/releases/tag/1.1) | `fsrcnnx` | > 1.30× |
| Ctrl+2 | [Ani4Kv2 ArtCNN](https://github.com/Sirosky/Upscale-Hub/releases/tag/Ani4k-v2-ArtCNN) | `ani4k` | > 1.20× |
| Ctrl+3 | [AniSD ArtCNN](https://github.com/Sirosky/Upscale-Hub/releases/tag/AniSD-ArtCNN) | `anisd` | > 1.20× |

The companion [glsl-sr](https://github.com/XIONGPEILIN/glsl-sr) repository
requires access. Its preset builder fetches pinned shader releases, verifies
the files and compiles the models locally. Keep the authors' notices and check
the terms for each shader. The ArtCNN weights use CC BY-NC 4.0.
This repository contains no model weights or private player configuration.

Run from the root of this checkout with `glsl-sr` in a sibling directory.
The following example uses a fresh config directory to keep your existing mpv
settings intact. Replace `video.mkv` with a small SDR video.

```sh
python3.11 -m venv build/converter
build/converter/bin/python -m pip install coremltools==9.0 numpy==2.4.6
build/converter/bin/python ../glsl-sr/mpv_models.py --download build/presets
mkdir -p build/presets/scripts
cp TOOLS/lua/apple_sr.lua build/presets/scripts/
build/mpv --config-dir="$PWD/build/presets" --vo=gpu-next --hwdec=auto-copy video.mkv
```

To use an existing local shader directory, replace `--download` with
`--shaders /path/to/shaders`. For regular use, copy just the generated
`apple-sr/models/`, three files under `shaders/` and
[`scripts/apple_sr.lua`](../TOOLS/lua/apple_sr.lua) to the same relative
paths under your active mpv config directory. Back up existing entries first.

For other converters, the [filter reference](man/vf.rst) describes the FP16
model interface. The Lua script reads `apple-sr/models/manifest.json` as an
array of filenames such as `["ani4k-720x248.mlmodelc"]`. Each file is a
compiled model directory named `<prefix>-<width>x<height>.mlmodelc`. The
standard shader filenames for fallback are `FSRCNNX_x2_8-0-4-1.glsl`,
`Ani4Kv2_ArtCNN_C4F32_i2.glsl` and `AniSD_ArtCNN_C4F32_i4.glsl`.

## Check playback

Enlarge an SDR image or video to about 2× and switch presets. The script
confirms the requested model, a processed frame, completed seeking and
doubled output dimensions. Press **Ctrl + backtick** to clear the preset.
The script loads models synchronously so a paused first frame can be processed.
Leave `warmup` off for still images and fixed-size encoding.

For a direct check without the script, run the following from this checkout.
The input width and height must each be at least the tile dimensions (320×128
here). Use a supported software pixel format.

```sh
build/mpv --no-config --vo=gpu-next --hwdec=no \
  --vf=@sr:apple-sr=model=build/presets/apple-sr/models/ani4k-320x128.mlmodelc:high-depth=yes \
  --term-status-msg='upscaled=${vf-metadata/sr/frames} failed=${vf-metadata/sr/failed}' video.mkv
```

Check that the counter increases. The script disables upscaling for HDR and
can fall back to GLSL. A LUMA shader needs a luma plane. The script converts
RGB24 and BGR24 stills to YUV before processing. A subsequent filter such as
`fps` requires ordinary YUV frames, so the direct GPU precision path is then
disabled. Debanding, dithering and scaling can change the final pixels.
For image comparisons use the same frame, size and color conversion on both
sides with `--no-deband --dither-depth=no` and a window screenshot.
