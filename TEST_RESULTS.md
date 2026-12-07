# Test results

**Environment:** Linux sandbox, **CPU only (no GPU)**, Python 3.13, PyTorch 2.15.0+cu132, ffmpeg version 6.1.1-3ubuntu5
(vidstab ✓, x264 ✓, x265 ✓, NVENC ✗). Models: the real RIFE 4.25/4.26 and Real-ESRGAN weights (SHA-256 verified).
Test clips are small (mostly 320×180) so the CPU can run the **real** pipeline end to end.

## Summary

| Suite | Result |
|---|---|
| Engine end-to-end (`tests/run_tests.py`, all cases) | **45 / 45 passed** (v3: fast stabiliser + 3 smart-speed cases) |
| Captions + tracking (`tests/test_tools.py`, synthetic subjects, stand-in models) | **31 / 31 passed** (v3.1: + SAM 3.1 chunking / text-prompt cases) |
| Server / API / security + tool flows (`tests/test_server.py`) | **48 / 48 passed** |
| ComfyUI login proxy against a **real ComfyUI 0.47** (CPU) + the pinned MiniMax-H3 Turbo nodes | **12 / 12 passed** (every node of the Turbo example workflow is registered) |
| Browser end-to-end (headless Chrome: login → chunked upload → settings → job → validation → download) | **passed**, no console errors |
| UI screenshots desktop 1440 px + phone 390 px, strict CSP | **checked**, layout bugs found and fixed |
| Whole notebook executed top to bottom in a Jupyter kernel | **all cells ran**. In-notebook engine self-test **20/20**, tools **22/24** (the 2 failures are the real SAM 2.1 / Whisper downloads: Hugging Face is blocked in the sandbox). Tunnel cell fails as expected (Cloudflare blocked in sandbox) with a clear error |

## Engine cases

Each case: synthetic FFmpeg video → full pipeline → independent ffprobe checks (frame count, fps, resolution, duration, audio length)
plus extra checks. **A/V sync** = measured offset between white-flash frames and 1 kHz beeps, compared with the source's own offset.
Tolerance = 1 output frame + 6 ms (20 ms for the tiny upscaling clip).

| Case | Settings | Checks | Pass | Details |
|---|---|---|---|---|
| 30to60 | speed=1, fps=60 | 9/9 | ✅ | 120→240 frames; 320×180 @ 60 fps; method rife; AI frames 112; 4.000 s (expected 4.000 s); A/V error 8.3 ms (tol 22.7) |
| 30to120 | speed=1, fps=120 | 8/8 | ✅ | 120→480 frames; 320×180 @ 120 fps; method rife; AI frames 336; 4.000 s (expected 4.000 s); A/V error 4.2 ms (tol 14.3) |
| 60to120 | speed=1, fps=120 | 8/8 | ✅ | 180→360 frames; 320×180 @ 120 fps; method rife; AI frames 174; 3.000 s (expected 3.000 s); A/V error 4.2 ms (tol 14.3) |
| 2x_60fps | speed=2, fps=60 | 9/9 | ✅ | 120→120 frames; 320×180 @ 60 fps; method passthrough; AI frames 0; 2.000 s (expected 2.000 s); A/V error 10.1 ms (tol 22.7) |
| 2x_120fps | speed=2, fps=120 | 9/9 | ✅ | 120→240 frames; 320×180 @ 120 fps; method rife; AI frames 112; 2.000 s (expected 2.000 s); A/V error 5.9 ms (tol 14.3) |
| 4x_120fps | speed=4, fps=120 | 9/9 | ✅ | 120→120 frames; 320×180 @ 120 fps; method passthrough; AI frames 0; 1.000 s (expected 1.000 s); A/V error 13.0 ms (tol 14.3) |
| 1.5x_60fps | speed=1.5, fps=60 | 9/9 | ✅ | 120→160 frames; 320×180 @ 60 fps; method rife; AI frames 112; 2.667 s (expected 2.667 s); A/V error 11.5 ms (tol 22.7) |
| 0.5x_60fps_slowmo | speed=0.5, fps=60 | 8/8 | ✅ | 120→480 frames; 320×180 @ 60 fps; method rife; AI frames 336; 8.000 s (expected 8.000 s); A/V error 16.8 ms (tol 22.7) |
| 8x_30fps_motionblur | speed=8, fps=30, motion_blur=True | 6/6 | ✅ | 120→15 frames; 320×180 @ 30 fps; method blend; AI frames 0; 0.500 s (expected 0.500 s) |
| 2x_30fps_tape_audio | speed=2, fps=30, audio=tape, motion_blur=False | 8/8 | ✅ | 120→60 frames; 320×180 @ 30 fps; method decimate; AI frames 0; 2.000 s (expected 2.000 s); A/V error 0.4 ms (tol 39.3) |
| 4x_30fps_no_blur | speed=4, fps=30, motion_blur=False | 6/6 | ✅ | 120→30 frames; 320×180 @ 30 fps; method decimate; AI frames 0; 1.000 s (expected 1.000 s) |
| noaudio_2x_60 | speed=2, fps=60 | 5/5 | ✅ | 90→90 frames; 320×180 @ 60 fps; method passthrough; AI frames 0; 1.500 s (expected 1.500 s) |
| mute_audio | speed=1, fps=60, audio=mute | 5/5 | ✅ | 120→240 frames; 320×180 @ 60 fps; method rife; AI frames 112; 4.000 s (expected 4.000 s) |
| trim_1to3s | speed=1, fps=60, trim_start=1.0, trim_end=3.0 | 8/8 | ✅ | 60→120 frames; 320×180 @ 60 fps; method rife; AI frames 56; 2.000 s (expected 2.000 s); A/V error 8.3 ms (tol 22.7) |
| stab_off | stabilization=off, fps=source | 4/4 | ✅ | 120→120 frames; 320×180 @ 30 fps; method passthrough; AI frames 0; 4.000 s (expected 4.000 s) |
| stab_medium | stabilization=medium, fps=source | 4/4 | ✅ | 120→120 frames; 320×180 @ 30 fps; method passthrough; AI frames 0; 4.000 s (expected 4.000 s) |
| stab_strong_2x_60 | stabilization=strong, speed=2, fps=60 | 5/5 | ✅ | 120→120 frames; 320×180 @ 60 fps; method passthrough; AI frames 0; 2.000 s (expected 2.000 s) |
| stab_auto | stabilization=auto, fps=source | 4/4 | ✅ | 120→120 frames; 320×180 @ 30 fps; method passthrough; AI frames 0; 4.000 s (expected 4.000 s) |
| stab_classic_vidstab | stabilization=medium, fps=source, stab_engine=vidstab | 4/4 | ✅ | 120→120 frames; 320×180 @ 30 fps; method passthrough; AI frames 0; 4.000 s (expected 4.000 s) |
| stab_rotation_medium | stabilization=medium, fps=source | 4/4 | ✅ | 120→120 frames; 320×180 @ 30 fps; method passthrough; AI frames 0; 4.000 s (expected 4.000 s) |
| stab_tripod | stabilization=medium, stab_tripod=True, fps=source | 4/4 | ✅ | 120→120 frames; 320×180 @ 30 fps; method passthrough; AI frames 0; 4.000 s (expected 4.000 s) |
| stab_adaptive | stabilization=strong, stab_border=adaptive, fps=source | 4/4 | ✅ | 120→120 frames; 320×180 @ 30 fps; method passthrough; AI frames 0; 4.000 s (expected 4.000 s) |
| stab_keep_borders | stabilization=medium, stab_border=keep, fps=source | 4/4 | ✅ | 120→120 frames; 320×180 @ 30 fps; method passthrough; AI frames 0; 4.000 s (expected 4.000 s) |
| stab_8x_60fps_blur | stabilization=medium, speed=8, fps=60 | 5/5 | ✅ | 120→30 frames; 320×180 @ 60 fps; method blend; AI frames 0; 0.500 s (expected 0.500 s) |
| scene_cut_30to120 | fps=120 | 4/4 | ✅ | 90→360 frames; 320×180 @ 120 fps; method rife; AI frames 264; 3.000 s (expected 3.000 s) |
| hdr10_keep_60 | fps=60 | 6/6 | ✅ | 60→120 frames; 320×180 @ 60 fps; method rife; AI frames 59; 2.000 s (expected 2.000 s) |
| rotated_portrait_60 | fps=60 | 6/6 | ✅ | 60→120 frames; 180×320 @ 60 fps; method rife; AI frames 59; 2.000 s (expected 2.000 s) |
| vfr_to_60 | fps=60 | 4/4 | ✅ | 90→180 frames; 320×180 @ 60 fps; method rife; AI frames 89; 3.000 s (expected 3.000 s) |
| upscale_720_general_2x_60 | resolution=720, speed=2, fps=60, ai_detail=0.8 | 10/10 | ✅ | 60→60 frames; 1280×720 @ 60 fps; method passthrough; AI frames 0; 1.000 s (expected 1.000 s); A/V error 9.1 ms (tol 36.7) |
| upscale_720_lanczos | resolution=720, fps=30, upscale_ai=False | 7/7 | ✅ | 60→60 frames; 1280×720 @ 30 fps; method passthrough; AI frames 0; 2.000 s (expected 2.000 s) |
| upscale_x4plus_60_hevc | resolution=720, fps=60, upscale_model=x4plus, codec=hevc | 7/7 | ✅ | 60→120 frames; 1280×720 @ 60 fps; method rife; AI frames 56; 2.000 s (expected 2.000 s) |
| downscale_denoise_sharpen | resolution=720, fps=30, denoise=medium, sharpen=0.6 | 5/5 | ✅ | 120→120 frames; 1280×720 @ 30 fps; method passthrough; AI frames 0; 4.000 s (expected 4.000 s) |
| custom_fps_47.952_speed_1.25 | speed=1.25, fps=47.952 | 7/7 | ✅ | 120→153 frames; 320×180 @ 47.952 fps; method rife; AI frames 143; 3.191 s (expected 3.191 s); A/V error 16.3 ms (tol 26.9) |
| rife_4.26 | fps=60, rife_model=4.26 | 6/6 | ✅ | 120→240 frames; 320×180 @ 60 fps; method rife; AI frames 112; 4.000 s (expected 4.000 s) |
| stab_medium: jitter + borders | – | – | ✅ | jitter 1.919% -> 0.012% of width (must be < 25% of input); edge brightness 127, black edge pixels 0.00% |
| stab_classic_vidstab: jitter + borders | – | – | ✅ | jitter 1.919% -> 0.008% of width (must be < 25% of input); edge brightness 127, black edge pixels 0.00% |
| stab_rotation_medium: jitter + borders | – | – | ✅ | jitter 1.541% -> 0.031% of width (must be < 35% of input); edge brightness 128, black edge pixels 0.00% |
| stab_tripod: jitter + borders | – | – | ✅ | jitter 1.919% -> 0.004% of width (must be < 25% of input); edge brightness 127, black edge pixels 0.00% |
| stab_adaptive: jitter + borders | – | – | ✅ | jitter 1.919% -> 0.010% of width (must be < 25% of input); edge brightness 127, black edge pixels 0.00% |
| stab_keep_borders: jitter + borders | – | – | ✅ | jitter 1.919% -> 0.018% of width (must be < 25% of input); edge brightness 129, black edge pixels 0.00% |
| stab_strong_2x_60: jitter + borders | – | – | ✅ | jitter 1.919% -> 0.019% of width (must be < 30% of input); edge brightness 127, black edge pixels 0.00% |
| stab_auto: jitter + borders | – | – | ✅ | jitter 1.919% -> 0.010% of width (must be < 30% of input); edge brightness 127, black edge pixels 0.00% |

Notes
* A/V errors of 4–17 ms come mostly from `atempo`'s overlap-add windowing at strong speed changes (0.5×, 4×). That is a fraction of one
  frame and well below the ~45 ms where people start to notice lip-sync errors (ITU-R BT.1359).
* **Fast stabiliser (v2, default):** motion analysis on 640 px frames + per-frame warp (GPU on Colab; CPU in this test).
  Measured on a 1080p clip (300 frames, 2 CPU cores): analysis **157 fps vs 18 fps for vidstab (8.8× faster)**.
  Residual jitter: translation shake 1.92 % → 0.012 %, rotation+translation shake 1.54 % → 0.031 %, tripod 0.004 %,
  all with 0.00 % black edge pixels (zoom, adaptive-zoom and no-zoom/mirror modes).
* `stab_*`: a textured still with simulated handshake (±3 % of width, 2–8 Hz). Residual jitter was measured with phase correlation:
  **1.92 % → 0.008 %** of frame width (medium), with no black borders (edge brightness check). The first version of this test used a flat
  colour-bar image that vidstab could not track (it made the jitter worse). The test clip was replaced with realistic texture: a test fix,
  not an engine fix.
* `scene_cut_30to120`: hard cut between two different sources. The frames around the cut used the nearest real frame instead of AI morphing.
* `hdr10_keep_60`: 10-bit HLG HEVC in → 10-bit HEVC out with `arib-std-b67`/BT.2020 tags preserved.
* `rotated_portrait_60`: phone-style rotation metadata → correctly output as 180×320 portrait.
* `8x_30fps_motionblur`: ≥2 source frames per output frame → frames blended (labelled conventional).

## Smart speed (auto-editor)
Synthetic clips with talking (beep) sections, action (a moving subject on a shaking camera) and idle stretches:
* `smart_audio_8x_30fps`: speech sections kept at exactly 1×, idle at 8×. **A/V sync inside kept sections 4–8 ms**; total duration matches the time map.
* `smart_action_6x_60fps`: the camera-compensated *action* detector finds the moving subject while ignoring pure camera shake; idle at 6×.
* `smart_audio_action_tape`: combined detection with tape-style audio.
Bugs found and fixed while testing: activity margin applied after blip removal (0% detected), camera compensation cancelling the subject's
own motion on low-texture frames, ~100 ms drift from ramps that overlapped speech (ramps now live inside idle parts).

## Captions + tracking cases (24)
* Captions: word grouping (1–3 words, no gaps/flicker between groups), all 5 styles burned in and checked by pixel sampling, SRT/ASS valid,
  transcript edits keep timings. Uses a fake transcript (no Whisper download here).
* Tracking: a red box moving over a grey texture; a colour tracker stands in for SAM 2.1. Checks **follow** (subject stays centred in a
  9:16 crop), **lock** (subject position steady, no borders), **blur / pixelate subject**, **blur background**, **label** follows the box.
* SAM 2.1 streaming API with random weights: masks produced frame by frame and **memory stays bounded** (old frames pruned).
* SAM 3.1 integration, using `FakeSam31`, a stand-in with the official predictor-model API (`init_state` / `add_prompt` /
  `propagate_in_video`, same output keys, object ids that change per session): tap mode over 10 chunks of 13 frames covers every frame
  with exact centres and **every chunk boundary is re-prompted on the subject**; start frame + stride respected; text mode with two
  objects keeps the **main object across 12 chunks** although ids change, and the blur mask covers **both** matches; text prompts are
  refused without SAM 3.1; re-prompt points always fall inside the mask.
* `--real` (run by the notebook self-test on Colab): real SAM 2.1 IoU on the moving box and a real Whisper load.

## Server / security cases (45)
Unauthenticated API → 401 · missing CSRF header → 403 · wrong password → 401 · login cookie HttpOnly + SameSite=Strict · CSP present ·
bad extension / oversize rejected · non-video content detected · **chunked upload with a simulated stale retry (409 + resume position)** ·
media ready + browser preview + HTTP Range 206 · plan math (2×@120 from 30 fps = 240 frames, 120 AI) · invalid settings rejected with a message ·
job runs, incremental logs, validation OK · download with attachment header · output preview Range · save to Drive output folder ·
Drive listing shows only videos in the input folder · `../` and absolute-path imports blocked · Drive import works ·
**cancel a running job → status "cancelled" and temp files removed** (bug found and fixed: it was reported as "failed") · unknown ids → 404 ·
logout invalidates the session. v3 adds: smart-speed job, track job + cache reuse, result → "use as source", transcribe → edit → captions →
SRT/ASS download, ComfyUI output import with `../` traversal blocked, Generate link only when ComfyUI is running.

## NOT verified (no hardware / network access in the build environment)
* **Any GPU execution:** CUDA, FP16 RIFE/Real-ESRGAN on L4/A100, VRAM profiles, batch/tiling OOM fallbacks, real speed. The code paths are
  the same as on CPU except `device="cuda"` / `dtype=float16`. Run **step 10** (self-test, optionally with the benchmark) on your runtime to verify them.
* **NVENC / NVDEC** (`h264_nvenc`, `hevc_nvenc`, `-hwaccel cuda`): detected at runtime with a real test encode and used only if that test passes,
  otherwise x264/x265 on the CPU.
* **Cloudflare Quick Tunnel** (cloudflared 2026.12.0 was downloaded and launched, but trycloudflare.com is unreachable from the sandbox), including
  the `--allowed-mail` e-mail lock and upload behaviour through Cloudflare's edge. The chunk sizes are chosen to respect the documented 100 MB limit.
* **Google Drive mount** (`google.colab` is not available outside Colab). Drive logic was tested with a local folder.
* **Colab's own FFmpeg build** (Ubuntu 22.04 ships 4.4.x). The notebook checks it for vidstab/x264/x265/NVENC and downloads a static build if anything is missing.
  The static-build download path was not executed here.
* **SAM 3.1 itself:** installing and running Meta's `sam3` package was not permitted in the build sandbox (and it needs CUDA and gated
  weights), so the integration was written against the pinned source (commit 31cb7e6) and exercised only through the stand-in. Step 10
  runs the real SAM 3.1 with a tap and with the text "red square".
* **Real AI models for the other tools:** SAM 2.1 tracking quality/speed and Whisper large-v3-turbo transcription (Hugging Face blocked
  here). Step 10 runs both on your runtime.
* **MiniMax-H3 video generation:** the ~55 GB model download, RAM/VRAM fit on an A100, and generation speed/quality. Only the ComfyUI
  install, node registration and the login proxy were verified.
