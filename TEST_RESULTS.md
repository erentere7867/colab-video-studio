# Test results

**Environment:** Linux sandbox, **CPU only (no GPU)**, Python 3.13, PyTorch 2.15.0+cu132, ffmpeg version 6.1.1-3ubuntu5
(vidstab ✓, x264 ✓, x265 ✓, NVENC ✗). Models: the real RIFE 4.25/4.26 and Real-ESRGAN weights (SHA-256 verified).
Test clips are small (mostly 320×180) so the CPU can run the **real** pipeline end to end.

## Summary

| Suite | Result |
|---|---|
| Engine end-to-end (`tests/run_tests.py`, all cases) | **42 / 42 passed** (v2, with the fast stabiliser) |
| Server / API / security (`tests/test_server.py`) | **31 / 31 passed** |
| Browser end-to-end (headless Chrome: login → chunked upload → settings → job → validation → download) | **passed**, no console errors |
| UI screenshots desktop 1440 px + phone 390 px, strict CSP | **checked**, layout bugs found and fixed |
| Whole notebook executed top to bottom in a Jupyter kernel | **all cells ran**. In-notebook self-test **17/17**. Tunnel cell fails as expected (Cloudflare blocked in sandbox) with a clear error |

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

## Server / security cases (31)
Unauthenticated API → 401 · missing CSRF header → 403 · wrong password → 401 · login cookie HttpOnly + SameSite=Strict · CSP present ·
bad extension / oversize rejected · non-video content detected · **chunked upload with a simulated stale retry (409 + resume position)** ·
media ready + browser preview + HTTP Range 206 · plan math (2×@120 from 30 fps = 240 frames, 120 AI) · invalid settings rejected with a message ·
job runs, incremental logs, validation OK · download with attachment header · output preview Range · save to Drive output folder ·
Drive listing shows only videos in the input folder · `../` and absolute-path imports blocked · Drive import works ·
**cancel a running job → status "cancelled" and temp files removed** (bug found and fixed: it was reported as "failed") · unknown ids → 404 ·
logout invalidates the session.

## NOT verified (no hardware / network access in the build environment)
* **Any GPU execution:** CUDA, FP16 RIFE/Real-ESRGAN on L4/A100, VRAM profiles, batch/tiling OOM fallbacks, real speed. The code paths are
  the same as on CPU except `device="cuda"` / `dtype=float16`. Run **step 9** (self-test, optionally with the benchmark) on your runtime to verify them.
* **NVENC / NVDEC** (`h264_nvenc`, `hevc_nvenc`, `-hwaccel cuda`): detected at runtime with a real test encode and used only if that test passes,
  otherwise x264/x265 on the CPU.
* **Cloudflare Quick Tunnel** (cloudflared 2026.12.0 was downloaded and launched, but trycloudflare.com is unreachable from the sandbox), including
  the `--allowed-mail` e-mail lock and upload behaviour through Cloudflare's edge. The chunk sizes are chosen to respect the documented 100 MB limit.
* **Google Drive mount** (`google.colab` is not available outside Colab). Drive logic was tested with a local folder.
* **Colab's own FFmpeg build** (Ubuntu 22.04 ships 4.4.x). The notebook checks it for vidstab/x264/x265/NVENC and downloads a static build if anything is missing.
  The static-build download path was not executed here.
