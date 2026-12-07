# Cloud Video Studio (Google Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erentere7867/colab-video-studio/blob/main/Cloud_Video_Studio.ipynb)

A browser-controlled AI video studio that runs on a Colab GPU (L4 / A100), published through a password-protected
**Cloudflare Quick Tunnel**:

* **Enhance:** AI frame interpolation (RIFE), correct speed-up/slow-down with smooth motion, **smart speed** (auto-editor: speed through
  the boring parts, keep the action at 1×), fast GPU stabilisation, AI upscaling/denoise (Real-ESRGAN)
* **Captions:** CapCut-style word-by-word captions (Whisper large-v3-turbo), editable text, 5 styles, SRT/ASS export
* **Track:** tap a subject **or describe it** ("the dog", "faces") → SAM 3.1 follows it: auto-reframe to 9:16, lock it in place,
  blur it (or the background, or every face), attach a label
* **Generate (optional, A100):** ComfyUI + MiniMax-H3 with the Turbo LoRA (4–8 steps) on its own login-protected link; generated clips
  import straight into the studio

### Repository layout
| Path | What it is |
|---|---|
| `Cloud_Video_Studio.ipynb` | **The notebook: all you need.** Self-contained; it writes the files below onto the Colab runtime. |
| `studio_engine.py` | Processing engine (probe, vidstab, RIFE, Real-ESRGAN, timing, audio, encode, validation) |
| `studio_tools.py` | Captions (faster-whisper → animated ASS → burn-in) and tracking (SAM 3.1 in chunks / SAM 2.1 streaming + GPU effects) |
| `studio_comfy_proxy.py` | Login gate in front of ComfyUI (HTTP + websocket proxy) |
| `studio_server.py` | FastAPI web server (auth, chunked uploads, jobs, tools, Drive and ComfyUI-output access) |
| `static/` | Web interface (HTML/CSS/JS, no external dependencies) |
| `tests/run_tests.py` | End-to-end pipeline tests on synthetic videos (`--colab` for the in-notebook self-test, `--bench` for GPU speed) |
| `tests/test_tools.py` | Captions + tracking tests (`--real` uses the real SAM 3.1 / SAM 2.1 / Whisper models: run by the notebook self-test) |
| `tests/test_server.py` | HTTP/security/tool-flow tests against a running server |
| `build_notebook.py` | Regenerates the notebook from the source files (`python build_notebook.py`) |
| `TEST_RESULTS.md` · `requirements.txt` | Test report · dependency list |

Edit the `.py`/`static` files, then run `python build_notebook.py` to rebuild the notebook.

---

## 1. Quick start

1. Open `Cloud_Video_Studio.ipynb` in Google Colab (File → Upload notebook).
2. **Runtime → Change runtime type → GPU → L4** (or A100).
3. Optionally edit **step 1** (settings form). Defaults are fine; the password is generated randomly.
4. **Runtime → Run all.** Allow Google Drive access if asked (you can turn Drive off in step 1).
5. Step 11 prints a link like `https://xxxx-xxxx.trycloudflare.com` plus the **username and password**. Open it on your phone or PC.
6. Upload a video → pick speed / fps / resolution / stabilisation → **Start processing** → **Download**.
7. When finished, tick **STOP_STUDIO** in **step 13** and run it (stops the tunnel; the link dies immediately).
   "Run all" never stops the app: step 13 does nothing unless the box is ticked.

**SAM 3.1 (best tracking, text prompts):** Meta gates it. Once: request access on https://huggingface.co/facebook/sam3.1 (approved
manually, can take a while), create a token on https://huggingface.co/settings/tokens (type *Read*), and add it in Colab as a **secret**
(🔑 on the left) named `HF_TOKEN` with *Notebook access* on. Never paste the token into a notebook cell or a chat. Step 4 downloads the
checkpoint (~3.5 GB). Without it, tracking falls back to SAM 2.1 (taps only).

**Video generation:** pick an **A100** runtime, tick `ENABLE_VIDEO_GENERATION` in step 1, then Run all. Step 7 installs ComfyUI and
downloads MiniMax-H3 + the Turbo LoRA (~55 GB, several minutes); step 11 prints a second **Generate** link (same login). In ComfyUI
open *Workflows → Cloud Video Studio · MiniMax-H3 Turbo*, write a prompt (describe shots **and** sound) and press Run. Back in the
studio, *Source → ✦ Import a generated video*.

The first run takes about 2–4 minutes (model downloads plus a 1–3 minute self-test). Keep the Colab tab open while you use the studio, because Colab
disconnects idle runtimes.

---

## 2. Using the app

| Control | What it does |
|---|---|
| **Playback speed** | 0.25× … 8× or custom (0.1–16). Audio is tempo-matched (pitch kept) or tape-style, or removed. |
| **Smart speed** | Detects activity by **sound/speech** (auto-editor), **action** (subject motion with the camera shake removed), both, or auto-editor motion. Active parts play at 1× (or your choice), boring parts at 2–16×, with smooth speed ramps placed inside the sped-up parts so speech always stays in sync. Audio in fast parts is muted by default. |
| **Output frame rate** | Source, 24 … 240 or custom (e.g. 59.94). |
| **Resolution** | Original, 720p, 1080p, 1440p, 4K (short side, so portrait videos work). Upscaling uses Real-ESRGAN (AI) or Lanczos. |
| **Stabilisation** | Off / Light / Medium / Strong / **Auto** (measures the shake first and picks a level or skips it). Engine (Advanced): **Fast (GPU warp)**, the default, or Classic vidstab (CPU, slow). |
| **AI frame interpolation** | RIFE 4.25 (default) or 4.26. Off = frames are repeated (labelled in the log). |
| **AI upscaling** | General v3 (natural, fast, with **AI denoise** slider), x4plus (strong, slow), x2plus, AnimeVideo v3. **AI detail** blends the AI result with a plain resize to avoid an over-processed look. |
| **Denoise / Sharpen** | Conventional `hqdn3d` / `unsharp` (labelled *conventional*). |
| **Test 5 s** | Processes only 5 seconds, so you can check settings quickly. |
| **Advanced** | RIFE flow scale, scene-cut sensitivity, fast-forward motion blur and shutter, stabiliser border mode / max crop / tripod mode, codec (H.264/HEVC), quality, encoder (NVENC/CPU), audio mode, HDR→SDR, trim, file name, auto-save to Drive. |

### Captions tab
1. **Transcribe** (Whisper large-v3-turbo by default; set the language or leave it automatic).
2. Fix any words in the list (timings are kept; if you change the number of words, the timing is shared out).
3. Pick a style (Pop, Bold highlight, One word, Karaoke fill, Minimal), position, size and highlight colour → **Add captions**.
   You get the captioned MP4 plus `.srt` and `.ass` files. To caption a processed video, use **↺ Use as source** on the result first.

### Track tab
Scrub to a frame where the subject is clearly visible and **tap it** (right-click / long-press marks something as *not* the subject),
**or type what to track** (SAM 3.1 only): "the dog", "person in red", "faces". A description finds *every* match: Blur then hides all of
them (e.g. every face), while Follow / Lock / Label stick to the largest one and keep following it.
Effects: **Follow** (virtual camera operator, e.g. landscape → 9:16 with smooth panning), **Lock** (subject stays fixed, the zoom is
computed so no borders show), **Blur** (the subject for privacy, or the background for a portrait look; blur or pixelate) and **Label**
(text that moves with the subject). The tracking is cached, so trying another effect on the same subject skips the tracking pass.
"Every 2nd frame" roughly halves tracking time.

The **plan panel** shows exactly what will happen before you start: input → output duration, frame counts, how many frames are AI-generated,
and warnings (for example "A100 has no NVENC", or "gyro metadata found").

### Big files
* **Direct upload:** split into adaptive 4–32 MB chunks (always under Cloudflare's 100 MB request limit). It is **resumable**: if the
  connection drops, the chunk is retried and the upload continues from where it stopped.
* **Google Drive:** copy the video to `MyDrive/VideoStudio/input`, click **Import from Google Drive**, pick it. Results can be saved to
  `MyDrive/VideoStudio/output` (button, or automatically). This is the best route for multi-GB files.

---

## 3. How the timing works (speed + fps)

For output frame *i* (shown at time *i / fps_out*), the matching source position is

```
p_i = i × speed × fps_src / fps_out        (in source-frame units, exact fractions)
```

* *p_i* is a whole number → the **real** source frame is used.
* *p_i* falls between frames → **RIFE** synthesises the frame at timestep `frac(p_i)` between `floor(p_i)` and `floor(p_i)+1`.
* Output frame count `M = round(N × fps_out / (fps_src × speed))`, so the duration is exactly `(N / fps_src) / speed`.

| Source | Speed | Target | Output | What happens |
|---|---|---|---|---|
| 30 fps, 10 s (300 f) | 1× | 60 fps | 10 s, 600 f | 1 AI frame between each pair |
| 30 fps, 10 s | 1× | 120 fps | 10 s, 1200 f | 3 AI frames per pair (t = .25/.5/.75) |
| 30 fps, 10 s | **2×** | 60 fps | **5 s, 300 f** | every source frame used once, nothing to interpolate (**not** "interpolate then speed up") |
| 30 fps, 10 s | 2× | 120 fps | 5 s, 600 f | 1 AI frame per pair |
| 30 fps, 10 s | 4× | 120 fps | 2.5 s, 300 f | real frames only |
| 30 fps, 10 s | 1.5× | 60 fps | 6.67 s, 400 f | positions 0, .75, 1.5, 2.25… → AI at fractional steps |
| 30 fps, 10 s | 8× | 30 fps | 1.25 s, 38 f | ≥2 source frames per output frame → optional **motion blur** (blend of real frames, conventional) instead of skipping |

Scene cuts are detected (SSIM + colour histogram) and the nearest real frame is used there instead of morphing across the cut.
Audio uses `atempo` (pitch-preserving) and is aligned to the first video frame with sample accuracy. Sync is verified by measurement (§7).

### Pipeline order (and why)
1. Inspect (ffprobe: fps, VFR, rotation, HDR, audio, gyro streams)
2. **Stabilise** first: motion analysis works best on the original frames, and interpolating already-stabilised frames gives cleaner motion.
   Fast engine: pass 1 tracks corners on 640 px grey frames (Lucas-Kanade + RANSAC similarity fit) and smooths the camera path
   (Gaussian; tripod = lock). The zoom needed to keep borders out of view is computed exactly per frame, and corrections larger than
   the max-crop setting are scaled back. Pass 2 applies one affine warp per frame **on the GPU**. Nothing is re-encoded in between.
3. Conventional denoise (optional), before interpolation, because noise disturbs optical flow.
4. **Speed + frame-rate resampling** (RIFE / real frames / blend) in one pass.
5. **AI upscale**: automatically placed *before* interpolation when that means fewer Real-ESRGAN runs (e.g. 30→120 fps), otherwise after.
6. Encode (NVENC on L4; x264/x265 on A100, which has no NVENC) → audio → mux → **ffprobe validation** (frame count, fps, size, duration, A/V length).

Everything streams through pipes (decode → GPU → encode) with bounded queues: no frame folders, no full-video RAM/VRAM loading, and 4K works with a few frames in memory.
10-bit/HDR sources go through a 16-bit pipeline and come out as 10-bit HEVC with the original HDR tags (or tone-mapped to SDR on request).

---

## 4. Research notes and design decisions

* **Interpolation: RIFE via PyTorch/CUDA, model 4.25.** Practical-RIFE's author recommends 4.25 as the default; 4.26 is offered too.
  The network code is the MIT-licensed Practical-RIFE IFNet as packaged in *vs-rife*, and it supports **arbitrary timesteps**, which the
  speed-aware timing needs. `rife-ncnn-vulkan` was not used: it needs a working Vulkan driver inside the container, which Colab does not
  guarantee, and PyTorch runs natively on CUDA in FP16. Official RIFE weights sit on a quota-limited Google Drive, so they are fetched from the
  vs-rife GitHub release with SHA-256 checks, with a Hugging Face mirror as fallback.
* **Upscaling: Real-ESRGAN through `spandrel`** rather than the `realesrgan` pip package, whose `basicsr` dependency breaks with current
  torchvision. Weights come from the official Real-ESRGAN releases. The AI denoise slider uses the official General-v3 / wdn network blend.
* **Stabilisation: own fast engine (default) + libvidstab (classic).** Both are **image-based, not AI**, and the UI labels them so.
  vidstab's analysis is single-pass CPU work at full resolution, measured at 18 fps on 1080p (≈25 min for an 8-min 60 fps clip). The fast
  engine measures motion on small frames (157 fps on the same CPU, 8.8× faster) and warps on the GPU, with the same or better jitter
  reduction in the tests. **Gyroflow** gives better results for cameras that record gyro data (GoPro, Sony, DJI, Insta360) and has a CLI, but it
  needs camera-specific lens profiles and sync. It is a desktop/GPU app that could not be tested here, so it is **not bundled**. The studio
  detects gyro streams and tells you. Recommended workflow for such footage: stabilise in Gyroflow → upload → interpolate with
  stabilisation *Off*. OpenCV's videostab module is not in standard OpenCV builds. Neural stabilisers (DIFRINT, DUT etc.) are research code
  without maintained releases.
* **Smart speed: auto-editor for analysis, our renderer for output.** auto-editor's sound analysis is excellent; its motion metric
  barely reacts to a moving subject and, on handheld footage, is dominated by camera shake. So an extra *action* detector measures the
  pixels that change after compensating camera motion. auto-editor's own timeline export rounds clip edges (gaps/overlaps of a few
  frames), so the studio only uses its levels and builds an exact time map itself. Speed ramps sit entirely inside the sped-up parts:
  speech plays at exactly 1× (sync error 4–8 ms in tests), the idle part's output length is solved so it still covers its source span.
* **Captions: faster-whisper + libass.** Whisper large-v3-turbo gives word timestamps in 99 languages; CapCut-style output needs
  per-word highlight/animation, which ASS subtitles (rendered by FFmpeg's libass) do natively, with no video re-render per word.
  Fonts are Google Fonts (Poppins, Anton; OFL) and support Turkish.
* **Tracking: SAM 3.1 (official `sam3` package), SAM 2.1 fallback.** SAM 3.1 (March 2026) adds text prompts and Object Multiplex
  and has no Hugging Face transformers port, so Meta's own package is installed, pinned to a reviewed commit, without its `numpy<2` pin.
  Its video session keeps every frame on the GPU (1008×1008 fp16, ~6 MB per frame), so the studio runs it in chunks sized from free
  VRAM/RAM (up to 900 frames); consecutive chunks share one frame, a tapped subject is re-prompted there with points from its last mask,
  a described subject is re-detected and matched by overlap. The predictor's builder leaves bf16 autocast switched on in the calling
  thread, so it is built in a helper thread and autocast is applied only around SAM calls (other tools keep their precision).
  SAM 2.1 (Apache-2.0, ungated, transformers streaming with pruned memory) is used automatically if SAM 3.1 is unavailable.
* **Generation: ComfyUI + MiniMax-H3 + Turbo LoRA.** ComfyUI has native H3 nodes (verified: every node of the Turbo example workflow
  exists in ComfyUI 0.47); the Turbo node repo was reviewed (no network/shell/eval code) and is pinned to commit 4274783. ComfyUI has
  no authentication, so it sits behind `studio_comfy_proxy.py` (same login, HMAC session cookie, websocket pass-through). It runs in its
  own virtualenv that reuses Colab's PyTorch.
* **Deblurring is not offered.** No open model handles real handheld video blur reliably enough without artifacts. That is better than
  shipping a fake "deblur" toggle.
* **Web UI: FastAPI + custom page instead of Gradio.** Cloudflare Quick Tunnels do **not support Server-Sent Events**, which Gradio 4/5
  uses for every event's progress/result, and Cloudflare caps request bodies at 100 MB. The custom app polls and uploads in chunks, so both
  problems disappear.
* **Quick Tunnel limits:** 200 concurrent requests, no uptime guarantee, a new random hostname each time. Cloudflare's optional
  `--allowed-mail` e-mail PIN lock is exposed in step 1.

## 5. Security

* Random 16-character password (or your own, ≥10 chars), stored in `/content/studio/credentials.json` with 0600 permissions, never in the code.
* Login is rate-limited per IP and globally. The session cookie is `HttpOnly` + `SameSite=Strict` + `Secure` behind HTTPS. Every
  state-changing request needs a custom header (CSRF protection), and a strict Content-Security-Policy is set (no external scripts).
* The server listens on `127.0.0.1` only; the tunnel is the only way in. Stopping the studio (step 13) ends access.
* Uploads get random file names, an extension whitelist, size/duration/resolution limits, a disk-space check and ffprobe validation.
* Drive: only files **directly inside** `MyDrive/<folder>/input` can be listed/imported (no subfolders, symlinks or `..`), and only
  `…/output` can be written. Drive credentials never pass through the app.
* **Anyone with the link can see the login page.** Don't share it publicly. Add the Cloudflare e-mail lock for a second factor.
* This is a personal tool, not a production service.

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| "No GPU found" in step 2 | Runtime → Change runtime type → GPU (L4/A100), then Run all again. |
| Step 4 model download fails | Re-run the cell (GitHub hiccup). It falls back to Hugging Face for RIFE. The features of missing models are disabled. |
| Step 11: tunnel did not start | Re-run step 11 (it already retries with HTTP/2). Check step 12 → `cloudflared.log`. Cloudflare sometimes rate-limits Quick Tunnels. |
| Link opens but shows a Cloudflare error (1033/530) | The tunnel restarted or the runtime disconnected. Re-run step 11 and use the **new** link. |
| "Session expired" / login loop | Re-running step 11 restarts the server and old sessions end; just sign in again. Make sure cookies are enabled. |
| Upload very slow | Your upload bandwidth is the limit. Put the file in Drive (`input` folder) and use **Import from Google Drive**. |
| Output preview doesn't play | HEVC/10-bit/4K results are previewed through a small H.264 proxy. If the proxy failed, just download the file. |
| "Not enough GPU memory" | Lower resolution, set RIFE flow scale 0.5 (Advanced), or use General v3 instead of x4plus. Batch size and tiles already adapt automatically. |
| Encoding slow on A100 | A100 has no hardware encoder. Choose quality "Balanced", or use an L4 for 4K/high-fps output. |
| Wobbly edges / warping in fast motion | Normal RIFE limits at very high multipliers. Use a lower target fps or enable scene-cut "High sensitivity". |
| Stabilisation crops too much | Advanced → Max crop lower (e.g. 6%), or "Adaptive zoom", or Light. |
| Stabilisation analysis slow | Make sure Advanced → Stabiliser engine is **Fast (GPU warp)**. Classic vidstab is CPU-only and much slower. |
| Link shows Cloudflare **error 1033** | The tunnel isn't running (runtime stopped, step 11 re-run, which gives a new link, or step 13 ticked). Run step 11 again and use the new link. |
| Self-test failure | Read the failing check's detail line. Run step 12 and look at the logs. The `TEST_RESULTS.md` tolerances explain each check. |
| Captions: "Could not load the speech model" | Hugging Face download failed; re-run. For Turkish, set the language explicitly (better accuracy). |
| Tracking loses the subject | Tap again on a frame where it is large and clear, add a negative tap on a similar-looking neighbour, use SAM 3.1 and "Every frame". |
| "SAM 3.1 needs a Hugging Face token…" / log says "Falling back to SAM 2.1" | Add the `HF_TOKEN` secret, make sure https://huggingface.co/facebook/sam3.1 shows access granted, re-run steps 4 and 11. |
| Text prompt finds nothing | Use a short noun phrase ("dog", "red car", "face"); pick a start frame where it is visible. |
| Generate link missing | `ENABLE_VIDEO_GENERATION` must be ticked before step 7 and step 11; check step 12 → `comfy.log`. Out-of-memory → use an A100. |
| ComfyUI asks for a missing model | Re-run step 7 (downloads resume); the workflow expects the files listed in step 7. |
| Anything else | Step 12 (diagnostics) prints process state, health checks, disk usage and log tails. |

## 7. Testing

The notebook includes the same test suite I used (`tests/run_tests.py`, `tests/test_tools.py`). Step 10 runs it on **your** GPU, and an optional benchmark measures
1080p→60/120 fps and 1080p→4K speed. Synthetic videos are generated with FFmpeg:

* **A/V sync:** a white flash frame and a 30 ms beep at every source second. After processing, flash times (video brightness) and beep times
  (audio envelope) are measured and must match the source's own offset within one output frame plus a few ms.
* **Timing:** frame count, fps, duration, resolution compared against the formula above.
* **Stabilisation:** a textured scene with simulated handheld shake. Residual jitter is measured with phase correlation, and edges are
  checked for black borders.
* **Scene cut, 10-bit HDR, rotated phone video, VFR, trim, no audio, muted audio, tape audio, upscaling (General/x4plus/Lanczos), 4.26.**

See **`TEST_RESULTS.md`** for what was run and what is **not verified** (any GPU/CUDA/NVENC behaviour and the live Cloudflare tunnel:
the build environment had no GPU and no access to trycloudflare.com).

## 8. Limitations

* Hardware not verified by me: L4/A100 speed, FP16 CUDA behaviour and NVENC were **not** tested (CPU only). Step 10 checks them on your runtime.
* Stabilisation is image-based (fast engine or vidstab), not AI. It does not fix rolling-shutter "jello" or motion blur inside frames.
  Gyroflow is not integrated (see §4).
* **Not verified here (no GPU, no Hugging Face access in the build sandbox, and running Meta's sam3 code was not possible here):**
  SAM 3.1 itself (install, load, speed, quality), MiniMax-H3 generation (download, VRAM/RAM fit, speed), real SAM 2.1 and Whisper.
  The SAM 3.1 integration was written against the pinned source and tested with a stand-in that mimics its API. The self-test (step 10)
  runs SAM 3.1 (tap + text), SAM 2.1 and Whisper on your runtime; generation is checked by running the workflow.
* SAM 3.1 access is approved manually by Meta and is sometimes refused; then tracking uses SAM 2.1 and text prompts are unavailable.
* Video generation needs ~55 GB of downloads per new runtime and ~50 GB RAM (A100). On an L4 runtime it will likely run out of RAM.
* Tracking starts at the frame you tap; before that frame the effect uses the first tracked position. If the subject leaves the frame,
  follow/lock hold the last position, blur/label switch off until it is found again.
* Smart-speed "action" detection is a heuristic; check the plan/log ("x% of the video is active") and adjust sensitivity.
* No deblur model. Real-ESRGAN can over-smooth fine textures; lower **AI detail** / **AI denoise** if faces or foliage look painted.
* RIFE artifacts are possible with very fast motion, thin repeating structures, or extreme multipliers (>8 AI frames per real frame).
* Source frames that are duplicates (e.g. 24 fps content in a 30 fps file) are interpolated as-is, so stutter there is preserved.
* HDR10 static mastering metadata is not copied (HLG and the colour tags are). HDR→SDR uses a simple Hable tone-map.
* Quick Tunnel: temporary URL, no uptime guarantee, 200 concurrent requests, one GPU job at a time (others queue).
* Colab: sessions end after inactivity or time limits, and files on the runtime disk vanish. Save important results to Drive.

## 9. Sources

* Practical-RIFE: https://github.com/hzwer/Practical-RIFE · RIFE paper/code: https://github.com/hzwer/ECCV2022-RIFE
* vs-rife (IFNet packaging + weight release): https://github.com/HolyWu/vs-rife · https://pypi.org/project/vsrife/
* RIFE weight mirror (fallback): https://huggingface.co/anon0077/RIFE-Models
* Real-ESRGAN: https://github.com/xinntao/Real-ESRGAN (weights: releases v0.1.0, v0.2.1, v0.2.5.0)
* spandrel: https://github.com/chaiNNer-org/spandrel
* FFmpeg filters (vidstab, atempo, hqdn3d, unsharp, zscale/tonemap): https://ffmpeg.org/ffmpeg-filters.html · vid.stab: https://github.com/georgmartius/vid.stab
* FFmpeg static builds (fallback): https://github.com/BtbN/FFmpeg-Builds
* Gyroflow: https://github.com/gyroflow/gyroflow · CLI docs: https://docs.gyroflow.xyz/app/advanced-usage/command-line-cli
* auto-editor: https://github.com/WyattBlue/auto-editor (Unlicense)
* faster-whisper: https://github.com/SYSTRAN/faster-whisper · Whisper large-v3-turbo: https://huggingface.co/openai/whisper-large-v3-turbo
* SAM 3 / 3.1 code: https://github.com/facebookresearch/sam3 (release notes RELEASE_SAM3p1.md) · weights: https://huggingface.co/facebook/sam3.1 (SAM License)
* SAM 2 video in transformers (fallback): https://huggingface.co/docs/transformers/en/model_doc/sam2_video
* ComfyUI: https://github.com/comfyanonymous/ComfyUI · MiniMax-H3 in ComfyUI: https://docs.comfy.org/tutorials/video/minimax/minimax-h3
* MiniMax-H3 weights (ComfyUI repack): https://huggingface.co/Comfy-Org/MiniMax-H3 · Turbo LoRA: https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora · nodes: https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo
* Fonts: https://github.com/google/fonts (Poppins, Anton; SIL OFL)
* Cloudflare Quick Tunnels (limits: SSE unsupported, 200 in-flight requests, `--allowed-mail`): https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/
* Cloudflare request body limit (100 MB Free/Pro): https://developers.cloudflare.com/workers/platform/limits/
* cloudflared releases: https://github.com/cloudflare/cloudflared/releases
* Gradio queue uses SSE: https://www.gradio.app/guides/setting-up-a-demo-for-maximum-performance
* FastAPI / Uvicorn: https://fastapi.tiangolo.com · https://www.uvicorn.org
