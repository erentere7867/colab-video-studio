"""Builds Cloud_Video_Studio.ipynb from the tested source files."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def src(path):
    with open(os.path.join(HERE, path)) as f:
        return f.read()


cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text, hidden=False):
    meta = {"cellView": "form"} if text.lstrip().startswith("#@title") else {}
    cells.append({"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


# ======================================================================= 0. intro
md(r"""
# 🎬 Cloud Video Studio
**AI frame interpolation · stabilisation · AI upscaling on a Colab GPU, controlled from your browser.**

Upload a video from your phone or PC, choose speed / frame rate / resolution / stabilisation, and download the result.
The web app runs on this Colab runtime and is published through a temporary **Cloudflare Quick Tunnel** with password login.

| Feature | Method | AI? |
|---|---|---|
| Frame interpolation (30→60/120/240 fps, slow-motion) | **RIFE 4.25 / 4.26** (PyTorch, CUDA, FP16), arbitrary timestep | ✅ AI |
| Speed change with smooth motion | Exact speed-aware resampling: output frame *i* = source time *i·speed/fps* | ✅ AI (RIFE) |
| Fast-forward motion blur (≥2 source frames per output frame) | Blends real frames (simulated shutter) | ❌ conventional, labelled |
| Upscaling 720p / 1080p / 1440p / 4K | **Real-ESRGAN** General v3 / x4plus / x2plus / AnimeVideo v3 (via `spandrel`) | ✅ AI |
| AI denoise | Real-ESRGAN General v3 denoise-strength blend | ✅ AI |
| Stabilisation off/light/medium/strong/auto | **Fast engine**: motion tracking on 640 px frames (OpenCV) + per-frame warp on the **GPU**, exact border-free zoom; classic **libvidstab** optional | ❌ image-based, labelled |
| Denoise / sharpen | ffmpeg `hqdn3d` / `unsharp` | ❌ conventional, labelled |
| Audio | ffmpeg `atempo` (keeps pitch) or tape-style, sample-accurate alignment | – |
| Smart speed (speed up the boring parts, keep the action) | **auto-editor** sound/motion analysis + camera-compensated action detection, smooth ramps | conventional analysis |
| CapCut-style captions (word-by-word highlight) | **Whisper large-v3-turbo** (faster-whisper) word timestamps → animated ASS → burned in, editable text, SRT export | ✅ AI |
| Tracking: follow (auto 9:16 reframe), lock, blur, label | **SAM 3.1** (Meta, Object Multiplex): tap the subject **or describe it** ("the dog", "faces"); SAM 2.1 as ungated fallback; GPU rendering | ✅ AI |
| Video generation (optional) | **ComfyUI + MiniMax-H3** with the **Turbo LoRA** (4–8 steps), behind its own password-protected link | ✅ AI |
| Encoding | NVENC (L4) or x264/x265 (A100 has **no** NVENC) | – |

### How to use
1. **Runtime → Change runtime type → GPU (L4 or A100)**.
2. **Runtime → Run all** (or run the cells one by one). Google Drive asks for permission if you enabled it.
3. Open the **https://…trycloudflare.com** link printed by step 11 and sign in with the printed username/password.
4. Keep this Colab tab open while you work. When you are done, tick **STOP_STUDIO** in **step 13** and run it.
   ("Run all" is safe: step 13 does nothing unless that box is ticked.)

**Video generation** (MiniMax-H3 + Turbo LoRA in ComfyUI) is off by default: it downloads ~55 GB and needs ~50 GB of RAM, so
use an **A100** runtime and tick `ENABLE_VIDEO_GENERATION` in step 1. It gets its own link (same login), and generated clips can be
imported into the studio for speed, stabilisation, tracking and captions.

⚠️ **Security:** the link is public: anyone who has it can reach the *login page*. The app is password-protected (random password, rate-limited login),
binds only to `127.0.0.1`, and only exposes the two Drive folders you configure. You can add Cloudflare's e-mail PIN lock in step 1 for a second layer.
Quick Tunnel URLs are **temporary**: a new one is created every time step 11 runs and it dies with the runtime.

📦 **Large files:** uploads go in resumable chunks (each under Cloudflare's ~100 MB request limit), so multi-GB uploads work but depend on your
upload speed. For very big files, put them in **Google Drive → MyDrive/VideoStudio/input** and import them from the app.
""")

# ======================================================================= 1. settings
code(r'''
#@title 1 · Settings { display-mode: "form" }
#@markdown **Login.** Leave the password empty to generate a strong random one (recommended). It is shown in step 11.
USERNAME = "studio"  #@param {type:"string"}
PASSWORD = ""  #@param {type:"string"}
#@markdown **Google Drive** (for big videos and to keep results). Only `MyDrive/<folder>/input` and `/output` are visible to the app.
USE_GOOGLE_DRIVE = True  #@param {type:"boolean"}
DRIVE_FOLDER = "VideoStudio"  #@param {type:"string"}
#@markdown **Optional second lock:** only these e-mail addresses can open the link (Cloudflare e-mails them a one-time PIN). Comma-separated; empty = off.
CLOUDFLARE_ALLOWED_EMAILS = ""  #@param {type:"string"}
#@markdown **Limits**
MAX_UPLOAD_GB = 20  #@param {type:"number"}
MAX_VIDEO_MINUTES = 60  #@param {type:"number"}
RUN_SELF_TEST = True  #@param {type:"boolean"}
#@markdown **Video generation** (ComfyUI + MiniMax-H3 + Turbo LoRA): ~55 GB download, needs an **A100** (≈50 GB RAM).
ENABLE_VIDEO_GENERATION = False  #@param {type:"boolean"}
H3_TURBO_LORA = "minimax_h3_turbo_v4_step600_ema.safetensors"  #@param ["minimax_h3_turbo_v4_step600_ema.safetensors", "minimax_h3_turbo_4step_ema_ckpt850.safetensors", "minimax_h3_turbo_v4_step600.safetensors"]

import os, re, json, secrets, stat

ROOT = os.environ.get("STUDIO_ROOT", "/content/studio")
APP, MODELS, BIN = f"{ROOT}/app", f"{ROOT}/models", f"{ROOT}/bin"
for d in (ROOT, APP, f"{APP}/static", f"{APP}/tests", f"{MODELS}/rife", f"{MODELS}/esrgan", BIN):
    os.makedirs(d, exist_ok=True)

if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", USERNAME):
    raise ValueError("USERNAME: 3-32 characters, letters/digits/_ . - only")
if PASSWORD and len(PASSWORD) < 10:
    raise ValueError("PASSWORD must be at least 10 characters (or leave it empty for a random one)")
if not re.fullmatch(r"[A-Za-z0-9 _.-]{1,60}", DRIVE_FOLDER) or DRIVE_FOLDER.strip(". ") != DRIVE_FOLDER.strip():
    raise ValueError("DRIVE_FOLDER: a simple folder name like VideoStudio")
EMAILS = [e.strip() for e in CLOUDFLARE_ALLOWED_EMAILS.split(",") if e.strip()]
for e in EMAILS:
    if not re.fullmatch(r"(\*|[^@\s]+)@[^@\s]+\.[^@\s]+", e):
        raise ValueError(f"Not an e-mail address: {e}")

# Keep a generated password stable across re-runs of this cell (stored with 0600 permissions).
CRED_FILE = f"{ROOT}/credentials.json"
_old = {}
if os.path.isfile(CRED_FILE):
    try: _old = json.load(open(CRED_FILE))
    except Exception: _old = {}
STUDIO_PASSWORD = PASSWORD or (_old.get("password") if _old.get("generated") else None) or secrets.token_urlsafe(12)
with open(os.open(CRED_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
    json.dump({"username": USERNAME, "password": STUDIO_PASSWORD, "generated": not PASSWORD}, f)

os.environ.update({
    "STUDIO_ROOT": ROOT, "STUDIO_MODELS": MODELS,
    "STUDIO_MAX_UPLOAD_GB": str(MAX_UPLOAD_GB), "STUDIO_MAX_DURATION_MIN": str(MAX_VIDEO_MINUTES),
})
print("✅ Settings saved. Working folder:", ROOT)
print("   Login user:", USERNAME, "| password:", "your own" if PASSWORD else "random (shown in step 11)")
print("   Video generation:", "ON (step 7 installs ComfyUI + MiniMax-H3)" if ENABLE_VIDEO_GENERATION else "off")
print("   Cloudflare e-mail lock:", ", ".join(EMAILS) if EMAILS else "off")
''')

# ======================================================================= 2. GPU
md(r"""## 2 · GPU detection
Shows GPU, VRAM, CUDA and PyTorch and picks processing settings from the available VRAM (batch size, tiling).
""")
code(r'''
#@title 2 · Detect GPU
import subprocess, torch

def _vram_profile(gb, cuda):
    if not cuda: return "cpu (very slow, testing only)", 1, "256 px tiles"
    if gb >= 38: return "high (A100/H100)", 8, "no tiling"
    if gb >= 20: return "medium (L4/A10)", 4, "no tiling"
    if gb >= 11: return "low (T4/V100)", 2, "768 px tiles"
    return "minimal", 1, "384 px tiles"

try:
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
except FileNotFoundError:
    smi = ""
print("nvidia-smi :", smi or "not available (no NVIDIA GPU attached)")
print("PyTorch    :", torch.__version__, "| CUDA (torch):", torch.version.cuda)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    gb = p.total_memory / 1024**3
    name, batch, tiles = _vram_profile(gb, True)
    print(f"GPU        : {p.name} | {gb:.1f} GB VRAM | compute {p.major}.{p.minor} | "
          f"FP16 ✓ | BF16 {'✓' if torch.cuda.is_bf16_supported() else '✗'}")
    print(f"Profile    : {name}: RIFE batch {batch}, Real-ESRGAN {tiles}, FP16 inference")
    if any(x in p.name for x in ("A100", "H100", "H200", "A30")):
        print("Note       : this GPU has no NVENC video encoder, so final encoding uses x264/x265 on the CPU "
              "(slower for 4K/120 fps). L4 has NVENC.")
else:
    print("⚠️  No GPU found! Runtime → Change runtime type → L4 or A100 GPU, then run all cells again.")
    print("   (The studio still works on CPU, but AI processing will be extremely slow.)")
''')

# ======================================================================= 3. deps
md(r"""## 3 · Dependencies
Installs only what is missing: `spandrel` (loads Real-ESRGAN weights without the outdated `basicsr` package), `fastapi`/`uvicorn`
(web server), OpenCV, `auto-editor` (smart speed analysis), `faster-whisper` (captions), Meta's `sam3` package pinned to a reviewed
commit (SAM 3.1 tracking; installed without its `numpy<2` pin so Colab's NumPy stays), a recent `transformers` (SAM 2.1 fallback),
`aiohttp`, and the `cloudflared` binary. PyTorch, CUDA and NumPy from the Colab image are used as they are, so nothing gets reinstalled.
""")
code(r'''
#@title 3 · Install missing dependencies
import importlib.util, subprocess, sys, os, urllib.request

REQ = {"spandrel": "spandrel>=0.4,<0.5", "fastapi": "fastapi>=0.110", "uvicorn": "uvicorn>=0.29",
       "cv2": "opencv-python-headless", "requests": "requests", "faster_whisper": "faster-whisper>=1.1",
       "aiohttp": "aiohttp", "huggingface_hub": "huggingface_hub", "psutil": "psutil"}
missing = [spec for mod, spec in REQ.items() if importlib.util.find_spec(mod) is None]
import shutil as _sh
if not _sh.which("auto-editor"):
    missing.append("auto-editor")
try:
    from transformers import Sam2VideoModel  # noqa: F401  (SAM 2 video tracking, transformers >= 4.57)
except Exception:
    missing.append("transformers>=4.57")
if missing:
    print("Installing:", ", ".join(missing))
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:]); raise RuntimeError("pip install failed (see above)")
else:
    print("All Python packages already present: nothing to install.")
# SAM 3.1: Meta's official package (github.com/facebookresearch/sam3), pinned. --no-deps keeps Colab's NumPy 2.x
# (the package pins numpy<2 but runs on 2.x); its real dependencies are installed separately if missing.
SAM3_COMMIT = "31cb7e624e4fe95301b1be1d4e809111593d2e45"
_marker = f"{BIN}/.sam3_{SAM3_COMMIT[:12]}"
if importlib.util.find_spec("sam3") is None or not os.path.isfile(_marker):
    from importlib.metadata import version as _v
    deps = [spec for mod, spec in {"ftfy": "ftfy", "regex": "regex", "iopath": "iopath>=0.1.10", "einops": "einops",
                                   "pycocotools": "pycocotools"}.items() if importlib.util.find_spec(mod) is None]
    try:
        if tuple(int(x) for x in _v("timm").split(".")[:3]) < (1, 0, 17): deps.append("timm>=1.0.17")
    except Exception:
        deps.append("timm>=1.0.17")
    print("Installing SAM 3.1 (Meta sam3 @", SAM3_COMMIT[:7] + ")", "+", ", ".join(deps) or "no extra deps")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *deps], capture_output=True, text=True) if deps else None
    r2 = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                         f"git+https://github.com/facebookresearch/sam3.git@{SAM3_COMMIT}"], capture_output=True, text=True)
    if (r and r.returncode) or r2.returncode:
        print("⚠️ SAM 3.1 install failed: tracking will use SAM 2.1.\n", ((r.stderr if r else "") + r2.stderr)[-1500:])
    else:
        open(_marker, "w").close()
try:
    import pkg_resources  # noqa: F401  (sam3 imports it; removed from very new setuptools)
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "setuptools<81"], capture_output=True)
_chk = subprocess.run([sys.executable, "-c", "import sam3.model_builder"], capture_output=True, text=True)
print("SAM 3.1 package:", "✓ importable" if _chk.returncode == 0 else "✗ " + (_chk.stderr.strip().splitlines() or ["?"])[-1][:200])

import spandrel, fastapi, uvicorn, cv2, numpy, torch, transformers, faster_whisper
print(f"spandrel {spandrel.__version__} | fastapi {fastapi.__version__} | uvicorn {uvicorn.__version__} | "
      f"opencv {cv2.__version__} | numpy {numpy.__version__} | torch {torch.__version__}")
print(f"transformers {transformers.__version__} | faster-whisper {faster_whisper.__version__} | "
      f"auto-editor {subprocess.run(['auto-editor', '--version'], capture_output=True, text=True).stdout.strip()}")

CLOUDFLARED = f"{BIN}/cloudflared"
if not os.path.isfile(CLOUDFLARED):
    print("Downloading cloudflared (official GitHub release)…")
    urllib.request.urlretrieve(
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", CLOUDFLARED)
    os.chmod(CLOUDFLARED, 0o755)
print(subprocess.run([CLOUDFLARED, "--version"], capture_output=True, text=True).stdout.strip())
''')

# ======================================================================= 4. models
md(r"""## 4 · AI models
**SAM 3.1 (tracking) is gated by Meta.** Once: request access on https://huggingface.co/facebook/sam3.1 (approval is manual), then add
your Hugging Face token as a Colab **secret** named `HF_TOKEN` (🔑 icon on the left, turn on *Notebook access*). The token stays in
Colab's secret store, it is never printed or written to a file. Without it, tracking uses SAM 2.1 (no access needed).

Downloads and **verifies (SHA-256)** the model weights:
* **RIFE 4.25** (recommended by the RIFE author) and **4.26**: Practical-RIFE weights, from the vs-rife GitHub release (mirror of the official
  Google-Drive files, which often hit download quotas). A Hugging Face mirror is the fallback.
* **Real-ESRGAN** General v3 (+ its weak-denoise twin for the denoise slider), x4plus, x2plus, AnimeVideo v3: official GitHub releases.
""")
code(r'''
#@title 4 · Download + verify models (~190 MB, skipped if already present)
import hashlib, os, urllib.request, zipfile, shutil, tempfile

GH_RIFE = "https://github.com/HolyWu/vs-rife/releases/download/model/"
GH_SR = "https://github.com/xinntao/Real-ESRGAN/releases/download/"
MODEL_FILES = [
    ("rife/flownet_v4.25.pkl", [GH_RIFE + "flownet_v4.25.pkl"],
     "6615790efd627772917205db291f51cd392528a157ecbb2ecaeec3bff8eb6de2",
     "https://huggingface.co/anon0077/RIFE-Models/resolve/main/RIFE_v4.25.zip"),
    ("rife/flownet_v4.26.pkl", [GH_RIFE + "flownet_v4.26.pkl"],
     "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f",
     "https://huggingface.co/anon0077/RIFE-Models/resolve/main/RIFE_v4.26.zip"),
    ("esrgan/realesr-general-x4v3.pth", [GH_SR + "v0.2.5.0/realesr-general-x4v3.pth"],
     "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292", None),
    ("esrgan/realesr-general-wdn-x4v3.pth", [GH_SR + "v0.2.5.0/realesr-general-wdn-x4v3.pth"],
     "1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca", None),
    ("esrgan/RealESRGAN_x4plus.pth", [GH_SR + "v0.1.0/RealESRGAN_x4plus.pth"],
     "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1", None),
    ("esrgan/RealESRGAN_x2plus.pth", [GH_SR + "v0.2.1/RealESRGAN_x2plus.pth"],
     "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb", None),
    ("esrgan/realesr-animevideov3.pth", [GH_SR + "v0.2.5.0/realesr-animevideov3.pth"],
     "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d", None),
]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def fetch(url, dst):
    req = urllib.request.Request(url, headers={"User-Agent": "cloud-video-studio"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)

problems = []
for rel, urls, digest, zip_fallback in MODEL_FILES:
    dst = f"{MODELS}/{rel}"
    if os.path.isfile(dst) and sha256(dst) == digest:
        print(f"✓ {rel} (verified)"); continue
    ok = False
    for u in urls:
        try:
            fetch(u, dst + ".tmp")
            if sha256(dst + ".tmp") == digest:
                os.replace(dst + ".tmp", dst); ok = True; print(f"✓ {rel} downloaded + verified"); break
            print(f"✗ checksum mismatch from {u}")
        except Exception as e:
            print(f"✗ {u}: {e}")
    if not ok and zip_fallback:
        try:   # Hugging Face mirror of the official Practical-RIFE zip
            tmpd = tempfile.mkdtemp(); zp = f"{tmpd}/m.zip"; fetch(zip_fallback, zp)
            with zipfile.ZipFile(zp) as z:
                name = next(n for n in z.namelist() if n.endswith("flownet.pkl"))
                with z.open(name) as fi, open(dst, "wb") as fo: shutil.copyfileobj(fi, fo)
            import torch
            sd = torch.load(dst, map_location="cpu", weights_only=True)
            assert any("block0" in k for k in sd)
            ok = True; print(f"✓ {rel} from Hugging Face mirror (official zip; loads correctly)")
        except Exception as e:
            print(f"✗ fallback failed: {e}")
    if not ok:
        problems.append(rel)
# Caption fonts (Google Fonts, SIL OFL)
os.makedirs(f"{MODELS}/fonts", exist_ok=True)
for fn, url in (("Poppins-ExtraBold.ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-ExtraBold.ttf"),
                ("Poppins-Black.ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Black.ttf"),
                ("Anton-Regular.ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/anton/Anton-Regular.ttf")):
    if not os.path.isfile(f"{MODELS}/fonts/{fn}"):
        try: fetch(url, f"{MODELS}/fonts/{fn}")
        except Exception as e: print("font", fn, "failed:", e)
print("✓ caption fonts")
# Hugging Face token (Colab secret HF_TOKEN) -> environment only, for the gated SAM 3.1 checkpoint
_tok = None
try:
    from google.colab import userdata
    _tok = userdata.get("HF_TOKEN")
except Exception as e:
    print(f"ℹ️ No HF_TOKEN secret available ({e.__class__.__name__}).")
if _tok:
    os.environ["HF_TOKEN"] = _tok.strip()
del _tok
SAM31_OK = False
if os.environ.get("HF_TOKEN"):
    try:
        from huggingface_hub import hf_hub_download
        print("SAM 3.1 checkpoint (~3.5 GB, cached after the first run)…")
        hf_hub_download("facebook/sam3.1", "sam3.1_multiplex.pt", cache_dir=f"{MODELS}/sam31")
        SAM31_OK = True
        print("✓ SAM 3.1 ready")
    except Exception as e:
        msg = str(e)
        if "gated" in msg.lower() or "403" in msg or "401" in msg or "GatedRepo" in e.__class__.__name__:
            print("✗ Your token has no access to facebook/sam3.1 yet: request it on https://huggingface.co/facebook/sam3.1 "
                  "(approval is manual) and re-run this cell. Tracking uses SAM 2.1 meanwhile.")
        else:
            print(f"✗ SAM 3.1 download failed ({e.__class__.__name__}): tracking uses SAM 2.1. Re-run this cell to retry.")
else:
    print("ℹ️ SAM 3.1 skipped (no HF_TOKEN secret): tracking uses SAM 2.1, and describing a subject in words is unavailable.")
print("ℹ️ Whisper (captions) and SAM 2.1 download automatically from Hugging Face the first time they are used.")
if problems:
    print("\n⚠️ Missing models:", problems, "→ the related features will be disabled. Re-run this cell to retry.")
else:
    print("\nAll models ready.")
''')

# ======================================================================= 5. ffmpeg
md(r"""## 5 · FFmpeg
The app needs an FFmpeg with **libvidstab**, **x264/x265** and, on L4, a working **NVENC**. The Colab system FFmpeg is tested first;
if something is missing, a static GPL build (BtbN, with vidstab + NVENC) is downloaded instead.
""")
code(r'''
#@title 5 · Check / set up FFmpeg
import shutil, subprocess, os, tarfile, urllib.request, torch

def ff_check(ff):
    def run(*a): return subprocess.run([ff, "-hide_banner", *a], capture_output=True, text=True, timeout=120)
    try:
        v = run("-version").stdout.splitlines()[0]
    except Exception:
        return None
    flt, enc = run("-filters").stdout, run("-encoders").stdout
    tiny = ["-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:d=0.2:r=10"]
    nv = torch.cuda.is_available() and "h264_nvenc" in enc and run(*tiny, "-c:v", "h264_nvenc", "-f", "null", "-").returncode == 0
    return {"path": ff, "version": v, "vidstab": "vidstabtransform" in flt, "x264": "libx264" in enc,
            "x265": "libx265" in enc, "nvenc": nv, "zscale": " zscale " in flt}

gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
gpu_has_nvenc = torch.cuda.is_available() and not any(x in gpu_name for x in ("A100", "H100", "H200", "A30"))
cands = []
sysff = shutil.which("ffmpeg")
if sysff: cands.append(ff_check(sysff))

def good(c): return c and c["vidstab"] and c["x264"] and c["x265"] and (c["nvenc"] or not gpu_has_nvenc)

if not good(cands[0] if cands else None):
    static = f"{BIN}/ffmpeg-static/ffmpeg"
    if not os.path.isfile(static):
        print("System FFmpeg is missing features: downloading static build…")
        urls = ["https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz",
                "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz"]
        for u in urls:
            try:
                tmp = f"{BIN}/ff.tar.xz"; urllib.request.urlretrieve(u, tmp)
                with tarfile.open(tmp) as t:
                    for m in t.getmembers():
                        base = os.path.basename(m.name)
                        if base in ("ffmpeg", "ffprobe") and m.isfile():
                            m.name = base; t.extract(m, f"{BIN}/ffmpeg-static")
                os.remove(tmp); break
            except Exception as e:
                print("  failed:", u, e)
    if os.path.isfile(static):
        cands.append(ff_check(static))

best = next((c for c in cands if good(c)), None) or next((c for c in cands if c and c["vidstab"] and c["x264"]), None)
if not best:
    raise RuntimeError("No usable FFmpeg (needs libvidstab + libx264). See the README troubleshooting section.")
os.environ["STUDIO_FFMPEG"] = best["path"]
os.environ["STUDIO_FFPROBE"] = os.path.join(os.path.dirname(best["path"]), "ffprobe") if "static" in best["path"] else shutil.which("ffprobe")
print("Using      :", best["path"]); print("Version    :", best["version"])
for k in ("vidstab", "x264", "x265", "nvenc", "zscale"):
    print(f"  {k:8s} : {'✓' if best[k] else '✗'}")
if not best["nvenc"]:
    print("Encoding will use the CPU (x264/x265)." + (" This GPU has no NVENC." if torch.cuda.is_available() and not gpu_has_nvenc else ""))
''')

# ======================================================================= 6. drive
md(r"""## 6 · Google Drive (optional)
Mounts Drive and creates `MyDrive/<folder>/input` (put big videos here) and `MyDrive/<folder>/output` (results can be saved here).
The web app can **only** list/read files directly inside `input` and write into `output`: the rest of your Drive is never exposed.
""")
code(r'''
#@title 6 · Mount Google Drive
os.environ.pop("STUDIO_DRIVE_IN", None); os.environ.pop("STUDIO_DRIVE_OUT", None)
if USE_GOOGLE_DRIVE:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        base = os.path.join("/content/drive/MyDrive", DRIVE_FOLDER)
        os.makedirs(f"{base}/input", exist_ok=True); os.makedirs(f"{base}/output", exist_ok=True)
        os.environ["STUDIO_DRIVE_IN"], os.environ["STUDIO_DRIVE_OUT"] = f"{base}/input", f"{base}/output"
        n = len([f for f in os.listdir(f"{base}/input") if not f.startswith(".")])
        print(f"✅ Drive ready. Input: MyDrive/{DRIVE_FOLDER}/input ({n} files) · Output: MyDrive/{DRIVE_FOLDER}/output")
    except Exception as e:
        print("⚠️ Drive not mounted:", e, "→ continuing without Drive (direct uploads still work).")
else:
    print("Google Drive disabled in settings: direct uploads only.")
''')

# ======================================================================= 7/8. code
md(r"""## 7 · Video generation (optional): ComfyUI + MiniMax-H3 + Turbo LoRA
Runs only when `ENABLE_VIDEO_GENERATION` is ticked in step 1. Installs ComfyUI in its **own virtual environment** (it reuses Colab's
PyTorch, but its other packages can't clash with the studio's), adds the
[MiniMax-H3 Turbo LoRA nodes](https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo) (pinned to a reviewed commit), downloads the models
from Hugging Face and adds a ready-to-use workflow (*Cloud Video Studio · MiniMax-H3 Turbo*) to ComfyUI's workflow list.

| file | size |
|---|---|
| `minimax_h3_fl2va_pruned_int8_convrot` (diffusion model) | 21.0 GB |
| `qwen3vl_32b_minimax_h3_int8_convrot` (text encoder) | 27.1 GB |
| video VAE fp16 + audio VAE | 5.8 GB |
| Turbo LoRA (larryvrh/MiniMax-H3-Turbo-Lora, Apache-2.0) | 0.74 GB |

MiniMax-H3 weights are under the *MiniMax H3 Community License* (not OSI open source; read it before commercial use).
""")
code(r'''
#@title 7 · Install ComfyUI + MiniMax-H3 (only if enabled in step 1)
import os, subprocess, sys, json, shutil
COMFY, COMFY_VENV = f"{ROOT}/ComfyUI", f"{ROOT}/comfy-venv"
TURBO_NODE_COMMIT = "4274783"
os.environ.pop("STUDIO_COMFY_OUT", None)

def _sh(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:]); raise RuntimeError("failed: " + " ".join(cmd[:4]))
    return r

if not ENABLE_VIDEO_GENERATION:
    print("Video generation is off (tick ENABLE_VIDEO_GENERATION in step 1 to enable it).")
else:
    import psutil, torch
    ram = psutil.virtual_memory().total / 1024**3
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3 if torch.cuda.is_available() else 0
    free = shutil.disk_usage(ROOT).free / 1024**3
    print(f"RAM {ram:.0f} GB · VRAM {vram:.0f} GB · free disk {free:.0f} GB")
    if ram < 60:
        print("⚠️ Less than 60 GB RAM: MiniMax-H3 may run out of memory. An A100 runtime (≈83 GB RAM) is recommended.")
    have = os.path.isfile(f"{COMFY}/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    if free < 70 and not have:
        raise RuntimeError("Need ~70 GB of free disk for the models.")
    if not os.path.isdir(COMFY):
        print("Cloning ComfyUI…"); _sh(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI", COMFY])
    if not os.path.isfile(f"{COMFY_VENV}/bin/python"):
        print("Creating ComfyUI environment (reuses Colab's PyTorch)…")
        _sh([sys.executable, "-m", "venv", "--system-site-packages", COMFY_VENV])
    print("Installing ComfyUI requirements…")
    _sh([f"{COMFY_VENV}/bin/pip", "install", "-q", "-r", f"{COMFY}/requirements.txt"])
    node = f"{COMFY}/custom_nodes/ComfyUI-MiniMax-H3-Turbo"
    if not os.path.isdir(node):
        _sh(["git", "clone", "https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo", node])
    _sh(["git", "-C", node, "checkout", "-q", TURBO_NODE_COMMIT])
    print("Turbo LoRA nodes @", TURBO_NODE_COMMIT)
    from huggingface_hub import hf_hub_download
    files = [("Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", f"{COMFY}/models"),
             ("Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", f"{COMFY}/models"),
             ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_fp16.safetensors", f"{COMFY}/models"),
             ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", f"{COMFY}/models"),
             ("larryvrh/MiniMax-H3-Turbo-Lora", H3_TURBO_LORA, f"{COMFY}/models/loras")]
    for repo, fn, dst in files:
        target = os.path.join(dst, fn)
        if os.path.isfile(target):
            print("✓", os.path.basename(fn)); continue
        print("⬇", os.path.basename(fn), "…", flush=True)
        hf_hub_download(repo_id=repo, filename=fn, local_dir=dst)
        print("✓", os.path.basename(fn))
    # ready-made workflow: the node's t2v example, switched to the files downloaded above
    wf = json.load(open(f"{node}/example_workflows/minimax_h3_t2v_turbo.json"))
    for n in wf["nodes"]:
        if n["type"] == "UNETLoader":
            n["widgets_values"][0] = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
        elif n["type"] == "MiniMaxH3TurboLoRA":
            n["widgets_values"][0] = H3_TURBO_LORA
        elif n["type"] == "BasicScheduler":
            n["widgets_values"][1] = 6 if "v4" in H3_TURBO_LORA else 4
    os.makedirs(f"{COMFY}/user/default/workflows", exist_ok=True)
    json.dump(wf, open(f"{COMFY}/user/default/workflows/Cloud Video Studio · MiniMax-H3 Turbo.json", "w"))
    os.makedirs(f"{COMFY}/output", exist_ok=True)
    os.environ["STUDIO_COMFY_OUT"] = f"{COMFY}/output"
    print("✅ ComfyUI + MiniMax-H3 Turbo ready. It starts together with the studio in step 11.")
''')

md(r"""## 8 · Processing engine
The cell below writes the engine module. Pipeline (streamed through pipes: **no temporary frame folders**, constant RAM/VRAM use even for 4K):

```
ffmpeg decode ─(vidstab transform, denoise, colour conversion)─► RGB frames ─► GPU
   ├─ [Real-ESRGAN first, if it means fewer AI upscales]
   ├─ speed-aware temporal resampling: output frame i ↔ source position i·speed·fps_src/fps_out
   │      integer → real frame · fractional → RIFE at that exact timestep · scene cut → nearest real frame
   │      ≥2 source frames per output frame → motion-blur blend (optional)
   └─ [Real-ESRGAN after]
► ffmpeg encode (NVENC / x264 / x265) ► atempo audio ► mux ► ffprobe validation
```
Exact fractions are used for all timing, so 2× speed at 60 fps from 30 fps footage gives exactly 300 frames for 10 s → 5 s.
""")
code("%%writefile {APP}/studio_engine.py\n" + src("studio_engine.py"))
md(r"""## 9 · Web app, tools (captions, tracking) and the ComfyUI login gate
**Why not Gradio?** Gradio 4/5 sends all progress over Server-Sent Events, which **Cloudflare Quick Tunnels do not support**, and a normal
browser upload is capped at ~100 MB per request by Cloudflare. This app uses simple polling plus resumable chunked uploads, so it works
reliably through the tunnel. The next cells write the server and the interface (HTML/CSS/JS, no external CDNs).
""")
code("%%writefile {APP}/studio_tools.py\n" + src("studio_tools.py"))
code("%%writefile {APP}/studio_comfy_proxy.py\n" + src("studio_comfy_proxy.py"))
code("%%writefile {APP}/studio_server.py\n" + src("studio_server.py"))
code("%%writefile {APP}/static/index.html\n" + src("static/index.html"))
code("%%writefile {APP}/static/app.css\n" + src("static/app.css"))
code("%%writefile {APP}/static/app.js\n" + src("static/app.js"))
code("%%writefile {APP}/static/favicon.svg\n" + src("static/favicon.svg"))
code("%%writefile {APP}/tests/run_tests.py\n" + src("tests/run_tests.py"))
code("%%writefile {APP}/tests/test_tools.py\n" + src("tests/test_tools.py"))

# ======================================================================= 9. self-test
md(r"""## 10 · Self-test on this GPU
Creates synthetic videos with FFmpeg (white flash + beep every second, a shaky clip, a scene cut, a 10-bit HDR clip) and runs them through
the real pipeline on **this** GPU. It checks frame count, fps, duration, resolution, **measured** A/V sync (flash vs. beep), stabilisation
jitter reduction and black borders, smart speed, then the tools with the **real models**: SAM 2.1 must track a moving subject
(IoU check) and Whisper must load and run. Takes about 2–5 minutes (the first run downloads SAM 2.1 and Whisper). Enable the
benchmark to measure 1080p/4K speed.
""")
code(r'''
#@title 10 · Run self-test
RUN_BENCHMARK = False  #@param {type:"boolean"}
import subprocess, sys, os, shutil
def _run_tests(args):
    env = os.environ.copy(); env["STUDIO_TEST_DIR"] = f"{ROOT}/selftest"; env["PYTHONUNBUFFERED"] = "1"
    p = subprocess.Popen([sys.executable, f"{APP}/tests/run_tests.py", *args], cwd=APP, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if line[:2].isdigit() and line[2:3] == ":":   # engine log lines: keep the output short
            continue
        print(line, end="")
    return p.wait()
if RUN_SELF_TEST:
    rc = _run_tests(["--colab"])
    print("\n--- tools (captions, tracking) with the real models ---")
    p = subprocess.Popen([sys.executable, f"{APP}/tests/test_tools.py", "--real"], cwd=APP,
                         env=dict(os.environ, STUDIO_TEST_DIR=f"{ROOT}/selftest/tools", PYTHONUNBUFFERED="1"),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if not (line[:2].isdigit() and line[2:3] == ":") and "deprecated" not in line:
            print(line, end="")
    rc2 = p.wait()
    print("\n✅ Self-test passed" if rc == 0 and rc2 == 0 else "\n⚠️ Some self-tests failed: see above and the README troubleshooting.")
else:
    print("Self-test skipped (RUN_SELF_TEST is off in step 1).")
if RUN_BENCHMARK:
    _run_tests(["--bench"])
shutil.rmtree(f"{ROOT}/selftest", ignore_errors=True)
''')

# ======================================================================= 10. launch
md(r"""## 11 · Launch the studio + Cloudflare tunnel
Starts the app on `127.0.0.1:7860` (not reachable from outside directly), opens a **Cloudflare Quick Tunnel** to it and prints the public
HTTPS link and the login, only after checking that the link really reaches the app. Re-running this cell restarts both and gives a
**new** link (old links then show Cloudflare error 1033).
""")
code(r'''
#@title 11 · Start
import subprocess, sys, os, re, time, json, signal, urllib.request
from IPython.display import HTML, display

PORT = 7860
PIDS = f"{ROOT}/pids.json"

def _stop_previous():
    try:
        for pid in json.load(open(PIDS)).values():
            try: os.killpg(pid, signal.SIGTERM)
            except Exception: pass
    except Exception: pass
    subprocess.run(["pkill", "-f", f"uvicorn studio_server:app --host 127.0.0.1 --port {PORT}"], capture_output=True)
    subprocess.run(["pkill", "-f", "cloudflared tunnel --no-autoupdate"], capture_output=True)
    subprocess.run(["pkill", "-f", "main.py --listen 127.0.0.1 --port 8188"], capture_output=True)
    subprocess.run(["pkill", "-f", "studio_comfy_proxy.py"], capture_output=True)
    try: os.remove(f"{ROOT}/comfy_url.txt")
    except FileNotFoundError: pass
    time.sleep(1)

def _get(url, timeout=5):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "studio-check"}), timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return None

_stop_previous()
env = os.environ.copy()
env.update(STUDIO_USER=USERNAME, STUDIO_PASSWORD=STUDIO_PASSWORD, STUDIO_STATIC=f"{APP}/static", PYTHONUNBUFFERED="1")
srv_log = open(f"{ROOT}/server.log", "a")
srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "studio_server:app", "--host", "127.0.0.1", "--port", str(PORT),
                        "--log-level", "warning", "--timeout-keep-alive", "75"],
                       cwd=APP, env=env, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True)
for _ in range(60):
    if _get(f"http://127.0.0.1:{PORT}/healthz") == 200: break
    if srv.poll() is not None: break
    time.sleep(1)
if _get(f"http://127.0.0.1:{PORT}/healthz") != 200:
    print(open(f"{ROOT}/server.log").read()[-3000:]); raise RuntimeError("The web app did not start (log above).")
json.dump({"server": srv.pid}, open(PIDS, "w"))
URL = None
print("✓ Web app running on 127.0.0.1:%d (local only)" % PORT)

def _start_tunnel(protocol, port=PORT, log_name="cloudflared.log", health="/healthz"):
    """Start cloudflared and return (process, url) only once Cloudflare reports a registered
    connection AND the public URL actually reaches the app. (cloudflared prints the URL before it is
    connected; if the connection never comes up, Cloudflare shows error 1033.)"""
    log_path = f"{ROOT}/{log_name}"
    open(log_path, "w").close()
    cmd = [CLOUDFLARED, "tunnel", "--no-autoupdate", "--protocol", protocol, "--edge-ip-version", "auto",
           "--url", f"http://127.0.0.1:{port}"]
    if EMAILS: cmd += ["--allowed-mail", ",".join(EMAILS)]
    p = subprocess.Popen(cmd, stdout=open(log_path, "a"), stderr=subprocess.STDOUT, start_new_session=True,
                         env={k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")})
    url, registered = None, False
    for _ in range(60):
        log = open(log_path).read()
        m = re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com", log)
        url = m.group(0) if m else None
        registered = "Registered tunnel connection" in log
        if (url and registered) or p.poll() is not None: break
        time.sleep(1)
    if url and registered:
        print(f"  tunnel connected ({protocol}); checking the public link", end="")
        for _ in range(30):
            st = _get(url + health, timeout=8)
            if st is not None and st < 500:   # 200 from the app (or a Cloudflare e-mail login page)
                print(" ok")
                return p, url
            print(".", end=""); time.sleep(2)
        print(" not reachable")
    else:
        print(f"  {protocol}: " + ("no connection to Cloudflare" if url else "no tunnel URL"))
    try: os.killpg(p.pid, signal.SIGTERM)
    except Exception: pass
    return None, None

cf = URL = None
for proto in ("http2", "quic"):          # HTTP/2 over TCP works where UDP/QUIC is blocked
    cf, URL = _start_tunnel(proto)
    if URL: break
if not URL:
    print(open(f"{ROOT}/cloudflared.log").read()[-3000:])
    raise RuntimeError("Cloudflare tunnel could not connect (log above). Wait a minute and re-run this cell; "
                       "Cloudflare sometimes rate-limits Quick Tunnels.")
json.dump({"server": srv.pid, "tunnel": cf.pid}, open(PIDS, "w"))

# ---- optional: ComfyUI (video generation) behind its own password gate + second tunnel
GEN_URL = None
if ENABLE_VIDEO_GENERATION and os.environ.get("STUDIO_COMFY_OUT"):
    print("Starting ComfyUI (MiniMax-H3)…")
    import torch
    env_gen = {k: v for k, v in env.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}   # not needed there
    comfy = subprocess.Popen([f"{COMFY_VENV}/bin/python", "main.py", "--listen", "127.0.0.1", "--port", "8188",
                              "--disable-auto-launch"] + ([] if torch.cuda.is_available() else ["--cpu"]), cwd=COMFY, stdout=open(f"{ROOT}/comfy.log", "a"),
                             stderr=subprocess.STDOUT, start_new_session=True, env=env_gen)
    gate = subprocess.Popen([sys.executable, f"{APP}/studio_comfy_proxy.py", "--port", "7861"], cwd=APP, env=env_gen,
                            stdout=open(f"{ROOT}/comfy_proxy.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(180):
        if _get("http://127.0.0.1:8188/system_stats") == 200: break
        if comfy.poll() is not None: break
        time.sleep(1)
    if _get("http://127.0.0.1:8188/system_stats") != 200:
        print(open(f"{ROOT}/comfy.log").read()[-3000:]); print("⚠️ ComfyUI did not start: video generation unavailable.")
    else:
        for proto in ("http2", "quic"):
            cf2, GEN_URL = _start_tunnel(proto, port=7861, log_name="cloudflared_gen.log", health="/__health")
            if GEN_URL: break
        if GEN_URL:
            open(f"{ROOT}/comfy_url.txt", "w").write(GEN_URL)
            json.dump({"server": srv.pid, "tunnel": cf.pid, "comfy": comfy.pid, "gate": gate.pid, "tunnel_gen": cf2.pid},
                      open(PIDS, "w"))
        else:
            print("⚠️ The video-generation tunnel did not start; re-run this cell to retry.")

bar = "═" * 64
print(f"\n{bar}\n  🎬 CLOUD VIDEO STUDIO IS RUNNING\n{bar}")
print(f"  Link     : {URL}")
print(f"  Username : {USERNAME}")
print(f"  Password : {STUDIO_PASSWORD}")
if EMAILS: print(f"  E-mail PIN lock (Cloudflare): {', '.join(EMAILS)}")
if GEN_URL: print(f"  Generate : {GEN_URL}   (ComfyUI · MiniMax-H3 Turbo, same login)")
print(f"{bar}")
print("  • The link is temporary: it changes every time this cell runs and stops with the runtime.")
print("  • Anyone with the link can reach the login page: don't post it publicly.")
print("  • Keep this Colab tab open. Tick STOP_STUDIO in step 13 and run it when you are done.")
if GEN_URL:
    print("  • In ComfyUI: Workflows → 'Cloud Video Studio · MiniMax-H3 Turbo', write a prompt, Run. Then in the studio:")
    print("    Source → '✦ Import a generated video'.")
display(HTML(f'<a href="{URL}" target="_blank" style="font-size:18px;font-weight:600">➜ Open Cloud Video Studio</a>'
             + (f' &nbsp; <a href="{GEN_URL}" target="_blank" style="font-size:16px">✦ Open Generate (ComfyUI)</a>' if GEN_URL else "")))
''')

# ======================================================================= 11. diagnostics
md(r"""## 12 · Diagnostics
Run any time: GPU state, process health, local and public reachability, disk space, and the last lines of every log.
""")
code(r'''
#@title 12 · Diagnostics
import subprocess, os, json, shutil, sys
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                          "--format=csv"], capture_output=True, text=True).stdout)
except FileNotFoundError:
    print("nvidia-smi: not available (no NVIDIA GPU attached)")
try:
    pids = json.load(open(f"{ROOT}/pids.json"))
    for k, pid in pids.items():
        alive = os.path.exists(f"/proc/{pid}")
        print(f"{k:7s} pid {pid}: {'running' if alive else 'NOT running'}")
except Exception:
    print("App not started yet (step 11).")
try:
    print("local health :", _get(f"http://127.0.0.1:{PORT}/healthz"))
    print("public health:", (_get(URL + "/healthz", timeout=10), URL) if URL else "no tunnel running")
except NameError:
    print("App not started in this session (run step 11).")
du = shutil.disk_usage(ROOT)
print(f"disk: {du.free / 1024**3:.1f} GB free of {du.total / 1024**3:.1f} GB")
for d in ("uploads", "outputs", "jobs", "media"):
    p = f"{ROOT}/{d}"
    if os.path.isdir(p):
        size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)
        print(f"  {d:8s}: {size / 1024**3:.2f} GB")
sys.path.insert(0, APP)
try:
    import studio_engine as _E
    caps = _E.detect_caps(force=True)
    print("engine caps:", json.dumps({k: v for k, v in caps.items() if k not in ("gpu",)}, default=str)[:900])
except Exception as e:
    print("engine import failed:", e)
for name in ("server.log", "cloudflared.log", "comfy.log", "comfy_proxy.log", "cloudflared_gen.log"):
    p = f"{ROOT}/{name}"
    if os.path.isfile(p):
        print(f"\n----- {name} (last 25 lines) -----")
        print("\n".join(open(p, errors="replace").read().splitlines()[-25:]))
''')

# ======================================================================= 12. shutdown
md(r"""## 13 · Stop and clean up
Stops the tunnel (the link stops working immediately) and the web app, **only when STOP_STUDIO is ticked**. Optionally deletes uploads/results from the runtime disk.
Files saved to Google Drive are never deleted. Colab also wipes everything when the runtime is disconnected.
""")
code(r'''
#@title 13 · Stop the studio
#@markdown Tick **STOP_STUDIO** and run this cell to shut down. (Unticked, it does nothing, so "Run all" can't stop the app by accident.)
STOP_STUDIO = False  #@param {type:"boolean"}
DELETE_UPLOADS_AND_RESULTS = False  #@param {type:"boolean"}
UNMOUNT_DRIVE = False  #@param {type:"boolean"}
import os, json, signal, subprocess, shutil, time
if not STOP_STUDIO:
    print("ℹ️ The studio is still running. To stop it, tick STOP_STUDIO above and run this cell again.")
else:
    try:
        for k, pid in json.load(open(f"{ROOT}/pids.json")).items():
            try: os.killpg(pid, signal.SIGTERM); print(f"stopped {k}")
            except ProcessLookupError: print(f"{k} was not running")
        os.remove(f"{ROOT}/pids.json")
    except FileNotFoundError:
        print("Nothing was running.")
    subprocess.run(["pkill", "-f", "uvicorn studio_server:app"], capture_output=True)
    subprocess.run(["pkill", "-f", "cloudflared tunnel --no-autoupdate"], capture_output=True)
    subprocess.run(["pkill", "-f", "main.py --listen 127.0.0.1 --port 8188"], capture_output=True)
    subprocess.run(["pkill", "-f", "studio_comfy_proxy.py"], capture_output=True)
    try: os.remove(f"{ROOT}/comfy_url.txt")
    except FileNotFoundError: pass
    if DELETE_UPLOADS_AND_RESULTS:
        for d in ("uploads", "outputs", "jobs", "media", "selftest"):
            shutil.rmtree(f"{ROOT}/{d}", ignore_errors=True)
        try: os.remove(f"{ROOT}/state.json")
        except FileNotFoundError: pass
        print("Deleted uploads, results and temporary files from the runtime.")
    if UNMOUNT_DRIVE:
        try:
            from google.colab import drive; drive.flush_and_unmount(); print("Drive unmounted.")
        except Exception as e:
            print("Drive:", e)
    print("✅ Studio stopped. The tunnel link no longer works.")
''')

nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "L4", "toc_visible": True, "name": "Cloud_Video_Studio.ipynb"},
        "accelerator": "GPU",
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    },
    "cells": cells,
}
out = os.path.join(HERE, "Cloud_Video_Studio.ipynb")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", out, len(cells), "cells")
