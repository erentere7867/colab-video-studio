"""
Cloud Video Studio - tools: CapCut-style captions and subject tracking.

Captions:  faster-whisper (Whisper large-v3-turbo by default) word timestamps -> word groups ->
           animated ASS subtitles (active-word highlight / karaoke fill) -> burned in with FFmpeg (libass).
Tracking:  SAM 3.1 (Meta's official sam3 package, Object Multiplex) follows a subject chosen by a tap or
           described in words ("the dog", "faces"); SAM 2.1 (transformers, streaming) is the ungated fallback;
           effects rendered on the GPU: follow (auto-reframe, e.g. 9:16), lock (subject stays still),
           blur (subject or background), label (text that moves with the subject).
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time

import numpy as np

import studio_engine as E
from studio_engine import StudioError, FFMPEG

FONT_DIR = os.path.join(E.MODEL_DIR, "fonts")
FONTS = {  # name -> (file, url) ; Google Fonts, SIL Open Font License
    "Poppins ExtraBold": ("Poppins-ExtraBold.ttf",
                          "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-ExtraBold.ttf"),
    "Poppins Black": ("Poppins-Black.ttf",
                      "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-Black.ttf"),
    "Anton": ("Anton-Regular.ttf", "https://raw.githubusercontent.com/google/fonts/main/ofl/anton/Anton-Regular.ttf"),
}
FALLBACK_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

ASR_MODELS = {
    "large-v3-turbo": "Whisper large-v3-turbo (fast, 99 languages)",
    "large-v3": "Whisper large-v3 (most accurate, slower)",
    "medium": "Whisper medium (lighter)",
}
SAM31_REPO = "facebook/sam3.1"
SAM31_FILE = "sam3.1_multiplex.pt"
SAM31_COMMIT = "31cb7e624e4fe95301b1be1d4e809111593d2e45"   # github.com/facebookresearch/sam3 (pinned by the notebook)
TRACK_MODELS = {
    "sam3.1": (SAM31_REPO, "SAM 3.1 (best · tap or describe the subject)"),
    "base": ("facebook/sam2.1-hiera-base-plus", "SAM 2.1 Base+ (no access needed)"),
    "large": ("facebook/sam2.1-hiera-large", "SAM 2.1 Large (best, slower)"),
    "small": ("facebook/sam2.1-hiera-small", "SAM 2.1 Small (fast)"),
    "tiny": ("facebook/sam2.1-hiera-tiny", "SAM 2.1 Tiny (fastest)"),
}
SAM2_MODELS = {k: v for k, v in TRACK_MODELS.items() if k != "sam3.1"}


def font_path(name: str) -> str:
    f = FONTS.get(name)
    if f and os.path.isfile(os.path.join(FONT_DIR, f[0])):
        return os.path.join(FONT_DIR, f[0])
    return FALLBACK_FONT


def ensure_fonts():
    """Download the caption fonts once (the notebook does this; also usable standalone)."""
    import urllib.request
    os.makedirs(FONT_DIR, exist_ok=True)
    for _, (fn, url) in FONTS.items():
        p = os.path.join(FONT_DIR, fn)
        if not os.path.isfile(p):
            try:
                urllib.request.urlretrieve(url, p + ".tmp")
                os.replace(p + ".tmp", p)
            except Exception:
                pass


# =====================================================================================
# Captions
# =====================================================================================
_WHISPER: dict = {}


def get_whisper(name: str):
    from faster_whisper import WhisperModel
    gi = E.gpu_info()
    device, compute = ("cuda", "float16") if gi["cuda"] else ("cpu", "int8")
    key = (name, device)
    if key not in _WHISPER:
        _WHISPER.clear()
        _WHISPER[key] = WhisperModel(name, device=device, compute_type=compute,
                                     download_root=os.path.join(E.MODEL_DIR, "whisper"))
    return _WHISPER[key]


TEST_FAKE_MODELS = os.environ.get("STUDIO_TEST_FAKE_MODELS") == "1"   # automated tests only (no model download)


def transcribe(path: str, model_name: str, language: str | None, ctx: E.JobContext) -> dict:
    if TEST_FAKE_MODELS:
        ctx.log("TEST MODE: fake transcript (no speech model)")
        ws = "this is a test of the caption system one two three".split()
        return {"language": "en", "duration": 4.0, "model": "fake",
                "words": [{"w": w, "s": 0.2 + i * 0.33, "e": 0.2 + i * 0.33 + 0.28} for i, w in enumerate(ws)]}
    ctx.update(stage="Loading speech model", progress=0.02)
    try:
        model = get_whisper(model_name)
    except Exception as e:
        raise StudioError(f"Could not load the speech model '{model_name}': {e}")
    ctx.log(f"Transcribing with faster-whisper {model_name} (word timestamps, VAD)")
    ctx.update(stage="Transcribing", progress=0.05)
    segments, info = model.transcribe(path, language=language or None, word_timestamps=True, vad_filter=True,
                                      vad_parameters={"min_silence_duration_ms": 500}, beam_size=5,
                                      condition_on_previous_text=False)
    ctx.log(f"Language: {info.language} ({info.language_probability:.0%}), duration {info.duration:.1f}s")
    words = []
    t0 = time.time()
    for seg in segments:
        ctx.check()
        for w in (seg.words or []):
            if w.word.strip():
                words.append({"w": w.word.strip(), "s": round(float(w.start), 3), "e": round(float(w.end), 3),
                              "p": round(float(w.probability), 3)})
        f = min(1.0, seg.end / max(1e-6, info.duration))
        ctx.update(progress=0.05 + 0.9 * f, eta=(time.time() - t0) / max(f, 1e-3) * (1 - f))
    ctx.log(f"{len(words)} words transcribed")
    return {"language": info.language, "duration": info.duration, "model": model_name, "words": words}


def group_words(words, max_words=3, max_chars=22, max_gap=0.6, max_dur=3.0):
    """Split words into short caption groups the way CapCut does: a few words at a time, breaking at
    pauses and sentence ends."""
    groups, cur = [], []
    for w in words:
        if cur:
            joined = len(" ".join(x["w"] for x in cur + [w]))
            if (len(cur) >= max_words or joined > max_chars or w["s"] - cur[-1]["e"] > max_gap
                    or w["e"] - cur[0]["s"] > max_dur or cur[-1]["w"][-1:] in ".!?…"):
                groups.append(cur)
                cur = []
        cur.append(dict(w))
    if cur:
        groups.append(cur)
    out = []
    for i, g in enumerate(groups):
        start, end = g[0]["s"], g[-1]["e"]
        nxt = groups[i + 1][0]["s"] if i + 1 < len(groups) else end + 0.6
        # stay on screen until the next group starts (no flicker between groups), but at most 0.6 s after
        # the speech stops; never overlap the next group
        end = max(end, min(nxt, end + 0.6))
        out.append({"start": round(start, 3), "end": round(end, 3), "words": g,
                    "text": " ".join(x["w"] for x in g)})
    return out


def apply_edits(groups, texts):
    """Apply user-edited caption texts. Same word count -> keep each word's timing; otherwise the new
    words share the group's time proportionally to their length."""
    out = []
    for g, t in zip(groups, texts):
        t = re.sub(r"\s+", " ", str(t or "")).strip()
        if not t:
            continue
        new = t.split(" ")
        if len(new) == len(g["words"]):
            ws = [dict(w, w=n) for w, n in zip(g["words"], new)]
        else:
            total = sum(len(n) + 1 for n in new)
            dur = g["words"][-1]["e"] - g["words"][0]["s"]
            t0 = g["words"][0]["s"]
            ws = []
            for n in new:
                d = dur * (len(n) + 1) / total
                ws.append({"w": n, "s": round(t0, 3), "e": round(t0 + d, 3)})
                t0 += d
        out.append(dict(g, words=ws, text=" ".join(w["w"] for w in ws)))
    return out


CAPTION_STYLES = {
    "pop": {"label": "Pop (CapCut)", "font": "Poppins ExtraBold", "upper": False, "words": 3, "chars": 22,
            "color": "#FFFFFF", "hl": "#FFE14D", "outline": 0.10, "pop": 1.15, "mode": "highlight"},
    "hormozi": {"label": "Bold highlight", "font": "Poppins Black", "upper": True, "words": 2, "chars": 16,
                "color": "#FFFFFF", "hl": "#3CF05A", "outline": 0.13, "pop": 1.2, "mode": "highlight"},
    "impact": {"label": "One word (impact)", "font": "Anton", "upper": True, "words": 1, "chars": 14,
               "color": "#FFFFFF", "hl": "#FFFFFF", "outline": 0.12, "pop": 1.25, "mode": "highlight"},
    "karaoke": {"label": "Karaoke fill", "font": "Poppins ExtraBold", "upper": False, "words": 6, "chars": 34,
                "color": "#FFFFFF", "hl": "#38D3FF", "outline": 0.09, "pop": 1.0, "mode": "karaoke"},
    "minimal": {"label": "Minimal (subtitle box)", "font": "Poppins ExtraBold", "upper": False, "words": 8,
                "chars": 42, "color": "#FFFFFF", "hl": "#FFFFFF", "outline": 0.0, "pop": 1.0, "mode": "box"},
}


def _ass_color(hex_rgb: str, alpha: int = 0) -> str:
    h = hex_rgb.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"&H{alpha:02X}{b:02X}{g:02X}{r:02X}"


def _ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _esc(t: str) -> str:
    return t.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


def build_ass(words, width: int, height: int, style: str = "pop", position: str = "bottom", size: float = 1.0,
              highlight: str | None = None) -> str:
    st = dict(CAPTION_STYLES[style])
    if highlight:
        st["hl"] = highlight
    vertical = height > width
    fs = int(round((0.095 * width if vertical else 0.085 * height) * size))
    if st["mode"] == "box":
        fs = int(fs * 0.72)
    margin_v = int(height * (0.20 if vertical else 0.08))
    align = {"bottom": 2, "middle": 5, "top": 8}[position]
    if position == "middle":
        margin_v = 0
    outline = max(0.0, st["outline"] * fs)
    border_style = 3 if st["mode"] == "box" else 1
    back = _ass_color("#000000", 0x60) if st["mode"] == "box" else _ass_color("#000000", 0x80)
    primary = _ass_color(st["hl"] if st["mode"] == "karaoke" else st["color"])
    secondary = _ass_color(st["color"])
    font_name = st["font"] if font_path(st["font"]) != FALLBACK_FONT else "DejaVu Sans"
    header = (
        "[Script Info]\nScriptType: v4.00+\nWrapStyle: 0\nScaledBorderAndShadow: yes\n"
        f"PlayResX: {width}\nPlayResY: {height}\nYCbCr Matrix: TV.709\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Cap,{font_name},{fs},{primary},{secondary},{_ass_color('#000000')},{back},0,0,0,0,100,100,0,0,"
        f"{border_style},{outline if border_style == 1 else fs * 0.25:.1f},{0 if st['mode'] == 'box' else 2},"
        f"{align},{int(width * 0.08)},{int(width * 0.08)},{margin_v},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    groups = group_words(words, max_words=st["words"], max_chars=st["chars"])
    lines = []
    hl = _ass_color(st["hl"])
    base = _ass_color(st["color"])
    p1 = int(round(st["pop"] * 100))
    for g in groups:
        ws = g["words"]
        disp = [(w["w"].upper() if st["upper"] else w["w"]) for w in ws]
        if st["mode"] == "karaoke":
            parts = []
            for j, w in enumerate(ws):
                nxt = ws[j + 1]["s"] if j + 1 < len(ws) else w["e"]
                k = max(1, int(round((max(nxt, w["e"]) - w["s"]) * 100)))
                lead = ""
                if j == 0 and w["s"] > g["start"]:
                    lead = f"{{\\k{int(round((w['s'] - g['start']) * 100))}}}"
                parts.append(f"{lead}{{\\kf{k}}}{_esc(disp[j])}")
            lines.append(f"Dialogue: 0,{_ass_time(g['start'])},{_ass_time(g['end'])},Cap,,0,0,0,,"
                         f"{{\\fad(80,60)}}" + " ".join(parts))
        elif st["mode"] == "box":
            lines.append(f"Dialogue: 0,{_ass_time(g['start'])},{_ass_time(g['end'])},Cap,,0,0,0,,"
                         f"{{\\fad(100,80)}}" + _esc(" ".join(disp)))
        else:
            for i, w in enumerate(ws):
                t0 = g["start"] if i == 0 else w["s"]
                t1 = ws[i + 1]["s"] if i + 1 < len(ws) else g["end"]
                if t1 - t0 < 0.02:
                    continue
                parts = []
                for j, d in enumerate(disp):
                    if j == i:
                        parts.append(f"{{\\c{hl}\\fscx100\\fscy100\\t(0,90,\\fscx{p1}\\fscy{p1})"
                                     f"\\t(90,180,\\fscx{100 + (p1 - 100) // 2}\\fscy{100 + (p1 - 100) // 2})}}"
                                     f"{_esc(d)}{{\\c{base}\\fscx100\\fscy100}}")
                    else:
                        parts.append(_esc(d))
                fade = "{\\fad(60,0)}" if i == 0 else ""
                lines.append(f"Dialogue: 0,{_ass_time(t0)},{_ass_time(t1)},Cap,,0,0,0,,{fade}" + " ".join(parts))
    return header + "\n".join(lines) + "\n"


def build_srt(words, max_words=8, max_chars=42) -> str:
    out = []
    for i, g in enumerate(group_words(words, max_words=max_words, max_chars=max_chars), 1):
        def ts(t):
            ms = int(round(t * 1000))
            h, ms = divmod(ms, 3600000)
            m, ms = divmod(ms, 60000)
            s, ms = divmod(ms, 1000)
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
        out.append(f"{i}\n{ts(g['start'])} --> {ts(g['end'])}\n{g['text']}\n")
    return "\n".join(out)


def _video_encoder_args(meta, quality="high"):
    caps = E.detect_caps()
    nv_cq, crf264, _ = E.QUALITY[quality]
    if caps.get("h264_nvenc") and max(meta["width"], meta["height"]) <= 4096:
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(nv_cq), "-b:v", "0",
                "-profile:v", "high", "-pix_fmt", "yuv420p"]
    if caps.get("libx264") and max(meta["width"], meta["height"]) <= 4096:
        return ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf264), "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx265", "-preset", "medium", "-crf", "21", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"]


def _sdr_prefix(meta):
    caps = E.detect_caps()
    return [E.SDR_TONEMAP] if (meta.get("hdr") and caps.get("zscale")) else []


def burn_captions(src, meta, ass_text, out_path, work_dir, ctx: E.JobContext, quality="high"):
    os.makedirs(work_dir, exist_ok=True)
    ass = os.path.join(work_dir, "captions.ass")
    with open(ass, "w", encoding="utf-8") as f:
        f.write(ass_text)
    fdir = FONT_DIR if os.path.isdir(FONT_DIR) else os.path.dirname(FALLBACK_FONT)
    vf = _sdr_prefix(meta) + [f"ass={ass}:fontsdir={fdir}", "format=yuv420p"]
    log = os.path.join(work_dir, "ffmpeg.log")
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", src, "-map", "0:v:0", "-map", "0:a:0?",
           "-vf", ",".join(vf), *_video_encoder_args(meta, quality), "-colorspace", "bt709", "-color_primaries",
           "bt709", "-color_trc", "bt709", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out_path]
    ctx.update(stage="Burning captions", progress=0.05)
    E._ffmpeg_progress(cmd, ctx, max(1, meta["frames"]), lambda f: ctx.update(progress=0.05 + 0.9 * f), log)


# =====================================================================================
# Tracking
# =====================================================================================
_SAM: dict = {}


def _free_trackers(keep=None):
    for k in [k for k in _SAM if k != keep]:
        del _SAM[k]
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _hf_errors():
    try:
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    except Exception:   # older huggingface_hub
        from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
    return GatedRepoError, RepositoryNotFoundError


SAM31_ACCESS_HELP = ("SAM 3.1 needs a Hugging Face token with access to facebook/sam3.1: request access on "
                     "https://huggingface.co/facebook/sam3.1 , add the token as the Colab secret HF_TOKEN "
                     "(key icon on the left, enable notebook access) and re-run steps 4 and 11.")


def sam31_checkpoint(download=True):
    """Local path of the SAM 3.1 checkpoint (downloads it if allowed). Raises StudioError with a clear reason."""
    from huggingface_hub import hf_hub_download
    Gated, NotFound = _hf_errors()
    try:
        return hf_hub_download(SAM31_REPO, SAM31_FILE, cache_dir=os.path.join(E.MODEL_DIR, "sam31"),
                               local_files_only=not download)
    except (Gated, NotFound):
        raise StudioError(SAM31_ACCESS_HELP)
    except Exception as e:
        if "401" in str(e) or "403" in str(e) or "gated" in str(e).lower():
            raise StudioError(SAM31_ACCESS_HELP)
        raise StudioError(f"Could not download SAM 3.1 ({e.__class__.__name__}). Check the internet connection "
                          "and Hugging Face status, then try again.")


_S31 = {"t": 0.0, "v": None}


def sam31_status() -> str:
    """ready | no-gpu | not-installed | no-access (checkpoint not downloaded: token/access missing).
    Cached for 20 s because the UI polls the status endpoint."""
    if TEST_FAKE_MODELS:
        return "ready"
    if _S31["v"] is None or time.time() - _S31["t"] > 20:
        _S31["v"], _S31["t"] = _sam31_status(), time.time()
    return _S31["v"]


def _sam31_status() -> str:
    import importlib.util
    try:
        if not E.gpu_info().get("cuda"):
            return "no-gpu"
    except Exception:
        return "no-gpu"
    if importlib.util.find_spec("sam3") is None:
        return "not-installed"
    try:
        sam31_checkpoint(download=False)
        return "ready"
    except Exception:
        return "no-access"


def get_sam31():
    """Build the official SAM 3.1 multiplex video predictor (GPU only). The builder leaves two bf16 autocast
    contexts open in the calling thread, so it runs in a short-lived helper thread; inference calls are wrapped
    in their own autocast instead (so other tools in the worker thread are not affected)."""
    if "sam3.1" in _SAM:
        return _SAM["sam3.1"]
    import importlib.util
    import threading
    import torch
    if not torch.cuda.is_available():
        raise StudioError("SAM 3.1 needs a GPU runtime.")
    if importlib.util.find_spec("sam3") is None:
        raise StudioError("SAM 3.1 is not installed. Re-run step 3 of the notebook.")
    _free_trackers()
    ckpt = sam31_checkpoint(download=True)
    holder = {}

    def build():
        try:
            import sam3.model_builder as mb
            cap = torch.cuda.get_device_capability()
            fa3 = cap[0] >= 9 and importlib.util.find_spec("flash_attn_interface") is not None
            holder["p"] = mb.build_sam3_multiplex_video_predictor(
                checkpoint_path=ckpt, use_fa3=fa3, use_rope_real=True, compile=False, warm_up=False,
                async_loading_frames=False, max_num_objects=16, multiplex_count=16)
        except BaseException as e:   # noqa: BLE001 - re-raised in the caller thread
            holder["e"] = e

    t = threading.Thread(target=build, name="sam31-build", daemon=True)
    t.start()
    t.join()
    if "e" in holder:
        e = holder["e"]
        if isinstance(e, ImportError):
            raise StudioError(f"SAM 3.1 could not be imported ({e}). Re-run step 3 of the notebook.")
        raise StudioError(f"SAM 3.1 failed to load: {e.__class__.__name__}: {str(e)[:200]}")
    _SAM["sam3.1"] = holder["p"].model
    return _SAM["sam3.1"]


def get_sam2(key: str):
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    repo = SAM2_MODELS[key][0]
    gi = E.gpu_info()
    device = "cuda" if gi["cuda"] else "cpu"
    dtype = torch.bfloat16 if (gi["cuda"] and gi.get("bf16")) else (torch.float16 if gi["cuda"] else torch.float32)
    if key not in _SAM:
        _free_trackers()
        cache = os.path.join(E.MODEL_DIR, "sam2")
        model = Sam2VideoModel.from_pretrained(repo, cache_dir=cache).to(device, dtype=dtype).eval()
        proc = Sam2VideoProcessor.from_pretrained(repo, cache_dir=cache)
        _SAM[key] = (model, proc, device, dtype)
    return _SAM[key]


class StreamingTracker:
    """SAM 2.1 streaming tracker with bounded memory (old frames and outputs are pruned)."""

    KEEP = 24   # frames of memory kept (model uses 7 mask memories + up to 16 object pointers)

    def __init__(self, model, processor, device, dtype):
        self.model, self.proc, self.device, self.dtype = model, processor, device, dtype
        self.session = processor.init_video_session(inference_device=device, dtype=dtype)
        self.i = 0

    def step(self, frame_rgb: np.ndarray, points=None):
        import torch
        inputs = self.proc(images=frame_rgb, device=self.device, return_tensors="pt")
        if points is not None:
            h, w = frame_rgb.shape[:2]
            pts = [[[[float(x * w), float(y * h)] for x, y, _ in points]]]
            lbl = [[[int(l) for _, _, l in points]]]
            self.proc.add_inputs_to_inference_session(inference_session=self.session, frame_idx=self.i, obj_ids=1,
                                                      input_points=pts, input_labels=lbl,
                                                      original_size=inputs.original_sizes[0])
        with torch.inference_mode():
            out = self.model(inference_session=self.session, frame=inputs.pixel_values[0].to(self.dtype),
                             frame_idx=self.i)
            masks = self.proc.post_process_masks([out.pred_masks], original_sizes=inputs.original_sizes,
                                                 binarize=False)[0]
        m = (masks[0, 0] > 0)
        self._prune()
        self.i += 1
        return m

    def _prune(self):
        s = self.session
        old = self.i - self.KEEP
        if old < 0:
            return
        if s.processed_frames:
            for k in [k for k in s.processed_frames if k < old and k != 0]:
                del s.processed_frames[k]
        for d in s.output_dict_per_obj.values():
            nc = d.get("non_cond_frame_outputs", {})
            for k in [k for k in nc if k < old]:
                del nc[k]
        for d in s.frames_tracked_per_obj.values():
            for k in [k for k in d if k < old]:
                del d[k]


def _mask_points(mask: np.ndarray, n: int = 3):
    """Up to n well-separated points deep inside a mask (relative coords), for re-prompting the tracker."""
    import cv2
    dt = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    h, w = mask.shape
    pts = []
    for _ in range(n):
        y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
        v = float(dt[y, x])
        if v <= 0 or (pts and v < 2):
            break
        pts.append(((x + 0.5) / w, (y + 0.5) / h, 1))
        cv2.circle(dt, (int(x), int(y)), max(3, int(v * 1.5)), 0, -1)
    return pts


class FakeSam31:
    """Automated tests only: mimics the official SAM 3.1 predictor model API (init_state / add_prompt /
    propagate_in_video / reset_state) on synthetic clips, segmenting pure-red blobs. Text prompts return every
    red blob (with ids that change per session, like the real model); a point prompt follows the blob under it."""

    def __init__(self):
        self.sessions = 0
        self.prompt_hits = []          # for each point prompt: did the first point land on the subject?

    @staticmethod
    def _blobs(f):
        import cv2
        f = f.astype(np.int16)
        red = ((f[..., 0] > 170) & (f[..., 1] < 90) & (f[..., 2] < 90)).astype(np.uint8)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(red)
        return [(lab == j, cent[j]) for j in range(1, n) if stats[j, 4] >= 12]

    def init_state(self, resource_path, offload_video_to_cpu=False, async_loading_frames=False, **_):
        self.sessions += 1
        return {"frames": [np.asarray(im.convert("RGB")) for im in resource_path], "cached_frame_outputs": {},
                "sid": self.sessions}

    def add_prompt(self, st, frame_idx, text_str=None, points=None, point_labels=None, obj_id=None,
                   rel_coordinates=True, output_prob_thresh=0.5, **_):
        st["text"] = text_str
        if points is not None:
            h, w = st["frames"][0].shape[:2]
            x, y = [float(v) for v in points[0]]
            px, py = min(w - 1, int(x * w)), min(h - 1, int(y * h))
            hit = None
            for m, c in self._blobs(st["frames"][0]):
                if m[py, px]:
                    hit = c
            self.prompt_hits.append(hit is not None)
            st["c"] = hit if hit is not None else np.array([px, py], float)
        return frame_idx, self._out(st, frame_idx)

    def _out(self, st, i):
        f = st["frames"][i]
        h, w = f.shape[:2]
        blobs = self._blobs(f)
        ids, ms = [], []
        if st.get("text"):
            for j, (m, _) in enumerate(blobs):     # ids differ per session and are in reverse order
                ids.append(1000 * st["sid"] + len(blobs) - j)
                ms.append(m)
        elif blobs:
            d = [np.hypot(*(c - st["c"])) for _, c in blobs]
            j = int(np.argmin(d))
            if d[j] < 0.15 * max(h, w):
                st["c"] = blobs[j][1]
                ids, ms = [1], [blobs[j][0]]
        return {"out_obj_ids": np.array(ids, np.int64),
                "out_binary_masks": np.stack(ms) if ms else np.zeros((0, h, w), bool)}

    def propagate_in_video(self, st, start_frame_idx=0, max_frame_num_to_track=None, reverse=False, **_):
        for i in range(start_frame_idx or 0, len(st["frames"])):
            st["cached_frame_outputs"][i] = True
            yield i, self._out(st, i)

    def reset_state(self, st):
        st.clear()


class Sam31ChunkTracker:
    """Runs SAM 3.1 (official predictor) over the video in chunks: a SAM 3.1 session keeps every frame of the
    session on the GPU (1008x1008 fp16, ~6 MB/frame), so long videos are split. Consecutive chunks share one
    frame. A tapped object is re-prompted on that frame with points taken from its last mask; for a text prompt
    the objects are re-detected and the main object is matched to the previous one by overlap.
    Each result is (frame_index, union_mask, main_mask) with masks as bool arrays (or None)."""

    def __init__(self, model, points=None, text=None, chunk=None, fps=30.0, progress=None, cancel=None, log=None):
        self.m, self.points, self.text = model, points, (text or None)
        self.chunk = chunk or self.auto_chunk()
        self.buf = []
        self.first = True
        self.primary = None
        self.prev_main = None        # main object's last mask (bool HxW)
        self.lost = 0
        self.lost_limit = max(3, int(round(fps)))
        self.last_pts = list(points or [])
        self.progress, self.cancel, self.log = progress, cancel, (log or (lambda *_: None))

    @staticmethod
    def auto_chunk():
        import torch
        try:
            import psutil
            ram = psutil.virtual_memory().available
        except Exception:
            ram = 8 << 30
        free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 8 << 30
        by_gpu = int(free * 0.45 / (7.6 * 2 ** 20))       # fp16 1008^2 frame + tracker state per frame
        by_ram = int(ram * 0.40 / (14 * 2 ** 20))        # PIL frame + resized fp16 copy + stacked tensor
        return int(max(48, min(900, by_gpu, by_ram)))

    def add(self, k, frame):
        self.buf.append((k, frame))
        return self._run() if len(self.buf) >= self.chunk else []

    def finish(self):
        return self._run() if len(self.buf) > (0 if self.first else 1) else []

    def _prompt_points(self):
        if self.first or self.text:
            return self.points
        if self.prev_main is not None and self.prev_main.sum() >= 12:
            pts = _mask_points(self.prev_main)
            if pts:
                self.last_pts = pts
                return pts
        self.log("SAM 3.1: subject not visible at a chunk boundary; re-using its last known position")
        return self.last_pts

    def _select(self, out):
        ids = [int(i) for i in np.asarray(out.get("out_obj_ids", [])).reshape(-1)]
        masks = out.get("out_binary_masks")
        if masks is None or not ids:
            self.lost += 1
            return None, None
        masks = np.asarray(masks)
        if masks.ndim == 4:
            masks = masks[:, 0]
        masks = masks.astype(bool)
        union = masks.any(0)
        main = None
        if not self.text:
            main = masks[ids.index(1)] if 1 in ids else None
        else:
            if self.primary in ids:
                main = masks[ids.index(self.primary)]
            else:
                pick = None
                if self.prev_main is not None:
                    inter = (masks & self.prev_main).sum((1, 2))
                    iou = inter / np.maximum(1, (masks | self.prev_main).sum((1, 2)))
                    if iou.max() > 0.2:
                        pick = int(iou.argmax())
                if pick is None and (self.prev_main is None or self.lost >= self.lost_limit):
                    pick = int(masks.sum((1, 2)).argmax())
                if pick is not None:
                    self.primary = ids[pick]
                    main = masks[pick]
        if main is not None and main.sum() >= 12:
            self.prev_main = main
            self.lost = 0
        else:
            main = None
            self.lost += 1
        return union, main

    def _run(self):
        import torch
        from PIL import Image
        frames = self.buf
        skip_first = not self.first
        imgs = [Image.fromarray(f) for _, f in frames]
        if len(imgs) == 1:
            imgs.append(imgs[0])           # a single frame would be treated as an image, not a video
        res = []
        self.primary = None                 # object ids restart in every session
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = self.m.init_state(resource_path=imgs, offload_video_to_cpu=False, async_loading_frames=False)
            try:
                if self.text:
                    _, first_out = self.m.add_prompt(st, 0, text_str=self.text, output_prob_thresh=0.5)
                else:
                    pts = self._prompt_points()
                    _, first_out = self.m.add_prompt(
                        st, 0, points=torch.tensor([[x, y] for x, y, _ in pts], dtype=torch.float32),
                        point_labels=torch.tensor([int(l) for _, _, l in pts], dtype=torch.int32),
                        obj_id=1, rel_coordinates=True)
                seen = set()
                for fi, out in self.m.propagate_in_video(st, start_frame_idx=0, max_frame_num_to_track=None,
                                                         reverse=False, output_prob_thresh=0.5):
                    st.get("cached_frame_outputs", {}).pop(fi, None)
                    if fi >= len(frames) or fi in seen or not isinstance(out, dict):
                        continue
                    seen.add(fi)
                    union, main = self._select(out)
                    if not (skip_first and fi == 0):
                        res.append((frames[fi][0], union, main))
                    if self.progress:
                        self.progress(frames[fi][0])
                    if self.cancel is not None and self.cancel.is_set():
                        break
                if 0 not in seen and isinstance(first_out, dict) and not skip_first:
                    union, main = self._select(first_out)
                    res.append((frames[0][0], union, main))
            finally:
                try:
                    self.m.reset_state(st)
                except Exception:
                    pass
                del st
                torch.cuda.empty_cache()
        self.first = False
        self.buf = [frames[-1]]
        res.sort(key=lambda r: r[0])
        return res


def track_video(src, meta, prompt_time: float, points, model_key: str, stride: int, ctx: E.JobContext,
                work_dir: str, tracker_factory=None, prompt_text: str = "", chunk_tracker=None) -> dict:
    """Pass 1: run the tracker over the whole clip (from the prompt frame on). Returns per-frame centre,
    box, presence and a compact mask (packed bits). With SAM 3.1 the subject can also be given as text; then
    `masks` covers every matching object (e.g. all faces for blurring) and centre/box follow the main one."""
    import torch
    F = torch.nn.functional
    fps = meta["fps"]
    n_total = max(1, meta["frames"])
    tw = min(960, E._even(meta["width"]))
    th = E._even(meta["height"] * tw / meta["width"])
    mw = min(512, tw)
    mh = E._even(meta["height"] * mw / meta["width"])
    k0 = int(round(prompt_time * fps))
    plan = {"src_fps_frac": meta["fps_frac"], "src_fps": fps, "trim_start": 0.0, "trim_end": meta["duration"]}
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", src, "-map", "0:v:0", "-an", "-sn", "-dn",
           "-vf", ",".join(E._base_filters(plan) + [f"scale={tw}:{th}:flags=area", "format=rgb24"]),
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    prompt_text = re.sub(r"\s+", " ", (prompt_text or "")).strip()[:80]
    tracker = chunker = None
    if tracker_factory is None and chunk_tracker is None and TEST_FAKE_MODELS and model_key == "sam3.1":
        fake = FakeSam31()
        chunk_tracker = lambda **kw: Sam31ChunkTracker(fake, chunk=50, **kw)  # noqa: E731
        ctx.log("TEST MODE: fake SAM 3.1 (red blobs) in chunks of 50 frames")
    if tracker_factory is None and chunk_tracker is None and TEST_FAKE_MODELS:
        class _Red:      # automated tests only: segments pure red pixels
            def step(self, frame, points=None):
                import torch
                f = frame.astype(np.int16)
                return torch.from_numpy((f[..., 0] > 170) & (f[..., 1] < 90) & (f[..., 2] < 90))
        tracker_factory = _Red
        ctx.log("TEST MODE: colour tracker instead of SAM")
    state = {"done": 0}

    def _progress(k):
        state["done"] += 1
        if time.time() - state.get("t", 0) > 0.5:
            state["t"] = time.time()
            ctx.update(progress=0.03 + 0.42 * min(1.0, (k + 1) / n_total),
                       fps=round(state["done"] / max(1e-6, time.time() - t0), 1), stab_frame=k + 1, stab_total=n_total)

    if chunk_tracker is not None:
        chunker = chunk_tracker(points=None if prompt_text else points, text=prompt_text or None, fps=fps,
                                progress=_progress, cancel=ctx.cancel_event, log=ctx.log)
    elif tracker_factory is not None:
        if prompt_text:
            raise StudioError("Describing the subject in words needs SAM 3.1.")
        tracker = tracker_factory()
    else:
        if model_key == "sam3.1":
            ctx.update(stage="Loading SAM 3.1", progress=0.02)
            try:
                model = get_sam31()
                chunker = Sam31ChunkTracker(model, points=None if prompt_text else points, text=prompt_text or None,
                                            fps=fps, progress=_progress, cancel=ctx.cancel_event, log=ctx.log)
                what = f'"{prompt_text}"' if prompt_text else "the tapped subject"
                ctx.log(f"Tracking {what} with SAM 3.1 on the GPU (bf16), {tw}x{th}, every {stride} frame(s), "
                        f"chunks of {chunker.chunk} frames")
            except StudioError as e:
                if prompt_text:
                    raise
                ctx.log(f"WARNING: {e} Falling back to SAM 2.1 Base+.")
                model_key = "base"
        if chunker is None:
            if prompt_text:
                raise StudioError("Describing the subject in words needs SAM 3.1.")
            ctx.update(stage="Loading SAM 2.1", progress=0.02)
            model, proc, device, dtype = get_sam2(model_key)
            tracker = StreamingTracker(model, proc, device, dtype)
            ctx.log(f"Tracking with {SAM2_MODELS[model_key][1]} on {device} ({str(dtype).split('.')[-1]}), "
                    f"{tw}x{th}, every {stride} frame(s)")
    results = {}

    def record(k, union, main):
        if union is not None and not isinstance(union, np.ndarray):
            union = union.cpu().numpy()
        if main is not None and not isinstance(main, np.ndarray):
            main = main.cpu().numpy()
        entry = [False, None, None, None]
        if main is not None and main.sum() >= 12:
            ys, xs = np.nonzero(main)
            entry[0] = True
            entry[1] = (float(xs.mean()) / tw, float(ys.mean()) / th)
            entry[2] = (xs.min() / tw, ys.min() / th, (xs.max() + 1) / tw, (ys.max() + 1) / th)
        if union is not None and union.sum() >= 12:
            small = F.interpolate(torch.from_numpy(union)[None, None].float(), size=(mh, mw), mode="area")[0, 0] > 0.5
            entry[3] = np.packbits(small.numpy(), axis=1)
        results[k] = entry

    present, center, box, masks = [], [], [], []
    log_path = os.path.join(work_dir, "ffmpeg.log")
    os.makedirs(work_dir, exist_ok=True)
    t0 = last = time.time()
    n = 0
    tracked = 0
    with open(log_path, "a") as lf:
        p = ctx.register(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=lf))
        while True:
            if ctx.cancel_event.is_set():
                p.kill()
                break
            buf = p.stdout.read(tw * th * 3)
            if len(buf) < tw * th * 3:
                break
            k = n
            n += 1
            if k < k0 or ((k - k0) % stride and k != k0):
                continue
            frame = np.frombuffer(buf, np.uint8).reshape(th, tw, 3)
            tracked += 1
            if chunker is not None:
                for kk, u, mm in chunker.add(k, frame.copy()):
                    record(kk, u, mm)
                continue
            m = tracker.step(frame, points if k == k0 else None)
            record(k, m, m)
            if time.time() - last > 0.5:
                last = time.time()
                f = min(1.0, n / n_total)
                rate = tracked / max(1e-6, time.time() - t0)
                ctx.update(progress=0.03 + 0.42 * f, fps=round(rate, 1), stab_frame=n, stab_total=n_total)
        p.stdout.close()
        p.wait()
    ctx.check()
    if chunker is not None:
        for kk, u, mm in chunker.finish():
            record(kk, u, mm)
        ctx.check()
    for k in range(n):
        e = results.get(k)
        if e is None:
            present.append(None)
            center.append(None)
            box.append(None)
            masks.append(None)
        else:
            present.append(e[0])
            center.append(e[1])
            box.append(e[2])
            masks.append(e[3])
    if not any(x for x in present if x):
        if prompt_text:
            raise StudioError(f'Nothing matching "{prompt_text}" was found. Try a simpler description '
                              '(e.g. "dog", "person in red") or tap the subject instead.')
        raise StudioError("The subject could not be found. Tap directly on it (and pick a frame where it is "
                          "clearly visible).")
    el = time.time() - t0
    ctx.log(f"Tracked {tracked} frames in {el:.1f}s ({tracked / max(el, 1e-6):.1f} fps); subject visible in "
            f"{sum(1 for x in present if x)} of them")
    return {"n": n, "k0": k0, "present": present, "center": center, "box": box, "masks": masks,
            "mask_size": (mh, mw), "stride": stride, "fps": fps}


def _fill_series(vals, n):
    """list of tuples/None -> (n, d) array with gaps linearly interpolated and ends held"""
    idx = [i for i, v in enumerate(vals) if v is not None]
    if not idx:
        return None
    arr = np.array([vals[i] for i in idx], np.float64)
    out = np.stack([np.interp(np.arange(n), idx, arr[:, j]) for j in range(arr.shape[1])], 1)
    return out


def _smooth(arr, sigma_frames):
    return E._gauss_smooth(arr, sigma_frames) if sigma_frames > 0 else arr


def render_track(src, meta, tr: dict, opts: dict, out_path, work_dir, ctx: E.JobContext):
    """Pass 2: apply the chosen effect frame by frame on the GPU and encode."""
    import torch
    os.makedirs(work_dir, exist_ok=True)
    F = torch.nn.functional
    gi = E.gpu_info()
    device = torch.device("cuda" if gi["cuda"] else "cpu")
    W, H = E._even(meta["width"]), E._even(meta["height"])
    n = tr["n"]
    fps = tr["fps"]
    effect = opts.get("effect", "follow")
    centers = _fill_series([c if p else None for c, p in zip(tr["center"], tr["present"])], n)
    boxes = _fill_series([b if p else None for b, p in zip(tr["box"], tr["present"])], n)
    vis = np.zeros(n)
    for i, p in enumerate(tr["present"]):
        if p:
            vis[i] = 1.0
    # presence for skipped (stride) frames: inherit from neighbours
    known = [i for i, p in enumerate(tr["present"]) if p is not None]
    if known:
        vis = np.interp(np.arange(n), known, [1.0 if tr["present"][i] else 0.0 for i in known])
    smooth_s = float(opts.get("smooth", 0.5))
    out_w, out_h = W, H
    zoom = float(opts.get("zoom", 1.0))
    if effect == "follow":
        aspect = {"9:16": 9 / 16, "4:5": 4 / 5, "1:1": 1.0, "16:9": 16 / 9, "original": W / H}[opts.get("aspect", "9:16")]
        if aspect < W / H:
            ch = H / zoom
            cw = ch * aspect
        else:
            cw = W / zoom
            ch = cw / aspect
        cw, ch = min(cw, W), min(ch, H)
        out_w, out_h = E._even(cw), E._even(ch)
        c = _smooth(centers, smooth_s * fps) * [W, H]
        cx = np.clip(c[:, 0], cw / 2, W - cw / 2)
        cy = np.clip(c[:, 1], ch / 2, H - ch / 2)
        th = np.zeros((n, 2, 3), np.float32)
        th[:, 0, 0] = cw / W
        th[:, 1, 1] = ch / H
        th[:, 0, 2] = 2 * cx / W - 1
        th[:, 1, 2] = 2 * cy / H - 1
        ctx.log(f"Follow: {opts.get('aspect', '9:16')} crop {out_w}x{out_h} from {W}x{H}, zoom {zoom:g}, "
                f"smoothing {smooth_s:g}s")
    elif effect == "lock":
        # Keep the subject at a fixed spot of the OUTPUT frame (its average position). In normalised
        # coordinates the output pixel x_o samples the input at x_o / z - 2*s, so the subject (input
        # position b = 2c-1) lands at the target a when s = (a/z - b) / 2, and the borders stay hidden
        # while |s| <= (1 - 1/z) / 2. Pick the smallest zoom that satisfies every frame (bounded by max crop).
        c = _smooth(centers, max(1.0, 0.08 * fps))
        a = 2 * c.mean(0) - 1
        b = 2 * c - 1
        zcap = 1.0 / max(0.25, 1 - float(opts.get("max_crop", 25)) / 100)

        def fits(z):
            return bool(np.all(np.abs(a / z - b) <= (1 - 1 / z) + 1e-9))
        lo, hi = max(1.0, zoom), zcap
        if fits(lo):
            z = lo
        elif not fits(hi):
            z = hi
        else:
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if fits(mid) else (mid, hi)
            z = hi
        s_ = np.clip((a / z - b) / 2, -(1 - 1 / z) / 2, (1 - 1 / z) / 2)
        th = np.zeros((n, 2, 3), np.float32)
        th[:, 0, 0] = 1 / z
        th[:, 1, 1] = 1 / z
        th[:, 0, 2] = -2 * s_[:, 0]
        th[:, 1, 2] = -2 * s_[:, 1]
        held = float(np.mean(np.all(np.abs(a / z - b) <= (1 - 1 / z) + 1e-9, axis=1)))
        ctx.log(f"Lock: subject held at ({(a[0] + 1) / 2:.2f}, {(a[1] + 1) / 2:.2f}) of the frame, zoom {z:.2f}"
                + ("" if held > 0.999 else f" (limited by max crop in {100 * (1 - held):.0f}% of frames)"))
    else:
        th = None
    label_img = None
    if effect == "label":
        from PIL import Image, ImageDraw, ImageFont
        text = str(opts.get("text") or "").strip()[:60] or "Subject"
        size = int(H * 0.045 * float(opts.get("size", 1.0)))
        font = ImageFont.truetype(font_path("Poppins ExtraBold"), size)
        bb = font.getbbox(text, stroke_width=max(1, size // 12))
        pad = size // 3
        img = Image.new("RGBA", (bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        col = opts.get("color", "#FF8A3D")
        if opts.get("pill", True):
            d.rounded_rectangle([0, 0, img.width - 1, img.height - 1], radius=img.height // 2, fill=col)
            d.text((pad - bb[0], pad - bb[1]), text, font=font, fill="white")
        else:
            d.text((pad - bb[0], pad - bb[1]), text, font=font, fill="white", stroke_width=max(1, size // 12),
                   stroke_fill="black")
        a = torch.from_numpy(np.array(img)).to(device).permute(2, 0, 1).float() / 255
        label_img = (a[:3], a[3:4])
        bx = _smooth(boxes, max(1.0, 0.1 * fps))
        ctx.log(f"Label '{text}' attached above the subject")
    if effect == "blur":
        mode = opts.get("blur_target", "subject")
        ctx.log(f"Blur: {mode} ({opts.get('blur_style', 'blur')}), strength {opts.get('strength', 1.0)}")

    plan = {"src_fps_frac": meta["fps_frac"], "src_fps": fps, "trim_start": 0.0, "trim_end": meta["duration"]}
    vf = E._base_filters(plan) + _sdr_prefix(meta) + [
        f"scale={W}:{H}:flags=bicubic:in_color_matrix={E._matrix(meta)}:in_range={E._range(meta)},format=rgb24"]
    dec = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", src, "-map", "0:v:0", "-an", "-sn",
           "-dn", "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    log = os.path.join(work_dir, "ffmpeg.log")
    prof = E.detect_caps()["profile"]
    reader = E.FrameReader(dec, W, H, False, prof["queue"], log, ctx)
    enc = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{out_w}x{out_h}", "-framerate", meta["fps_frac"], "-i", "-", "-i", src, "-map", "0:v:0",
           "-map", "1:a:0?", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           *_video_encoder_args({"width": out_w, "height": out_h}),
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", out_path]
    writer = E.FrameWriter(enc, prof["queue"], log, ctx)
    reader.start()
    writer.start()
    theta = torch.from_numpy(th).to(device) if th is not None else None
    mh, mw = tr["mask_size"]
    last_mask = None
    k = 0
    t0 = last = time.time()
    try:
        while True:
            arr = reader.q.get()
            if arr is None:
                break
            ctx.check()
            x = E._to_tensor(arr, device, False)
            i = min(k, n - 1)
            if effect in ("follow", "lock"):
                grid = F.affine_grid(theta[i:i + 1], [1, 3, out_h, out_w], align_corners=False)
                x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
            elif effect == "blur":
                pk = tr["masks"][i] if i < len(tr["masks"]) else None
                if pk is not None:
                    last_mask = pk
                elif vis[i] < 0.5:
                    last_mask = None
                if last_mask is not None:
                    m = torch.from_numpy(np.unpackbits(last_mask, axis=1)[:, :mw].astype(np.float32)).to(device)
                    m = F.interpolate(m[None, None], size=(H, W), mode="bilinear", align_corners=False)
                    grow = max(3, int(min(H, W) * 0.02)) | 1
                    m = F.max_pool2d(m, grow, 1, grow // 2)
                    m = F.avg_pool2d(m, grow, 1, grow // 2).clamp(0, 1)
                    strength = float(opts.get("strength", 1.0))
                    if opts.get("blur_style") == "pixelate":
                        b = max(4, int(min(H, W) * 0.035 * strength))
                        small = F.interpolate(x, size=(max(1, H // b), max(1, W // b)), mode="area")
                        bl = F.interpolate(small, size=(H, W), mode="nearest")
                    else:
                        f = max(4, int(16 * strength)) if opts.get("blur_target") != "background" else max(3, int(7 * strength))
                        small = F.interpolate(x, size=(max(1, H // f), max(1, W // f)), mode="area")
                        bl = F.interpolate(small, size=(H, W), mode="bilinear", align_corners=False)
                    if opts.get("blur_target") == "background":
                        x = m * x + (1 - m) * bl
                    else:
                        x = m * bl + (1 - m) * x
            elif effect == "label" and label_img is not None and vis[i] > 0.05:
                rgb, al = label_img
                lh, lw = rgb.shape[1:]
                x0, y0, x1, y1 = bx[i] * [W, H, W, H]
                px = int(np.clip((x0 + x1) / 2 - lw / 2, 0, W - lw))
                above = y0 - lh - H * 0.015
                py = int(np.clip(above if above > 0 else y1 + H * 0.015, 0, H - lh))
                a = al * float(min(1.0, vis[i]))
                region = x[0, :, py:py + lh, px:px + lw]
                x[0, :, py:py + lh, px:px + lw] = a * rgb + (1 - a) * region
            writer.put(E._to_numpy(x, False))
            k += 1
            if time.time() - last > 0.5:
                last = time.time()
                f = min(1.0, k / max(1, n))
                rate = k / max(1e-6, time.time() - t0)
                ctx.update(progress=0.45 + 0.5 * f, fps=round(rate, 1), out_frame=k, out_total=n,
                           eta=(n - k) / rate if rate > 0 else None)
        writer.q.put(None)
        writer.join()
        reader.join(timeout=30)
    except BaseException:
        ctx.kill_all()
        E._abort_io(reader, writer)
        raise
    if writer.error or writer.returncode != 0:
        raise StudioError("Encoding failed:\n" + E._tail(log, 800))
    return {"frames": k, "width": out_w, "height": out_h}
