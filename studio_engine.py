"""
Cloud Video Studio - processing engine
=====================================

Streaming pipeline (no temporary frame folders):

    ffmpeg decode (+ vidstab transform, optional denoise, colour conversion)
        -> raw RGB frames through a pipe
        -> GPU: [AI upscale first?] -> speed-aware temporal resampling
                (RIFE 4.25/4.26 arbitrary-timestep interpolation, or frame blending
                 for large speed-ups) -> [AI upscale after?]
        -> raw RGB frames through a pipe -> ffmpeg encode (NVENC or x264/x265)
    audio: ffmpeg atempo (pitch-preserving) or asetrate (tape style), aligned to video
    mux -> validate with ffprobe

Frame timing (the important part)
---------------------------------
Output frame i is shown at output time  i / T  (T = target fps).
Because playback runs at speed S, that instant corresponds to source time  i * S / T,
i.e. source frame position  p_i = i * S * F / T  (F = source fps).
If p_i is an integer the real source frame is used; otherwise RIFE synthesises the
frame between floor(p_i) and floor(p_i)+1 at timestep frac(p_i).
Output frame count  M = round(N * T / (F * S))  so that the duration is exactly
(N / F) / S, matching the tempo-adjusted audio.
All arithmetic is done with exact fractions, so there is no drift on long videos.

RIFE network code: Practical-RIFE (hzwer, MIT) as packaged by vs-rife (HolyWu, MIT).
"""
from __future__ import annotations

import json
import math
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import traceback
from dataclasses import dataclass, asdict, field
from fractions import Fraction
from typing import Callable, Optional

import numpy as np

# --------------------------------------------------------------------------------------
# Paths / globals
# --------------------------------------------------------------------------------------
STUDIO_ROOT = os.environ.get("STUDIO_ROOT", "/content/studio")
MODEL_DIR = os.environ.get("STUDIO_MODELS", os.path.join(STUDIO_ROOT, "models"))
FFMPEG = os.environ.get("STUDIO_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = os.environ.get("STUDIO_FFPROBE") or shutil.which("ffprobe") or "ffprobe"

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts", ".m2ts", ".ts",
              ".3gp", ".mpg", ".mpeg", ".wmv", ".flv", ".insv", ".lrv", ".mxf"}

RIFE_MODELS = {
    "4.25": {"label": "RIFE 4.25 (recommended)", "file": "flownet_v4.25.pkl",
             "sha256": "6615790efd627772917205db291f51cd392528a157ecbb2ecaeec3bff8eb6de2"},
    "4.26": {"label": "RIFE 4.26", "file": "flownet_v4.26.pkl",
             "sha256": "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f"},
}
UPSCALE_MODELS = {
    "general": {"label": "Real-ESRGAN General v3 (fast, natural, adjustable denoise)",
                "file": "realesr-general-x4v3.pth", "wdn": "realesr-general-wdn-x4v3.pth"},
    "x4plus": {"label": "Real-ESRGAN x4plus (strong restoration, slow)", "file": "RealESRGAN_x4plus.pth"},
    "x2plus": {"label": "Real-ESRGAN x2plus (2x, slow)", "file": "RealESRGAN_x2plus.pth"},
    "anime": {"label": "Real-ESRGAN AnimeVideo v3 (cartoons/anime)", "file": "realesr-animevideov3.pth"},
}

QUALITY = {  # (nvenc cq, x264 crf, x265 crf)
    "max": (16, 15, 17),
    "high": (19, 18, 20),
    "balanced": (23, 21, 23),
    "small": (28, 25, 27),
}

STAB_PRESETS = {  # shakiness (detect), smoothing (frames, each side)
    "light": dict(shakiness=4, smoothing=8),
    "medium": dict(shakiness=6, smoothing=18),
    "strong": dict(shakiness=9, smoothing=35),
}


class StudioError(Exception):
    """Error with a message that is safe and useful to show to the user."""


class Cancelled(Exception):
    pass


def _run(cmd, timeout=None):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _tail(path, n=1500):
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()[-n:]
    except OSError:
        return ""


def fmt_frac(fr: Fraction) -> str:
    return f"{fr.numerator}/{fr.denominator}"


def fps_str(fr: Fraction) -> str:
    v = float(fr)
    return f"{v:.3f}".rstrip("0").rstrip(".")


# --------------------------------------------------------------------------------------
# Capabilities
# --------------------------------------------------------------------------------------
_CAPS: Optional[dict] = None
_CAPS_LOCK = threading.Lock()


def gpu_info() -> dict:
    info = {"cuda": False, "name": "CPU only", "vram_gb": 0.0, "torch": None, "cuda_version": None,
            "capability": None, "bf16": False}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(cuda=True, name=p.name, vram_gb=round(p.total_memory / 1024 ** 3, 1),
                        capability=f"{p.major}.{p.minor}", bf16=torch.cuda.is_bf16_supported())
    except Exception as e:  # pragma: no cover
        info["error"] = str(e)
    return info


def vram_profile(vram_gb: float, cuda: bool) -> dict:
    """Processing settings chosen from available VRAM."""
    if not cuda:
        return {"name": "cpu", "rife_batch": 1, "esrgan_tile": 256, "queue": 4}
    if vram_gb >= 38:   # A100 40/80 GB, H100
        return {"name": "high", "rife_batch": 8, "esrgan_tile": 0, "queue": 12}
    if vram_gb >= 20:   # L4 24 GB, A10, 3090/4090
        return {"name": "medium", "rife_batch": 4, "esrgan_tile": 0, "queue": 8}
    if vram_gb >= 11:   # T4 16 GB, V100
        return {"name": "low", "rife_batch": 2, "esrgan_tile": 768, "queue": 6}
    return {"name": "minimal", "rife_batch": 1, "esrgan_tile": 384, "queue": 4}


def _ffmpeg_test(args) -> bool:
    try:
        r = _run([FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", *args], timeout=60)
        return r.returncode == 0
    except Exception:
        return False


def detect_caps(force=False) -> dict:
    global _CAPS
    with _CAPS_LOCK:
        if _CAPS is not None and not force:
            return _CAPS
        caps = {"ffmpeg": FFMPEG, "ffprobe": FFPROBE}
        r = _run([FFMPEG, "-hide_banner", "-version"])
        caps["ffmpeg_version"] = (r.stdout.splitlines() or ["?"])[0]
        filters = _run([FFMPEG, "-hide_banner", "-filters"]).stdout
        encoders = _run([FFMPEG, "-hide_banner", "-encoders"]).stdout
        caps["vidstab"] = "vidstabdetect" in filters and "vidstabtransform" in filters
        caps["zscale"] = " zscale " in filters and " tonemap " in filters
        caps["libx264"] = "libx264" in encoders
        caps["libx265"] = "libx265" in encoders
        gi = gpu_info()
        caps["gpu"] = gi
        caps["h264_nvenc"] = caps["hevc_nvenc"] = caps["nvdec"] = False
        if gi["cuda"]:
            tiny = ["-f", "lavfi", "-i", "testsrc2=s=320x240:d=0.2:r=10"]
            for enc in ("h264_nvenc", "hevc_nvenc"):
                if enc in encoders:
                    caps[enc] = _ffmpeg_test([*tiny, "-c:v", enc, "-f", "null", "-"])
            caps["nvdec"] = _ffmpeg_test(["-hwaccel", "cuda", *tiny, "-f", "null", "-"])
        caps["profile"] = vram_profile(gi["vram_gb"], gi["cuda"])
        caps["models"] = model_status()
        _CAPS = caps
        return caps


def model_status() -> dict:
    out = {}
    for k, m in RIFE_MODELS.items():
        out["rife-" + k] = os.path.isfile(os.path.join(MODEL_DIR, "rife", m["file"]))
    for k, m in UPSCALE_MODELS.items():
        out["sr-" + k] = os.path.isfile(os.path.join(MODEL_DIR, "esrgan", m["file"]))
    return out


# --------------------------------------------------------------------------------------
# Probe
# --------------------------------------------------------------------------------------
def _frac(s, default=None):
    try:
        f = Fraction(str(s))
        return f if f > 0 else default
    except (ValueError, ZeroDivisionError):
        return default


def probe(path: str) -> dict:
    if not os.path.isfile(path):
        raise StudioError("File not found")
    r = _run([FFPROBE, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
             timeout=120)
    if r.returncode != 0:
        detail = (r.stderr.strip().splitlines() or [""])[-1].replace(path, "file")
        detail = re.sub(r"\[[^\]]*@ 0x[0-9a-f]+\]\s*", "", detail)
        raise StudioError("This file could not be read as a video (%s)" % detail[-200:])
    info = json.loads(r.stdout or "{}")
    streams = info.get("streams", [])
    fmt = info.get("format", {})
    vids = [s for s in streams if s.get("codec_type") == "video"
            and not s.get("disposition", {}).get("attached_pic")]
    if not vids:
        raise StudioError("No video stream found in this file")
    v = vids[0]
    auds = [s for s in streams if s.get("codec_type") == "audio"]
    a = auds[0] if auds else None

    r_rate = _frac(v.get("r_frame_rate"))
    avg = _frac(v.get("avg_frame_rate"))
    if avg and r_rate and abs(float(r_rate) - float(avg)) / float(avg) < 0.05 and float(r_rate) <= 1000:
        fps = r_rate          # constant (or nearly constant, e.g. phone) frame rate
    else:
        fps = avg or r_rate   # true VFR -> use average rate
    if not fps or float(fps) > 1000 or float(fps) < 1:
        raise StudioError("Could not determine a valid frame rate")
    fps = fps.limit_denominator(1001) if fps.denominator > 1001 else fps
    vfr = bool(avg and r_rate and abs(float(r_rate) - float(avg)) / float(avg) > 0.002)

    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            try:
                rot = int(round(float(sd["rotation"])))
            except (TypeError, ValueError):
                pass
    if not rot and "rotate" in v.get("tags", {}):
        try:
            rot = int(v["tags"]["rotate"])
        except ValueError:
            pass
    cw, ch = int(v.get("width", 0)), int(v.get("height", 0))
    if cw <= 0 or ch <= 0:
        raise StudioError("Invalid video dimensions")
    w, h = (ch, cw) if abs(rot) % 180 == 90 else (cw, ch)

    def _f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    duration = _f(v.get("duration")) or _f(fmt.get("duration"))
    if not duration or duration <= 0:
        raise StudioError("Could not determine the video duration")
    nb = v.get("nb_frames")
    try:
        nb = int(nb)
    except (TypeError, ValueError):
        nb = None
    pix = v.get("pix_fmt", "")
    try:
        depth = int(v.get("bits_per_raw_sample") or 0)
    except ValueError:
        depth = 0
    if not depth:
        m = re.search(r"(\d+)(le|be)$", pix)
        depth = int(m.group(1)) if m and pix.startswith(("yuv", "gbr", "gray")) else (10 if "p010" in pix else 8)
    transfer = v.get("color_transfer", "") or ""
    hdr = transfer in ("smpte2084", "arib-std-b67")

    gyro = []
    for s in streams:
        tag = (s.get("codec_tag_string") or "").lower()
        handler = (s.get("tags", {}).get("handler_name") or "").lower()
        if tag in ("gpmd", "camm") or "gopro met" in handler or "camm" in handler:
            gyro.append(tag or handler)
    fmt_start = _f(fmt.get("start_time")) or 0.0
    return {
        "path": path,
        "size_bytes": int(fmt.get("size") or os.path.getsize(path)),
        "container": fmt.get("format_name", ""),
        "duration": duration,
        "width": w, "height": h, "coded_width": cw, "coded_height": ch, "rotation": rot,
        "fps": float(fps), "fps_frac": fmt_frac(fps), "vfr": vfr,
        "r_frame_rate": v.get("r_frame_rate"), "avg_frame_rate": v.get("avg_frame_rate"),
        "frames": nb if nb else int(round(duration * float(fps))),
        "codec": v.get("codec_name", "?"), "profile": v.get("profile", ""), "pix_fmt": pix,
        "bit_depth": depth,
        "color_space": v.get("color_space", ""), "color_transfer": transfer,
        "color_primaries": v.get("color_primaries", ""), "color_range": v.get("color_range", ""),
        "hdr": hdr,
        "bitrate": int(fmt.get("bit_rate") or 0),
        "v_start": _f(v.get("start_time")) or 0.0,
        "fmt_start": fmt_start,
        "has_audio": a is not None,
        "audio_codec": a.get("codec_name") if a else None,
        "audio_rate": int(a.get("sample_rate") or 48000) if a else None,
        "audio_channels": int(a.get("channels") or 2) if a else None,
        "a_start": (_f(a.get("start_time")) or 0.0) if a else None,
        "gyro_streams": gyro,
    }


# --------------------------------------------------------------------------------------
# Settings + plan
# --------------------------------------------------------------------------------------
@dataclass
class Settings:
    speed: float = 1.0
    speed_mode: str = "constant"    # constant | smart (auto-editor / activity based speed ramp)
    smart_detect: str = "audio"     # audio | motion | action | audio_action
    smart_sensitivity: str = "normal"   # low | normal | high
    smart_active_speed: float = 1.0
    smart_idle_speed: float = 8.0
    smart_margin: float = 0.3       # seconds kept "active" around detected activity
    smart_min_idle: float = 1.0     # idle gaps shorter than this are not sped up
    smart_ramp: float = 0.4         # speed transition length (output seconds)
    smart_mute_above: float = 3.0   # mute audio where tempo is above this (0 = never)
    fps: str = "60"                 # number or "source"
    resolution: str = "original"    # original | 720 | 1080 | 1440 | 2160
    stabilization: str = "off"      # off | light | medium | strong | auto
    interpolation: bool = True
    rife_model: str = "4.25"
    rife_scale: str = "auto"        # auto | 1.0 | 0.5 | 0.25
    scene_detect: bool = True
    scene_sensitivity: str = "normal"   # low | normal | high
    motion_blur: bool = True        # frame blending when speeding up >= 2 source frames/output frame
    shutter: float = 0.5            # blend window as fraction of the frame interval (0.5 = 180 deg)
    upscale_ai: bool = True         # when resolution is increased: AI (Real-ESRGAN) or Lanczos
    upscale_model: str = "general"
    ai_detail: float = 0.8          # 0..1 blend of AI result with plain resize
    ai_denoise: float = 0.5         # 0..1, General v3 model only
    denoise: str = "off"            # conventional hqdn3d: off | light | medium | strong
    sharpen: float = 0.0            # conventional unsharp amount 0..1.5
    stab_border: str = "zoom"       # zoom | adaptive | keep
    stab_max_crop: float = 12.0     # % (limits shift/rotation so the zoom stays bounded)
    stab_tripod: bool = False
    stab_engine: str = "gpu"        # gpu (fast: OpenCV analysis + GPU warp) | vidstab (classic, CPU)
    codec: str = "h264"             # h264 | hevc
    quality: str = "high"
    encoder: str = "auto"           # auto | gpu | cpu
    audio: str = "keep"             # keep | tape | mute
    hdr: str = "keep"               # keep | sdr
    trim_start: float = 0.0
    trim_end: float = 0.0           # 0 = until the end
    output_name: str = ""
    save_to_drive: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        s = cls()
        d = d or {}
        for k in asdict(s):
            if k in d and d[k] is not None:
                setattr(s, k, d[k])
        # ---- validation / normalisation
        def num(x, lo, hi, name):
            try:
                x = float(x)
            except (TypeError, ValueError):
                raise StudioError(f"Invalid value for {name}")
            if not math.isfinite(x) or x < lo or x > hi:
                raise StudioError(f"{name} must be between {lo} and {hi}")
            return x
        s.speed = num(s.speed, 0.1, 16, "Speed")
        if str(s.fps).lower() != "source":
            s.fps = str(num(s.fps, 1, 480, "Frame rate"))
        else:
            s.fps = "source"
        s.resolution = str(s.resolution)
        if s.resolution not in ("original", "720", "1080", "1440", "2160"):
            raise StudioError("Invalid resolution")
        for name, allowed in (("stabilization", ("off", "light", "medium", "strong", "auto")),
                              ("scene_sensitivity", ("low", "normal", "high")),
                              ("denoise", ("off", "light", "medium", "strong")),
                              ("stab_border", ("zoom", "adaptive", "keep")),
                              ("stab_engine", ("gpu", "vidstab")),
                              ("speed_mode", ("constant", "smart")),
                              ("smart_detect", ("audio", "motion", "action", "audio_action")),
                              ("smart_sensitivity", ("low", "normal", "high")),
                              ("codec", ("h264", "hevc")), ("quality", tuple(QUALITY)),
                              ("encoder", ("auto", "gpu", "cpu")), ("audio", ("keep", "tape", "mute")),
                              ("hdr", ("keep", "sdr")), ("rife_scale", ("auto", "1.0", "0.5", "0.25")),
                              ("rife_model", tuple(RIFE_MODELS)), ("upscale_model", tuple(UPSCALE_MODELS))):
            val = str(getattr(s, name))
            if val not in allowed:
                raise StudioError(f"Invalid value for {name}: {val}")
            setattr(s, name, val)
        for b in ("interpolation", "scene_detect", "motion_blur", "upscale_ai", "stab_tripod", "save_to_drive"):
            setattr(s, b, bool(getattr(s, b)) and str(getattr(s, b)).lower() not in ("false", "0", ""))
        s.shutter = num(s.shutter, 0.05, 1.0, "Shutter")
        s.smart_active_speed = num(s.smart_active_speed, 0.25, 4, "Active-part speed")
        s.smart_idle_speed = num(s.smart_idle_speed, 1, 32, "Idle-part speed")
        s.smart_margin = num(s.smart_margin, 0, 3, "Margin")
        s.smart_min_idle = num(s.smart_min_idle, 0, 30, "Minimum idle length")
        s.smart_ramp = num(s.smart_ramp, 0, 3, "Ramp length")
        s.smart_mute_above = num(s.smart_mute_above, 0, 64, "Mute above")
        s.ai_detail = num(s.ai_detail, 0, 1, "AI detail")
        s.ai_denoise = num(s.ai_denoise, 0, 1, "AI denoise")
        s.sharpen = num(s.sharpen, 0, 1.5, "Sharpen")
        s.stab_max_crop = num(s.stab_max_crop, 2, 30, "Max crop")
        s.trim_start = num(s.trim_start or 0, 0, 1e7, "Trim start")
        s.trim_end = num(s.trim_end or 0, 0, 1e7, "Trim end")
        s.output_name = re.sub(r"[^A-Za-z0-9 ._-]", "", str(s.output_name or ""))[:80].strip(" .")
        return s


def _even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


def target_dims(w: int, h: int, res: str):
    if res == "original":
        return _even(w), _even(h)
    short = int(res)
    if min(w, h) == short:
        return _even(w), _even(h)
    if w >= h:
        return _even(w * short / h), short
    return short, _even(h * short / w)


def make_plan(meta: dict, s: Settings, caps: Optional[dict] = None) -> dict:
    caps = caps or detect_caps()
    F = Fraction(meta["fps_frac"])
    dur = meta["duration"]
    t0 = min(max(0.0, s.trim_start), dur)
    t1 = s.trim_end if 0 < s.trim_end <= dur else dur
    if t1 - t0 < 2 / float(F):
        raise StudioError("Selected range is too short")
    # snap trim start to the frame grid
    k0 = int(round(t0 * float(F)))
    t0 = k0 / float(F)
    n_est = max(2, int(round((t1 - t0) * float(F))))
    if t1 >= dur and t0 == 0 and meta.get("frames"):
        n_est = max(2, int(meta["frames"]))
    smart = s.speed_mode == "smart"
    S = Fraction(s.speed).limit_denominator(1000)
    if smart:   # rough estimate until the activity analysis has run: assume 1/3 active
        eff = 1.0 / (1 / 3 / s.smart_active_speed + 2 / 3 / s.smart_idle_speed)
        S = Fraction(eff).limit_denominator(1000)
    T = F if s.fps == "source" else Fraction(float(s.fps)).limit_denominator(1001)
    step = S * F / T                         # source frames advanced per output frame
    m_est = max(1, round(n_est * T / (F * S)))
    blend = s.motion_blur and step >= 2
    frac_positions = step.denominator != 1   # some outputs fall between source frames
    if smart:
        temporal = "smart"
    elif blend:
        temporal = "blend"
    elif frac_positions:
        temporal = "rife" if s.interpolation else "nearest"
    elif step == 1:
        temporal = "passthrough"
    else:
        temporal = "decimate"
    ai_frames = 0
    if temporal == "rife":
        ai_frames = int(round(m_est * (1 - 1 / step.denominator)))

    W, H = target_dims(meta["width"], meta["height"], s.resolution)
    up = W * H > meta["width"] * meta["height"] * 1.02
    down = W * H < meta["width"] * meta["height"] * 0.98
    ai_up = up and s.upscale_ai
    if ai_up and not model_status().get("sr-" + s.upscale_model):
        raise StudioError(f"Upscaling model '{s.upscale_model}' is not installed. Run the model cell.")
    if (temporal == "rife" or (smart and s.interpolation)) and not model_status().get("rife-" + s.rife_model):
        raise StudioError(f"RIFE model {s.rife_model} is not installed. Run the model cell.")
    # Upscale before interpolation when it means fewer Real-ESRGAN passes
    upscale_first = ai_up and temporal in ("rife", "nearest", "smart") and m_est > n_est
    work_w, work_h = (W, H) if (down or upscale_first) else (_even(meta["width"]), _even(meta["height"]))
    # pipeline bit depth
    src_hdr = meta.get("hdr")
    to_sdr = bool(src_hdr and s.hdr == "sdr")
    if to_sdr and not caps.get("zscale"):
        raise StudioError("HDR->SDR conversion needs an ffmpeg build with zscale/tonemap")
    high_bit = meta.get("bit_depth", 8) > 8 and not to_sdr
    codec = s.codec
    warnings = []
    if high_bit and codec == "h264":
        codec = "hevc"
        warnings.append("Source is 10-bit%s: output switched to HEVC 10-bit to keep it." % (" HDR" if src_hdr else ""))
    if codec == "h264" and max(W, H) > 4096:
        codec = "hevc"
        warnings.append("H.264 is limited to 4096 px: switched to HEVC.")
    use_gpu_enc = False
    enc_name = f"{codec}_nvenc"
    if s.encoder in ("auto", "gpu") and caps.get(enc_name):
        use_gpu_enc = True
    elif s.encoder == "gpu":
        warnings.append("NVENC is not available on this GPU (e.g. A100 has no video encoder): using CPU encoder.")
    if smart and s.smart_detect in ("audio", "audio_action") and not meta.get("has_audio"):
        raise StudioError("Smart speed by sound needs a video with audio: choose motion or action detection")
    if smart:
        warnings.append("Smart speed: the final length is known after the activity analysis (estimate shown).")
    if temporal == "nearest":
        warnings.append("AI interpolation is off: in-between frames are repeated/dropped (not smooth).")
    if temporal == "decimate" and not s.motion_blur:
        warnings.append("Speed-up skips source frames; enable motion blur for smoother fast-forward.")
    if float(T) > float(F) * float(S) * 8 and temporal == "rife":
        warnings.append("More than 8 AI frames per real frame: fast motion may show artifacts.")
    if meta.get("gyro_streams") and s.stabilization != "off":
        warnings.append("Gyro metadata found (%s). For gyro-based stabilisation use Gyroflow; this app "
                        "uses image-based stabilisation." % ", ".join(meta["gyro_streams"]))
    px_rate = W * H * float(T)
    if not use_gpu_enc and px_rate > 1920 * 1080 * 120:
        warnings.append("CPU encoding at this resolution/frame rate will be slow.")
    out_dur = (n_est / float(F)) / float(S)
    return {
        "src_fps": float(F), "src_fps_frac": fmt_frac(F), "target_fps": float(T), "target_fps_frac": fmt_frac(T),
        "speed": float(S), "speed_frac": fmt_frac(S), "step": float(step), "step_frac": fmt_frac(step),
        "trim_start": t0, "trim_end": t1, "src_frames": n_est, "src_duration": n_est / float(F),
        "out_frames": m_est, "out_duration": out_dur, "ai_frames": ai_frames,
        "temporal": temporal, "blend": blend,
        "width": W, "height": H, "work_width": work_w, "work_height": work_h,
        "upscale": up, "downscale": down, "ai_upscale": ai_up, "upscale_first": upscale_first,
        "high_bit": high_bit, "to_sdr": to_sdr, "hdr": bool(src_hdr and not to_sdr),
        "codec": codec, "gpu_encoder": use_gpu_enc,
        "encoder": (f"{codec}_nvenc" if use_gpu_enc else ("libx264" if codec == "h264" else "libx265")),
        "audio": bool(meta.get("has_audio")) and s.audio != "mute",
        "smart": smart, "estimate": smart,
        "stabilization": s.stabilization, "stab_engine": s.stab_engine, "warnings": warnings,
    }


# --------------------------------------------------------------------------------------
# Job context (progress, logging, cancellation)
# --------------------------------------------------------------------------------------
class JobContext:
    def __init__(self, on_update: Optional[Callable] = None):
        self.cancel_event = threading.Event()
        self.logs: list[str] = []
        self.stage = "queued"
        self.progress = 0.0
        self.stats: dict = {}
        self._on_update = on_update
        self._t0 = time.time()
        self._procs: list[subprocess.Popen] = []
        self.lock = threading.Lock()

    def log(self, msg: str):
        line = time.strftime("%H:%M:%S ") + msg
        with self.lock:
            self.logs.append(line)
            if len(self.logs) > 4000:
                del self.logs[:1000]
        print(line, flush=True)

    def update(self, stage=None, progress=None, **stats):
        with self.lock:
            if stage:
                self.stage = stage
            if progress is not None:
                self.progress = max(0.0, min(1.0, progress))
            self.stats.update(stats)
        if self._on_update:
            self._on_update(self)

    def check(self):
        if self.cancel_event.is_set():
            raise Cancelled()

    def register(self, p):
        self._procs.append(p)
        return p

    def kill_all(self):
        for p in self._procs:
            try:
                if p.poll() is None:
                    p.kill()
            except Exception:
                pass


def _ffmpeg_progress(cmd, ctx: JobContext, total_frames: int, cb, log_path):
    """Run ffmpeg with -progress pipe:1 and report frame progress."""
    with open(log_path, "a") as lf:
        p = ctx.register(subprocess.Popen(cmd + ["-progress", "pipe:1", "-nostats"],
                                          stdout=subprocess.PIPE, stderr=lf, text=True))
        for line in p.stdout:
            if ctx.cancel_event.is_set():
                p.kill()
                break
            if line.startswith("frame="):
                try:
                    cb(min(1.0, int(line.split("=")[1]) / max(1, total_frames)))
                except ValueError:
                    pass
        p.wait()
    ctx.check()
    if p.returncode != 0:
        raise StudioError("ffmpeg failed:\n" + _tail(log_path, 800))


# --------------------------------------------------------------------------------------
# Colour handling helpers
# --------------------------------------------------------------------------------------
def _matrix(meta) -> str:
    cs = meta.get("color_space") or ""
    if "2020" in cs:
        return "bt2020"
    if cs in ("bt709",):
        return "bt709"
    if cs in ("smpte170m", "bt470bg"):
        return "smpte170m"
    return "bt709" if meta["height"] >= 720 or meta["width"] >= 1280 else "smpte170m"


def _range(meta) -> str:
    return "full" if meta.get("color_range") == "pc" else "tv"


def _out_color(meta, plan):
    """(scale out_color_matrix, ffmpeg -colorspace/-color_primaries/-color_trc args)"""
    if plan["to_sdr"]:
        return "bt709", ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    m = _matrix(meta)
    if m == "bt2020":
        trc = meta.get("color_transfer") or "bt709"
        return "bt2020", ["-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", trc]
    if m == "smpte170m":
        return "smpte170m", ["-colorspace", "smpte170m", "-color_primaries", "smpte170m", "-color_trc", "smpte170m"]
    return "bt709", ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]


SDR_TONEMAP = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
               "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


# --------------------------------------------------------------------------------------
# Stabilisation (conventional, image based: libvidstab)
# --------------------------------------------------------------------------------------
def analyze_shake(src: str, meta: dict, plan: dict, max_seconds=20.0) -> dict:
    """Estimate high-frequency camera jitter with phase correlation (OpenCV) on a
    small grey proxy. Returns jitter as % of frame width and a recommended preset."""
    import cv2
    w = 320
    h = _even(meta["height"] * w / meta["width"])
    dur = min(max_seconds, plan["trim_end"] - plan["trim_start"])
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-ss", f"{plan['trim_start']:.4f}",
           "-t", f"{dur:.4f}", "-i", src, "-map", "0:v:0",
           "-vf", f"fps={plan['src_fps_frac']},scale={w}:{h}:flags=area,format=gray",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    prev, dx, dy = None, [], []
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    while True:
        buf = p.stdout.read(w * h)
        if len(buf) < w * h:
            break
        g = np.frombuffer(buf, np.uint8).reshape(h, w).astype(np.float32)
        if prev is not None:
            (sx, sy), _ = cv2.phaseCorrelate(prev, g, win)
            dx.append(sx)
            dy.append(sy)
        prev = g
    p.wait()
    if len(dx) < 8:
        return {"jitter_pct": 0.0, "preset": "light", "frames": len(dx)}
    path = np.stack([np.cumsum(dx), np.cumsum(dy)], 1)
    k = max(5, int(round(plan["src_fps"] / 2)) | 1)   # ~0.5 s smoothing window
    pad = np.pad(path, ((k // 2, k // 2), (0, 0)), mode="edge")
    kern = np.ones(k) / k
    smooth = np.stack([np.convolve(pad[:, i], kern, mode="valid") for i in range(2)], 1)
    jitter = float(np.sqrt(((path - smooth) ** 2).sum(1).mean()))
    pct = 100.0 * jitter / w
    if pct < 0.12:
        preset = "off"
    elif pct < 0.45:
        preset = "light"
    elif pct < 1.2:
        preset = "medium"
    else:
        preset = "strong"
    return {"jitter_pct": round(pct, 3), "preset": preset, "frames": len(dx)}


def _stab_params(s: Settings, preset: str, meta: dict) -> dict:
    p = dict(STAB_PRESETS[preset])
    short = min(meta["width"], meta["height"])
    crop = s.stab_max_crop / 100.0
    p["maxshift"] = max(4, int(short * crop / 2))
    p["maxangle"] = round(min(0.12, crop * 0.6), 4)  # radians
    p["optzoom"] = {"zoom": 1, "adaptive": 2, "keep": 0}[s.stab_border]
    p["crop"] = "keep"  # with optzoom the borders are zoomed out of view; "keep" fills any rest with the previous frame
    p["tripod"] = 1 if s.stab_tripod else 0
    return p


def _base_filters(plan) -> list:
    return [f"fps={plan['src_fps_frac']}"]


def _seek_args(plan, meta, for_audio=False) -> list:
    """Input seek so that video and audio start at the same absolute instant."""
    base = max(0.0, meta.get("v_start", 0.0) - meta.get("fmt_start", 0.0))
    t = plan["trim_start"]
    if t <= 0 and not for_audio:
        return []
    ss = base + t
    if not for_audio:
        ss = max(0.0, ss - 0.25 / plan["src_fps"])   # make sure the frame exactly at ss is included
    return ["-ss", f"{ss:.6f}"] if ss > 0 else []


def stab_detect(src, meta, plan, s, preset, trf, ctx: JobContext, log_path, hw):
    sp = _stab_params(s, preset, meta)
    dur = plan["trim_end"] - plan["trim_start"]
    vf = _base_filters(plan) + [
        f"vidstabdetect=shakiness={sp['shakiness']}:accuracy=15:stepsize=6:mincontrast=0.25:"
        f"tripod={sp['tripod']}:result={trf}"]
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", *hw, *_seek_args(plan, meta),
           "-t", f"{dur:.6f}", "-i", src, "-map", "0:v:0", "-an", "-sn", "-dn",
           "-vf", ",".join(vf), "-f", "null", "-"]
    ctx.log(f"Stabilisation analysis (vidstabdetect, preset={preset}, shakiness={sp['shakiness']})")
    marks = {"next": 0.1}

    def cb(f):
        ctx.update(progress=0.02 + 0.2 * f)
        if f >= marks["next"]:
            ctx.log(f"Stabilisation analysis (vidstab, CPU) {int(f * 100)}%")
            marks["next"] = (int(f * 10) + 1) / 10
    _ffmpeg_progress(cmd, ctx, plan["src_frames"], cb, log_path)
    if not os.path.isfile(trf) or os.path.getsize(trf) == 0:
        raise StudioError("Stabilisation analysis produced no motion data")


def stab_transform_filter(s, preset, meta, trf) -> list:
    sp = _stab_params(s, preset, meta)
    f = (f"vidstabtransform=input={trf}:smoothing={sp['smoothing']}:optzoom={sp['optzoom']}:"
         f"zoomspeed=0.2:maxshift={sp['maxshift']}:maxangle={sp['maxangle']}:crop={sp['crop']}:"
         f"interpol=bicubic:tripod={sp['tripod']}")
    # vidstab's documentation recommends a light unsharp after the transform (interpolation softens)
    return [f, "unsharp=5:5:0.5:3:3:0.0"]


# --------------------------------------------------------------------------------------
# Fast stabiliser: motion analysis on small frames (OpenCV), warping on the GPU (PyTorch)
# --------------------------------------------------------------------------------------
STAB_SIGMA_S = {"light": 0.25, "medium": 0.6, "strong": 1.3}   # camera-path smoothing (Gaussian sigma, seconds)


def _gauss_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along axis 0 with edge padding (x: (N,) or (N,C))."""
    if sigma <= 0 or len(x) < 3:
        return x.copy()
    r = int(min(len(x) - 1, max(1, round(3 * sigma))))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    x2 = x if x.ndim == 2 else x[:, None]
    pad = np.pad(x2, ((r, r), (0, 0)), mode="edge")
    out = np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(x2.shape[1])], 1)
    return out if x.ndim == 2 else out[:, 0]


def _running(x: np.ndarray, r: int, fn) -> np.ndarray:
    """running min/max over a +-r window"""
    if r <= 0:
        return x.copy()
    pad = np.pad(x, (r, r), mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view
    return fn(sliding_window_view(pad, 2 * r + 1), axis=1)


def fast_stab_analyze(src, meta, plan, ctx: JobContext, log_path, hw, aw=640) -> dict:
    """Pass 1: per-frame camera motion (dx, dy, rotation) between consecutive frames, measured on a
    small grey copy with corner tracking (Lucas-Kanade) + robust similarity fit (RANSAC)."""
    import cv2
    aw = min(aw, _even(meta["width"]))
    ah = _even(meta["height"] * aw / meta["width"])
    dur = plan["trim_end"] - plan["trim_start"]
    vf = _base_filters(plan) + [f"scale={aw}:{ah}:flags=area", "format=gray"]
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", *hw, *_seek_args(plan, meta),
           "-t", f"{dur:.6f}", "-i", src, "-map", "0:v:0", "-an", "-sn", "-dn",
           "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    ctr = np.array([aw / 2.0, ah / 2.0], np.float32)
    motions = [(0.0, 0.0, 0.0)]
    fails = 0
    prev = None
    n = 0
    total = max(1, plan["src_frames"])
    t0 = last_ui = time.time()
    next_log = 0.1
    with open(log_path, "a") as lf:
        p = ctx.register(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=lf, bufsize=aw * ah * 4))
        while True:
            if ctx.cancel_event.is_set():
                p.kill()
                break
            buf = p.stdout.read(aw * ah)
            if len(buf) < aw * ah:
                break
            g = np.frombuffer(buf, np.uint8).reshape(ah, aw)
            n += 1
            if prev is not None:
                m = (0.0, 0.0, 0.0)
                pts = cv2.goodFeaturesToTrack(prev, maxCorners=300, qualityLevel=0.01, minDistance=12, blockSize=5)
                if pts is not None and len(pts) >= 12:
                    nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(21, 21), maxLevel=3)
                    ok = st.reshape(-1) == 1
                    if ok.sum() >= 10:
                        a = pts.reshape(-1, 2)[ok] - ctr
                        b = nxt.reshape(-1, 2)[ok] - ctr
                        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5,
                                                             maxIters=1000, confidence=0.995)
                        if M is not None and inl is not None and inl.sum() >= 8:
                            m = (float(M[0, 2]), float(M[1, 2]), float(math.atan2(M[1, 0], M[0, 0])))
                if m == (0.0, 0.0, 0.0):
                    fails += 1
                motions.append(m)
            prev = g
            now = time.time()
            if now - last_ui > 0.5:
                last_ui = now
                f = min(1.0, n / total)
                rate = n / max(1e-6, now - t0)
                ctx.update(progress=0.02 + 0.10 * f, stab_frame=n, stab_total=total, fps=round(rate, 1),
                           eta=(total - n) / rate if rate > 0 else None, out_frame=None, out_total=None)
                if f >= next_log:
                    ctx.log(f"Stabilisation analysis {int(f * 100)}%: {n}/{total} frames, {rate:.0f} fps")
                    next_log += 0.1
        p.stdout.close()
        p.wait()
    ctx.check()
    if p.returncode not in (0, None) or n < 2:
        raise StudioError("Stabilisation analysis failed:\n" + _tail(log_path, 600))
    el = time.time() - t0
    ctx.log(f"Stabilisation analysis done: {n} frames in {el:.1f}s ({n / max(el, 1e-6):.0f} fps), "
            f"{fails} frames without reliable motion (treated as still)")
    return {"motions": np.array(motions, np.float64), "aw": aw, "ah": ah, "frames": n}


def _required_zoom(cx, cy, ca, W, H):
    """Smallest zoom z per frame so that the corrected frame (rotate ca, shift cx/cy, scale z, about the
    centre) still covers the whole output frame (no empty borders)."""
    corners = np.array([[-W / 2, -H / 2], [W / 2, -H / 2], [W / 2, H / 2], [-W / 2, H / 2]], np.float64)
    c, s_ = np.cos(ca)[:, None], np.sin(ca)[:, None]
    # source position of an output corner q:  R(-a) (q / z) - R(-a) t  ->  u * A - B  with u = 1/z
    Ax = c * corners[None, :, 0] + s_ * corners[None, :, 1]
    Ay = -s_ * corners[None, :, 0] + c * corners[None, :, 1]
    Bx = (c[:, 0] * cx + s_[:, 0] * cy)[:, None]
    By = (-s_[:, 0] * cx + c[:, 0] * cy)[:, None]
    umax = np.full(len(cx), np.inf)
    for A, B, half in ((Ax, Bx, W / 2), (Ay, By, H / 2)):
        with np.errstate(divide="ignore", invalid="ignore"):
            ub = np.where(A > 1e-9, (half + B) / A, np.where(A < -1e-9, (B - half) / A, np.inf))
        umax = np.minimum(umax, ub.min(1))
    with np.errstate(divide="ignore"):
        z = np.where(umax > 1e-6, 1.0 / umax, np.inf)
    return np.maximum(z, 1.0)


def fast_stab_plan(an: dict, s: Settings, preset: str, fps: float) -> dict:
    """Smooth the camera path and turn it into per-frame corrections + zoom, with exact border control."""
    mot = an["motions"]
    W, H = float(an["aw"]), float(an["ah"])
    traj = np.cumsum(mot, axis=0)
    if s.stab_tripod:
        target = np.repeat(traj[:1], len(traj), axis=0)
    else:
        target = _gauss_smooth(traj, STAB_SIGMA_S[preset] * fps)
    corr = target - traj                                   # (N, 3): dx, dy, da
    zcap = 1.0 / max(0.5, 1.0 - s.stab_max_crop / 100.0)   # e.g. 12 % crop -> zoom 1.136
    mode = s.stab_border
    need = _required_zoom(corr[:, 0], corr[:, 1], corr[:, 2], W, H)
    # frames needing more zoom than allowed: scale their correction down (bisection), then smooth the
    # scale factors (running min first, so smoothing never exceeds the allowed correction)
    f = np.ones(len(corr))
    if mode != "keep":
        bad = need > zcap
        if bad.any():
            lo, hi = np.zeros(bad.sum()), np.ones(bad.sum())
            cb = corr[bad]
            for _ in range(25):
                mid = (lo + hi) / 2
                zz = _required_zoom(cb[:, 0] * mid, cb[:, 1] * mid, cb[:, 2] * mid, W, H)
                ok = zz <= zcap
                lo = np.where(ok, mid, lo)
                hi = np.where(ok, hi, mid)
            f[bad] = lo
            r = max(1, int(round(0.25 * fps)))
            f = _running(f, r, np.min)
            k = np.ones(2 * r + 1) / (2 * r + 1)
            f = np.convolve(np.pad(f, (r, r), mode="edge"), k, mode="valid")
    corr = corr * f[:, None]
    need = _required_zoom(corr[:, 0], corr[:, 1], corr[:, 2], W, H)
    if mode == "zoom":
        zoom = np.full(len(corr), min(zcap, float(need.max())))
    elif mode == "adaptive":
        r = max(1, int(round(0.5 * fps)))
        zoom = _running(np.minimum(need, zcap), r, np.max)
        k = np.ones(2 * r + 1) / (2 * r + 1)
        zoom = np.maximum(np.convolve(np.pad(zoom, (r, r), mode="edge"), k, mode="valid"), np.minimum(need, zcap))
    else:
        zoom = np.ones(len(corr))
    residual = float(np.sqrt(((traj[:, :2] + corr[:, :2] - _gauss_smooth(traj[:, :2] + corr[:, :2],
                                                                         0.5 * fps)) ** 2).sum(1).mean()))
    jitter_in = float(np.sqrt(((traj[:, :2] - _gauss_smooth(traj[:, :2], 0.5 * fps)) ** 2).sum(1).mean()))
    return {"corr": corr, "zoom": zoom, "W": W, "H": H, "limited": int((f < 0.999).sum()),
            "zoom_pct": round((float(zoom.max()) - 1) * 100, 1), "jitter_in_pct": round(100 * jitter_in / W, 3),
            "jitter_out_pct": round(100 * residual / W, 3), "mode": mode}


def fast_stab_jitter_pct(an: dict, fps: float) -> float:
    traj = np.cumsum(an["motions"], axis=0)[:, :2]
    return float(100 * np.sqrt(((traj - _gauss_smooth(traj, 0.5 * fps)) ** 2).sum(1).mean()) / an["aw"])


class GpuStabiliser:
    """Applies the per-frame correction with one affine warp per frame on the GPU."""

    def __init__(self, sp: dict, frame_w: int, frame_h: int, device):
        torch = _T()
        sx, sy = frame_w / sp["W"], frame_h / sp["H"]
        corr = sp["corr"].copy()
        corr[:, 0] *= sx
        corr[:, 1] *= sy
        self.W, self.H = frame_w, frame_h
        c, s_ = np.cos(corr[:, 2]), np.sin(corr[:, 2])
        z = sp["zoom"]
        tx, ty = corr[:, 0], corr[:, 1]
        th = np.zeros((len(corr), 2, 3), np.float32)
        th[:, 0, 0] = c / z
        th[:, 0, 1] = s_ / z * frame_h / frame_w
        th[:, 0, 2] = -(c * tx + s_ * ty) * 2 / frame_w
        th[:, 1, 0] = -s_ / z * frame_w / frame_h
        th[:, 1, 1] = c / z
        th[:, 1, 2] = -(-s_ * tx + c * ty) * 2 / frame_h
        self.theta = torch.from_numpy(th).to(device)
        self.pad = "reflection" if sp["mode"] == "keep" else "border"

    def __call__(self, t, k: int):
        torch = _T()
        F = torch.nn.functional
        k = min(k, len(self.theta) - 1)
        grid = F.affine_grid(self.theta[k:k + 1], list(t.shape), align_corners=False)
        return F.grid_sample(t, grid, mode="bicubic", padding_mode=self.pad, align_corners=False).clamp_(0, 1)


# --------------------------------------------------------------------------------------
# Smart speed: activity detection (auto-editor + camera-compensated motion) and time map
# --------------------------------------------------------------------------------------
AUTO_EDITOR = os.environ.get("STUDIO_AUTO_EDITOR") or shutil.which("auto-editor") or "auto-editor"
SMART_THRESH = {"audio": {"low": 0.08, "normal": 0.04, "high": 0.02},
                "motion": {"low": 0.04, "normal": 0.02, "high": 0.01},
                "action": {"low": 0.5, "normal": 0.3, "high": 0.15}}


def auto_editor_levels(src, method: str, tb: int = 30) -> np.ndarray:
    """Per-chunk levels (tb chunks per second) from auto-editor's analysers (audio loudness or motion)."""
    try:
        r = _run([AUTO_EDITOR, "levels", src, "--edit", method, "-tb", str(tb), "--no-cache"], timeout=7200)
    except FileNotFoundError:
        raise StudioError("auto-editor is not installed (re-run the dependency cell)")
    if r.returncode != 0:
        raise StudioError("auto-editor analysis failed: " + (r.stderr or r.stdout)[-400:])
    vals = []
    for line in r.stdout.splitlines():
        line = line.strip()
        try:
            vals.append(float(line))
        except ValueError:
            continue
    if not vals:
        raise StudioError("auto-editor returned no analysis data")
    return np.array(vals, np.float64)


def action_levels(src, meta, plan, ctx: JobContext, log_path, hw, aw=320) -> np.ndarray:
    """Fraction of pixels that change after compensating the camera movement (so handheld
    shake/panning does not count as 'action')."""
    import cv2
    aw = min(aw, _even(meta["width"]))
    ah = _even(meta["height"] * aw / meta["width"])
    dur = plan["trim_end"] - plan["trim_start"]
    vf = _base_filters(plan) + [f"scale={aw}:{ah}:flags=area", "format=gray"]
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", *hw, *_seek_args(plan, meta),
           "-t", f"{dur:.6f}", "-i", src, "-map", "0:v:0", "-an", "-sn", "-dn",
           "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    out = [0.0]
    prev = None
    n = 0
    total = max(1, plan["src_frames"])
    last_ui = time.time()
    m = max(2, aw // 40)
    with open(log_path, "a") as lf:
        p = ctx.register(subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=lf))
        while True:
            if ctx.cancel_event.is_set():
                p.kill()
                break
            buf = p.stdout.read(aw * ah)
            if len(buf) < aw * ah:
                break
            g = cv2.GaussianBlur(np.frombuffer(buf, np.uint8).reshape(ah, aw), (5, 5), 0)
            n += 1
            if prev is not None:
                warped = prev
                pts = cv2.goodFeaturesToTrack(prev, maxCorners=200, qualityLevel=0.01, minDistance=10)
                # Camera compensation only when the scene has enough texture spread over the frame;
                # otherwise the "camera motion" would really be the subject's motion and cancel it out.
                if pts is not None and len(pts) >= 40:
                    pp = pts.reshape(-1, 2)
                    spread = (np.ptp(pp[:, 0]) > aw * 0.5) and (np.ptp(pp[:, 1]) > ah * 0.5)
                    if spread:
                        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(21, 21), maxLevel=3)
                        ok = st.reshape(-1) == 1
                        if ok.sum() >= 30:
                            M, inl = cv2.estimateAffinePartial2D(pp[ok], nxt.reshape(-1, 2)[ok],
                                                                 method=cv2.RANSAC, ransacReprojThreshold=2.0)
                            if M is not None and inl is not None and inl.mean() > 0.5:
                                warped = cv2.warpAffine(prev, M, (aw, ah), borderMode=cv2.BORDER_REPLICATE)
                d = cv2.absdiff(warped, g)[m:-m, m:-m]
                out.append(float((d > 18).mean()))
            prev = g
            if time.time() - last_ui > 0.5:
                last_ui = time.time()
                ctx.update(progress=0.02 + 0.08 * min(1.0, n / total))
        p.stdout.close()
        p.wait()
    ctx.check()
    return np.array(out, np.float64)


def _runs(mask: np.ndarray):
    """[(start, end_exclusive, value)] runs of a boolean array"""
    if len(mask) == 0:
        return []
    idx = np.flatnonzero(np.diff(mask.astype(np.int8))) + 1
    starts = np.concatenate([[0], idx])
    ends = np.concatenate([idx, [len(mask)]])
    return [(int(a), int(b), bool(mask[a])) for a, b in zip(starts, ends)]


def activity_mask(levels_by_frame: np.ndarray, kind: str, sens: str, fps: float, margin_s: float,
                  min_idle_s: float, min_active_s: float = 0.25) -> np.ndarray:
    lv = levels_by_frame
    if kind == "action":
        ref = float(np.percentile(lv, 95)) if len(lv) else 0.0
        act = (lv > SMART_THRESH["action"][sens] * max(ref, 1e-6)) & (lv > 0.003)
    else:
        act = lv > SMART_THRESH[kind][sens]
    # keep a margin around activity (short sounds such as single words survive), then drop blips that
    # are still tiny (noise), then ignore idle gaps too short to be worth speeding up
    mg = int(round(margin_s * fps))
    if mg > 0 and act.any():
        k = np.ones(2 * mg + 1)
        act = np.convolve(act.astype(float), k, mode="same") > 0
    for a, b, v in _runs(act):
        if v and (b - a) < min_active_s * fps:
            act[a:b] = False
    for a, b, v in _runs(act):
        if not v and (b - a) < min_idle_s * fps and a > 0 and b < len(act):
            act[a:b] = True
    return act


def build_timemap(active: np.ndarray, F: float, T: float, sp_active: float, sp_idle: float, ramp_s: float) -> dict:
    """Map output frames to (fractional) source frame positions for a variable speed.

    Active parts run at exactly `sp_active` (so speech stays perfectly in sync with its audio).
    Speed transitions happen *inside* the idle parts: the speed eases (smoothstep) from the active speed
    up to the idle speed over `ramp_s` output seconds and back down before the next active part. The
    idle part's output length is solved so it still covers exactly its source span.
    """
    runs = _runs(active)
    pieces = []   # (src_a, src_b, out_len, rin, rout, kind)
    a_, i_ = float(sp_active), float(sp_idle)
    for idx, (a, b, v) in enumerate(runs):
        D = (b - a) / F
        if v or abs(i_ - a_) < 1e-9:
            pieces.append((a / F, b / F, D / (a_ if v else i_), 0.0, 0.0, "const"))
            continue
        rin = ramp_s if idx > 0 else 0.0
        rout = ramp_s if idx < len(runs) - 1 else 0.0
        L = (D + (i_ - a_) * (rin + rout) / 2) / i_
        if rin + rout > L > 0:          # short idle part: ramps take all of it
            L = 2 * D / (i_ + a_) if (rin and rout) else D / ((i_ + a_) / 2)
            k = L / (rin + rout)
            rin, rout = rin * k, rout * k
        pieces.append((a / F, b / F, L, rin, rout, "idle"))
    dt = 1.0 / (16 * T)
    grid_parts, src_parts = [np.zeros(1)], [np.zeros(1)]
    t0 = 0.0
    for sa, sb, L, rin, rout, kind in pieces:
        n = max(2, int(math.ceil(L / dt)) + 1)
        u = np.linspace(0.0, L, n)
        if kind == "const" or (rin == 0 and rout == 0):
            src = sa + (sb - sa) * u / L
        else:
            def ease(x):
                x = np.clip(x, 0.0, 1.0)
                return x * x * (3 - 2 * x)
            rate = np.full(n, i_)
            if rin > 0:
                rate -= (i_ - a_) * (1 - ease(u / rin))
            if rout > 0:
                rate -= (i_ - a_) * (1 - ease((L - u) / rout))
            rate = np.maximum(rate, a_ * 0.5)
            cum = np.concatenate([[0.0], np.cumsum((rate[:-1] + rate[1:]) / 2 * np.diff(u))])
            src = sa + (sb - sa) * cum / cum[-1]     # exact source span (removes integration error)
        grid_parts.append(t0 + u[1:])
        src_parts.append(src[1:])
        t0 += L
    grid = np.concatenate(grid_parts)
    src_s = np.concatenate(src_parts)
    total = float(t0)
    M = max(1, int(round(total * T)))
    pos = np.interp(np.arange(M) / T, grid, src_s) * F
    step = np.gradient(pos) if M > 1 else np.ones(1)
    return {"pos": pos, "step": step, "grid": grid, "src_s": src_s, "total": total, "frames": M,
            "pieces": pieces}


def timemap_out_time(tm: dict, src_sec):
    """source seconds -> output seconds"""
    return np.interp(src_sec, tm["src_s"], tm["grid"])


def smart_segments(active: np.ndarray, F: float):
    return [(a / F, b / F, v) for a, b, v in _runs(active)]


def process_audio_smart(src, meta, plan, s: Settings, n_frames, tm, segments, out_path, log_path, ctx):
    dur_in = n_frames / plan["src_fps"]
    out_total = n_frames and float(timemap_out_time(tm, min(dur_in, tm["src_s"][-1])))
    segs = []
    for a, b, v in segments:
        b = min(b, dur_in)
        if b - a <= 1e-4:
            continue
        oa, ob = float(timemap_out_time(tm, a)), float(timemap_out_time(tm, b))
        if ob - oa <= 1e-4:
            continue
        segs.append((a, b, oa, ob))
    # keep the filter graph bounded: merge the shortest segments into neighbours
    while len(segs) > 300:
        i = min(range(len(segs) - 1), key=lambda j: (segs[j][1] - segs[j][0]) + (segs[j + 1][1] - segs[j + 1][0]))
        a, _, oa, _ = segs[i]
        _, b, _, ob = segs[i + 1]
        segs[i:i + 2] = [(a, b, oa, ob)]
    head = ["aresample=async=1:first_pts=0", f"apad=whole_dur={dur_in:.6f}", f"asplit={len(segs)}"]
    graph = ["[0:a]" + ",".join(head) + "".join(f"[s{i}]" for i in range(len(segs)))]
    sr = meta["audio_rate"]
    muted = 0
    for i, (a, b, oa, ob) in enumerate(segs):
        tempo = (b - a) / (ob - oa)
        f = [f"atrim=start={a:.6f}:end={b:.6f}", "asetpts=PTS-STARTPTS"]
        if s.audio == "tape":
            f += [f"asetrate={sr * tempo:.3f}", f"aresample={sr}"]
        else:
            f += tempo_filters(tempo)
        f.append(f"atrim=end={ob - oa:.6f}")
        if s.smart_mute_above and tempo > s.smart_mute_above + 1e-6:
            f.append("volume=0")
            muted += 1
        f.append(f"apad=whole_dur={ob - oa:.6f}")
        graph.append(f"[s{i}]" + ",".join(f) + f"[o{i}]")
    graph.append("".join(f"[o{i}]" for i in range(len(segs))) + f"concat=n={len(segs)}:v=0:a=1[aout]")
    fc = ";".join(graph)
    if len(fc) > 120000:
        raise StudioError("Too many speed segments for the audio graph; raise 'minimum idle length'")
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
           *_seek_args(plan, meta, for_audio=True), "-t", f"{dur_in:.6f}", "-i", src,
           "-filter_complex", fc, "-map", "[aout]", "-t", f"{out_total:.6f}",
           "-c:a", "aac", "-b:a", "192k", out_path]
    ctx.log(f"Audio: {len(segs)} speed segments, tempo-matched to the video time map"
            + (f", {muted} fast segments muted" if muted else ""))
    with open(log_path, "a") as lf:
        p = ctx.register(subprocess.Popen(cmd, stderr=lf))
        p.wait()
    if p.returncode != 0:
        raise StudioError("Audio processing failed:\n" + _tail(log_path, 600))


# --------------------------------------------------------------------------------------
# Torch models
# --------------------------------------------------------------------------------------
_torch = None


def _T():
    global _torch
    if _torch is None:
        import torch
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        _torch = torch
    return _torch


def _build_rife_classes():
    torch = _T()
    nn = torch.nn
    F = torch.nn.functional

    def warp(tenInput, tenFlow, tenFlow_div, backwarp_tenGrid):
        dtype = tenInput.dtype
        tenInput = tenInput.to(torch.float)
        tenFlow = tenFlow.to(torch.float)
        tenFlow = torch.cat([tenFlow[:, 0:1] / tenFlow_div[0], tenFlow[:, 1:2] / tenFlow_div[1]], 1)
        g = (backwarp_tenGrid + tenFlow).permute(0, 2, 3, 1)
        return F.grid_sample(input=tenInput, grid=g, mode="bilinear", padding_mode="border",
                             align_corners=True).to(dtype)

    def conv(i, o, k=3, s=1, p=1, d=1):
        return nn.Sequential(nn.Conv2d(i, o, k, s, p, dilation=d, bias=True), nn.LeakyReLU(0.2, True))

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
            self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            x = x.clamp(0.0, 1.0)
            x = self.relu(self.cnn0(x))
            x = self.relu(self.cnn1(x))
            x = self.relu(self.cnn2(x))
            return self.cnn3(x)

    class ResConv(nn.Module):
        def __init__(self, c, dilation=1):
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            return self.relu(self.conv(x) * self.beta + x)

    class IFBlock(nn.Module):
        def __init__(self, in_planes, c=64):
            super().__init__()
            self.conv0 = nn.Sequential(conv(in_planes, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
            self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
            self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

        def forward(self, x, flow=None, scale=1):
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear")
            if flow is not None:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear") / scale
                x = torch.cat((x, flow), 1)
            feat = self.conv0(x)
            feat = self.convblock(feat)
            tmp = self.lastconv(feat)
            tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear")
            return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]

    class IFNet(nn.Module):
        """RIFE HDv3 IFNet, architecture shared by v4.25 and v4.26."""

        def __init__(self, scale=1.0):
            super().__init__()
            self.block0 = IFBlock(7 + 8, c=192)
            self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
            self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
            self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
            self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
            self.encode = Head()
            self.set_scale(scale)

        def set_scale(self, scale):
            self.scale_list = [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]

        def forward(self, img0, img1, timestep, tenFlow_div, backwarp_tenGrid, f0, f1):
            img0 = img0.clamp(0.0, 1.0)
            img1 = img1.clamp(0.0, 1.0)
            warped_img0, warped_img1 = img0, img1
            flow = mask = feat = None
            blocks = [self.block0, self.block1, self.block2, self.block3, self.block4]
            for i in range(5):
                if flow is None:
                    flow, mask, feat = blocks[i](torch.cat((img0, img1, f0, f1, timestep), 1), None,
                                                 scale=self.scale_list[i])
                else:
                    wf0 = warp(f0, flow[:, :2], tenFlow_div, backwarp_tenGrid)
                    wf1 = warp(f1, flow[:, 2:4], tenFlow_div, backwarp_tenGrid)
                    fd, m0, feat = blocks[i](
                        torch.cat((warped_img0, warped_img1, wf0, wf1, timestep, mask, feat), 1),
                        flow, scale=self.scale_list[i])
                    mask = m0
                    flow = flow + fd
                warped_img0 = warp(img0, flow[:, :2], tenFlow_div, backwarp_tenGrid)
                warped_img1 = warp(img1, flow[:, 2:4], tenFlow_div, backwarp_tenGrid)
            mask = torch.sigmoid(mask)
            return warped_img0 * mask + warped_img1 * (1 - mask)

    return IFNet


class RIFE:
    """Arbitrary-timestep RIFE with batching and per-frame feature caching."""

    def __init__(self, version: str, device, dtype):
        torch = _T()
        path = os.path.join(MODEL_DIR, "rife", RIFE_MODELS[version]["file"])
        if not os.path.isfile(path):
            raise StudioError(f"RIFE model file missing: {path}")
        try:
            sd = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            raise StudioError("RIFE weights could not be loaded (corrupt download?). Re-run the model cell.")
        if any(k.startswith("module.") for k in sd):
            sd = {k[len("module."):]: v for k, v in sd.items() if k.startswith("module.")}
        IFNet = _build_rife_classes()
        net = IFNet()
        missing, unexpected = net.load_state_dict(sd, strict=False)
        if missing:
            raise StudioError(f"RIFE weights do not match the network ({len(missing)} missing tensors)")
        self.net = net.eval().to(device=device, dtype=dtype)
        self.device, self.dtype, self.version = device, dtype, version
        self.unexpected = unexpected
        self.shape = None

    def prepare(self, h, w, scale):
        torch = _T()
        tmp = max(64, int(64 / scale))
        self.h, self.w = h, w
        self.ph = math.ceil(h / tmp) * tmp
        self.pw = math.ceil(w / tmp) * tmp
        self.scale = scale
        self.net.set_scale(scale)
        ph, pw = self.ph, self.pw
        self.tenFlow_div = torch.tensor([(pw - 1.0) / 2.0, (ph - 1.0) / 2.0], dtype=torch.float, device=self.device)
        hor = torch.linspace(-1.0, 1.0, pw, dtype=torch.float, device=self.device).view(1, 1, 1, pw).expand(-1, -1, ph, -1)
        ver = torch.linspace(-1.0, 1.0, ph, dtype=torch.float, device=self.device).view(1, 1, ph, 1).expand(-1, -1, -1, pw)
        self.grid = torch.cat([hor, ver], 1)

    def pad(self, img):
        F = _T().nn.functional
        if self.ph != self.h or self.pw != self.w:
            img = F.pad(img, (0, self.pw - self.w, 0, self.ph - self.h))
        return img.to(self.dtype)

    def features(self, padded):
        with _T().inference_mode():
            return self.net.encode(padded)

    def interpolate(self, img0s, img1s, f0s, f1s, ts):
        torch = _T()
        with torch.inference_mode():
            b = len(ts)
            i0 = torch.cat(img0s, 0)
            i1 = torch.cat(img1s, 0)
            f0 = torch.cat(f0s, 0)
            f1 = torch.cat(f1s, 0)
            t = torch.tensor(ts, dtype=self.dtype, device=self.device).view(b, 1, 1, 1).expand(b, 1, self.ph, self.pw)
            out = self.net(i0, i1, t, self.tenFlow_div, self.grid, f0, f1)
            return out[:, :, :self.h, :self.w].float()


class Upscaler:
    """Real-ESRGAN family through spandrel, with VRAM-aware tiling and detail blending."""

    def __init__(self, key: str, device, half: bool, denoise: float, tile: int):
        torch = _T()
        from spandrel import ModelLoader
        info = UPSCALE_MODELS[key]
        path = os.path.join(MODEL_DIR, "esrgan", info["file"])
        if not os.path.isfile(path):
            raise StudioError(f"Upscaling model missing: {path}")
        desc = ModelLoader().load_from_file(path)
        self.note = info["label"]
        if key == "general" and info.get("wdn"):
            wdn_path = os.path.join(MODEL_DIR, "esrgan", info["wdn"])
            if os.path.isfile(wdn_path):
                # Real-ESRGAN "denoise strength": network interpolation between the normal
                # model (strong denoise) and the -wdn model (weak denoise), as in the official CLI.
                sd_g = desc.model.state_dict()
                sd_w = ModelLoader().load_from_file(wdn_path).model.state_dict()
                d = float(denoise)
                desc.model.load_state_dict({k: d * sd_g[k] + (1 - d) * sd_w[k] for k in sd_g})
                self.note += f", denoise {d:.2f}"
        self.scale = int(desc.scale)
        self.half = bool(half and desc.supports_half)
        self.model = desc.model.eval().to(device)
        if self.half:
            self.model = self.model.half()
        self.device = device
        self.tile = int(tile)
        self.pad = 16

    def _run(self, x):
        torch = _T()
        with torch.inference_mode():
            y = self.model(x.half() if self.half else x.float())
            return y.float()

    def _tiled(self, x):
        torch = _T()
        _, c, h, w = x.shape
        t = self.tile
        if t <= 0 or (h <= t and w <= t):
            return self._run(x)
        s, p = self.scale, self.pad
        out = torch.empty((1, c, h * s, w * s), device=x.device, dtype=torch.float32)
        for y0 in range(0, h, t):
            for x0 in range(0, w, t):
                y1, x1 = min(y0 + t, h), min(x0 + t, w)
                py0, px0 = max(0, y0 - p), max(0, x0 - p)
                py1, px1 = min(h, y1 + p), min(w, x1 + p)
                o = self._run(x[:, :, py0:py1, px0:px1])
                oy, ox = (y0 - py0) * s, (x0 - px0) * s
                out[:, :, y0 * s:y1 * s, x0 * s:x1 * s] = o[:, :, oy:oy + (y1 - y0) * s, ox:ox + (x1 - x0) * s]
        return out

    def __call__(self, x, out_h, out_w, detail: float):
        torch = _T()
        F = torch.nn.functional
        while True:
            try:
                y = self._tiled(x)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                h, w = x.shape[-2:]
                self.tile = (max(h, w) // 2) if self.tile <= 0 else self.tile // 2
                if self.tile < 64:
                    raise StudioError("Not enough GPU memory for upscaling, even with small tiles")
        if y.shape[-2:] != (out_h, out_w):
            y = F.interpolate(y, size=(out_h, out_w), mode="bicubic", align_corners=False,
                              antialias=y.shape[-2] > out_h)
        if detail < 0.999:
            base = F.interpolate(x.float(), size=(out_h, out_w), mode="bicubic", align_corners=False)
            y = detail * y + (1 - detail) * base
        return y.clamp_(0, 1)


_MODEL_CACHE: dict = {}


def get_rife(version, device, dtype):
    key = ("rife", version, str(device), str(dtype))
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = RIFE(version, device, dtype)
    return _MODEL_CACHE[key]


def get_upscaler(key, device, half, denoise, tile):
    k = ("sr", key, str(device), half, round(denoise, 3) if key == "general" else None)
    if k not in _MODEL_CACHE:
        # keep only one upscaler resident
        for old in [x for x in _MODEL_CACHE if x[0] == "sr"]:
            del _MODEL_CACHE[old]
        _MODEL_CACHE[k] = Upscaler(key, device, half, denoise, tile)
    return _MODEL_CACHE[k]


# --------------------------------------------------------------------------------------
# Scene change detection
# --------------------------------------------------------------------------------------
SCENE_THRESH = {"low": 0.12, "normal": 0.2, "high": 0.3}


def _scene_stats(a, b):
    torch = _T()
    F = torch.nn.functional

    def small(x):
        return F.interpolate(x.float(), size=(64, 64), mode="area")

    sa, sb = small(a), small(b)
    w = torch.tensor([0.299, 0.587, 0.114], device=sa.device).view(1, 3, 1, 1)
    x, y = (sa * w).sum(1, keepdim=True), (sb * w).sum(1, keepdim=True)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mx, my = F.avg_pool2d(x, 7, 1), F.avg_pool2d(y, 7, 1)
    sxx = F.avg_pool2d(x * x, 7, 1) - mx * mx
    syy = F.avg_pool2d(y * y, 7, 1) - my * my
    sxy = F.avg_pool2d(x * y, 7, 1) - mx * my
    ssim = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
    ha = torch.stack([torch.histc(sa[0, c], 32, 0, 1) for c in range(3)]) / (64 * 64)
    hb = torch.stack([torch.histc(sb[0, c], 32, 0, 1) for c in range(3)]) / (64 * 64)
    hdist = (ha - hb).abs().sum(1).mean() / 2
    return float(ssim.mean()), float(hdist)


def is_scene_cut(a, b, sensitivity="normal"):
    ssim, hd = _scene_stats(a, b)
    thr = SCENE_THRESH[sensitivity]
    return (ssim < thr and hd > 0.15) or hd > 0.6


# --------------------------------------------------------------------------------------
# Frame I/O threads
# --------------------------------------------------------------------------------------
class FrameReader(threading.Thread):
    def __init__(self, cmd, w, h, high_bit, qsize, log_path, ctx):
        super().__init__(daemon=True)
        self.cmd, self.w, self.h, self.high_bit = cmd, w, h, high_bit
        self.q = queue.Queue(maxsize=qsize)
        self.log_path, self.ctx = log_path, ctx
        self.error = None
        self.frames = 0
        self.returncode = None

    def run(self):
        nbytes = self.w * self.h * 3 * (2 if self.high_bit else 1)
        try:
            with open(self.log_path, "a") as lf:
                p = self.ctx.register(subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=lf,
                                                       bufsize=nbytes))
                while not self.ctx.cancel_event.is_set():
                    arr = np.empty(self.w * self.h * 3, dtype=np.uint16 if self.high_bit else np.uint8)
                    mv = memoryview(arr).cast("B")
                    got = 0
                    while got < nbytes:
                        n = p.stdout.readinto(mv[got:])
                        if not n:
                            break
                        got += n
                    if got < nbytes:
                        break
                    self.q.put(arr.reshape(self.h, self.w, 3))
                    self.frames += 1
                if self.ctx.cancel_event.is_set():
                    p.kill()
                p.stdout.close()
                self.returncode = p.wait()
        except Exception as e:
            self.error = e
        finally:
            self.q.put(None)


class FrameWriter(threading.Thread):
    def __init__(self, cmd, qsize, log_path, ctx):
        super().__init__(daemon=True)
        self.q = queue.Queue(maxsize=qsize)
        self.cmd, self.log_path, self.ctx = cmd, log_path, ctx
        self.error = None
        self.returncode = None
        self.written = 0
        self.lf = open(log_path, "a")
        self.p = ctx.register(subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self.lf))

    def run(self):
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                if self.error is None:
                    self.p.stdin.write(memoryview(item).cast("B") if item.flags["C_CONTIGUOUS"] else item.tobytes())
                    self.written += 1
        except (BrokenPipeError, OSError) as e:
            self.error = e
            while self.q.get() is not None:   # drain so the producer never blocks
                pass
        finally:
            try:
                self.p.stdin.close()
            except Exception:
                pass
            self.returncode = self.p.wait()
            self.lf.close()

    def put(self, arr):
        if self.error is not None:
            raise StudioError("Encoder stopped unexpectedly:\n" + _tail(self.log_path, 800))
        self.q.put(arr)


# --------------------------------------------------------------------------------------
# Encoder / audio / mux / validate
# --------------------------------------------------------------------------------------
def encoder_cmd(out_path, plan, s: Settings, meta, in_w, in_h, caps):
    T = plan["target_fps_frac"]
    pix_in = "rgb48le" if plan["high_bit"] else "rgb24"
    out_matrix, color_args = _out_color(meta, plan)
    W, H = plan["width"], plan["height"]
    vf = []
    if (in_w, in_h) != (W, H):  # conventional (Lanczos) resize, used only when AI upscaling is off
        vf.append(f"scale={W}:{H}:flags=lanczos")
    tgt_fmt = "yuv420p10le" if plan["high_bit"] else "yuv420p"
    vf.append(f"scale=out_color_matrix={out_matrix}:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,"
              f"format={tgt_fmt}")
    if s.sharpen > 0:
        vf.append(f"unsharp=5:5:{s.sharpen:.2f}:5:5:0")
    nv_cq, crf264, crf265 = QUALITY[s.quality]
    codec = plan["codec"]
    if plan["gpu_encoder"]:
        enc = [f"-c:v", f"{codec}_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(nv_cq),
               "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1", "-bf", "3"]
        if codec == "hevc":
            enc += ["-profile:v", "main10" if plan["high_bit"] else "main", "-tag:v", "hvc1"]
        else:
            enc += ["-profile:v", "high"]
        if plan["high_bit"]:
            enc += ["-pix_fmt", "p010le"]
    else:
        px = W * H * plan["target_fps"]
        preset = "medium" if px <= 1920 * 1080 * 60 else ("faster" if px <= 1920 * 1080 * 120 else "veryfast")
        if codec == "h264":
            enc = ["-c:v", "libx264", "-preset", preset, "-crf", str(crf264), "-profile:v", "high"]
        else:
            enc = ["-c:v", "libx265", "-preset", preset, "-crf", str(crf265), "-tag:v", "hvc1",
                   "-x265-params", "log-level=error" + (":hdr-opt=1:repeat-headers=1" if plan["hdr"] else "")]
            if plan["high_bit"]:
                enc += ["-profile:v", "main10"]
    return [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "rawvideo", "-pix_fmt", pix_in, "-s", f"{in_w}x{in_h}", "-framerate", T, "-i", "-",
            "-vf", ",".join(vf), *enc, *color_args, "-color_range", "tv", "-r", T,
            "-an", "-movflags", "+faststart", out_path]


def tempo_filters(speed: float) -> list:
    chain, s = [], float(speed)
    while s > 2.0:
        chain.append("atempo=2.0")
        s /= 2.0
    while s < 0.5:
        chain.append("atempo=0.5")
        s /= 0.5
    if abs(s - 1.0) > 1e-6:
        chain.append(f"atempo={s:.6f}")
    return chain


def process_audio(src, meta, plan, s: Settings, n_frames, out_path, log_path, ctx):
    dur_in = n_frames / plan["src_fps"]
    out_dur = dur_in / plan["speed"]
    af = ["aresample=async=1:first_pts=0", f"apad=whole_dur={dur_in:.6f}"]
    if s.audio == "tape":
        sr = meta["audio_rate"]
        af += [f"asetrate={sr * plan['speed']:.3f}", f"aresample={sr}"]
    else:
        af += tempo_filters(plan["speed"])
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
           *_seek_args(plan, meta, for_audio=True), "-t", f"{dur_in:.6f}", "-i", src,
           "-map", "0:a:0", "-vn", "-af", ",".join(af), "-t", f"{out_dur:.6f}",
           "-c:a", "aac", "-b:a", "192k", out_path]
    ctx.log("Audio: " + ", ".join(af[2:]) if len(af) > 2 else "Audio: speed 1x (copy timing)")
    with open(log_path, "a") as lf:
        p = ctx.register(subprocess.Popen(cmd, stderr=lf))
        p.wait()
    if p.returncode != 0:
        raise StudioError("Audio processing failed:\n" + _tail(log_path, 600))


def mux(video, audio, out_path, log_path):
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", video]
    if audio:
        cmd += ["-i", audio, "-map", "0:v:0", "-map", "1:a:0"]
    else:
        cmd += ["-map", "0:v:0"]
    cmd += ["-c", "copy", "-movflags", "+faststart", out_path]
    with open(log_path, "a") as lf:
        r = subprocess.run(cmd, stderr=lf)
    if r.returncode != 0:
        raise StudioError("Muxing failed:\n" + _tail(log_path, 600))


def validate(path, plan, expect_frames, expect_audio) -> dict:
    r = _run([FFPROBE, "-v", "error", "-count_packets", "-print_format", "json",
              "-show_streams", "-show_format", path], timeout=600)
    info = json.loads(r.stdout or "{}")
    v = next((s for s in info.get("streams", []) if s["codec_type"] == "video"), None)
    a = next((s for s in info.get("streams", []) if s["codec_type"] == "audio"), None)
    checks = []
    if not v:
        return {"ok": False, "checks": [{"name": "video stream", "ok": False, "detail": "missing"}]}
    frames = int(v.get("nb_read_packets") or v.get("nb_frames") or 0)
    fps = Fraction(v.get("r_frame_rate", "0/1"))
    vdur = frames / float(fps) if fps else 0.0
    T = plan["target_fps"]
    checks.append({"name": "frame count", "ok": frames == expect_frames,
                   "detail": f"{frames} (expected {expect_frames})"})
    checks.append({"name": "frame rate", "ok": abs(float(fps) - T) < 0.01,
                   "detail": f"{float(fps):.3f} fps (expected {T:.3f})"})
    checks.append({"name": "resolution", "ok": (v["width"], v["height"]) == (plan["width"], plan["height"]),
                   "detail": f"{v['width']}x{v['height']}"})
    exp_dur = expect_frames / T
    checks.append({"name": "duration", "ok": abs(vdur - exp_dur) <= 1.0 / T + 1e-6,
                   "detail": f"{vdur:.3f} s (expected {exp_dur:.3f} s)"})
    adur = None
    if expect_audio:
        if not a:
            checks.append({"name": "audio", "ok": False, "detail": "missing"})
        else:
            adur = float(a.get("duration") or 0)
            tol = max(0.06, 2.0 / T)
            checks.append({"name": "audio/video length", "ok": abs(adur - vdur) <= tol,
                           "detail": f"audio {adur:.3f} s vs video {vdur:.3f} s"})
    return {"ok": all(c["ok"] for c in checks), "checks": checks, "frames": frames, "fps": float(fps),
            "video_duration": vdur, "audio_duration": adur, "codec": v.get("codec_name"),
            "size_bytes": int(info.get("format", {}).get("size") or 0)}


def make_preview(src, out, meta=None, max_short=720, log_path=None):
    """Small H.264 proxy so any browser can preview (HEVC/ProRes/HDR may not play)."""
    meta = meta or probe(src)
    w, h = meta["width"], meta["height"]
    if min(w, h) > max_short:
        w, h = target_dims(w, h, str(max_short))
    else:
        w, h = _even(w), _even(h)
    caps = detect_caps()
    vf = []
    if meta.get("hdr") and caps.get("zscale"):
        vf.append(SDR_TONEMAP)
    vf += [f"scale={w}:{h}:flags=bicubic", "format=yuv420p"]
    if meta["fps"] > 60:
        vf.append("fps=60")
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", src, "-map", "0:v:0",
           "-map", "0:a:0?", "-vf", ",".join(vf), "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", out]
    if log_path:
        with open(log_path, "a") as lf:
            r = subprocess.run(cmd, stderr=lf)
    else:
        r = subprocess.run(cmd, capture_output=True)
    return r.returncode == 0


# --------------------------------------------------------------------------------------
# Main job
# --------------------------------------------------------------------------------------
def _to_tensor(arr, device, high_bit):
    torch = _T()
    if high_bit:
        t = torch.from_numpy(arr.view(np.int16)).to(device, non_blocking=True).to(torch.int32) & 0xFFFF
        return (t.permute(2, 0, 1).unsqueeze(0).float() / 65535.0)
    t = torch.from_numpy(arr).to(device, non_blocking=True)
    return t.permute(2, 0, 1).unsqueeze(0).float() / 255.0


def _to_numpy(t, high_bit):
    torch = _T()
    x = t.clamp(0, 1)[0].permute(1, 2, 0)
    if high_bit:
        return (x * 65535.0).round().to(torch.int32).cpu().numpy().astype(np.uint16)
    return (x * 255.0).round().to(torch.uint8).cpu().numpy()


def _abort_io(reader, writer):
    """Unblock the I/O threads after an error/cancel (processes are already killed)."""
    deadline = time.time() + 10
    if writer is not None and writer.is_alive():
        while time.time() < deadline:
            try:
                writer.q.put_nowait(None)
                break
            except queue.Full:
                time.sleep(0.05)
    if reader is not None:
        while reader.is_alive() and time.time() < deadline:
            try:
                reader.q.get(timeout=0.1)
            except queue.Empty:
                pass


def run_job(src: str, meta: dict, s: Settings, work_dir: str, out_path: str, ctx: JobContext) -> dict:
    torch = _T()
    caps = detect_caps()
    os.makedirs(work_dir, exist_ok=True)
    log_path = os.path.join(work_dir, "ffmpeg.log")
    t_start = time.time()
    reader = writer = None
    try:
        ctx.update(stage="Planning", progress=0.01)
        plan = make_plan(meta, s, caps)
        ctx.log(f"Source: {meta['width']}x{meta['height']} @ {fps_str(Fraction(meta['fps_frac']))} fps, "
                f"{meta['duration']:.2f}s, {meta['codec']} {meta['pix_fmt']}"
                f"{' HDR' if meta.get('hdr') else ''}{', audio' if meta['has_audio'] else ', no audio'}")
        ctx.log(f"Plan: speed {plan['speed']:g}x, {plan['src_fps']:.3f} -> {plan['target_fps']:.3f} fps, "
                f"step {plan['step_frac']} source frames/output frame, method={plan['temporal']}, "
                f"~{plan['out_frames']} frames ({plan['out_duration']:.2f}s), "
                f"{plan['width']}x{plan['height']}, encoder={plan['encoder']}")
        for w_ in plan["warnings"]:
            ctx.log("Note: " + w_)

        gi = caps["gpu"]
        device = torch.device("cuda" if gi["cuda"] else "cpu")
        dtype = torch.float16 if gi["cuda"] else torch.float32
        prof = caps["profile"]
        hw = ["-hwaccel", "cuda"] if caps.get("nvdec") else []

        # ---------------- stabilisation
        stab_filters = []
        fast_stab = None
        preset = s.stabilization
        if preset != "off" and s.stab_engine == "gpu":
            ctx.update(stage="Stabilisation analysis", progress=0.02)
            ctx.log(f"Stabilisation (fast): motion analysis on {min(640, meta['width'])}px frames, "
                    f"correction warped on the {'GPU' if gi['cuda'] else 'CPU'} (image-based, not AI)")
            an = fast_stab_analyze(src, meta, plan, ctx, log_path, hw)
            if preset == "auto":
                jp = fast_stab_jitter_pct(an, plan["src_fps"])
                preset = "off" if jp < 0.12 else "light" if jp < 0.45 else "medium" if jp < 1.2 else "strong"
                ctx.log(f"Auto stabilisation: jitter {jp:.3f}% of width -> '{preset}'")
                if preset == "off":
                    ctx.log("Footage is already steady: stabilisation skipped")
            if preset != "off":
                fast_stab = fast_stab_plan(an, s, preset, plan["src_fps"])
                ctx.log(f"Stabilisation plan ({preset}{', tripod' if s.stab_tripod else ''}): jitter "
                        f"{fast_stab['jitter_in_pct']}% -> {fast_stab['jitter_out_pct']}% of width, zoom "
                        f"+{fast_stab['zoom_pct']}% ({fast_stab['mode']}), {fast_stab['limited']} frames limited "
                        f"by the max-crop setting")
        elif preset != "off":
            if not caps["vidstab"]:
                raise StudioError("This ffmpeg build has no vidstab support (re-run the setup cell)")
            if preset == "auto":
                ctx.update(stage="Analysing shake")
                an = analyze_shake(src, meta, plan)
                preset = an["preset"]
                ctx.log(f"Auto stabilisation: jitter {an['jitter_pct']}% of width -> '{preset}'")
                if preset == "off":
                    ctx.log("Footage is already steady: stabilisation skipped")
            if preset != "off":
                ctx.update(stage="Stabilisation analysis", progress=0.02)
                trf = os.path.join(work_dir, "transforms.trf")
                stab_detect(src, meta, plan, s, preset, trf, ctx, log_path, hw)
                stab_filters = stab_transform_filter(s, preset, meta, trf)
        ctx.check()

        # ---------------- smart speed analysis
        tm = smart_segs = None
        if plan["smart"]:
            ctx.update(stage="Analysing activity", progress=0.02)
            Fs = plan["src_fps"]
            nfr = plan["src_frames"]
            t_frames = plan["trim_start"] + np.arange(nfr) / Fs
            masks = []
            kinds = {"audio": ["audio"], "motion": ["motion"], "action": ["action"],
                     "audio_action": ["audio", "action"]}[s.smart_detect]
            for kind in kinds:
                if kind == "action":
                    lv = action_levels(src, meta, plan, ctx, log_path, hw)
                    lv = np.pad(lv, (0, max(0, nfr - len(lv))), mode="edge")[:nfr]
                    how = "camera-compensated motion (OpenCV)"
                else:
                    ae = auto_editor_levels(src, kind, tb=30)
                    idx = np.clip((t_frames * 30).astype(int), 0, len(ae) - 1)
                    lv = ae[idx]
                    how = f"auto-editor {kind} levels"
                mk = activity_mask(lv, kind, s.smart_sensitivity, Fs, s.smart_margin, s.smart_min_idle)
                ctx.log(f"Activity ({how}): {100 * mk.mean():.0f}% of the video is active")
                masks.append(mk)
            active = np.logical_or.reduce(masks)
            tm = build_timemap(active, Fs, plan["target_fps"], s.smart_active_speed, s.smart_idle_speed,
                               s.smart_ramp)
            smart_segs = smart_segments(active, Fs)
            nseg = sum(1 for x in smart_segs if not x[2])
            ctx.log(f"Smart speed: {nseg} idle part(s) at {s.smart_idle_speed:g}x, active parts at "
                    f"{s.smart_active_speed:g}x, {s.smart_ramp:g}s ramps -> {tm['total']:.2f}s output "
                    f"({tm['frames']} frames)")
            plan.update(out_frames=tm["frames"], out_duration=tm["total"], estimate=False,
                        active_pct=round(100 * float(active.mean()), 1))
            ctx.check()

        # ---------------- decoder
        p0 = 0.22 if stab_filters else (0.12 if (fast_stab or tm is not None) else 0.03)
        work_w, work_h = plan["work_width"], plan["work_height"]
        in_w, in_h = _even(meta["width"]), _even(meta["height"])
        dec_w, dec_h = (work_w, work_h) if plan["downscale"] else (in_w, in_h)
        vf = _base_filters(plan) + stab_filters
        if s.denoise != "off":
            vf.append({"light": "hqdn3d=1.5:1.5:3:3", "medium": "hqdn3d=3:3:5:5",
                       "strong": "hqdn3d=5:4:8:7"}[s.denoise])
            ctx.log(f"Conventional denoise (hqdn3d, {s.denoise})")
        in_matrix = _matrix(meta)
        if plan["to_sdr"]:
            vf.append(SDR_TONEMAP)
            in_matrix, in_range = "bt709", "tv"
            ctx.log("HDR -> SDR tone mapping (zscale + hable)")
        else:
            in_range = _range(meta)
        pix = "rgb48le" if plan["high_bit"] else "rgb24"
        vf.append(f"scale={dec_w}:{dec_h}:flags=lanczos+accurate_rnd+full_chroma_int:"
                  f"in_color_matrix={in_matrix}:in_range={in_range},format={pix}")
        dur = plan["trim_end"] - plan["trim_start"]
        dec_cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", *hw,
                   *_seek_args(plan, meta), "-t", f"{dur:.6f}", "-i", src, "-map", "0:v:0", "-an", "-sn", "-dn",
                   "-vf", ",".join(vf), "-f", "rawvideo", "-pix_fmt", pix, "-"]
        reader = FrameReader(dec_cmd, dec_w, dec_h, plan["high_bit"], prof["queue"], log_path, ctx)
        stabiliser = GpuStabiliser(fast_stab, dec_w, dec_h, device) if fast_stab else None

        # ---------------- models
        temporal = plan["temporal"]
        rife = None
        if temporal == "rife" or (temporal == "smart" and s.interpolation):
            ctx.update(stage="Loading RIFE")
            rife = get_rife(s.rife_model, device, dtype)
            rw, rh = (plan["width"], plan["height"]) if plan["upscale_first"] else (dec_w, dec_h)
            if s.rife_scale == "auto":
                scale = 1.0 if rw * rh <= 2560 * 1440 else 0.5
            else:
                scale = float(s.rife_scale)
            rife.prepare(rh, rw, scale)
            ctx.log(f"AI interpolation: RIFE {s.rife_model} ({'fp16' if dtype == torch.float16 else 'fp32'}, "
                    f"{device.type}), flow scale {scale}, batch {prof['rife_batch']}, {rw}x{rh}")
        ups = None
        if plan["ai_upscale"]:
            ctx.update(stage="Loading Real-ESRGAN")
            ups = get_upscaler(s.upscale_model, device, gi["cuda"], s.ai_denoise, prof["esrgan_tile"])
            ctx.log(f"AI upscaling: {ups.note}, x{ups.scale} -> {plan['width']}x{plan['height']}, "
                    f"detail {s.ai_detail:.2f}, {'before' if plan['upscale_first'] else 'after'} interpolation, "
                    f"tile {'off' if ups.tile == 0 else ups.tile}")
        elif plan["upscale"]:
            ctx.log("Upscaling with Lanczos (conventional, AI upscaling disabled)")
        if temporal == "blend":
            ctx.log(f"Speed-up motion blur: blending real source frames over {s.shutter:.2f} of each "
                    f"output interval (conventional, no AI)")
        elif temporal == "nearest":
            ctx.log("Temporal resampling: nearest frame (conventional, AI interpolation disabled)")

        out_w_pipe, out_h_pipe = (plan["width"], plan["height"]) if ups else (work_w if plan["downscale"] else dec_w,
                                                                             work_h if plan["downscale"] else dec_h)
        video_tmp = os.path.join(work_dir, "video.mp4")
        enc_cmd = encoder_cmd(video_tmp, plan, s, meta, out_w_pipe, out_h_pipe, caps)
        writer = FrameWriter(enc_cmd, prof["queue"], log_path, ctx)
        reader.start()
        writer.start()

        # ---------------- temporal resampling loop
        F_ = Fraction(plan["src_fps_frac"])
        T_ = Fraction(plan["target_fps_frac"])
        S_ = Fraction(plan["speed_frac"])
        step = S_ * F_ / T_
        half_win = step * Fraction(s.shutter).limit_denominator(100) / 2

        cache = {}       # k -> tensor (1,3,h,w) float on device, at "frame" resolution
        padded = {}      # k -> padded tensor for RIFE
        feats = {}       # k -> RIFE features
        cut_after = {}   # k -> scene cut between k and k+1
        state = {"loaded": -1, "eof": False, "n": None}
        up_cache = {}

        def load_next():
            arr = reader.q.get()
            if arr is None:
                state["eof"] = True
                state["n"] = state["loaded"] + 1
                return False
            ctx.check()
            k = state["loaded"] + 1
            t = _to_tensor(arr, device, plan["high_bit"])
            if stabiliser is not None:
                t = stabiliser(t, k)
            if ups is not None and plan["upscale_first"]:
                t = ups(t, plan["height"], plan["width"], s.ai_detail)
            cache[k] = t
            if rife is not None:
                padded[k] = rife.pad(t)
                feats[k] = rife.features(padded[k])
                if s.scene_detect and k > 0 and (k - 1) in cache:
                    cut_after[k - 1] = is_scene_cut(cache[k - 1], t, s.scene_sensitivity)
            state["loaded"] = k
            return True

        def ensure(k):
            while state["loaded"] < k and not state["eof"]:
                load_next()
            return state["loaded"] >= k

        def evict(min_keep):
            for d in (cache, padded, feats, cut_after, up_cache):
                for kk in [x for x in d if x < min_keep]:
                    del d[kk]

        def finish_frame(t, src_k=None):
            """upscale-after (if needed) and send to encoder"""
            if ups is not None and not plan["upscale_first"]:
                if src_k is not None and src_k in up_cache:
                    t = up_cache[src_k]
                else:
                    t = ups(t, plan["height"], plan["width"], s.ai_detail)
                    if src_k is not None:
                        up_cache.clear()
                        up_cache[src_k] = t
            writer.put(_to_numpy(t, plan["high_bit"]))

        batch_size = prof["rife_batch"]
        pending = []   # list of ("frame", k) | ("interp", k, t)
        stats = {"ai": 0, "real": 0, "blend": 0, "nearest": 0, "cuts": 0}
        ctx.update(stage="Processing frames", progress=p0)
        t_loop = time.time()
        last_ui = 0.0
        next_log = 0.1
        out_i = 0
        m_est = plan["out_frames"]

        def flush():
            nonlocal batch_size
            jobs = [j for j in pending if j[0] == "interp"]
            results = {}
            idx = 0
            while idx < len(jobs):
                chunk = jobs[idx: idx + batch_size]
                try:
                    out = rife.interpolate([padded[j[1]] for j in chunk], [padded[j[1] + 1] for j in chunk],
                                           [feats[j[1]] for j in chunk], [feats[j[1] + 1] for j in chunk],
                                           [j[2] for j in chunk])
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if batch_size > 1:
                        batch_size = max(1, batch_size // 2)
                        ctx.log(f"GPU memory low: RIFE batch reduced to {batch_size}")
                        continue
                    raise StudioError("Out of GPU memory during interpolation. Try flow scale 0.5 "
                                      "or a lower resolution.")
                for n, j in enumerate(chunk):
                    results[id(j)] = out[n:n + 1]
                idx += len(chunk)
            for j in pending:
                if j[0] == "frame":
                    finish_frame(cache[j[1]], j[1])
                else:
                    finish_frame(results[id(j)])
            pending.clear()

        if tm is not None:
            m_est = tm["frames"]
            shutter_f = Fraction(s.shutter).limit_denominator(100)
        while True:
            ctx.check()
            if tm is not None:            # smart speed: per-frame position from the time map
                if out_i >= tm["frames"]:
                    break
                pf = float(tm["pos"][out_i])
                if abs(pf - round(pf)) < 1e-3:
                    pf = float(round(pf))
                p = Fraction(int(round(pf * 4096)), 4096)
                lstep = float(tm["step"][out_i])
                mode = "blend" if (s.motion_blur and lstep >= 2) else ("rife" if s.interpolation else "nearest")
                hwin = Fraction(lstep).limit_denominator(4096) * shutter_f / 2
            else:
                p = out_i * step
                mode = temporal
                hwin = half_win
            k = p.numerator // p.denominator
            frac = p - k
            if mode == "blend":
                hi_needed = int(math.floor(p + hwin))
            else:
                hi_needed = k + (1 if frac else 0)
            ensure(hi_needed + 1)       # look-ahead also detects EOF
            n = state["n"]
            if n is not None and tm is None:
                m_final = max(1, round(Fraction(n) * T_ / (F_ * S_)))
                if out_i >= m_final:
                    break
                m_est = m_final
            last = state["loaded"]
            if last < 0:
                raise StudioError("The decoder produced no frames:\n" + _tail(log_path, 600))

            if mode == "blend":
                if pending:
                    flush()
                lo = max(0, int(math.ceil(p - hwin)))
                hi = min(last, int(math.floor(p + hwin)))
                lo = min(lo, hi)
                if hi > lo:
                    acc = cache[lo].clone()
                    for kk in range(lo + 1, hi + 1):
                        acc += cache[kk]
                    finish_frame(acc / (hi - lo + 1))
                    stats["blend"] += 1
                else:
                    finish_frame(cache[lo], lo)
                    stats["real"] += 1
                evict(lo)
            else:
                if k >= last:      # past the end: hold the last frame
                    k, frac = last, Fraction(0)
                if frac == 0:
                    pending.append(("frame", k))
                    stats["real"] += 1
                elif mode == "rife":
                    if cut_after.get(k):
                        pending.append(("frame", k if frac < Fraction(1, 2) else k + 1))
                        stats["cuts"] += 1
                    else:
                        pending.append(("interp", k, float(frac)))
                        stats["ai"] += 1
                else:   # nearest
                    pending.append(("frame", k if frac < Fraction(1, 2) else k + 1))
                    stats["nearest"] += 1
                n_interp = sum(1 for j in pending if j[0] == "interp")
                if mode != "rife" or n_interp >= batch_size or len(pending) >= 64 or len(cache) > 32:
                    flush()
                    evict(k)
            out_i += 1
            now = time.time()
            if now - last_ui > 0.5:
                last_ui = now
                el = now - t_loop
                rate = out_i / el if el > 0 else 0
                frac_done = out_i / max(1, m_est)
                eta = (m_est - out_i) / rate if rate > 0 else None
                mem = None
                if gi["cuda"]:
                    mem = round(torch.cuda.memory_allocated() / 1024 ** 3, 2)
                ctx.update(progress=p0 + (0.95 - p0) * min(1.0, frac_done), out_frame=out_i, out_total=m_est,
                           fps=round(rate, 2), eta=eta, vram_gb=mem, ai_frames=stats["ai"])
                if frac_done >= next_log:
                    ctx.log(f"Processing {int(frac_done * 100)}%: frame {out_i}/{m_est}, {rate:.1f} fps, "
                            f"ETA {int(eta or 0) // 60}m {int(eta or 0) % 60}s")
                    next_log = (int(frac_done * 10) + 1) / 10
        if pending:
            flush()
        ctx.update(out_frame=out_i, out_total=out_i, ai_frames=stats["ai"], eta=0)
        writer.q.put(None)
        writer.join()
        reader.join(timeout=30)
        n = state["n"] or state["loaded"] + 1
        if reader.error:
            raise StudioError(f"Decoder error: {reader.error}")
        if reader.returncode not in (0, None) and not ctx.cancel_event.is_set():
            raise StudioError("Decoding failed:\n" + _tail(log_path, 800))
        if writer.error or writer.returncode != 0:
            raise StudioError("Encoding failed:\n" + _tail(log_path, 800))
        ctx.check()
        el = time.time() - t_loop
        ctx.log(f"Frames: {n} source -> {out_i} output in {el:.1f}s ({out_i / max(el, 1e-6):.2f} fps). "
                f"AI-interpolated: {stats['ai']}, real: {stats['real']}, blended: {stats['blend']}, "
                f"scene-cut holds: {stats['cuts']}, repeated/nearest: {stats['nearest']}")
        if stats["cuts"]:
            ctx.log(f"{stats['cuts']} frames at scene cuts used the nearest real frame instead of AI blending")

        # ---------------- audio + mux
        audio_tmp = None
        if plan["audio"]:
            ctx.update(stage="Processing audio", progress=0.96)
            audio_tmp = os.path.join(work_dir, "audio.m4a")
            if tm is not None:
                process_audio_smart(src, meta, plan, s, n, tm, smart_segs, audio_tmp, log_path, ctx)
            else:
                process_audio(src, meta, plan, s, n, audio_tmp, log_path, ctx)
        ctx.update(stage="Muxing", progress=0.97)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        mux(video_tmp, audio_tmp, out_path, log_path)

        # ---------------- validate
        ctx.update(stage="Validating", progress=0.98)
        val = validate(out_path, plan, out_i, plan["audio"])
        for c in val["checks"]:
            ctx.log(f"Check {c['name']}: {'OK' if c['ok'] else 'FAILED'} - {c['detail']}")
        total = time.time() - t_start
        ctx.log(f"Done in {total:.1f}s -> {os.path.basename(out_path)} ({val['size_bytes'] / 1e6:.1f} MB)")
        ctx.update(stage="Done", progress=1.0)
        return {"plan": plan, "validation": val, "stats": stats, "source_frames": n, "output_frames": out_i,
                "seconds": round(total, 1), "stab_preset": preset if s.stabilization != "off" else "off"}
    except Cancelled:
        ctx.kill_all()
        _abort_io(reader, writer)
        raise
    except StudioError:
        ctx.kill_all()
        _abort_io(reader, writer)
        if ctx.cancel_event.is_set():     # processes were killed by the cancel request
            raise Cancelled()
        raise
    except Exception as e:
        ctx.kill_all()
        _abort_io(reader, writer)
        if ctx.cancel_event.is_set():
            raise Cancelled()
        tb = traceback.format_exc()
        ctx.log(tb)
        if "CUDA out of memory" in str(e) or e.__class__.__name__ == "OutOfMemoryError":
            raise StudioError("GPU out of memory. Lower the resolution or use RIFE flow scale 0.5.")
        raise StudioError(f"Unexpected error: {e}")
    finally:
        try:
            if _torch is not None and _torch.cuda.is_available():
                _torch.cuda.empty_cache()
        except Exception:
            pass
