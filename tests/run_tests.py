"""
End-to-end tests for the Cloud Video Studio engine using synthetic FFmpeg videos.

Every case runs the real pipeline (decode -> stabilise -> RIFE/blend -> upscale -> encode -> audio -> mux)
and verifies the result independently with ffprobe plus signal-level checks:
  * frame count / fps / resolution / duration
  * A/V sync: white flash frames and 1 kHz beeps are generated at the same instants;
    after processing, flash times (from video brightness) are compared with beep times (from audio)
  * stabilisation: residual jitter (phase correlation) before vs after
  * scene cuts: no AI blending across a hard cut
Usage:  python run_tests.py [--quick] [--only name1,name2]
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import studio_engine as E  # noqa: E402

WORK = os.environ.get("STUDIO_TEST_DIR", "/tmp/studio_tests")
os.makedirs(WORK, exist_ok=True)


def ff(*args):
    r = subprocess.run([E.FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)


# ------------------------------------------------------------------ synthetic sources
def make_sync_video(path, w=320, h=180, fps=30, dur=4, audio=True, rate="30"):
    """Grey background, a red box moving smoothly, a full white flash frame at every whole second,
    and a 1 kHz 30 ms beep starting at every whole second."""
    vf = (f"drawbox=x='mod(t*120,{w - 40})':y={h // 2 - 20}:w=40:h=40:color=red:t=fill,"
          f"drawbox=x=0:y=0:w={w}:h={h}:color=white:t=fill:enable='lt(mod(n,{fps}),1)'")
    args = ["-f", "lavfi", "-i", f"color=c=0x404040:s={w}x{h}:r={rate}:d={dur}"]
    if audio:
        args += ["-f", "lavfi", "-i",
                 f"aevalsrc='if(lt(mod(t,1),0.03),0.8*sin(2*PI*1000*t),0)':s=48000:d={dur}"]
    args += ["-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "30"]
    if audio:
        args += ["-c:a", "aac", "-b:a", "128k"]
    ff(*args, path)


def make_texture(path, w=640, h=360, seed=1):
    """Photo-like multi-scale texture (vidstab needs texture, like real footage)."""
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    for sc, amp in ((4, 1.0), (16, 0.6), (64, 0.35)):
        n = rng.random((h // sc + 2, w // sc + 2, 3)).astype(np.float32)
        img += amp * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    img = (img - img.min()) / (img.max() - img.min())
    for _ in range(40):  # some hard-edged objects
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        col = tuple(float(c) for c in rng.random(3))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 60)), y + int(rng.integers(10, 60))), col, -1)
    cv2.imwrite(path, (img * 255).astype(np.uint8))


def make_smart_video(path, w=320, h=180, fps=30, dur=12, a0=4, a1=8):
    """Idle (static, quiet) - active (moving box, flash + beep every second) - idle."""
    act = f"between(t,{a0},{a1 - 0.001})"
    vf = (f"drawbox=x='if({act},mod((t-{a0})*150,{w - 40}),10)':y={h // 2 - 20}:w=40:h=40:color=red:t=fill,"
          f"drawbox=x=0:y=0:w={w}:h={h}:color=white:t=fill:enable='{act}*lt(mod(n,{fps}),1)'")
    aud = f"aevalsrc='if({act}*lt(mod(t,1),0.03),0.8*sin(2*PI*1000*t),0.001*sin(2*PI*50*t))':s=48000:d={dur}"
    ff("-f", "lavfi", "-i", f"color=c=0x404040:s={w}x{h}:r={fps}:d={dur}", "-f", "lavfi", "-i", aud,
       "-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "30", "-c:a", "aac", "-b:a", "128k", path)


def smart_check(src_path, idle_speed, a0=4, a1=8, dur=12):
    def f(out, res):
        if src_path not in _BASE:
            _BASE[src_path] = float(np.median(av_offsets(src_path)[2]))
        T = res["plan"]["target_fps"]
        ft, bt, offs = av_offsets(out)
        err = [o - _BASE[src_path] for o in offs]
        worst = max((abs(e) for e in err), default=99)
        d = np.diff(ft)
        m = E.probe(out)
        # expected: active part at 1x, idle parts at idle_speed (ramps change this slightly)
        exp = (a1 - a0) + (dur - (a1 - a0)) / idle_speed
        return [{"name": "A/V sync in active part", "ok": bool(offs) and worst <= 1 / T + 0.012,
                 "detail": f"{len(ft)} flashes, worst error {worst * 1000:.1f} ms"},
                {"name": "active part plays at 1x", "ok": len(d) >= 2 and abs(float(np.median(d)) - 1.0) < 0.05,
                 "detail": f"flash spacing {float(np.median(d)) if len(d) else 0:.3f}s"},
                {"name": "idle parts sped up", "ok": abs(m["duration"] - exp) < 0.6,
                 "detail": f"output {m['duration']:.2f}s vs ~{exp:.2f}s expected"}]
    return f


def make_shaky_video(path, w=320, h=180, fps=30, dur=4):
    """Static textured scene filmed with simulated handheld shake (+-~3% of width, 2-8 Hz)."""
    still = os.path.join(WORK, "texture.png")
    make_texture(still)
    crop = (f"crop={w}:{h}:x='160+6*sin(n*0.9)+3*sin(n*2.3)+2*sin(n*4.1)':"
            f"y='90+5*sin(n*1.7)+2.5*cos(n*3.1)'")
    ff("-loop", "1", "-framerate", str(fps), "-t", str(dur), "-i", still, "-vf", crop,
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", path)


def make_shaky_rot_video(path, w=320, h=180, fps=30, dur=4):
    """Handheld shake with rotation as well as translation."""
    still = os.path.join(WORK, "texture.png")
    if not os.path.isfile(still):
        make_texture(still)
    vf = ("rotate='0.02*sin(n*1.1)+0.012*sin(n*2.9)':ow=640:oh=360:c=black,"
          f"crop={w}:{h}:x='160+5*sin(n*0.9)+3*sin(n*2.3)':y='90+4*sin(n*1.7)'")
    ff("-loop", "1", "-framerate", str(fps), "-t", str(dur), "-i", still, "-vf", vf,
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", path)


def make_cut_video(path, w=320, h=180, fps=30):
    a = os.path.join(WORK, "cut_a.mp4")
    b = os.path.join(WORK, "cut_b.mp4")
    ff("-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r={fps}:d=1.5", "-c:v", "libx264", "-pix_fmt", "yuv420p", a)
    ff("-f", "lavfi", "-i", f"mandelbrot=s={w}x{h}:r={fps}", "-t", "1.5", "-c:v", "libx264", "-pix_fmt",
       "yuv420p", b)
    ff("-i", a, "-i", b, "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", path)


def make_hdr_video(path, w=320, h=180, fps=30, dur=2):
    ff("-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r={fps}:d={dur}", "-f", "lavfi", "-i",
       f"sine=f=440:d={dur}", "-c:v", "libx265", "-pix_fmt", "yuv420p10le",
       "-x265-params", "log-level=error", "-color_primaries", "bt2020", "-color_trc", "arib-std-b67",
       "-colorspace", "bt2020nc", "-c:a", "aac", "-tag:v", "hvc1", path)


def make_rotated_video(path):
    base = os.path.join(WORK, "rot_base.mp4")
    ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", base)
    ff("-display_rotation", "90", "-i", base, "-c", "copy", path)


def make_vfr_video(path):
    # timestamps jitter around 30 fps (like phones) -> engine must resample to a clean grid
    ff("-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=3",
       "-vf", "setpts='N/30/TB+if(eq(mod(N,7),3),0.012/TB,0)'", "-fps_mode", "vfr",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-video_track_timescale", "90000", path)


# ------------------------------------------------------------------ measurements
def read_gray(path, w=64):
    m = E.probe(path)
    h = E._even(m["height"] * w / m["width"])
    p = subprocess.run([E.FFMPEG, "-v", "error", "-i", path, "-vf", f"scale={w}:{h},format=gray",
                        "-f", "rawvideo", "-"], capture_output=True)
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, h, w).astype(np.float32), m


def flash_times(path):
    frames, m = read_gray(path)
    b = frames.mean((1, 2))
    fps = m["fps"]
    bright = b > (b.min() + 0.5 * (b.max() - b.min()))
    times, i = [], 0
    while i < len(b):
        if bright[i]:
            j = i
            while j + 1 < len(b) and bright[j + 1]:
                j += 1
            idx = np.arange(i, j + 1)
            wts = b[idx] - b.min()
            times.append(float((idx * wts).sum() / wts.sum()) / fps)
            i = j + 1
        else:
            i += 1
    return times


def beep_times(path):
    p = subprocess.run([E.FFMPEG, "-v", "error", "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", "48000",
                        "-f", "f32le", "-"], capture_output=True)
    x = np.abs(np.frombuffer(p.stdout, np.float32))
    if not len(x):
        return []
    env = np.convolve(x, np.ones(96) / 96, mode="same")
    on = env > 0.1 * env.max()
    times, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            times.append(((i + j) / 2) / 48000.0)
            i = j + 1
        else:
            i += 1
    return times


def av_offsets(path):
    ft, bt = flash_times(path), beep_times(path)
    offs = []
    for f in ft:
        if bt:
            nb = min(bt, key=lambda b: abs(b - f))
            offs.append(nb - f)
    return ft, bt, offs


def jitter(path):
    m = E.probe(path)
    plan = {"trim_start": 0, "trim_end": m["duration"], "src_fps_frac": m["fps_frac"], "src_fps": m["fps"]}
    return E.analyze_shake(path, m, plan)["jitter_pct"]


# ------------------------------------------------------------------ runner
RESULTS = []


def run_case(name, src, settings, checks=None, expect=None):
    t0 = time.time()
    rec = {"name": name, "settings": settings}
    try:
        meta = E.probe(src)
        s = E.Settings.from_dict(settings)
        out = os.path.join(WORK, "out", f"{name}.mp4")
        ctx = E.JobContext()
        res = E.run_job(src, meta, s, os.path.join(WORK, "work", name), out, ctx)
        res["settings_audio"] = s.audio
        val = res["validation"]
        rec.update(ok=val["ok"], validation=val["checks"], stats=res["stats"], plan={
            k: res["plan"][k] for k in ("temporal", "out_frames", "ai_frames", "width", "height", "encoder",
                                        "target_fps", "speed", "upscale_first", "high_bit")},
            output_frames=res["output_frames"], source_frames=res["source_frames"])
        if expect:
            for k, v in expect.items():
                got = {"frames": res["output_frames"], "width": val.get("checks") and res["plan"]["width"],
                       "height": res["plan"]["height"]}.get(k)
                okk = got == v
                rec.setdefault("extra", []).append({"name": f"expected {k}", "ok": okk, "detail": f"{got} vs {v}"})
                rec["ok"] = rec["ok"] and okk
        if checks:
            for c in checks(out, res):
                rec.setdefault("extra", []).append(c)
                rec["ok"] = rec["ok"] and c["ok"]
        rec["out"] = out
    except Exception as e:
        rec.update(ok=False, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-2000:])
    rec["seconds"] = round(time.time() - t0, 1)
    RESULTS.append(rec)
    status = "PASS" if rec.get("ok") else "FAIL"
    print(f"[{status}] {name} ({rec['seconds']}s)", flush=True)
    for c in rec.get("validation", []) + rec.get("extra", []):
        print(f"     {'ok ' if c['ok'] else 'BAD'} {c['name']}: {c['detail']}")
    if "error" in rec:
        print("     ERROR", rec["error"])
        print(rec.get("tb", ""))
    return rec


_BASE = {}
SRC = "__SRC__"


def sync_check(src_path, max_extra=0.006):
    """Offset beep-vs-flash in the output must equal the source's own offset (scaled by speed)
    within one output frame + a few ms."""
    if src_path == SRC:     # resolved per case to the case's source file
        g = lambda real: sync_check(real, max_extra)  # noqa: E731
        g._needs_src = True
        return g
    def f(out, res):
        if src_path not in _BASE:
            _BASE[src_path] = float(np.median(av_offsets(src_path)[2]))
        T = res["plan"]["target_fps"]
        S = res["plan"]["speed"]
        base = _BASE[src_path] / S
        ft, bt, offs = av_offsets(out)
        err = [o - base for o in offs]
        worst = max((abs(e) for e in err), default=99)
        tol = 1.0 / T + max_extra
        exp_flashes = int(round(res["plan"]["out_duration"] * S))
        return [{"name": "A/V sync (flash vs beep)", "ok": bool(offs) and worst <= tol,
                 "detail": f"{len(ft)} flashes, {len(bt)} beeps, worst error {worst * 1000:.1f} ms vs source "
                           f"(tolerance {tol * 1000:.1f} ms = 1 frame + {max_extra * 1000:.0f} ms)"},
                {"name": "flash count", "ok": len(ft) >= max(1, exp_flashes - 1),
                 "detail": f"{len(ft)} (source seconds ~{exp_flashes})"}]
    return f


def flash_spacing_check(speed):
    def f(out, res):
        ft = flash_times(out)
        d = np.diff(ft)
        ok = len(d) > 0 and abs(float(np.median(d)) - 1.0 / speed) < 1.5 / res["plan"]["target_fps"]
        return [{"name": "flash spacing = 1s/speed", "ok": bool(ok),
                 "detail": f"median {float(np.median(d)) if len(d) else 0:.4f}s vs {1 / speed:.4f}s"}]
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--colab", action="store_true", help="core cases for the notebook self-test")
    ap.add_argument("--bench", action="store_true", help="1080p/4K speed benchmark (GPU)")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    only = set(x for x in a.only.split(",") if x)
    caps = E.detect_caps(force=True)
    print("ffmpeg:", caps["ffmpeg_version"])
    print("GPU:", json.dumps(caps["gpu"]))
    print("vidstab:", caps["vidstab"], "nvenc:", caps["h264_nvenc"], "models:", caps["models"])

    src = {}
    src["sync"] = os.path.join(WORK, "sync30.mp4")
    src["noaudio"] = os.path.join(WORK, "noaudio30.mp4")
    src["shaky"] = os.path.join(WORK, "shaky30.mp4")
    src["shakyrot"] = os.path.join(WORK, "shakyrot30.mp4")
    src["smart"] = os.path.join(WORK, "smart30.mp4")
    src["cut"] = os.path.join(WORK, "cut30.mp4")
    src["hdr"] = os.path.join(WORK, "hdr10.mp4")
    src["rot"] = os.path.join(WORK, "rotated.mp4")
    src["vfr"] = os.path.join(WORK, "vfr.mp4")
    src["sync60"] = os.path.join(WORK, "sync60.mp4")
    src["tiny"] = os.path.join(WORK, "tiny.mp4")
    makers = [("sync", lambda p: make_sync_video(p)), ("noaudio", lambda p: make_sync_video(p, audio=False, dur=3)),
              ("sync60", lambda p: make_sync_video(p, fps=60, rate="60", dur=3)),
              ("tiny", lambda p: make_sync_video(p, w=160, h=90, dur=2)), ("shaky", make_shaky_video),
              ("shakyrot", make_shaky_rot_video), ("smart", make_smart_video),
              ("cut", make_cut_video), ("hdr", make_hdr_video), ("rot", make_rotated_video), ("vfr", make_vfr_video)]
    skipped = set()
    for key, fn in makers:
        try:
            fn(src[key])
        except Exception as e:  # e.g. old ffmpeg without -display_rotation / -fps_mode
            skipped.add(key)
            print(f"(skipping tests that need the '{key}' source: {str(e).strip()[:120]})")
    if a.bench:
        src["bench"] = os.path.join(WORK, "bench1080.mp4")
        ff("-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=3", "-f", "lavfi", "-i", "sine=f=440:d=3",
           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", src["bench"])

    cases = [
        ("30to60", src["sync"], {"speed": 1, "fps": 60}, [sync_check(SRC), flash_spacing_check(1)], {"frames": 240}),
        ("30to120", src["sync"], {"speed": 1, "fps": 120}, [sync_check(SRC)], {"frames": 480}),
        ("60to120", src["sync60"], {"speed": 1, "fps": 120}, [sync_check(SRC)], {"frames": 360}),
        ("2x_60fps", src["sync"], {"speed": 2, "fps": 60}, [sync_check(SRC), flash_spacing_check(2)], {"frames": 120}),
        ("2x_120fps", src["sync"], {"speed": 2, "fps": 120}, [sync_check(SRC), flash_spacing_check(2)], {"frames": 240}),
        ("4x_120fps", src["sync"], {"speed": 4, "fps": 120}, [sync_check(SRC), flash_spacing_check(4)], {"frames": 120}),
        ("1.5x_60fps", src["sync"], {"speed": 1.5, "fps": 60}, [sync_check(SRC), flash_spacing_check(1.5)], {"frames": 160}),
        ("0.5x_60fps_slowmo", src["sync"], {"speed": 0.5, "fps": 60}, [sync_check(SRC)], {"frames": 480}),
        ("8x_30fps_motionblur", src["sync"], {"speed": 8, "fps": 30, "motion_blur": True}, None, {"frames": 15}),
        ("2x_30fps_tape_audio", src["sync"], {"speed": 2, "fps": 30, "audio": "tape", "motion_blur": False},
         [sync_check(SRC)], {"frames": 60}),
        ("4x_30fps_no_blur", src["sync"], {"speed": 4, "fps": 30, "motion_blur": False}, None, {"frames": 30}),
        ("noaudio_2x_60", src["noaudio"], {"speed": 2, "fps": 60}, None, {"frames": 90}),
        ("mute_audio", src["sync"], {"speed": 1, "fps": 60, "audio": "mute"}, None, {"frames": 240}),
        ("trim_1to3s", src["sync"], {"speed": 1, "fps": 60, "trim_start": 1.0, "trim_end": 3.0},
         [sync_check(SRC)], {"frames": 120}),
        ("stab_off", src["shaky"], {"stabilization": "off", "fps": "source"}, None, None),
        ("stab_medium", src["shaky"], {"stabilization": "medium", "fps": "source"}, None, None),
        ("stab_strong_2x_60", src["shaky"], {"stabilization": "strong", "speed": 2, "fps": 60}, None, {"frames": 120}),
        ("stab_auto", src["shaky"], {"stabilization": "auto", "fps": "source"}, None, None),
        ("stab_classic_vidstab", src["shaky"], {"stabilization": "medium", "fps": "source", "stab_engine": "vidstab"},
         None, None),
        ("stab_rotation_medium", src["shakyrot"], {"stabilization": "medium", "fps": "source"}, None, None),
        ("stab_tripod", src["shaky"], {"stabilization": "medium", "stab_tripod": True, "fps": "source"}, None, None),
        ("stab_adaptive", src["shaky"], {"stabilization": "strong", "stab_border": "adaptive", "fps": "source"},
         None, None),
        ("stab_keep_borders", src["shaky"], {"stabilization": "medium", "stab_border": "keep", "fps": "source"},
         None, None),
        ("stab_8x_60fps_blur", src["shaky"], {"stabilization": "medium", "speed": 8, "fps": 60}, None, {"frames": 30}),
        ("scene_cut_30to120", src["cut"], {"fps": 120}, None, None),
        ("hdr10_keep_60", src["hdr"], {"fps": 60}, None, {"frames": 120}),
        ("rotated_portrait_60", src["rot"], {"fps": 60}, None, {"width": 180, "height": 320}),
        ("vfr_to_60", src["vfr"], {"fps": 60}, None, None),
        ("upscale_720_general_2x_60", src["tiny"], {"resolution": "720", "speed": 2, "fps": 60, "ai_detail": 0.8},
         [sync_check(SRC, 0.02)], {"frames": 60, "width": 1280, "height": 720}),
        ("upscale_720_lanczos", src["tiny"], {"resolution": "720", "fps": 30, "upscale_ai": False}, None,
         {"width": 1280, "height": 720}),
        ("upscale_x4plus_60_hevc", src["tiny"], {"resolution": "720", "fps": 60, "upscale_model": "x4plus",
                                                 "codec": "hevc"}, None, {"width": 1280, "height": 720}),
        ("downscale_denoise_sharpen", src["sync"], {"resolution": "720", "fps": 30, "denoise": "medium",
                                                     "sharpen": 0.6}, None, None),
        ("custom_fps_47.952_speed_1.25", src["sync"], {"speed": 1.25, "fps": 47.952}, [sync_check(SRC)], None),
        ("rife_4.26", src["sync"], {"fps": 60, "rife_model": "4.26"}, None, {"frames": 240}),
        ("smart_audio_8x_30fps", src["smart"], {"speed_mode": "smart", "smart_detect": "audio", "fps": 30,
                                                "smart_idle_speed": 8, "smart_mute_above": 0},
         [lambda out, res: smart_check(src["smart"], 8)(out, res)], None),
        ("smart_action_6x_60fps", src["smart"], {"speed_mode": "smart", "smart_detect": "action", "fps": 60,
                                                 "smart_idle_speed": 6, "stabilization": "light"},
         [lambda out, res: smart_check(src["smart"], 6)(out, res)[1:]], None),
        ("smart_audio_action_tape", src["smart"], {"speed_mode": "smart", "smart_detect": "audio_action", "fps": 30,
                                                   "smart_idle_speed": 4, "audio": "tape", "smart_mute_above": 0},
         [lambda out, res: smart_check(src["smart"], 4)(out, res)], None),
    ]
    if a.quick:
        cases = [c for c in cases if c[0] in ("30to60", "2x_60fps", "stab_medium", "noaudio_2x_60")]
    if a.colab:   # self-test run inside the notebook: core timing/sync/stabilisation/upscale cases
        keep = {"30to60", "30to120", "60to120", "2x_60fps", "2x_120fps", "4x_120fps", "0.5x_60fps_slowmo",
                "8x_30fps_motionblur", "noaudio_2x_60", "stab_off", "stab_medium", "stab_rotation_medium",
                "stab_8x_60fps_blur", "scene_cut_30to120", "smart_audio_8x_30fps",
                "hdr10_keep_60", "upscale_720_general_2x_60", "custom_fps_47.952_speed_1.25"}
        cases = [c for c in cases if c[0] in keep]
    if a.bench:
        cases = [("bench_1080p_30to60", src["bench"], {"fps": 60}, None, {"frames": 180}),
                 ("bench_1080p_2x_120fps", src["bench"], {"speed": 2, "fps": 120}, None, {"frames": 180}),
                 ("bench_1080p_30to120", src["bench"], {"fps": 120}, None, {"frames": 360}),
                 ("bench_1080p_to_4K_60", src["bench"], {"fps": 60, "resolution": "2160", "trim_end": 1.0},
                  None, {"frames": 60})]
    cases = [c for c in cases if not any(src.get(k) == c[1] for k in skipped)]
    for name, s_, st, chk, exp in cases:
        chk = [c(s_) if getattr(c, "_needs_src", False) else c for c in (chk or [])]
        if only and name not in only:
            continue

        def combined(out, res, chk=chk):
            r = []
            for c in (chk or []):
                r += c(out, res)
            return r
        run_case(name, s_, st, combined, exp)

    for r in RESULTS:
        if r["name"].startswith("bench_") and "seconds" in r and r.get("output_frames"):
            print(f"BENCH {r['name']}: {r['output_frames']} frames in {r['seconds']}s "
                  f"= {r['output_frames'] / r['seconds']:.1f} output fps (whole pipeline incl. encode)")
    # stabilisation effectiveness + borders (every stabilised output)
    names = {r["name"] for r in RESULTS}
    if "stab_off" in names:
        try:
            j_in = jitter(src["shaky"])
            j_rot_in = jitter(src["shakyrot"]) if "shakyrot" not in skipped else None
            for nm, limit in (("stab_medium", 0.25), ("stab_classic_vidstab", 0.25), ("stab_rotation_medium", 0.35),
                              ("stab_tripod", 0.25), ("stab_adaptive", 0.25), ("stab_keep_borders", 0.25),
                              ("stab_strong_2x_60", 0.3), ("stab_auto", 0.3)):
                pth = os.path.join(WORK, "out", f"{nm}.mp4")
                if nm not in names or not os.path.isfile(pth):
                    continue
                ref = j_rot_in if nm == "stab_rotation_medium" else j_in
                j = jitter(pth)
                fr, _ = read_gray(pth, w=320)
                edge = float(np.concatenate([fr[:, :, :3].ravel(), fr[:, :, -3:].ravel(),
                                             fr[:, :3, :].ravel(), fr[:, -3:, :].ravel()]).mean())
                dark = float((np.concatenate([fr[:, :, :2].ravel(), fr[:, :, -2:].ravel()]) < 8).mean())
                ok = j < limit * ref and dark < 0.01
                RESULTS.append({"name": f"{nm}: jitter + borders", "ok": ok,
                                "detail": f"jitter {ref:.3f}% -> {j:.3f}% of width (must be < {limit * 100:.0f}% of input); "
                                          f"edge brightness {edge:.0f}, black edge pixels {dark * 100:.2f}%"})
                print(("[PASS] " if ok else "[FAIL] ") + RESULTS[-1]["name"] + ": " + RESULTS[-1]["detail"])
        except Exception as e:
            RESULTS.append({"name": "stabilisation measurement", "ok": False, "detail": repr(e)})
            print("stab measurement failed", e)

    for r in RESULTS:
        if r["name"] == "scene_cut_30to120" and "stats" in r:
            ok = r["stats"]["cuts"] >= 2
            r["ok"] = r["ok"] and ok
            print(("[PASS] " if ok else "[FAIL] ") + f"scene cut handled: {r['stats']['cuts']} hold frames at the cut")
        if r["name"] == "hdr10_keep_60" and "out" in r:
            m = E.probe(r["out"])
            ok = m["bit_depth"] == 10 and m["color_transfer"] == "arib-std-b67" and m["codec"] == "hevc"
            r["ok"] = r["ok"] and ok
            print(("[PASS] " if ok else "[FAIL] ") + f"HDR kept: {m['codec']} {m['pix_fmt']} {m['color_transfer']}")

    passed = sum(1 for r in RESULTS if r.get("ok"))
    print(f"\n{passed}/{len(RESULTS)} passed")
    with open(os.path.join(WORK, "results.json"), "w") as f:
        json.dump({"caps": {k: v for k, v in caps.items() if k != "models"}, "results": RESULTS}, f, indent=1,
                  default=str)
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
