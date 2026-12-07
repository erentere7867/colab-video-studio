"""Tests for studio_tools: tracking effects (synthetic tracker + real SAM 2 API with random weights),
caption grouping / ASS / SRT / burn-in. Real model weights (SAM 2.1, Whisper) need Hugging Face access and
are exercised by the notebook self-test on Colab instead."""
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import studio_engine as E  # noqa: E402
import studio_tools as T  # noqa: E402

WORK = os.environ.get("STUDIO_TEST_DIR", "/tmp/studio_tools_tests")
os.makedirs(WORK, exist_ok=True)
R = []


def check(name, ok, detail=""):
    R.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""), flush=True)


def ff(*a):
    r = subprocess.run([E.FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *a], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)


def frames(path, w=None):
    m = E.probe(path)
    w = w or m["width"]
    h = E._even(m["height"] * w / m["width"])
    p = subprocess.run([E.FFMPEG, "-v", "error", "-i", path, "-vf", f"scale={w}:{h}", "-f", "rawvideo", "-pix_fmt",
                        "rgb24", "-"], capture_output=True)
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, h, w, 3).astype(np.int16), m


def red_mask(fr):
    return (fr[..., 0] > 170) & (fr[..., 1] < 90) & (fr[..., 2] < 90)


class ColorTracker:
    """stand-in for SAM 2: segments the red box exactly"""
    def step(self, frame, points=None):
        import torch
        return torch.from_numpy(red_mask(frame.astype(np.int16)))


def make_subject_video(path):
    # red box moving in a big loop over a photo-like texture (no pure black/red in it), with audio
    sys.path.insert(0, HERE)
    import run_tests
    tex = os.path.join(WORK, "tex.png")
    run_tests.make_texture(tex, w=320, h=180, seed=3)
    ff("-loop", "1", "-framerate", "30", "-t", "4", "-i", tex, "-f", "lavfi", "-i", "color=c=red:s=36x36:r=30:d=4",
       "-f", "lavfi", "-i", "sine=f=330:d=4", "-filter_complex",
       "[0:v]format=gray,format=rgb24[bg];[bg][1:v]overlay=x='140+100*sin(t*1.6)':y='70+50*cos(t*1.6)':eval=frame[v]", "-map", "[v]", "-map", "2:a",
       "-c:v", "libx264", "-pix_fmt", "yuv444p", "-crf", "12", "-c:a", "aac", "-t", "4", path)


def main():
    src = os.path.join(WORK, "subject.mp4")
    make_subject_video(src)
    meta = E.probe(src)

    # ------------------------------------------------ tracking effects with the synthetic tracker
    ctx = E.JobContext()
    tr = T.track_video(src, meta, 0.0, [(0.5, 0.5, 1)], "base", 1, ctx, os.path.join(WORK, "w1"),
                       tracker_factory=ColorTracker)
    check("tracker pass: subject found in every frame", sum(1 for p in tr["present"] if p) == tr["n"],
          f"{tr['n']} frames")
    tr2 = T.track_video(src, meta, 0.0, [(0.5, 0.5, 1)], "base", 3, ctx, os.path.join(WORK, "w1b"),
                        tracker_factory=ColorTracker)
    check("stride 3 tracks a third of the frames", sum(1 for p in tr2["present"] if p) == (tr2["n"] + 2) // 3)

    def run(effect, **o):
        out = os.path.join(WORK, f"track_{effect}_{o.get('aspect', o.get('blur_target', ''))}.mp4")
        res = T.render_track(src, meta, tr, dict(effect=effect, **o), out, os.path.join(WORK, "w2"), E.JobContext())
        return out, res

    out, res = run("follow", aspect="9:16", zoom=1.0, smooth=0.2)
    fr, m = frames(out)
    cx = []
    for f in fr:
        mk = red_mask(f)
        if mk.sum() > 20:
            cx.append(np.nonzero(mk)[1].mean() / f.shape[1])
    cx = np.array(cx)
    in_frame = np.mean(np.abs(cx - 0.5) < 0.3) if len(cx) else 0
    check("follow 9:16: portrait output", m["height"] > m["width"] and abs(m["width"] / m["height"] - 9 / 16) < 0.03,
          f"{m['width']}x{m['height']}")
    check("follow 9:16: subject kept in frame", len(cx) >= 0.95 * len(fr) and in_frame > 0.9,
          f"subject visible in {len(cx)}/{len(fr)} frames, {in_frame:.0%} near centre")
    check("follow keeps audio", E.probe(out)["has_audio"])

    out, res = run("lock", zoom=1.0, max_crop=70)
    fr, m = frames(out)
    pos = np.array([np.argwhere(red_mask(f)).mean(0) for f in fr if red_mask(f).sum() > 20])
    src_fr, _ = frames(src)
    src_pos = np.array([np.argwhere(red_mask(f)).mean(0) for f in src_fr if red_mask(f).sum() > 20])
    spread_out, spread_in = pos.std(0).mean(), src_pos.std(0).mean()
    check("lock: subject held still", spread_out < 0.3 * spread_in,
          f"subject position spread {spread_in:.1f}px -> {spread_out:.1f}px")
    dark = float((fr[:, :, :2].mean(-1) < 5).mean())
    check("lock: same size, no black borders", (m["width"], m["height"]) == (320, 180) and dark < 0.02,
          f"dark edge pixels {dark:.2%}")

    for style in ("blur", "pixelate"):
        out, _ = run("blur", blur_target="subject", blur_style=style, strength=1.5)
        fr, _ = frames(out)
        # around the subject the picture must change a lot; far from it, nothing may change
        near, far = [], []
        for f, g in zip(fr, src_fr):
            mk = red_mask(g)
            if mk.sum() < 20:
                continue
            ys, xs = np.nonzero(mk)
            y0, y1, x0, x1 = max(0, ys.min() - 4), ys.max() + 5, max(0, xs.min() - 4), xs.max() + 5
            d = np.abs(f.astype(float) - g)
            near.append(d[y0:y1, x0:x1].mean())
            far_mask = np.ones(mk.shape, bool)
            far_mask[max(0, y0 - 20):y1 + 20, max(0, x0 - 20):x1 + 20] = False
            far.append(d[far_mask].mean())
        need = 25 if style == "blur" else 10   # pixelating a solid square only changes its edges
        check(f"blur subject ({style}): subject hidden, rest untouched", np.mean(near) > need and np.mean(far) < 3,
              f"change near subject {np.mean(near):.1f}, elsewhere {np.mean(far):.1f}")

    out, _ = run("blur", blur_target="background", strength=1.0)
    fr, _ = frames(out)
    def texture(a):
        g = a.mean(-1)
        return np.abs(np.diff(g, axis=2)).mean()
    check("blur background: background softened", texture(fr) < 0.6 * texture(src_fr),
          f"texture {texture(src_fr):.1f} -> {texture(fr):.1f}")

    out, _ = run("label", text="Ali", color="#FF8A3D", size=1.0)
    fr, _ = frames(out)
    orange = ((fr[..., 0] > 200) & (fr[..., 1] > 100) & (fr[..., 1] < 170) & (fr[..., 2] < 100))
    hits = 0
    for f, o in zip(fr, orange):
        mk = red_mask(f)
        if mk.sum() < 20 or o.sum() < 30:
            continue
        if np.argwhere(o)[:, 0].mean() < np.argwhere(mk)[:, 0].mean():
            hits += 1
    check("label follows above the subject", hits > 0.8 * len(fr), f"{hits}/{len(fr)} frames")

    if "--real" in sys.argv:
        # ------------------------------------------------ REAL models (Colab self-test; needs Hugging Face)
        try:
            ctx = E.JobContext()
            fr0, _ = frames(src)
            ys, xs = np.nonzero(red_mask(fr0[0]))
            tap = [(xs.mean() / fr0.shape[2], ys.mean() / fr0.shape[1], 1)]
            t0 = time.time()
            trr = T.track_video(src, meta, 0.0, tap, "base", 1, ctx, os.path.join(WORK, "wr"))
            ious = []
            for i, f in enumerate(fr0):
                if trr["masks"][i] is None:
                    ious.append(0.0)
                    continue
                mh, mw = trr["mask_size"]
                pm = np.unpackbits(trr["masks"][i], axis=1)[:, :mw].astype(bool)
                gt = red_mask(f)
                gt = np.array(__import__("PIL.Image", fromlist=["Image"]).fromarray(gt.astype(np.uint8) * 255)
                              .resize((mw, mh))) > 127
                ious.append((pm & gt).sum() / max(1, (pm | gt).sum()))
            check("REAL SAM 2.1 tracks the subject", np.mean(ious) > 0.6,
                  f"mean IoU {np.mean(ious):.2f} over {len(ious)} frames, {len(ious) / (time.time() - t0):.1f} fps")
        except Exception as e:
            check("REAL SAM 2.1 tracks the subject", False, repr(e)[:300])
        try:
            t0 = time.time()
            tr = T.transcribe(src, "large-v3-turbo", "en", E.JobContext())
            check("REAL Whisper large-v3-turbo loads and runs", isinstance(tr["words"], list),
                  f"{len(tr['words'])} words from a test tone, {time.time() - t0:.1f}s incl. download")
        except Exception as e:
            check("REAL Whisper large-v3-turbo loads and runs", False, repr(e)[:300])

    if "--real" not in sys.argv:   # random-weights API check (CPU); on Colab the real model is used instead
        # ------------------------------------------------ real SAM 2 video API (random weights) + memory bound
        try:
            import torch
            from transformers import Sam2VideoConfig, Sam2VideoModel, Sam2VideoProcessor
            from transformers import Sam2ImageProcessorFast, Sam2VideoVideoProcessor
            cfg = Sam2VideoConfig()
            model = Sam2VideoModel(cfg).eval()
            proc = Sam2VideoProcessor(image_processor=Sam2ImageProcessorFast(), video_processor=Sam2VideoVideoProcessor())
            trk = T.StreamingTracker(model, proc, "cpu", torch.float32)
            trk.KEEP = 4
            fr, _ = frames(src)
            t0 = time.time()
            for i in range(8):
                mk = trk.step(fr[i].astype(np.uint8), [(0.5, 0.5, 1)] if i == 0 else None)
            sess = trk.session
            nc = len(sess.output_dict_per_obj[0]["non_cond_frame_outputs"])
            check("SAM 2 streaming API runs (random weights)", tuple(mk.shape) == (180, 320),
                  f"mask {tuple(mk.shape)}, {time.time() - t0:.1f}s for 8 frames")
            check("SAM 2 memory stays bounded", len(sess.processed_frames) <= trk.KEEP + 2 and nc <= trk.KEEP + 1,
                  f"stored frames {len(sess.processed_frames)}, stored outputs {nc}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            check("SAM 2 streaming API runs (random weights)", False, repr(e)[:300])

    # ------------------------------------------------ captions
    words = [{"w": w, "s": 0.3 + i * 0.35, "e": 0.3 + i * 0.35 + 0.3}
             for i, w in enumerate("Merhaba bugün sizlere çok güzel bir yer göstereceğim. Hadi başlayalım!".split())]
    groups = T.group_words(words, max_words=3, max_chars=22)
    check("caption groups: max 3 words, break at sentence end",
          all(len(g["words"]) <= 3 for g in groups) and any(g["text"].endswith("göstereceğim.") for g in groups),
          " | ".join(g["text"] for g in groups))
    edited = T.apply_edits(groups, [g["text"] for g in groups[:-1]] + ["Hadi gidelim, başlıyoruz!"])
    check("caption edit keeps timing range", abs(edited[-1]["words"][-1]["e"] - groups[-1]["words"][-1]["e"]) < 1e-6
          and edited[-1]["text"] == "Hadi gidelim, başlıyoruz!")
    T.ensure_fonts()
    check("caption fonts available", all(os.path.isfile(T.font_path(n)) for n in T.FONTS),
          ", ".join(os.path.basename(T.font_path(n)) for n in T.FONTS))
    for style in T.CAPTION_STYLES:
        ass = T.build_ass(words, 1080, 1920, style=style)
        n_ev = ass.count("Dialogue:")
        out = os.path.join(WORK, f"cap_{style}.mp4")
        vid = os.path.join(WORK, "vert.mp4")
        if not os.path.isfile(vid):
            ff("-f", "lavfi", "-i", "color=c=0x305070:s=540x960:r=30:d=4", "-f", "lavfi", "-i", "sine=d=4",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", vid)
        vm = E.probe(vid)
        T.burn_captions(vid, vm, T.build_ass(words, vm["width"], vm["height"], style=style), out,
                        os.path.join(WORK, "w3_" + style), E.JobContext())
        fr, _ = frames(out)
        at = int(1.2 * 30)
        bright = (fr[at].mean(-1) > 200).mean()
        check(f"captions '{style}': burned in", bright > 0.0005 and E.probe(out)["has_audio"],
              f"{n_ev} events, text pixels {bright:.2%} at 1s")
    # active-word highlight: at the time of word 2 the highlight colour must be present
    out = os.path.join(WORK, "cap_pop.mp4")
    fr, _ = frames(out)
    t = int((words[1]["s"] + 0.15) * 30)
    yellow = ((fr[t][..., 0] > 200) & (fr[t][..., 1] > 190) & (fr[t][..., 2] < 140)).mean()
    check("pop style highlights the spoken word", yellow > 0.0005, f"highlight pixels {yellow:.3%}")
    srt = T.build_srt(words)
    check("SRT export", srt.startswith("1\n00:00:00,300 --> ") and "-->" in srt, srt.splitlines()[1])
    try:
        import faster_whisper  # noqa: F401
        check("faster-whisper importable", True)
    except Exception as e:
        check("faster-whisper importable", False, repr(e))
    print(f"\n{sum(r[1] for r in R)}/{len(R)} passed")
    return 0 if all(r[1] for r in R) else 1


if __name__ == "__main__":
    sys.exit(main())
