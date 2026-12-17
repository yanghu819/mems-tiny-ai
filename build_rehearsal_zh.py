#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chinese follow-along rehearsal video for EST4800 MEMS (95% AI / 5% MEMS)."""
import asyncio, os, re, subprocess, wave, sys
import numpy as np
import edge_tts
from pptx import Presentation
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
PPTX = os.path.join(HERE, "20251203376_EST4800_AI_in_MEMS_Sensor_中文版.pptx")
SLD = os.path.join(HERE, "slides")
WORK = os.path.join(HERE, "rehearsal_zh"); os.makedirs(WORK, exist_ok=True)
OUT = os.path.join(HERE, "MEMS_AI_汇报跟读视频_中文版.mp4")
SRT_OUT = os.path.join(HERE, "MEMS_AI_汇报跟读字幕_中文.srt")
VOICE, RATE, SR = "zh-CN-YunxiNeural", "-4%", 48000
GAP, SLIDE_GAP = 0.55, 1.1

sys.path.insert(0, HERE)
from script_zh import GIST, ZH

FONT_EN = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
FONT_ZH = "/System/Library/Fonts/Hiragino Sans GB.ttc"


def split_sentences(t):
    return [x.strip() for x in re.findall(r"[^。]+。?", t.strip()) if x.strip()]


async def tts(text, path, sem):
    if os.path.exists(path) and os.path.getsize(path) > 800:
        return
    async with sem:
        for k in range(5):
            try:
                await edge_tts.Communicate(text, VOICE, rate=RATE).save(path)
                return
            except Exception:
                await asyncio.sleep(1.5 * (k + 1))
        raise RuntimeError(path)


def pcm(path):
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"]
    )
    a = np.frombuffer(raw, dtype=np.float32).copy()
    nz = np.where(np.abs(a) > 0.004)[0]
    if len(nz):
        a = a[max(0, nz[0] - int(0.04 * SR)): nz[-1] + int(0.08 * SR)]
    return a


def wrap(d, text, f, w):
    out, cur = [], ""
    for ch in text:
        if d.textlength(cur + ch, font=f) <= w or not cur:
            cur += ch
        else:
            out.append(cur)
            cur = ch
    out.append(cur)
    return out


def frame(slide_idx, n_slides, sent, nxt, si, ns, gist):
    img = Image.new("RGB", (1920, 1080), (12, 16, 24))
    s = Image.open(os.path.join(SLD, f"slide{slide_idx:02d}.png")).convert("RGB").resize((1504, 846), Image.Resampling.LANCZOS)
    img.paste(s, (208, 8))
    d = ImageDraw.Draw(img)
    fz = ImageFont.truetype(FONT_ZH, 24, index=2)
    fz_s = ImageFont.truetype(FONT_ZH, 22, index=0)
    fe = ImageFont.truetype(FONT_ZH, 36, index=2)
    fn = ImageFont.truetype(FONT_ZH, 22, index=0)
    # Left rail: slide counter & progress dots
    d.text((40, 30), "第", font=fz, fill=(147, 197, 253))
    d.text((40, 64), f"{slide_idx}", font=ImageFont.truetype(FONT_EN, 64), fill=(255, 255, 255))
    d.text((40, 140), f"/ {n_slides} 页", font=fz, fill=(147, 197, 253))
    d.text((40, 200), f"第 {si}/{ns} 句", font=fz_s, fill=(203, 213, 225))
    step = min(44, int(560 / max(1, n_slides)))
    for k in range(n_slides):
        y = 256 + k * step
        col = (13, 148, 136) if k + 1 == slide_idx else ((71, 85, 105) if k + 1 > slide_idx else (148, 163, 184))
        d.ellipse([50, y, 74, y + 24], fill=col)
    # Right rail tip
    for i, ln in enumerate(["跟读", "提示", "", "先听", "一句", "", "暂停", "跟念"]):
        d.text((1760, 40 + i * 34), ln, font=fz_s, fill=(148, 163, 184))
    # Bottom subtitle tray
    d.rectangle([0, 862, 1920, 1080], fill=(15, 23, 42))
    d.rectangle([0, 862, 1920, 866], fill=(13, 148, 136))
    d.text((60, 876), "本页：" + gist, font=fz, fill=(250, 204, 21))
    lines = wrap(d, sent, fe, 1800)
    if len(lines) > 2:
        fe = ImageFont.truetype(FONT_ZH, 31, index=2)
        lines = wrap(d, sent, fe, 1800)
    y = 918
    for ln in lines[:3]:
        d.text((60, y), ln, font=fe, fill=(255, 255, 255))
        y += fe.size + 10
    if nxt and y < 1040:
        nx = wrap(d, "下一句：" + nxt, fn, 1800)[0]
        if len(nx) < len("下一句：" + nxt):
            nx += " …"
        d.text((60, 1044), nx, font=fn, fill=(100, 116, 139))
    return img


async def main():
    prs = Presentation(PPTX)
    assert len(prs.slides) == len(ZH) == len(GIST)
    slides = [split_sentences(ZH[i]) for i in range(len(prs.slides))]
    sem = asyncio.Semaphore(8)
    jobs = [
        tts(t, os.path.join(WORK, f"s{i:02d}_{j:02d}.mp3"), sem)
        for i, sents in enumerate(slides, 1)
        for j, t in enumerate(sents)
    ]
    await asyncio.gather(*jobs)

    audio = [np.zeros(int(0.8 * SR), np.float32)]
    concat, t, srt, k = [], 0.8, [], 1
    first = True
    for i, sents in enumerate(slides, 1):
        for j, sent in enumerate(sents):
            a = pcm(os.path.join(WORK, f"s{i:02d}_{j:02d}.mp3"))
            dur = len(a) / SR
            gap = SLIDE_GAP if j == len(sents) - 1 else GAP
            nxt = sents[j + 1] if j + 1 < len(sents) else (slides[i][0] if i < len(slides) else "")
            fp = os.path.join(WORK, f"f{i:02d}_{j:02d}.png")
            frame(i, len(slides), sent, nxt, j + 1, len(sents), GIST[i - 1]).save(fp)
            show = dur + gap + (0.8 if first else 0)
            first = False
            concat.append((fp, show))

            def ts(x):
                ms = int(x * 1000)
                return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

            srt.append(f"{k}\n{ts(t)} --> {ts(t + dur)}\n{sent}\n")
            k += 1
            audio += [a, np.zeros(int(gap * SR), np.float32)]
            t += dur + gap

    total = sum(len(x) for x in audio) / SR
    mono = np.concatenate(audio)
    mono = mono / max(1e-6, np.abs(mono).max()) * 0.85
    wavp = os.path.join(WORK, "narr.wav")
    with wave.open(wavp, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((mono * 32767).astype(np.int16).tobytes())
    lst = os.path.join(WORK, "list.txt")
    with open(lst, "w") as f:
        for fp, dsec in concat:
            f.write(f"file '{fp}'\nduration {dsec:.3f}\n")
        f.write(f"file '{concat[-1][0]}'\n")
    with open(SRT_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(srt))
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", wavp,
            "-vf", "fps=24,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-tune", "stillimage", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", OUT,
        ],
        check=True,
    )
    print(f"DONE {OUT} total={total:.1f}s ({total / 60:.2f} min), sentences={k - 1}")


if __name__ == "__main__":
    asyncio.run(main())
