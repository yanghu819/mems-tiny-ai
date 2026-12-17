#!/usr/bin/env python3
"""Faithful PPTX -> PNG renderer with CJK line-wrapping & Hiragino Sans GB bold/regular support."""
import io, os, re, sys
from pptx import Presentation
from pptx.util import Emu
from pptx.enum.text import PP_ALIGN
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTCollection, TTFont

SRC, OUTD, WPX = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1600
os.makedirs(OUTD, exist_ok=True)
prs = Presentation(SRC)
SC = WPX / prs.slide_width
HPX = int(prs.slide_height * SC)

HIR = "/System/Library/Fonts/Hiragino Sans GB.ttc"
ARU = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
ttc = TTCollection(HIR)
CMAP_R = set(ttc.fonts[0].getBestCmap())
CMAP_B = set(ttc.fonts[2].getBestCmap())
_F = {}

NO_START = set("，。、：；！？）》】”’%·.,:;!?)")


def font_for(text, size_pt, bold):
    cm = CMAP_B if bold else CMAP_R
    px = max(6, round(size_pt * 12700 * SC))
    if all(ord(c) in cm or c in " \n" for c in text):
        idx = 2 if bold else 0
        k = (HIR, idx, px)
        if k not in _F:
            _F[k] = ImageFont.truetype(HIR, px, index=idx)
    else:
        k = (ARU, 0, px)
        if k not in _F:
            _F[k] = ImageFont.truetype(ARU, px)
    return _F[k], px


def P(v): return int(round(v * SC))


def rgb(fontobj, default=(30, 41, 59)):
    try:
        c = fontobj.color.rgb
        if c is not None:
            return tuple(c)
    except Exception:
        pass
    return default


def run_props(p, r):
    size = (r.font.size or p.font.size or Emu(228600)) / 12700
    bold = r.font.bold if r.font.bold is not None else bool(p.font.bold)
    col = rgb(r.font, rgb(p.font))
    return size, bold, col


def tokenize(text):
    """Split mixed Chinese/English into wrap-friendly pieces without breaking English words or dangling punctuation."""
    raw = re.findall(r"[A-Za-z0-9_.\-%+/@]+ ?|.", text)
    out = []
    for tok in raw:
        if out and tok and tok[0] in NO_START and len(tok.strip()) == 1:
            out[-1] += tok
        else:
            out.append(tok)
    return out


def draw_textframe(d, tf, x, y, w, h, inset=(0.1, 0.05)):
    lx = x + P(Emu(int(inset[0] * 914400)))
    ty = y + P(Emu(int(inset[1] * 914400)))
    maxw = w - 2 * P(Emu(int(inset[0] * 914400)))
    cy = ty
    for p in tf.paragraphs:
        runs = [r for r in p.runs if r.text]
        if not runs:
            size = (p.font.size or Emu(228600)) / 12700
            cy += round(size * 12700 * SC * 1.25)
            continue
        tokens = []
        for r in runs:
            size, bold, col = run_props(p, r)
            for piece in tokenize(r.text):
                tokens.append((piece, size, bold, col))
        lines, cur, curw = [], [], 0
        for tok in tokens:
            f, _ = font_for(tok[0], tok[1], tok[2])
            tw = d.textlength(tok[0], font=f)
            if cur and curw + d.textlength(tok[0].rstrip(), font=f) > maxw:
                lines.append(cur)
                cur, curw = [], 0
            cur.append((tok, f, tw))
            curw += tw
        if cur:
            lines.append(cur)
        size0 = tokens[0][1]
        lh = round(size0 * 12700 * SC * 1.32)
        for ln in lines:
            totw = sum(tw for _, _, tw in ln)
            if p.alignment == PP_ALIGN.CENTER:
                sx = lx + (maxw - totw) / 2
            elif p.alignment == PP_ALIGN.RIGHT:
                sx = lx + maxw - totw
            else:
                sx = lx
            for tok, f, tw in ln:
                d.text((sx, cy + (lh - f.size) * 0.15), tok[0], font=f, fill=tok[3])
                sx += tw
            cy += lh
        sa = p.space_after.pt if p.space_after is not None else 0
        cy += round(sa * 12700 * SC)
    return cy


imgs = []
for idx, s in enumerate(prs.slides, 1):
    img = Image.new("RGB", (WPX, HPX), "white")
    d = ImageDraw.Draw(img)
    for sh in s.shapes:
        x, y, w, h = P(sh.left), P(sh.top), P(sh.width), P(sh.height)
        if sh.shape_type == 13:
            im = Image.open(io.BytesIO(sh.image.blob)).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
            img.paste(im, (x, y))
            continue
        if getattr(sh, "has_table", False) and sh.has_table:
            tbl = sh.table
            cy = y
            for ri, row in enumerate(tbl.rows):
                cx = x
                rh = P(row.height)
                for ci, cell in enumerate(row.cells):
                    cw = P(tbl.columns[ci].width)
                    fill = (255, 255, 255)
                    try: fill = tuple(cell.fill.fore_color.rgb)
                    except Exception: pass
                    d.rectangle([cx, cy, cx + cw, cy + rh], fill=fill, outline=(203, 213, 225))
                    draw_textframe(d, cell.text_frame, cx, cy + P(Emu(int(0.11 * 914400))), cw, rh)
                    cx += cw
                cy += rh
            continue
        fill = None; line = None
        try:
            if sh.fill.type == 1: fill = tuple(sh.fill.fore_color.rgb)
        except Exception: pass
        try:
            if sh.line.fill.type == 1: line = tuple(sh.line.color.rgb)
        except Exception: pass
        if fill or line:
            name = sh.auto_shape_type if sh.shape_type == 1 else None
            rad = 0
            try:
                if "ROUNDED" in str(name): rad = int(min(w, h) * sh.adjustments[0])
            except Exception: pass
            lw = max(1, P(sh.line.width)) if line and sh.line.width else (2 if line else 0)
            if rad:
                d.rounded_rectangle([x, y, x + w, y + h], radius=rad, fill=fill, outline=line, width=lw)
            else:
                d.rectangle([x, y, x + w, y + h], fill=fill, outline=line, width=lw)
        if sh.has_text_frame and sh.text_frame.text.strip():
            draw_textframe(d, sh.text_frame, x, y, w, h)
    fp = os.path.join(OUTD, f"slide{idx:02d}.png")
    img.save(fp)
    imgs.append(img)

# Build contact sheet automatically (handles 12..16 slides)
cols = 4 if len(imgs) > 12 else 3
rows = (len(imgs) + cols - 1) // cols
tw, th = 560, 315
sheet = Image.new("RGB", (cols * tw, rows * th), (240, 244, 248))
for i, im in enumerate(imgs):
    sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), ((i % cols) * tw, (i // cols) * th))
sheet.save(os.path.join(OUTD, "sheet.png"))
print("RENDERED", len(prs.slides), "+ sheet.png")
