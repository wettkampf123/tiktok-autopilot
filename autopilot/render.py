"""Zeichnet die Simulation Bild für Bild und schreibt über ffmpeg ein TikTok-fertiges MP4."""
import math
import random
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import skia
from PIL import Image, ImageDraw, ImageFont

from . import sim
from .sim import FPS, H, W

FONTS = Path(__file__).parent.parent / "assets" / "fonts"
_heavy = skia.Typeface.MakeFromFile(str(FONTS / "Inter-ExtraBold.otf"))
_bold = skia.Typeface.MakeFromFile(str(FONTS / "Inter-Bold.otf"))
BGS = [("#101526", "#26154A"), ("#0B1D2A", "#0E4A4F"), ("#1C1024", "#5A1737"), ("#0E1A2F", "#123C7A"), ("#17171F", "#3D2C12")]


def col(h, a=255):
    h = h.lstrip("#")
    return skia.Color(int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16), a)


def ink(h):
    """Schwarz oder Weiß, je nachdem was auf der Farbe besser lesbar ist."""
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    return "#101018" if 0.299 * r + 0.587 * g + 0.114 * b > 165 else "#FFFFFF"


@lru_cache(None)
def emoji(ch):
    f = ImageFont.truetype(str(FONTS / "NotoColorEmoji.ttf"), 109, layout_engine=ImageFont.Layout.RAQM)
    im = Image.new("RGBA", (180, 180))
    ImageDraw.Draw(im).text((20, 20), ch, font=f, embedded_color=True)
    box = im.getbbox()
    if not box:
        raise RuntimeError(f"Emoji {ch} nicht darstellbar")
    im = im.crop(box)
    return skia.Image.fromarray(np.array(im), colorType=skia.kRGBA_8888_ColorType)


@lru_cache(4096)
def _font(size, heavy=True):
    f = skia.Font(_heavy if heavy else _bold, size)
    f.setEdging(skia.Font.Edging.kAntiAlias)
    return f


def fit(text, size, maxw, heavy=True):
    while size > 14 and _font(size, heavy).measureText(text) > maxw:
        size -= 2
    return size


def text(c, s, x, y, size, color="#FFFFFF", align="c", heavy=True, outline=0, alpha=255):
    f = _font(size, heavy)
    w = f.measureText(s)
    x -= w / 2 if align == "c" else w if align == "r" else 0
    if outline:
        c.drawString(s, x, y, f, skia.Paint(Color=col("#000000", alpha), AntiAlias=True, Style=skia.Paint.kStroke_Style,
                                          StrokeWidth=outline, StrokeJoin=skia.Paint.kRound_Join))
    c.drawString(s, x, y, f, skia.Paint(Color=col(color, alpha), AntiAlias=True))
    return w


def wrap(s, size, maxw):
    lines, cur = [], ""
    for w in s.split():
        if cur and _font(size).measureText(cur + " " + w) > maxw:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur]


class Painter:
    def __init__(self, mode, res, theme, info, episode, subs, table, seed):
        self.m, self.r, self.theme, self.T = mode, res, theme, theme["teams"]
        self.info, self.ep, self.subs, self.table = info, episode, subs, table
        rng = random.Random(seed)
        a, b = rng.choice(BGS)
        self.bg = skia.Paint(Shader=skia.GradientShader.MakeLinear([(0, 0), (W, H)], [col(a), col(b)]))
        self.frage = theme["frage"].format(verb=info["verb"])
        self.conf = [(rng.uniform(0, W), rng.uniform(-1900, 0), rng.uniform(300, 620), rng.uniform(0, 6),
                      rng.choice(self.T)["color"]) for _ in range(160)]
        self.balls = [self._ball(t, res["radius"]) for t in self.T]
        self.trail = []

    def _ball(self, team, r):
        """Kugel einmal in doppelter Auflösung vorzeichnen."""
        s = int(r * 4 + 16)
        surf = skia.Surface(s, s)
        c = surf.getCanvas()
        m, R = s / 2, r * 2 - 2
        c.drawCircle(m, m, R, skia.Paint(Color=col(team["color"]), AntiAlias=True))
        if team["emoji"]:
            im = emoji(team["emoji"])
            k = (R * 1.45) / max(im.width(), im.height())
            w, h = im.width() * k, im.height() * k
            c.drawImageRect(im, skia.Rect.MakeXYWH(m - w / 2, m - h / 2, w, h), skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear))
        else:
            size = fit(team["short"], int(R * 1.15), R * 1.5)
            text(c, team["short"], m, m + size * 0.36, size, ink(team["color"]))
        c.drawCircle(m, m, R - 3, skia.Paint(Color=skia.ColorWHITE, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=5))
        return surf.makeImageSnapshot(), s / 2

    def ball(self, c, i, x, y, scale=1.0, alpha=1.0):
        im, s = self.balls[i]
        s *= scale
        c.drawImageRect(im, skia.Rect.MakeXYWH(x - s / 2, y - s / 2, s, s), skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear),
                        skia.Paint(Alphaf=alpha, AntiAlias=True))

    # ---- Spielfelder
    def ring(self, c, f):
        cx, cy = sim.RING_C
        R = sim.RING_R + 9
        rect = skia.Rect.MakeLTRB(cx - R, cy - R, cx + R, cy + R)
        g = math.degrees(f["gap"])
        c.drawCircle(cx, cy, R, skia.Paint(Color=skia.Color(0, 0, 0, 70), AntiAlias=True))
        p = skia.Paint(Color=skia.ColorWHITE, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=16,
                       StrokeCap=skia.Paint.kRound_Cap)
        start = math.degrees(f["ang"]) + g / 2
        c.drawArc(rect, start, 359.99 - g, False, p)
        if g:
            p.setColor(col("#FF3B5C", 150))
            p.setStrokeWidth(6)
            c.drawArc(rect, start - g, g, False, p)
        for k, old in enumerate(self.trail[-10:]):
            for i, (x, y) in enumerate(old["pos"]):
                if old["alive"][i] and f["alive"][i]:
                    c.drawCircle(x, y, self.r["radius"] * (0.3 + 0.05 * k), skia.Paint(Color=col(self.T[i]["color"], 14 + 5 * k), AntiAlias=True))
        for i, (x, y) in enumerate(f["pos"]):
            if f["show"][i]:
                self.ball(c, i, x, y)
        text(c, f"Noch {sum(f['alive'])} von {len(self.T)}", W / 2, 425, 46, "#FFD54A")

    def rennen(self, c, f):
        cam = f["cam"]
        c.save()
        c.translate(0, -cam)
        white = skia.Paint(Color=col("#E8ECFF"), AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap)
        pegp = skia.Paint(Color=col("#AEB8E8"), AntiAlias=True)
        bump = skia.Paint(Color=col("#FF4F81"), AntiAlias=True)
        fin = self.r["finish"]
        if cam + H > fin - 100:
            for k in range(28):
                for j in range(3):
                    c.drawRect(skia.Rect.MakeXYWH(sim.LEFT + k * 35, fin + j * 35, 35, 35),
                               skia.Paint(Color=skia.ColorWHITE if (k + j) % 2 else skia.ColorBLACK))
        for s in self.r["static"]:
            if s[0] == "seg":
                if max(s[2], s[4]) < cam - 50 or min(s[2], s[4]) > cam + H + 50:
                    continue
                white.setStrokeWidth(s[5] * 2)
                c.drawLine(s[1], s[2], s[3], s[4], white)
            elif cam - 60 < s[2] < cam + H + 60:
                c.drawCircle(s[1], s[2], s[3], bump if s[0] == "bump" else pegp)
                if s[0] == "bump":
                    c.drawCircle(s[1], s[2], s[3] * .55, skia.Paint(Color=skia.Color(255, 255, 255, 90), AntiAlias=True))
        white.setStrokeWidth(20)
        white.setColor(col("#FFD54A"))
        for (x, y, l), a in zip(self.r["spinners"], f["spin"]):
            if cam - 200 < y < cam + H + 200:
                dx, dy = l * math.cos(a), l * math.sin(a)
                c.drawLine(x - dx, y - dy, x + dx, y + dy, white)
                c.drawLine(x + dy, y - dx, x - dy, y + dx, white)
        for i, (x, y) in enumerate(f["pos"]):
            if cam - 50 < y < cam + H + 50:
                c.save()
                c.translate(x, y)
                c.rotate(math.degrees(f["rot"][i]) if not self.T[i]["emoji"] else 0)
                self.ball(c, i, 0, 0)
                c.restore()
        c.restore()
        # Kopfzeile lesbar halten, Rangliste
        c.drawRect(skia.Rect.MakeLTRB(0, 0, W, 530), skia.Paint(Shader=skia.GradientShader.MakeLinear(
            [(0, 455), (0, 530)], [skia.Color(12, 14, 30, 255), skia.Color(12, 14, 30, 0)])))
        for k, i in enumerate(f["order"][:5]):
            x = 150 + k * 195
            text(c, f"{k + 1}.", x - 52, 414, 34, "#FFD54A")
            self.ball(c, i, x + 10, 402, 1.05)

    def gebiet(self, c, f):
        cell, gx, gy = sim.CELL, sim.GX, sim.GY + 60
        arr = np.frombuffer(f["grid"], np.uint8).reshape(sim.ROWS, sim.COLS)
        if not hasattr(self, "pal"):
            self.pal = np.array([[int(t["color"][i:i + 2], 16) for i in (1, 3, 5)] + [255] for t in self.T], np.uint8)
        im = skia.Image.fromarray(self.pal[arr].copy(), colorType=skia.kRGBA_8888_ColorType)
        c.drawImageRect(im, skia.Rect.MakeXYWH(gx, gy, sim.COLS * cell, sim.ROWS * cell), skia.SamplingOptions(skia.FilterMode.kNearest))
        line = skia.Paint(Color=skia.Color(0, 0, 0, 36), StrokeWidth=2)
        for k in range(sim.COLS + 1):
            c.drawLine(gx + k * cell, gy, gx + k * cell, gy + sim.ROWS * cell, line)
        for k in range(sim.ROWS + 1):
            c.drawLine(gx, gy + k * cell, gx + sim.COLS * cell, gy + k * cell, line)
        for i, x, y in f["balls"]:
            self.ball(c, i, gx + x * cell, gy + y * cell)
        total = sim.COLS * sim.ROWS
        for k, i in enumerate(f["order"][:4]):
            x = 50 + k * 225
            self.ball(c, i, x + 30, 402, 1.3)
            text(c, f"{100 * f['count'][i] / total:.0f} %", x + 72, 416, 36, align="l")
        s = math.ceil(f["left"])
        if s:
            text(c, f"{s}", W - 60, 416, 54, "#FF5C7A" if s <= 10 else "#FFD54A", "r")

    # ---- Rahmen
    def frame(self, c, k):
        f, t = self.r["frames"][k], k / FPS
        c.drawPaint(self.bg)
        getattr(self, self.m)(c, f)
        if self.m == "ring":
            self.trail = (self.trail + [f])[-10:]
        size = fit(self.frage, 64, 960)
        text(c, self.frage, W / 2, 250, size, outline=10)
        text(c, f"{self.theme['titel']} · Folge {self.ep}", W / 2, 312, 34, "#C9D2FF", heavy=False)
        text(c, "Simulation · KI-Stimme", W / 2, 170, 24, "#FFFFFF", heavy=False, alpha=170)
        end = self.r["end"]
        if t < 2.2:                                  # Aufhänger ab dem ersten Bild
            a = min(1, (2.2 - t) / .3)
            c.drawRoundRect(skia.Rect.MakeXYWH(130, 1415, 820, 116), 36, 36, skia.Paint(Color=col("#FFD54A", int(245 * a)), AntiAlias=True))
            s = f"Findest du {self.theme['dein']}?"
            text(c, s, W / 2, 1491, fit(s, 54, 760), "#15131F", alpha=int(255 * a))
        if t >= end:
            self.finale(c, t - end)
        for a, b, s in self.subs:
            if a <= t <= b + 0.1 and t < end + 0.1:
                lines = wrap(s, 50, 880)
                # lange Sätze zweizeilig weiterblättern
                pages = [lines[i:i + 2] for i in range(0, len(lines), 2)]
                p = pages[min(len(pages) - 1, int((t - a) / max(b - a, .01) * len(pages)))]
                for j, ln in enumerate(p):
                    text(c, ln, W / 2, 1585 + j * 62, 50, outline=12)

    def finale(self, c, t):
        a = min(1, t / .35)
        win = self.r["ranking"][0]
        c.drawPaint(skia.Paint(Color=skia.Color(8, 8, 20, int(200 * a))))
        for x, y, v, ph, color in self.conf:
            yy = y + v * t + 900
            if -20 < yy < H:
                c.save()
                c.translate(x + 30 * math.sin(3 * t + ph), yy)
                c.rotate(200 * t + 60 * ph)
                c.drawRect(skia.Rect.MakeXYWH(-9, -5, 18, 10), skia.Paint(Color=col(color, int(255 * a)), AntiAlias=True))
                c.restore()
        pop = 1 + 0.15 * math.exp(-4 * t) * math.cos(14 * t)
        self.ball(c, win, W / 2, 560, 230 / (2 * self.r["radius"]) * a * pop, a)
        name = self.T[win]["name"]
        text(c, name, W / 2, 770, fit(name, 96, 940), "#FFD54A", outline=10, alpha=int(255 * a))
        text(c, "gewinnt!", W / 2, 850, 60, alpha=int(255 * a))
        if t > 0.9:
            b = min(1, (t - .9) / .3)
            c.drawRoundRect(skia.Rect.MakeXYWH(130, 920, 820, 545), 36, 36, skia.Paint(Color=skia.Color(255, 255, 255, int(28 * b)), AntiAlias=True))
            text(c, "Gesamtwertung", W / 2, 985, 42, "#C9D2FF", alpha=int(255 * b))
            for k, (i, pts, plus) in enumerate(self.table[:5]):
                y = 1065 + k * 84
                text(c, f"{k + 1}.", 175, y, 42, "#FFD54A", "l", alpha=int(255 * b))
                self.ball(c, i, 275, y - 14, 62 / (2 * self.r["radius"]), b)
                n = self.T[i]["name"]
                text(c, n, 325, y, fit(n, 40, 390), align="l", alpha=int(255 * b))
                text(c, f"{pts}" + (f" (+{plus})" if plus else ""), 910, y, 40, "#FFFFFF", "r", alpha=int(255 * b))
            text(c, "Folge für die nächste Runde", W / 2, 1555, 46, outline=8, alpha=int(255 * b))


def write_video(painter, wav, out, preset="veryfast"):
    n = len(painter.r["frames"])
    buf = np.zeros((H, W, 4), np.uint8)              # skia zeichnet direkt in diesen Puffer
    surf = skia.Surface(buf, colorType=skia.kBGRA_8888_ColorType)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-i", str(wav), "-map", "0:v", "-map", "1:a",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", preset, "-crf", "21", "-maxrate", "9M", "-bufsize", "18M", "-profile:v", "high",
           "-g", str(FPS * 2), "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "44100", "-c:a", "aac", "-b:a", "160k",
           "-movflags", "+faststart", "-t", f"{n / FPS:.3f}", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for k in range(n):
            painter.frame(surf.getCanvas(), k)
            surf.flushAndSubmit()
            p.stdin.write(buf.data)
        p.stdin.close()
    except BrokenPipeError:
        pass
    err = p.stderr.read().decode()
    if p.wait():
        raise RuntimeError(f"ffmpeg: {err[-800:]}")


def still(painter, k):
    """Einzelbild zur Kontrolle; baut vorher die Spur auf."""
    s = skia.Surface(W, H)
    for j in range(max(0, k - 10), k + 1):
        painter.frame(s.getCanvas(), j)
    return s.makeImageSnapshot()
