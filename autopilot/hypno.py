"""Wortlose Kurzvideos mit vielen Teilchen: blade | rings | glass. Nur lokaler Test, nichts wird gepostet."""
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import skia
import soundfile

from .audio import SR, _pluck
from .render import FONTS, text

W, H, FPS = 1080, 1920, 60
DT = 1 / FPS
PAL = np.array([[255, 62, 108], [255, 176, 32], [64, 224, 160], [38, 160, 255], [176, 92, 255], [255, 110, 48],
                [0, 220, 230], [245, 70, 220], [170, 235, 50]], np.float32)
CX, CY, R0 = 540.0, 900.0, 450.0


class Dust:
    """Teilchenwolke: Position, Tempo, Farbe."""
    def __init__(self, rng, x, y, vx, vy, c=0):
        self.rng = rng
        self.p = np.array([[x, y]], np.float32)
        self.v = np.array([[vx, vy]], np.float32)
        self.c = np.full(1, c, np.int16)
        self.s = np.full(1, 1.0, np.float32)          # Helligkeit
        self.k = np.full(1, -1, np.int32)             # zuletzt geteilt bei Schritt k

    def __len__(self):
        return len(self.p)

    def split(self, mask, m, kick, color, step):
        """Jedes getroffene Teilchen wird zu m Teilchen."""
        i = np.flatnonzero(mask)
        if not len(i):
            return 0
        self.c[i], self.k[i] = color, step
        j = np.repeat(i, m - 1)
        n = len(j)
        a = self.rng.uniform(0, 2 * math.pi, n)
        d = np.stack([np.cos(a), np.sin(a)], 1).astype(np.float32)
        self.p = np.concatenate([self.p, self.p[j] + d * 3])
        self.v = np.concatenate([self.v, self.v[j] + d * (kick * self.rng.uniform(.3, 1, (n, 1))).astype(np.float32)])
        self.c = np.concatenate([self.c, np.full(n, color, np.int16)])
        self.k = np.concatenate([self.k, np.full(n, step, np.int32)])
        self.s = np.concatenate([self.s, self.rng.uniform(.72, 1.1, n).astype(np.float32)])
        return n

    def pressure(self, rad, force, area):
        """Dichte Stellen schieben auseinander, damit die Wolke Fläche füllt."""
        g = 20
        gw, gh = W // g + 2, H // g + 2
        ix = np.clip((self.p[:, 0] / g).astype(int), 0, gw - 1)
        iy = np.clip((self.p[:, 1] / g).astype(int), 0, gh - 1)
        d = np.bincount(iy * gw + ix, minlength=gw * gh).reshape(gh, gw).astype(np.float32)
        q = np.pad(d, 1)
        d = (q[1:-1, 1:-1] * 2 + q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:]) / 6
        d = np.minimum(d / max(1.0, 1.1 * len(self) * g * g / area), 6)
        gy, gx = np.gradient(d)
        f = np.stack([gx[iy, ix], gy[iy, ix]], 1)
        self.v -= f * force * DT


def radius(n, area):
    return float(np.clip(math.sqrt(area * 0.50 / (n * math.pi)), 1.5, 17))


class Canvas:
    def __init__(self):
        self.buf = np.zeros((H, W, 4), np.uint8)
        self.surf = skia.Surface(self.buf, colorType=skia.kBGRA_8888_ColorType)
        self.c = self.surf.getCanvas()
        self.glow = skia.ImageFilters.Blur(7, 7)
        self.offs = {}

    def clear(self):
        self.buf[:] = (0, 0, 0, 255)

    def dust(self, d, r, shift=(0, 0), flash=0.0):
        if len(d) <= 900:
            for (x, y), c, s in zip(d.p - np.array(shift), d.c, d.s):
                if -40 < y < H + 40:
                    b = np.clip(PAL[c % len(PAL)] * s, 0, 255).astype(int)
                    col = skia.Color(*map(int, b))
                    self.c.drawCircle(float(x), float(y), r, skia.Paint(AntiAlias=True, Shader=skia.GradientShader.MakeRadial(
                        (float(x - r * .35), float(y - r * .4)), r * 1.5, [skia.Color(*[int(v + (255 - v) * .6) for v in b]), col,
                                                                          skia.Color(*[int(v * .45) for v in b])], [0, .45, 1])))
        else:
            key = round(r * 2)
            if key not in self.offs:
                k = int(math.ceil(r))
                yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
                m = xx ** 2 + yy ** 2 <= (r + .25) ** 2
                lit = 1.12 - 0.30 * (xx + yy + 2 * k) / max(1, 4 * k) * 1.6
                self.offs[key] = (yy[m] * W + xx[m], lit[m], k)
            o, lit, k = self.offs[key]
            x = (d.p[:, 0] - shift[0]).astype(np.int64)
            y = (d.p[:, 1] - shift[1]).astype(np.int64)
            ok = (x > k) & (x < W - k - 1) & (y > k) & (y < H - k - 1)
            base = (PAL[d.c[ok] % len(PAL)] * (d.s[ok, None] + flash))[:, ::-1]
            at = y[ok] * W + x[ok]
            flat = self.buf.reshape(-1, 4)
            for q, l in zip(o, lit):
                flat[at + q, :3] = np.minimum(base * l, 255).astype(np.uint8)

    def bloom(self, a=0.55):
        small = self.buf[::8, ::8].copy()
        im = skia.Image.fromarray(small, colorType=skia.kBGRA_8888_ColorType)
        p = skia.Paint(Alphaf=a, BlendMode=skia.BlendMode.kPlus)
        t = skia.Surface(W // 8, H // 8)
        t.getCanvas().drawImage(im, 0, 0, skia.SamplingOptions(), skia.Paint(ImageFilter=self.glow))
        self.c.drawImageRect(t.makeImageSnapshot(), skia.Rect.MakeWH(W, H), skia.SamplingOptions(skia.FilterMode.kLinear), p)

    def head(self, n, rule, punch):
        text(self.c, f"{n:,}", W / 2, 300, 118 * (1 + .10 * punch), outline=14)
        text(self.c, rule, W / 2, 368, 42, "#D6DAF5", outline=8)


def pulse(t, beat):
    return math.exp(-7 * (t % beat))


# ------------------------------------------------------------ 1) Klinge: cut 1, get 3
def blade(rng, cv):
    beat, half = 0.5, 1.0                  # eine halbe Drehung je Sekunde, im Takt
    steps, out = 11, []
    d = Dust(rng, CX + 190, CY + 120, -260, -330)
    cuts, sweep_end, gone = [], steps * half, None
    area = math.pi * R0 ** 2

    def angle(t):
        k = min(math.floor(t / half), steps)
        u = min(1, (t / half - k) / .8) if k < steps else 0
        return math.pi * (k + u * u * (3 - 2 * u)) - .35
    total = sweep_end + .9 + 1.7
    for f in range(int(total * FPS)):
        t = f * DT
        a0, a1, step = angle(t), angle(t + DT), int(t / half)
        rel = d.p - (CX, CY)
        th = np.arctan2(rel[:, 1], rel[:, 0])
        if t < sweep_end:
            hit = (((th - a0) % math.pi) <= (a1 - a0) + .004) & (d.k != step)
            # am Ende jeder Drehung bleibt keiner ungeteilt
            if int((t + DT) / half) != step:
                hit |= d.k != step
            n = d.split(hit, 3, 230, step, step)
            if n:
                out.append((t, n))
        boom = t - sweep_end - .9
        if boom < 0:
            d.pressure(0, 5200, area)
            sp = np.linalg.norm(d.v, axis=1, keepdims=True) + 1e-6
            d.v *= np.clip(sp, 150, 560) / sp
            d.p += d.v * DT
            rel = d.p - (CX, CY)
            dist = np.linalg.norm(rel, axis=1)
            r = radius(len(d), area)
            o = dist > R0 - r
            if o.any():
                nrm = rel[o] / dist[o, None]
                vn = (d.v[o] * nrm).sum(1, keepdims=True)
                d.v[o] -= np.maximum(vn, 0) * 1.9 * nrm
                d.p[o] = np.array([CX, CY]) + nrm * (R0 - r)
        else:
            if gone is None:
                gone = t
                rel = d.p - (CX, CY)
                d.v = (rel * rng.uniform(.5, 3.6, (len(d), 1)) + rng.normal(0, 130, d.p.shape)).astype(np.float32)
                d.c = (np.arctan2(rel[:, 1], rel[:, 0]) / (2 * math.pi) * 9 + 9).astype(np.int16)      # Regenbogen
                r = 2.5
            d.v[:, 1] += 700 * DT
            d.p += d.v * DT
        cv.clear()
        cv.dust(d, r, flash=.22 * pulse(t, beat))
        cv.bloom()
        c = cv.c
        if boom < 0:
            c.drawCircle(CX, CY, R0 + 6, skia.Paint(Color=skia.ColorWHITE, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=7 + 7 * pulse(t, beat)))
            c.save()
            c.translate(CX, CY)
            c.rotate(math.degrees(a0))
            for s in (1, -1):
                c.scale(s, s)
                bl = skia.Path()
                bl.moveTo(0, -15); bl.lineTo(R0 - 60, -11); bl.lineTo(R0 - 4, 10); bl.lineTo(0, 15); bl.close()
                c.drawPath(bl, skia.Paint(AntiAlias=True, Shader=skia.GradientShader.MakeLinear([(0, -14), (0, 14)], [skia.Color(250, 252, 255), skia.Color(120, 130, 160)])))
                c.scale(s, s)
            c.restore()
            c.drawCircle(CX, CY, 30, skia.Paint(Color=skia.Color(40, 44, 62), AntiAlias=True))
            c.drawCircle(CX, CY, 13, skia.Paint(Color=skia.ColorWHITE, AntiAlias=True))
        cv.head(len(d), "cut 1, get 3", pulse(t, beat))
        yield
    cv.audio = dict(total=total, beat=beat, hits=out, drop=sweep_end, boom=sweep_end + .9, slash=half)


# ------------------------------------------------------------ 2) Ringe: break a ring, x3
def rings(rng, cv):
    beat = 0.5
    radii = np.linspace(95, 480, 10)
    breaks = [1.0 + 1.25 * i for i in range(10)]
    d = Dust(rng, CX, CY, 330, -250)
    alive = list(range(10))
    shards, out, total = [], [], breaks[-1] + 1.8
    for f in range(int(total * FPS)):
        t = f * DT
        ri = alive[0] if alive else None
        area = math.pi * (radii[ri] if alive else 900) ** 2
        r = min(radius(len(d), area), 15)
        if alive:
            lim = radii[ri] - r - 5
            d.pressure(0, 3600 if len(d) > 60 else 0, area)
            sp = np.linalg.norm(d.v, axis=1, keepdims=True) + 1e-6
            d.v *= np.clip(sp, 380, 720) / sp
        else:
            d.v[:, 1] += 700 * DT
            r = 2.8
        d.p += d.v * DT
        broke = False
        if alive:
            rel = d.p - (CX, CY)
            dist = np.linalg.norm(rel, axis=1)
            o = dist > lim
            if o.any():
                nrm = rel[o] / np.maximum(dist[o, None], 1e-3)
                vn = (d.v[o] * nrm).sum(1, keepdims=True)
                d.v[o] -= np.maximum(vn, 0) * 2 * nrm
                d.v[o] += rng.normal(0, 60, (o.sum(), 2)).astype(np.float32)
                d.p[o] = np.array([CX, CY]) + nrm * lim
                if len(d) < 40:
                    out.append((t, 1))
            if t >= breaks[ri]:
                broke = True
                a = rng.uniform(0, 2 * math.pi, 70)
                e = np.stack([np.cos(a), np.sin(a)], 1)
                shards.append([t, e * radii[ri] + (CX, CY), e * rng.uniform(150, 800, (70, 1)), rng.uniform(0, 360, 70), ri])
                alive.pop(0)
                n = d.split(np.ones(len(d), bool), 3, 420, ri + 1, ri)
                out.append((t, n))
                if not alive:
                    rel = d.p - (CX, CY)
                    d.v = (rel * rng.uniform(.4, 2.8, (len(d), 1)) + rng.normal(0, 160, d.p.shape)).astype(np.float32)
                    d.c = (np.arctan2(rel[:, 1], rel[:, 0]) / (2 * math.pi) * 9 + 9).astype(np.int16)
        cv.clear()
        cv.dust(d, r, flash=.35 if broke else .15 * pulse(t, beat))
        cv.bloom()
        c = cv.c
        for i in alive:
            col = PAL[(i + 1) % len(PAL)].astype(int)
            dmg = max(0, 1 - (breaks[i] - t) / 1.25) if i == ri else 0
            sh = 5 * dmg * math.sin(t * 90)
            pn = skia.Paint(Color=skia.Color(*map(int, col)), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=10 + 5 * pulse(t, beat) * (i == ri))
            if i == ri and dmg > .15:        # Risse kündigen den Bruch an
                gaps = 5 + int(dmg * 9)
                seg = 2 * math.pi * radii[i] / gaps
                pn.setPathEffect(skia.DashPathEffect.Make([seg * (1 - .35 * dmg), seg * .35 * dmg], 0))
            c.save()
            c.rotate(t * 25 * (1 if i % 2 else -1), CX, CY)
            c.drawCircle(CX + sh, CY, float(radii[i]), pn)
            c.restore()
        for t0, p, v, rot, i in shards:
            u = t - t0
            if u < 1.2:
                col = PAL[(i + 1) % len(PAL)].astype(int)
                pn = skia.Paint(Color=skia.Color(*map(int, col), int(255 * (1 - u / 1.2))), AntiAlias=True, StrokeWidth=9, StrokeCap=skia.Paint.kRound_Cap)
                q = p + v * u + np.array([0, 700 * u * u])
                for (x, y), a in zip(q, rot + 400 * u):
                    dx, dy = 15 * math.cos(math.radians(a)), 15 * math.sin(math.radians(a))
                    c.drawLine(float(x - dx), float(y - dy), float(x + dx), float(y + dy), pn)
        last = max([0] + [math.exp(-8 * (t - s[0])) for s in shards if t >= s[0]])
        cv.head(len(d), "break a ring, x3", last)
        yield
    cv.audio = dict(total=total, beat=beat, hits=out, drop=breaks[-1], boom=breaks[-1], breaks=breaks)


# ------------------------------------------------------------ 3) Glas: can 1 ball fill this?
def glass(rng, cv):
    beat, gap, speed = 0.5, 1.0, 760.0
    mult = [3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2]          # 1 -> 46.656
    X0, X1, cell = 120, 960, 4
    first = 1060.0
    gates = [first + i * speed * gap for i in range(len(mult))]
    top = gates[-1] + 900                                # Oberkante Glas
    cols, rows = (X1 - X0) // cell, 190                  # 39.900 Plätze: es läuft über
    floor = top + rows * cell
    d = Dust(rng, CX, first - speed * .9, 60, speed)
    height = np.zeros(cols, int)
    pile = np.zeros((rows, cols), np.int16) - 1
    pw = np.ones((rows, cols), np.float32)
    out, landed, spilled, cam = [], 0, 0, 0.0
    total = .9 + gap * len(mult) + 3.6
    full_at = None
    for f in range(int(total * FPS)):
        t = f * DT
        in_flight = d.p[:, 1] < floor + 900
        # freier Fall mit Streuung, Wände halten den Strom zusammen
        d.v[:, 0] += rng.normal(0, 26, len(d)).astype(np.float32)
        d.v[:, 0] *= .985
        d.v[d.k == len(gates) - 1, 0] = 0                 # Streifen bleiben sauber getrennt
        sp = ~(d.k == 999)
        want = speed * np.where(d.k == len(gates) - 1, 1 - 1.45 * np.clip(d.s - .72, 0, .38), 1)   # zieht den Strahl am Ende lang
        d.v[sp, 1] += (want[sp] - d.v[sp, 1]) * .05
        d.v[~sp, 1] += 1800 * DT
        y0 = d.p[:, 1].copy()
        d.p += d.v * DT
        for x, s in ((X0 + 12, 1), (X1 - 12, -1)):
            o = ((d.p[:, 0] - x) * s < 0) & sp
            d.v[o, 0] = np.abs(d.v[o, 0]) * s
            d.p[o, 0] = x
        for i, g in enumerate(gates):
            hit = (y0 < g) & (d.p[:, 1] >= g) & (d.k < i)
            if hit.any():
                n = d.split(hit, mult[i], 95 + 14 * i, i + 1, i)
                y0 = np.concatenate([y0, np.full(n, g)])        # Neue zählen an diesem Tor nicht noch einmal
                out.append((t, n))
                if i == len(gates) - 1:             # Finale: Regenbogen quer über das Glas
                    last = d.k == i
                    d.c[last] = np.clip((d.p[last, 0] - X0) / (X1 - X0) * 9, 0, 8).astype(np.int16)
        sp = d.k != 999
        # Landen: auf der niedrigsten der Nachbarspalten liegen bleiben
        ix = np.clip(((d.p[:, 0] - X0) / cell).astype(int), 0, cols - 1)
        down = np.flatnonzero((d.p[:, 1] >= floor - height[ix] * cell) & sp)
        if len(down):
            keep = np.ones(len(d), bool)
            for j in down:
                x = ix[j]
                lo, hi = max(0, x - 4), min(cols, x + 5)
                w = height[lo:hi]
                x = lo + int(rng.choice(np.flatnonzero(w == w.min())))
                if height[x] < rows:
                    h = rows - 1 - height[x]
                    pile[h, x], pw[h, x] = d.c[j], d.s[j]
                    height[x] += 1
                    landed += 1
                    keep[j] = False
                else:                                    # voll: springt über den Rand
                    full_at = full_at or t
                    side = 1 if d.p[j, 0] > CX else -1
                    d.k[j] = 999
                    d.v[j] = (side * rng.uniform(150, 950), -rng.uniform(500, 1300))
                    spilled += 1
            for name in ("p", "v", "c", "s", "k"):
                setattr(d, name, getattr(d, name)[keep])
        # Kamera: führt den Strom, hält am Glas an
        lead = first - speed * .9 + speed * t
        cam = min(lead - 830, floor - 1420)
        cv.clear()
        n = len(d) + landed
        r = float(np.clip(20 * n ** -.22, 2.2, 17))
        gy = floor - cam
        vis = slice(max(0, int((420 - (top - cam)) // cell)), rows) if top - cam < H else None
        if vis is not None and landed:
            ys, xs = np.nonzero(pile[vis] >= 0)
            ys = ys + vis.start
            base = (PAL[pile[ys, xs] % len(PAL)] * pw[ys, xs, None])[:, ::-1]
            px = np.minimum(base, 255).astype(np.uint8)
            Y, X = (top - cam + ys * cell).astype(int), X0 + xs * cell
            for a in range(cell):
                for b in range(cell):
                    ok = (Y + a >= 0) & (Y + a < H)
                    cv.buf[Y[ok] + a, X[ok] + b, :3] = px[ok]
        if len(d):
            cv.dust(d, r, (0, cam))
        cv.bloom()
        c = cv.c
        wall = skia.Paint(Color=skia.Color(255, 255, 255, 60), StrokeWidth=4)
        c.drawLine(X0 - 8, 0, X0 - 8, min(H, top - cam - 130), wall)
        c.drawLine(X1 + 4, 0, X1 + 4, min(H, top - cam - 130), wall)
        for i, g in enumerate(gates):
            y = g - cam
            if 440 < y < H + 60:
                u = max([0] + [math.exp(-9 * (t - h[0])) for h in out[-40:] if h[0] <= t and abs(lead - g) < 500])
                col = tuple(map(int, PAL[(i + 1) % len(PAL)]))
                c.drawRoundRect(skia.Rect.MakeLTRB(X0, y - 30, X1, y + 30), 30, 30, skia.Paint(Color=skia.Color(*col, int(90 + 130 * u)), AntiAlias=True))
                text(c, f"x{mult[i]}", CX, y + 20, 56, outline=8)
        if top - cam < H:
            p = skia.Path()
            p.moveTo(X0 - 8, top - cam - 24); p.lineTo(X0 - 8, gy + 8); p.lineTo(X1 + 8, gy + 8); p.lineTo(X1 + 8, top - cam - 24)
            c.drawPath(p, skia.Paint(Color=skia.ColorWHITE, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=14, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join))
        cv.head(n if not spilled else landed + spilled + int((d.k != 999).sum()), "can 1 ball fill the glass?", pulse(t, beat) if t < .9 + gap * 12 else 0)
        yield
    print("Glas voll bei", full_at, "gelandet", landed, "übergelaufen", spilled)
    cv.audio = dict(total=total, beat=beat, hits=out, drop=.9 + gap * len(mult), boom=full_at or total - 1, offset=.4)


# ------------------------------------------------------------ Ton
def sound(a, rng):
    """Beat im Takt der Bewegung, jede Teilung klingt eine Stufe höher."""
    n = int(a["total"] * SR)
    y = np.zeros(n + 3 * SR, np.float32)

    def add(t, x, v):
        i = int(t * SR)
        if 0 <= i < n:
            y[i:i + len(x)] += (x * v).astype(np.float32)[:len(y) - i]
    tk = np.arange(int(.32 * SR)) / SR
    kick = np.sin(2 * np.pi * (46 * tk + 10 * (1 - np.exp(-tk * 28)))) * np.exp(-tk * 10)
    nz = rng.normal(size=int(1.8 * SR))
    tn = np.arange(len(nz)) / SR
    hat = np.diff(nz[:int(.06 * SR)], prepend=0) * np.exp(-tn[:int(.06 * SR)] * 80)
    clap = np.diff(nz[:int(.2 * SR)], prepend=0) * np.exp(-tn[:int(.2 * SR)] * 24)
    beat, off = a["beat"], a.get("offset", 0) % a["beat"]
    roots = [45, 45, 41, 43]
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    scale = [0, 3, 5, 7, 10]
    k, t = 0, off
    while t < a["total"]:
        pre = a["drop"] - 1.0 < t < a["drop"]                # kurze Luft vor dem Höhepunkt
        hot = t / a["drop"]
        if not pre or k % 2 == 0:
            add(t, kick, .95)
        if k % 2 == 1:
            add(t, clap, .28 * min(1, hot + .2))
        add(t + beat / 2, hat, .30)
        if hot > .5:
            add(t + beat / 4, hat, .16)
            add(t + beat * .75, hat, .16)
        root = roots[(k // 4) % 4]
        for q in (1, 2, 3):                                   # Bass zwischen den Schlägen
            tb = np.arange(int(beat / 4 * .95 * SR)) / SR
            add(t + q * beat / 4, np.tanh(2.5 * np.sin(2 * np.pi * hz(root - 12) * tb)) * np.exp(-tb * 7), .30)
        for q in range(4):
            lift = 12 * (hot > .45) + 12 * (hot > .8)
            add(t + q * beat / 4, _pluck(hz(root + 12 + lift + scale[(k * 4 + q * 3) % 5]), .22, .3), .13)
        k += 1
        t += beat
    last, size = -1, 1
    for t, c in a["hits"]:
        size += c if c > 1 else 0
        if t - last < .045:
            continue
        last = t
        deg = int(3 * math.log(size + 1, 3))
        add(t, _pluck(hz(69 + scale[deg % 5] + 12 * min(2, deg // 10)), .18, .45), .20)
    u = np.arange(int(1.6 * SR)) / SR                          # Anstieg zum Höhepunkt
    add(a["drop"] - 1.6, np.sin(2 * np.pi * (160 * u + 260 * u ** 2)) * (u / 1.6) ** 2, .16)
    for tb in a.get("breaks", []):
        add(tb, np.diff(nz[:int(.5 * SR)], prepend=0) * np.exp(-tn[:int(.5 * SR)] * 11), .42)
    add(a["boom"], np.convolve(nz, np.ones(24) / 24, "same") * np.exp(-tn * 2.6), 1.6)
    sub = np.arange(int(1.4 * SR)) / SR
    add(a["boom"], np.sin(2 * np.pi * (70 * sub - 14 * sub ** 2)) * np.exp(-sub * 2.4), .9)
    y = np.tanh(y[:n] * .85)
    y[-int(.12 * SR):] *= np.linspace(1, 0, int(.12 * SR))
    return y


def make(kind, out, seed=1):
    rng = np.random.default_rng(seed)
    cv = Canvas()
    with tempfile.TemporaryDirectory() as tmp:
        raw, wav = Path(tmp) / "v.mp4", Path(tmp) / "a.wav"
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                              "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                              "-maxrate", "22M", "-bufsize", "30M", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(raw)], stdin=subprocess.PIPE)
        for _ in {"blade": blade, "rings": rings, "glass": glass}[kind](rng, cv):
            cv.surf.flushAndSubmit()
            p.stdin.write(cv.buf.data)
        p.stdin.close()
        if p.wait():
            raise RuntimeError("ffmpeg fehlgeschlagen")
        soundfile.write(wav, sound(cv.audio, rng), SR)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-i", str(wav), "-c:v", "copy", "-af", "loudnorm=I=-13:TP=-1.5:LRA=11",
                        "-ar", "44100", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)], check=True)


if __name__ == "__main__":
    make(sys.argv[1], sys.argv[2])
