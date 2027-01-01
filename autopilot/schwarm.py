"""Kugelschwärme: aus einer Kugel werden nach einer sichtbaren Regel Zehntausende. Kein Wort, nur Zähler, Regel und Klang.
Alle Kugeln stoßen wirklich aneinander (Impuls bleibt erhalten); der Zähler zeigt die echte Zahl der simulierten Kugeln.
Maße in Pixeln, Zeit in Sekunden."""
import itertools
import math
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import skia
from numba import njit, prange

from .katalog import FARBEN
from .render import text
from .satisfy import FPS, H, SKALEN, SR, W, Mix, ease, farbe, modal, note

CX, CY, R0 = 540., 950., 452.
DT = 1 / FPS
NMAX = 140000


# ================================================================ Physik
@njit(cache=True)
def _sortieren(n, x, y, cell, gw, gh, start, order):
    start[:] = 0
    for i in range(n):
        cx = min(max(int(x[i] / cell) + 1, 0), gw - 1); cy = min(max(int(y[i] / cell) + 1, 0), gh - 1)
        start[cy * gw + cx + 1] += 1
    for k in range(gw * gh):
        start[k + 1] += start[k]
    for i in range(n - 1, -1, -1):
        cx = min(max(int(x[i] / cell) + 1, 0), gw - 1); cy = min(max(int(y[i] / cell) + 1, 0), gh - 1)
        k = cy * gw + cx + 1
        start[k] -= 1
        order[start[k]] = i
    # start[k+1] zeigt jetzt auf den Anfang der Zelle k; letzter Eintrag ist das Ende
    for k in range(gw * gh):
        start[k] = start[k + 1]
    start[gw * gh] = n


@njit(cache=True)
def _paar(i, j, x, y, vx, vy, r, e, it):
    """Stoß zweier Kugeln, Masse nach Fläche: Überlappung auflösen, Impuls austauschen"""
    dx = x[j] - x[i]; dy = y[j] - y[i]
    rr = r[i] + r[j]
    d2 = dx * dx + dy * dy
    if d2 >= rr * rr:
        return
    d = math.sqrt(d2)
    if d < 1e-4:
        dx, dy = (1e-3 if i < j else -1e-3), 1e-3 * ((i * 7 + j) % 5 - 2)
        d = math.sqrt(dx * dx + dy * dy)
    dx /= d; dy /= d
    mi, mj = r[i] * r[i], r[j] * r[j]
    wi, wj = mj / (mi + mj), mi / (mi + mj)
    c = (rr - d) * .9
    x[i] -= dx * c * wi; y[i] -= dy * c * wi
    x[j] += dx * c * wj; y[j] += dy * c * wj
    if it == 0:
        vn = (vx[j] - vx[i]) * dx + (vy[j] - vy[i]) * dy
        if vn < 0:
            p = -(1 + e) * vn
            vx[i] -= dx * p * wi; vy[i] -= dy * p * wi
            vx[j] += dx * p * wj; vy[j] += dy * p * wj


@njit(cache=True)
def _schritt(n, x, y, vx, vy, r, aus, sub, iters, g, e, ew, drall, arena, obs, hit, vmax, druck):
    """Ein Bild weiter: freier Flug, Stöße Kugel-Kugel, Wand und bewegte Platten.
    arena = (cx, cy, R, Ecken, Winkel, Lücke Mitte, Lücke halb); obs = [cx, cy, hx, hy, Winkel, vx, vy, omega]"""
    dt = 1 / 60 / sub
    cx, cy, R, ecken, rot, gm, gh_ = arena
    ecken = int(ecken)
    rm, mittel = 0., 0.
    for i in range(n):
        rm = max(rm, r[i]); mittel += r[i] / max(1, n)
        hit[i] = 0.
    gross, ng = np.empty(64, np.int32), 0
    if n > 300:                                               # Raster nach den vielen kleinen auslegen
        k = 0
        for i in range(n):
            k += r[i] > 1.9 * mittel
        if k <= 64:
            for i in range(n):
                if r[i] > 1.9 * mittel:
                    gross[ng] = i; ng += 1
            rm = 1.9 * mittel
    cell = 2.04 * rm
    gw, gh = int(1080 / cell) + 4, int(1920 / cell) + 4
    start, order = np.empty(gw * gh + 1, np.int32), np.empty(n, np.int32)
    px, py = np.empty(n, np.float32), np.empty(n, np.float32)
    ob = obs.copy()
    for s in range(sub):
        for k in range(len(ob)):
            ob[k, 0] += ob[k, 5] * dt; ob[k, 1] += ob[k, 6] * dt; ob[k, 4] += ob[k, 7] * dt
        for i in range(n):
            vy[i] += g * dt
            q = vx[i] * vx[i] + vy[i] * vy[i]
            if q > vmax * vmax:
                q = vmax / math.sqrt(q)
                vx[i] *= q; vy[i] *= q
            x[i] += vx[i] * dt; y[i] += vy[i] * dt
            px[i], py[i] = x[i], y[i]
        _sortieren(n, x, y, cell, gw, gh, start, order)
        for it in range(iters):
            for zy in range(gh):
                for zx in range(gw):
                    k = zy * gw + zx
                    for a in range(start[k], start[k + 1]):
                        i = order[a]
                        if r[i] > rm:
                            continue
                        for q in range(5):
                            if q == 0:
                                lo, hi = a + 1, start[k + 1]
                            else:
                                nx = zx + (1 if q == 1 else q - 3); ny = zy + (0 if q == 1 else 1)
                                if nx < 0 or nx >= gw or ny >= gh:
                                    continue
                                lo = start[ny * gw + nx]; hi = start[ny * gw + nx + 1]
                            for b in range(lo, hi):
                                j = order[b]
                                dx = x[j] - x[i]; dy = y[j] - y[i]
                                rr = r[i] + r[j]
                                d2 = dx * dx + dy * dy
                                if d2 >= rr * rr or r[j] > rm:
                                    continue
                                d = math.sqrt(d2)
                                if d < 1e-4:
                                    dx, dy = (1e-3 if i < j else -1e-3), 1e-3 * ((i * 7 + j) % 5 - 2)
                                    d = math.sqrt(dx * dx + dy * dy)
                                dx /= d; dy /= d
                                mi, mj = r[i] * r[i], r[j] * r[j]
                                wi, wj = mj / (mi + mj), mi / (mi + mj)
                                c = (rr - d) * .9
                                x[i] -= dx * c * wi; y[i] -= dy * c * wi
                                x[j] += dx * c * wj; y[j] += dy * c * wj
                                if it == 0:
                                    vn = (vx[j] - vx[i]) * dx + (vy[j] - vy[i]) * dy
                                    if vn < 0:
                                        p = -(1 + e) * vn
                                        vx[i] -= dx * p * wi; vy[i] -= dy * p * wi
                                        vx[j] += dx * p * wj; vy[j] += dy * p * wj
            for a in range(ng):                               # einzelne große Kugeln gegen alle
                i = gross[a]
                for j in range(n):
                    if j != i and (r[j] <= rm or j > i) and abs(x[j] - x[i]) < r[i] + r[j]:
                        _paar(i, j, x, y, vx, vy, r, e, it)
            for i in range(n):
                # Platten
                for k in range(len(ob)):
                    ca, sa = math.cos(ob[k, 4]), math.sin(ob[k, 4])
                    dx, dy = x[i] - ob[k, 0], y[i] - ob[k, 1]
                    u, w = ca * dx + sa * dy, -sa * dx + ca * dy
                    hx, hy = ob[k, 2], ob[k, 3]
                    if abs(u) >= hx + r[i] or abs(w) >= hy + r[i]:
                        continue
                    if abs(u) <= hx and abs(w) <= hy:
                        if hx - abs(u) < hy - abs(w):
                            nu, nw, tief = (1. if u > 0 else -1.), 0., hx - abs(u) + r[i]
                        else:
                            nu, nw, tief = 0., (1. if w > 0 else -1.), hy - abs(w) + r[i]
                    else:
                        qu, qw = min(max(u, -hx), hx), min(max(w, -hy), hy)
                        nu, nw = u - qu, w - qw
                        d = math.sqrt(nu * nu + nw * nw)
                        if d >= r[i] or d < 1e-6:
                            continue
                        nu /= d; nw /= d; tief = r[i] - d
                    nx_, ny_ = ca * nu - sa * nw, sa * nu + ca * nw
                    x[i] += nx_ * tief; y[i] += ny_ * tief
                    wx, wy = ob[k, 5] - ob[k, 7] * dy, ob[k, 6] + ob[k, 7] * dx
                    vn = (vx[i] - wx) * nx_ + (vy[i] - wy) * ny_
                    if vn < 0:
                        vx[i] -= (1 + ew) * vn * nx_; vy[i] -= (1 + ew) * vn * ny_
                # Wand
                if R <= 0:
                    continue
                dx, dy = x[i] - cx, y[i] - cy
                if ecken == 0:
                    d = math.sqrt(dx * dx + dy * dy)
                    if aus[i]:
                        if d < R + r[i] + 5 and d > 1e-6:
                            tief = R + r[i] + 5 - d
                            dx /= d; dy /= d
                            x[i] += dx * tief; y[i] += dy * tief
                            vn = vx[i] * dx + vy[i] * dy
                            if vn < 0:
                                vx[i] -= 1.5 * vn * dx; vy[i] -= 1.5 * vn * dy
                        continue
                    if d > R - r[i]:
                        dx /= d; dy /= d
                        if gh_ > 0:
                            a = (math.atan2(dy, dx) - gm + math.pi) % (2 * math.pi) - math.pi
                            if abs(a) < gh_ - r[i] / R:
                                if d > R + r[i] + 5:
                                    aus[i] = 1
                                continue
                        x[i] = cx + dx * (R - r[i]); y[i] = cy + dy * (R - r[i])
                        vn = vx[i] * dx + vy[i] * dy
                        if vn > 0:
                            hit[i] = max(hit[i], vn)
                            vx[i] -= (1 + ew) * vn * dx; vy[i] -= (1 + ew) * vn * dy
                            vx[i] -= drall * dy; vy[i] += drall * dx
                else:
                    for k in range(ecken):
                        a = rot + 2 * math.pi * k / ecken
                        nx_, ny_ = math.cos(a), math.sin(a)
                        t = (x[i] - cx) * nx_ + (y[i] - cy) * ny_ - (R - r[i])
                        if t > 0:
                            x[i] -= nx_ * t; y[i] -= ny_ * t
                            vn = vx[i] * nx_ + vy[i] * ny_
                            if vn > 0:
                                hit[i] = max(hit[i], vn)
                                vx[i] -= (1 + ew) * vn * nx_; vy[i] -= (1 + ew) * vn * ny_
        # Verdrängung wirkt als Druck weiter, begrenzt, damit nichts explodiert
        for i in range(n):
            dx, dy = (x[i] - px[i]) / dt * druck, (y[i] - py[i]) / dt * druck
            q = math.sqrt(dx * dx + dy * dy)
            if q > 60:
                dx *= 60 / q; dy *= 60 / q
            vx[i] += dx; vy[i] += dy


@njit(cache=True, parallel=True)
def _malen(img, n, x, y, r, c, s, neu, pal):
    """Kugeln mit weichem Rand und Glanzlicht; parallel in waagerechten Streifen, daher ohne Wettlauf."""
    hh, ww = img.shape[0], img.shape[1]
    nb = 24
    for b in prange(nb):
        y0, y1 = hh * b // nb, hh * (b + 1) // nb
        for i in range(n):
            ri = r[i]
            if y[i] + ri + 1 < y0 or y[i] - ri - 1 >= y1:
                continue
            f = neu[i]
            cr = pal[c[i], 0] * s[i]; cg = pal[c[i], 1] * s[i]; cb = pal[c[i], 2] * s[i]
            cr += (1.15 - cr) * f; cg += (1.15 - cg) * f; cb += (1.15 - cb) * f
            gl = min(1., max(0., (ri - 2.2) / 5))
            for yy in range(max(y0, int(y[i] - ri - 1)), min(y1, int(y[i] + ri + 2))):
                for xx in range(max(0, int(x[i] - ri - 1)), min(ww, int(x[i] + ri + 2))):
                    dx, dy = xx + .5 - x[i], yy + .5 - y[i]
                    d = math.sqrt(dx * dx + dy * dy)
                    a = ri + .5 - d
                    if a <= 0:
                        continue
                    a = min(a, 1.)
                    u, w = dx / ri, dy / ri
                    l = 1 - .16 * (u + w) * .7 - gl * .42 * max(0., (d / ri)) ** 3
                    h = gl * max(0., 1 - ((u + .36) ** 2 + (w + .42) ** 2) * 7) ** 1.5 * .85
                    img[yy, xx, 0] += a * (cr * l + h); img[yy, xx, 1] += a * (cg * l + h); img[yy, xx, 2] += a * (cb * l + h); img[yy, xx, 3] += a


@njit(cache=True, parallel=True)
def _fertig(img, bl, buf, st, hg):
    """Hintergrund, Kugeln und Leuchten zusammen in 8 Bit"""
    hh, ww = img.shape[0], img.shape[1]
    for yy in prange(hh):
        gy = min(max((yy + .5) / 4 - .5, 0), bl.shape[0] - 1.001); iy = int(gy); fy = gy - iy
        for xx in range(ww):
            gx = min(max((xx + .5) / 4 - .5, 0), bl.shape[1] - 1.001); ix = int(gx); fx = gx - ix
            for k in range(3):
                b = ((bl[iy, ix, k] * (1 - fx) + bl[iy, ix + 1, k] * fx) * (1 - fy) + (bl[iy + 1, ix, k] * (1 - fx) + bl[iy + 1, ix + 1, k] * fx) * fy)
                d = img[yy, xx, 3]
                v = img[yy, xx, k] / max(1., d)
                v = hg[yy, k] * (1 - min(1., d)) + v + st * b
                v = v if v < .8 else .8 + .2 * math.tanh((v - .8) / .2)
                buf[yy, xx, 2 - k] = int(min(255., v * 255 + .5))
            buf[yy, xx, 3] = 255


class Welt:
    """Alle Kugeln samt Farbe; teilen() macht aus einer Kugel m gleiche Teile mit gleicher Gesamtfläche und gleichem Impuls."""
    F = ("x", "y", "vx", "vy", "r", "s", "neu")
    I = ("c", "k", "aus")

    def __init__(self, rng, ende, flaeche, r1=21., hoch=.5, voll=.79):
        self.rng, self.n, self.ende, self.flaeche, self.r1, self.hoch, self.voll = rng, 0, ende, flaeche, r1, hoch, voll
        for f in self.F:
            setattr(self, f, np.zeros(NMAX, np.float32))
        for f in self.I:
            setattr(self, f, np.zeros(NMAX, np.int32))
        self.hit = np.zeros(NMAX, np.float32)
        self.ziel = None                                  # sonst Funktion: Zielradius je Kugel

    def neu_kugel(self, x, y, vx, vy, c, r=None):
        i, m = self.n, len(x)
        if i + m > NMAX:
            raise RuntimeError("zu viele Kugeln")
        z = slice(i, i + m)
        self.x[z], self.y[z], self.vx[z], self.vy[z], self.c[z] = x, y, vx, vy, c
        self.r[z] = self.radius() if r is None else r
        self.s[z], self.neu[z], self.k[z], self.aus[z] = self.rng.uniform(.88, 1.1, m), 1, -1, 0
        self.n += m

    def radius(self):
        n = max(1, self.n)
        f = self.voll * min(1, n / self.ende) ** self.hoch
        return min(self.r1, math.sqrt(f * self.flaeche / (n * math.pi)))

    def teilen(self, i, m, farbe_, schub, marke=0):
        """i: Indizes; jede dieser Kugeln wird zu m Kugeln der Farbe farbe_"""
        if not len(i):
            return
        r0 = self.r[i] / math.sqrt(m)
        a0 = self.rng.uniform(0, 2 * math.pi, len(i))
        ab, x, y, vx, vy = self.r[i] - r0, self.x[i].copy(), self.y[i].copy(), self.vx[i].copy(), self.vy[i].copy()
        for q in range(m):
            ca, sa = np.cos(a0 + 2 * math.pi * q / m), np.sin(a0 + 2 * math.pi * q / m)
            if q == 0:
                self.x[i], self.y[i], self.vx[i], self.vy[i] = x + ab * ca, y + ab * sa, vx + schub * ca, vy + schub * sa
                self.r[i], self.c[i], self.neu[i], self.k[i] = r0, farbe_, 1, marke
            else:
                n = self.n
                self.neu_kugel(x + ab * ca, y + ab * sa, vx + schub * ca, vy + schub * sa, farbe_, r0)
                self.k[n:self.n] = marke

    def behalten(self, ok):
        ok = np.flatnonzero(ok)
        for f in self.F + self.I + ("hit",):
            a = getattr(self, f)
            a[:len(ok)] = a[ok]
        self.n = len(ok)

    def weiter(self, arena, obs=None, g=0., e=.96, ew=1., sub=8, iters=2, drall=0., vmax=1100., druck=.05, reibung=0.):
        n = self.n
        if not n:
            return
        ziel = self.radius() if self.ziel is None else self.ziel(self)
        d = ziel - self.r[:n]
        self.r[:n] += np.where(d > 0, d * .13, d * .22)
        self.neu[:n] *= .84
        if reibung:
            self.vx[:n] *= 1 - reibung; self.vy[:n] *= 1 - reibung
        ob = np.zeros((0, 8)) if obs is None else np.array(obs, float)
        # nach Lage ordnen: Nachbarn liegen dann auch im Speicher beieinander
        if n > 1500:
            o = np.lexsort(((self.x[:n] / 24).astype(np.int32), (self.y[:n] / 24).astype(np.int32)))
            for f in self.F + self.I:
                a = getattr(self, f)
                a[:n] = a[:n][o]
        _schritt(n, self.x, self.y, self.vx, self.vy, self.r, self.aus, sub, iters, g, e, ew, drall, np.array(arena, float), ob, self.hit, vmax, druck)
        if not np.isfinite(self.x[:n]).all():
            raise RuntimeError("Simulation instabil")


# ================================================================ Bild
def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c < .0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - .055)


class Leinwand:
    def __init__(self, farbwelt, seed):
        self.p = p = FARBEN[farbwelt]
        q = random.Random(f"farben-{seed}")
        a, n = q.random(), 12
        # Nachbarwellen sollen sich klar unterscheiden: goldener Schnitt durch die Farbwelt, hell und dunkel im Wechsel
        self.pal = np.array([srgb(farbe(p, (a + i * .381966) % 1, .73 + (.09 if i % 2 else -.09), .18)) for i in range(n)], np.float32)
        self.buf = np.zeros((H, W, 4), np.uint8)
        self.c = skia.Surface(self.buf, colorType=skia.kBGRA_8888_ColorType).getCanvas()
        self.img = np.zeros((H, W, 4), np.float32)              # Farbe mal Deckung, Deckung
        b = srgb(np.array(p["boden"]) * .55)
        u = np.abs((np.arange(H) - CY) / 950)[:, None]
        self.hg = (b * np.clip(1 - u * .8, .15, 1)).astype(np.float32)

    def farbe(self, i, a=255):
        return skia.Color(*[int(min(255, 255 * v)) for v in self.pal[i % len(self.pal)]], a)

    def kugeln(self, w, leuchten=.5):
        from scipy.ndimage import gaussian_filter
        self.img[:] = 0
        n = w.n
        _malen(self.img, n, w.x, w.y, w.r, w.c % len(self.pal), w.s, w.neu * .6, self.pal)
        k = self.img[::2, ::2].reshape(H // 4, 2, W // 4, 2, 4).mean((1, 3))
        k = k[..., :3] / np.maximum(1, k[..., 3:])
        b = gaussian_filter(k, (5, 5, 0)) * .6 + gaussian_filter(k, (16, 16, 0)) * .5
        # volle Flächen sollen satt bleiben und nicht überstrahlen
        _fertig(self.img, b.astype(np.float32), self.buf, leuchten, self.hg)

    def rahmen(self, ecken, R, rot=0, puls=0., luecke=None):
        c = self.c
        weg = skia.Path()
        R += 5
        if ecken == 0:
            if luecke:
                m, h = luecke
                weg.addArc(skia.Rect.MakeLTRB(CX - R, CY - R, CX + R, CY + R), math.degrees(m + h), 360 - 2 * math.degrees(h))
            else:
                weg.addCircle(CX, CY, R)
        else:
            a = [rot + 2 * math.pi * (k + .5) / ecken for k in range(ecken)]
            q = R / math.cos(math.pi / ecken)
            weg.addPoly([skia.Point(CX + q * math.cos(t), CY + q * math.sin(t)) for t in a], True)
        st, st2 = (skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeJoin=skia.Paint.kRound_Join, StrokeCap=skia.Paint.kRound_Cap) for _ in "12")
        st.setColor(skia.Color(255, 255, 255, int(40 + 110 * puls))); st.setStrokeWidth(20)
        st.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 11))
        c.drawPath(weg, st)
        st2.setColor(skia.ColorWHITE); st2.setStrokeWidth(7 + 3 * puls)
        c.drawPath(weg, st2)

    def balken(self, o, farben, rund=6):
        """Rechteck o = (cx, cy, hx, hy, Winkel) mit Verlauf quer dazu"""
        c = self.c
        c.save()
        c.translate(float(o[0]), float(o[1])); c.rotate(math.degrees(o[4]))
        r = skia.Rect.MakeLTRB(-float(o[2]), -float(o[3]), float(o[2]), float(o[3]))
        quer = [(-float(o[2]), 0), (float(o[2]), 0)] if o[2] < o[3] else [(0, -float(o[3])), (0, float(o[3]))]
        c.drawRoundRect(r, rund, rund, skia.Paint(AntiAlias=True, Shader=skia.GradientShader.MakeLinear(quer, farben, [0, .3, 1])))
        c.restore()

    def metall(self, i=None):
        if i is None:
            return [skia.Color(196, 202, 220), skia.ColorWHITE, skia.Color(120, 126, 150)]
        v = self.pal[i % len(self.pal)] * 255
        h = lambda q, w=0.: skia.Color(*[int(min(255, z * q + 255 * w)) for z in v])
        return [h(.8), h(.9, .35), h(.5)]

    def kopf(self, n, regel, puls):
        text(self.c, f"{n:,}", W / 2, 322, 124 * (1 + .09 * puls), outline=14)
        text(self.c, regel, W / 2, 400, 46, "#D9DDF2", outline=8)


# ================================================================ Klang
class Ton:
    """Sammelt, was im Bild wirklich passiert, und macht daraus leise Plopps, Perlen und Töne."""
    def __init__(self, v):
        self.v, self.ev = v, []

    def __call__(self, t, art, x=CX, st=1., n=1):
        self.ev.append((t, art, x, st, n))

    def mischen(self, dur, rng):
        mx, v = Mix(dur), self.v
        sk, tief = SKALEN[v["skala"]], 57 + v["ton"]
        tt = np.arange(int(.09 * SR)) / SR
        koerner = []
        for i in range(40):
            if v["klang"] == "plopp":                     # Wassertropfen: kurzer, nach oben ziehender Ton
                f = note(int(rng.integers(5, 16)), tief, sk) * rng.uniform(.985, 1.015)
                ph = 2 * np.pi * np.cumsum(f * (1 + .9 * (1 - np.exp(-tt * 45)))) / SR
                koerner.append(np.sin(ph) * np.exp(-tt * rng.uniform(45, 80)) * np.minimum(1, tt / .0015))
            elif v["klang"] == "perle":
                q = rng.uniform(.8, 1.3)
                koerner.append(modal([q * 3100, q * 5300, q * 7900], [.016, .010, .006], [1, .6, .35], rng, .2, .5))
            elif v["klang"] == "holz":
                q = rng.uniform(.8, 1.3)
                koerner.append(modal([q * 690, q * 1630, q * 2900], [.03, .015, .008], [1, .5, .28], rng, .15, 1.))
            else:                                         # Glöckchen
                f = note(int(rng.integers(8, 19)), tief, sk)
                koerner.append(modal([f, f * 2.76, f * 5.4], [.14, .05, .02], [1, .35, .1], rng, .08, .6))
        stab = [modal([f, f * 2, f * 3.01, f * 5.4], [.55, .26, .12, .05], [1, .25, .12, .12], rng, .05, 1.5) for f in (note(i, tief - 12, sk) for i in range(28))]
        td = np.arange(int(.5 * SR)) / SR
        wumm = np.sin(2 * np.pi * (52 * td + 2.2 * (1 - np.exp(-td * 30)))) * np.exp(-td * 9) * np.minimum(1, td / .004)
        rauh = rng.normal(size=int(.5 * SR))
        from scipy.signal import butter, sosfilt
        hauch = sosfilt(butter(2, [350, 2400], "band", fs=SR, output="sos"), rauh) * np.minimum(1, td / .05) * np.exp(-td * 9)
        klirr = sum(np.roll(np.pad(modal([q * 2300, q * 4100, q * 6900], [.09, .05, .03], [1, .7, .5], rng, .3, .8), (0, SR))[:SR], int(rng.uniform(0, .16) * SR)) * rng.uniform(.3, 1)
                    for q in rng.uniform(.6, 1.7, 16))
        for t, art, x, st, n in self.ev:
            pan = .75 * (x - CX) / 540
            if art == "korn":                             # viele gleichzeitig: wenige Körner, dafür etwas lauter
                k = min(n, 7)
                for _ in range(k):
                    mx.add(t + rng.uniform(0, DT), koerner[rng.integers(40)], .17 * st * (n / k) ** .22, np.clip(pan + rng.normal(0, .2), -1, 1))
            elif art == "note":
                i = min(27, max(0, int(n)))
                mx.add(t, stab[i], .55 * st * (1 - .012 * i), pan)
            elif art == "wumm":
                mx.add(t, wumm, .75 * st, pan)
            elif art == "hauch":
                mx.add(t, hauch, .5 * st, pan)
            elif art == "klirr":
                mx.add(t, klirr, .17 * st, pan)
        return mx.finish(dur, rng, .2, 1.1)


def koerner(ton, t, x, st=1.):
    """Teilungen dieses Bildes, auf drei Zonen links/Mitte/rechts verteilt"""
    if len(x):
        for lo, hi in ((0, 380), (380, 700), (700, 1080)):
            k = x[(x >= lo) & (x < hi)]
            if len(k):
                ton(t, "korn", float(k.mean()), st, len(k))


def rahmenflaeche(ecken, R):
    return math.pi * R * R if ecken == 0 else ecken * R * R * math.tan(math.pi / ecken)


def finale(w, ton, t, art, c, neu):
    """Gemeinsamer Schluss. art 'regen': der Rahmen springt auf, alles fällt. 'voll': der volle Kreis atmet nach."""
    if neu:
        ton(t, "wumm", CX, 1.1)
        if art == "regen":
            ton(t, "klirr", CX, 1.2)
            n = w.n
            dx, dy = w.x[:n] - CX, w.y[:n] - CY
            q = w.rng.uniform(.5, 1.9, n)
            w.vx[:n] += dx * q; w.vy[:n] += dy * q - 260
        for i in range(5):
            ton(t + .05 * i, "note", CX + 90 * (i - 2), .6, 10 + 2 * i)
    if art == "regen":
        w.weiter((CX, CY, 0, 0, 0, 0, 0), g=1900, sub=4, iters=1, e=.3, vmax=2600)
        n = w.n
        w.behalten((w.y[:n] < H + 40) & (w.x[:n] > -40) & (w.x[:n] < W + 40))
        if w.n and w.rng.random() < .8:
            k = np.flatnonzero(w.vy[:w.n] > 500)
            if len(k):
                koerner(ton, t, w.x[k[:: max(1, len(k) // 9)]], .5)


# ------------------------------------------------ 1 Presse
def presse(v, rng, ton, cv):
    m, T, a, ecken, R = v["m"], v["takt"], v["winkel"], v["ecken"], v["R"]
    F = rahmenflaeche(ecken, R)
    w = Welt(rng, v["ende"], F - 2 * 30 * 2 * v["hoehe"] - 2 * R * 16)
    w.neu_kugel([CX + 30], [CY - 20], [90.], [-60.], 0)
    hy, xmax, xmin = v["hoehe"], R - 74, v["spalt"] + 14
    ca, sa = math.cos(a), math.sin(a)

    halt = 1e9                                                # ab hier bleiben die Platten offen, der Kreis füllt sich

    def ort(t):
        u = (t % T) / T if t < halt else 0
        s = ease(u / .44) ** 1.5 if u < .44 else 1. if u < .5 else 1 - ease((u - .5) / .5)
        return xmax + (xmin - xmax) * s

    def platten(t):
        p0, p1 = ort(t), ort(t + DT)
        out = []
        for s in (-1, 1):
            out.append((CX + s * ca * p0, CY + s * sa * p0, 14, hy, a, s * ca * (p1 - p0) / DT, s * sa * (p1 - p0) / DT, 0))
            l = (R + 40 - p0) / 2
            out.append((CX + s * ca * (p0 + l), CY + s * sa * (p0 + l), l, 8, a, s * ca * (p1 - p0) / DT, s * sa * (p1 - p0) / DT, 0))
        return out
    t, hub, puls, ende, zahl, aus = 0., 0, 0., None, 1, v["schluss"] == "regen"
    while ende is None or t < ende + (1.5 if aus else 1.1):
        zu = ort(t)
        if ende is None:
            if t < halt and int((t + .5 * T) / T) > hub:                    # ganz geschlossen
                hub += 1
                n = w.n
                dx, dy = w.x[:n] - CX, w.y[:n] - CY
                i = np.flatnonzero((np.abs(ca * dx + sa * dy) < zu) & (np.abs(-sa * dx + ca * dy) < hy + 6))
                xs = w.x[i].copy()
                w.teilen(i, m, hub, 150, hub)
                koerner(ton, t, xs)
                ton(t, "wumm", CX, .8)
                if len(i):
                    for q in (0, 2, 4):
                        ton(t + .035 * q, "note", CX + 60 * (q - 2), .5, 4 + hub % 12 + q)
                puls = 1.
            if (t % T) < DT and t < halt:
                ton(t + .02 * T, "hauch", CX, .45)
            if halt > 1e8 and (w.n >= v["ende"] or t > 16.5):
                if w.n < .5 * v["ende"]:
                    raise RuntimeError(f"Presse wird nicht voll: {w.n}")
                halt = hub * T
            if t > halt + .45:
                ende = t
        arena = (CX, CY, R, ecken, v["rot"], 0, 0)
        if ende is None or not aus:
            obs = platten(t)
            w.weiter(arena, obs, vmax=1000, reibung=.004 if w.n > 3000 else 0)
            zahl = w.n
            if ende is not None and t - ende < DT / 2:
                finale(w, ton, t, "voll", 0, True)
        else:
            finale(w, ton, t, "regen", 0, t - ende < DT / 2)
        puls *= .9
        if cv:
            cv.kugeln(w)
            if ende is None or not aus:
                cv.rahmen(ecken, R, v["rot"], puls)
                for k, o in enumerate(obs):
                    cv.balken(o, cv.metall(3 if k < 2 else 7))
            cv.kopf(zahl, v["regel"].format(m=m), puls)
        yield zahl
        t += DT


# ------------------------------------------------ 2 Klinge oder Lichtbalken
def klinge(v, rng, ton, cv):
    m, T, R, form, ecken = v["m"], v["takt"], v["R"], v["form"], v["ecken"]
    w = Welt(rng, m ** v["runden"], rahmenflaeche(ecken, R))
    q = rng.uniform(0, 2 * math.pi)
    w.neu_kugel([CX + 200], [CY + 130], [330 * math.cos(q)], [330 * math.sin(q)], 0)

    runden = 99                                               # steht fest, sobald der Kreis voll ist

    def ort(t):
        k = min(int(t / T + 1e-9), runden)
        u = ease((t / T - k) / .84) if k < runden else 0
        if form == "dreh":
            return math.pi * (k + u) - .5
        u = u if k % 2 == 0 else 1 - u                             # Balken fährt auf und ab
        if k == runden:
            u = k % 2
        return CY - R + 2 * R * u
    t, puls, ende, zahl, aus, schluss = 0., 0., None, 1, v["schluss"] == "regen", 1e9
    while ende is None or t < ende + (1.5 if aus else 1.0):
        k, o0, o1, n = int(t / T + 1e-9), ort(t), ort(t + DT), w.n
        if runden == 99 and (t + DT) // T > t // T and (w.n >= .6 * m ** v["runden"] or t > 17):
            if w.n < .3 * m ** v["runden"]:
                raise RuntimeError(f"Klinge wird nicht fertig: {w.n}")
            runden = k + 1
            schluss = runden * T
            o1 = ort(t + DT)
        if t < schluss:
            dx, dy = w.x[:n] - CX, w.y[:n] - CY
            if form == "dreh":
                ab = -math.sin(o0) * dx + math.cos(o0) * dy
                th = (np.arctan2(dy, dx) - o0) % math.pi
                tr = (np.abs(ab) < w.r[:n] + 3) | (th <= o1 - o0 + .002)
            else:
                lo, hi = min(o0, o1), max(o0, o1)
                tr = (w.y[:n] > lo - w.r[:n] - 3) & (w.y[:n] < hi + w.r[:n] + 3)
            i = np.flatnonzero(tr & (w.k[:n] != k + 1) & (abs(o1 - o0) > 1e-4))
            xs = w.x[i].copy()
            w.teilen(i, m, k + 1, 120, k + 1)
            koerner(ton, t, xs, 1 if n < 400 else .8)
            if t % T < DT:
                ton(t, "wumm", CX, .55); ton(t, "hauch", CX, .7)
                for q in (0, 2, 4):
                    ton(t + .04 * q, "note", CX + 60 * (q - 2), .5, 3 + k + q)
                puls = 1.
        elif ende is None and t > schluss + .55:
            ende = t
        if ende is None or not aus:
            w.weiter((CX, CY, R, ecken, v["rot"], 0, 0), vmax=800, reibung=.004 if w.n > 3000 else 0)
            zahl = w.n
            if ende is not None and t - ende < DT / 2:
                finale(w, ton, t, "voll", 0, True)
        else:
            finale(w, ton, t, "regen", 0, t - ende < DT / 2)
        puls *= .9
        if cv:
            cv.kugeln(w)
            if ende is None or not aus:
                cv.rahmen(ecken, R, v["rot"], puls)
                if form == "dreh":
                    cv.balken((CX, CY, R - 4, 7, o0), cv.metall())
                    cv.c.drawCircle(CX, CY, 24, skia.Paint(Color=skia.ColorWHITE, AntiAlias=True))
                    cv.c.drawCircle(CX, CY, 11, skia.Paint(Color=skia.Color(30, 32, 48), AntiAlias=True))
                else:
                    b = R if ecken else math.sqrt(max(0, R * R - (o0 - CY) ** 2))
                    p = skia.Paint(Color=cv.farbe(k + 1, 150), AntiAlias=True, StrokeWidth=34, StrokeCap=skia.Paint.kRound_Cap, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 14))
                    cv.c.drawLine(CX - b, o0, CX + b, o0, p)
                    cv.c.drawLine(CX - b, o0, CX + b, o0, skia.Paint(Color=skia.ColorWHITE, AntiAlias=True, StrokeWidth=9, StrokeCap=skia.Paint.kRound_Cap))
            cv.kopf(zahl, v["regel"].format(m=m), puls)
        yield zahl
        t += DT


# ------------------------------------------------ 3 Ringe
def ringe(v, rng, ton, cv):
    m, k, T = v["m"], v["ringe"], v["takt"]
    radien = [float(r) for r in np.linspace(v["r0"], v["R"], k)]
    w = Welt(rng, 1, 1, r1=18)
    q = rng.uniform(0, 2 * math.pi)
    w.neu_kugel([CX], [CY], [420 * math.cos(q)], [420 * math.sin(q)], 0)
    t, i, zuletzt, zahl, splitter, puls, sprung, ende, frei = 0., 0, 0., 1, [], 0., 0., None, 0.
    while ende is None or t < ende + 1.5:
        if ende is None:
            R = radien[i]
            # Zielradius: je weiter außen, desto voller
            w.flaeche, w.ende, w.hoch, w.voll = math.pi * R * R, 1, 0, .035 + (v["voll"] - .035) * ((i + .3) / (k - .7)) ** .8
            w.weiter((CX, CY, R - 6, 0, 0, 0, 0), vmax=900, drall=18, reibung=.003 if w.n > 3000 else 0)
            hits = np.flatnonzero(w.hit[:w.n] > 60)
            sprung = min(1., (t - zuletzt) / T)
            if len(hits) and w.n < 400:
                koerner(ton, t, w.x[hits[:3]], .45)
            if sprung >= 1 and len(hits):                     # ein echter Aufprall löst den Bruch aus
                a = rng.uniform(0, 2 * math.pi, 56)
                e = np.stack([np.cos(a), np.sin(a)], 1)
                splitter.append((t, e * R + (CX, CY), e * rng.uniform(160, 720, (56, 1)), rng.uniform(0, 360, 56), i))
                w.teilen(np.arange(w.n), m, i + 1, 190, i + 1)
                koerner(ton, t, w.x[:w.n:max(1, w.n // 30)])
                ton(t, "klirr", CX, .9); ton(t, "wumm", CX, .7)
                for q in (0, 2, 4):
                    ton(t + .04 * q, "note", CX + 70 * (q - 2), .55, 2 + i + q)
                i, zuletzt, puls = i + 1, t, 1.
                zahl = w.n
                if i == k:
                    ende = t
                    finale(w, ton, t, "regen", 0, True)
        else:
            finale(w, ton, t, "regen", 0, False)
        puls *= .9
        if cv:
            cv.kugeln(w)
            c = cv.c
            for j in range(i, k):
                f = cv.farbe(j + 1)
                p = skia.Paint(Color=f, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=9 if j > i else 11)
                riss = sprung if j == i else 0
                if riss > .2:                                  # Risse kündigen den Bruch an
                    z = 4 + int(riss * 9)
                    s = 2 * math.pi * radien[j] / z
                    p.setPathEffect(skia.DashPathEffect.Make([s * (1 - .22 * riss), s * .22 * riss], 0))
                c.save(); c.rotate(t * 20 * (1 if j % 2 else -1), CX, CY)
                c.drawCircle(CX, CY, radien[j], p); c.restore()
            for t0, p0, v0, rot, j in splitter:
                u = t - t0
                if u < 1.1:
                    p = skia.Paint(Color=cv.farbe(j + 1, int(255 * (1 - u / 1.1))), AntiAlias=True, StrokeWidth=9, StrokeCap=skia.Paint.kRound_Cap)
                    for (x, y), a in zip(p0 + v0 * u + (0, 700 * u * u), np.radians(rot + 300 * u)):
                        c.drawLine(x - 15 * math.cos(a), y - 15 * math.sin(a), x + 15 * math.cos(a), y + 15 * math.sin(a), p)
            cv.kopf(zahl, v["regel"].format(m=m), puls)
        yield zahl
        t += DT


# ------------------------------------------------ 4 Abprall
def abprall(v, rng, ton, cv):
    R, ecken = v["R"], v["ecken"]
    w = Welt(rng, v["ende"], rahmenflaeche(ecken, R), r1=24, voll=.87)
    w.neu_kugel([CX - 120], [CY - 250], [620.], [330.], 0)
    t, puls, zahl, ende, aus = 0., 0., 1, None, v["schluss"] == "regen"
    w.k[:1] = -99
    while ende is None or t < ende + (1.5 if aus else 1.1):
        bild = round(t * FPS)
        if ende is None or not aus:
            w.weiter((CX, CY, R, ecken, v["rot"], 0, 0), g=v["g"], e=.97, vmax=1500, druck=.06, reibung=.002 if w.n > 3000 else 0)
        else:
            finale(w, ton, t, "regen", 0, t - ende < DT / 2)
        if ende is None:
            n = w.n
            # jeder echte Aufprall zählt; eine frisch geteilte Kugel braucht einen Moment Pause
            i = np.flatnonzero((w.hit[:n] > v["hart"]) & (bild - w.k[:n] > v["pause"]))
            if len(i):
                xs = w.x[i].copy()
                stufe = 1 + int(t / v["farbtakt"])
                w.teilen(i, v["m"], stufe, 140, bild)
                koerner(ton, t, xs, 1 if n < 200 else .75)
                if n < 24:
                    ton(t, "note", float(xs[0]), .8, 6 + int(math.log2(n + 1) * 2)); puls = 1
            zahl = w.n
            if bild % round(v["farbtakt"] * FPS) == 0 and bild:
                ton(t, "wumm", CX, .5)
                for q in (0, 2, 4):
                    ton(t + .04 * q, "note", CX + 70 * (q - 2), .45, 3 + int(t / v["farbtakt"]) + q)
                puls = max(puls, .7)
            if w.n >= v["ende"] or t > 18:
                if w.n < .35 * v["ende"]:
                    raise RuntimeError(f"Abprall wird nicht voll: {w.n}")
                ende = t + DT
        elif not aus and t - ende < DT / 2:
            finale(w, ton, t, "voll", 0, True)
        puls *= .9
        if cv:
            cv.kugeln(w)
            if ende is None or not aus:
                cv.rahmen(ecken, R, v["rot"], puls)
            cv.kopf(zahl, v["regel"].format(m=v["m"]), puls)
        yield zahl
        t += DT


# ------------------------------------------------ 5 Flucht
def flucht(v, rng, ton, cv):
    m, R = v["m"], v["R"]
    w = Welt(rng, v["ende"], math.pi * R * R, r1=v["r1"], hoch=.6, voll=.74)
    w.neu_kugel([CX], [CY - 120], [220.], [0.], 0)
    t, puls, zahl, ende, raus, stufe, drin, puls_t = 0., 0., 1, None, 0, 0, 1, 0.
    while ende is None or t < ende + 1.5:
        gm = math.pi / 2 + v["dreh"] * (t - .75)                # beim ersten Auftreffen steht die Lücke unten
        if ende is None:
            # die Lücke wächst langsam mit, damit auch die vielen durchkommen
            gh_ = math.radians(min(34, v["luecke"] + 1.2 * t))
            w.weiter((CX, CY, R, 0, 0, gm, gh_), g=v["g"], e=.95, vmax=1500, druck=.06)
            n = w.n
            fort = w.aus[:n] == 1
            neu = np.flatnonzero(fort & (w.k[:n] != -7))
            w.k[neu] = -7
            if len(neu):
                raus += len(neu)
                stufe += 1
                k = m * len(neu)
                a = rng.uniform(0, 2 * math.pi, k)
                d = np.sqrt(rng.uniform(0, 1, k)) * (10 + 3 * math.sqrt(k))
                w.neu_kugel(CX + d * np.cos(a), CY - 60 + d * np.sin(a), 260 * np.cos(a), 260 * np.sin(a) - 120, 1 + int(3.2 * math.log2(raus + 1)), 5.)
                koerner(ton, t, w.x[neu])
                if raus < 14 or t - puls_t > .28:
                    ton(t, "note", float(w.x[neu[0]]), .7, 4 + (stufe * 2) % 9 + int(t / 3)); puls_t = t; puls = 1
            harte = np.flatnonzero((w.hit[:n] > 500) & ~fort)
            if len(harte):
                koerner(ton, t, w.x[harte[:3]], .28)
            w.behalten((w.y[:w.n] < H + 40) & (w.x[:w.n] > -40) & (w.x[:w.n] < W + 40))
            drin = int((w.aus[:w.n] == 0).sum())
            zahl = drin
            if drin >= v["ende"] or t > 18:
                if drin < .4 * v["ende"]:
                    raise RuntimeError(f"Flucht wird nicht voll: {drin}")
                ende = t + DT
        else:
            finale(w, ton, t, "regen", 0, t - ende < DT / 2)
        puls *= .88
        if cv:
            cv.kugeln(w, .6)
            if ende is None:
                cv.rahmen(0, R, 0, puls, (gm, gh_))
            cv.kopf(zahl, v["regel"].format(m=m), puls)
        yield zahl
        t += DT


# ------------------------------------------------ 6 Glas
def glas(v, rng, ton, cv):
    """Jede Kugel wird in drei Toren zu Hunderten und füllt das Glas um eine farbige Schicht; alles stapelt sich wirklich."""
    X, oben, boden = v["breite"] / 2, 1010., 1610.
    tore = list(zip((590., 740., 890.), v["mult"]))
    je = int(np.prod(v["mult"]))
    r_ende = math.sqrt(v["voll"] * 2 * X * (boden - oben) / (je * v["lagen"]) / math.pi)
    w = Welt(rng, 1, 1)
    stufen = np.array([15., max(9., 1.7 * r_ende), max(6.2, 1.3 * r_ende), r_ende], np.float32)
    w.ziel = lambda w_: stufen[w_.k[:w_.n] + 1]
    wand = [(CX - X - 20, (boden + 440) / 2, 20, (boden - 440) / 2, 0), (CX + X + 20, (boden + 440) / 2, 20, (boden - 440) / 2, 0)]
    zapfen, b = [], 2 * X / 5
    for z, y in enumerate((665., 815., 950.)):
        zapfen += [(CX - X + b * (j + .5 * (1 - z % 2)), y, 7.5, 7.5, math.pi / 4) for j in range(5 + z % 2)]
    fest = [o + (0, 0, 0) for o in wand + zapfen]
    grund = [(CX, boden + 30, X + 40, 30, 0, 0, 0, 0)]
    t, puls, leucht, lage, letzte, ende = 0., 0., [-9.] * 3, 0, 0., None
    aus = v["schluss"] == "regen"
    while ende is None or t < ende + (1.5 if aus else 1.0):
        if lage < v["lagen"] and t >= lage * v["takt"]:
            w.neu_kugel([CX + rng.uniform(-40, 40)], [470.], [rng.uniform(-40, 40)], [60.], lage, 15.)
            ton(t, "note", CX, .8, 4 + lage)
            lage += 1
            puls = 1.
        for i, (gy, m) in enumerate(tore):
            n = w.n
            neu = np.flatnonzero((w.y[:n] > gy) & (w.k[:n] == i - 1))
            if len(neu):
                xs = w.x[neu].copy()
                for c in np.unique(w.c[neu]):                 # jede Ladung behält ihre Farbe
                    w.teilen(neu[w.c[neu] == c], m, c, 120, i)
                koerner(ton, t, xs)
                if t - leucht[i] > .25:
                    ton(t, "note", float(xs[0]), .5, 4 + lage + 2 * i)
                leucht[i] = letzte = t
        w.weiter((CX, CY, 0, 0, 0, 0, 0), fest + (grund if ende is None or not aus else []), g=v["g"] if ende is None or not aus else 2000, e=.25, ew=.25, vmax=1000 if ende is None else 1900, sub=18, iters=1, reibung=.004)
        n = w.n
        if ende is None:
            zahl = n
        if n > 60:
            k = np.flatnonzero((w.y[:n] > oben - 60) & (np.abs(w.vy[:n]) > 300))
            koerner(ton, t, w.x[k[::max(1, len(k) // 5)]], .45)
        if ende is None and lage == v["lagen"] and t > letzte + 1.1:
            if zahl != je * v["lagen"]:
                raise RuntimeError(f"Glas: {zahl} statt {je * v['lagen']} Kugeln")
            ende, puls = t, 1.
            ton(t, "wumm", CX, 1.1)
            for i in range(5):
                ton(t + .05 * i, "note", CX + 90 * (i - 2), .6, 10 + 2 * i)
        if ende is not None and aus:
            w.behalten(w.y[:n] < H + 40)
        puls *= .9
        if cv:
            cv.kugeln(w, .45)
            c = cv.c
            for i, (gy, m) in enumerate(tore):
                u = math.exp(-9 * (t - leucht[i]))
                c.drawRect(skia.Rect.MakeLTRB(CX - X, gy - 22, CX + X, gy + 22), skia.Paint(Color=skia.Color(150, 170, 255, int(45 + 120 * u)), AntiAlias=True))
                text(c, f"x{m}", CX, gy + 15, 42, outline=8)
            for o in zapfen:
                c.drawCircle(o[0], o[1], 9.5, skia.Paint(Color=skia.Color(225, 230, 245), AntiAlias=True))
            st = skia.Paint(Color=skia.ColorWHITE, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=11, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
            p = skia.Path()
            p.moveTo(CX - X - 6, 440); p.lineTo(CX - X - 6, boden + 6)
            (p.lineTo if ende is None or not aus else p.moveTo)(CX + X + 6, boden + 6)
            p.lineTo(CX + X + 6, 440)
            c.drawPath(p, st)
            cv.kopf(zahl, v["regel"].format(m=f"{je:,}"), puls)
        yield zahl
        t += DT


SCENES = dict(presse=presse, klinge=klinge, ringe=ringe, abprall=abprall, flucht=flucht, glas=glas)
KLANG = ["plopp", "perle", "holz", "glocke"]


def variante(kind, seed):
    """Zu jedem Startwert gehört genau eine Spielart der Szene."""
    q = random.Random(f"{kind}-{seed}")
    v = dict(skala=q.randrange(len(SKALEN)), ton=q.choice([-3, -2, 0, 2, 3]), klang=q.choice(KLANG), schluss=q.choice(["voll", "regen"]),
             R=R0, rot=0., ecken=0)
    if kind == "presse":
        v.update(ecken=q.choice([0, 0, 4, 6]), m=q.choice([6, 7, 8, 9]), takt=q.choice([.8, .86, .92]), ende=q.choice([20000, 26000, 32000]), hoehe=q.choice([150, 170, 190]), spalt=q.choice([34, 40, 46]))
        v.update(winkel=q.choice([0, math.pi / 2, math.pi / 4] if v["ecken"] == 0 else [0, math.pi / 2]), regel=q.choice(["squeeze 1, get {m}", "press 1, get {m}"]))
    elif kind == "klinge":
        form = q.choice(["dreh", "dreh", "wand"])
        m, runden, takt = q.choice([(2, 15, .8), (3, 10, 1.1), (4, 7, 1.45), (5, 6, 1.6)])
        v.update(form=form, m=m, runden=runden, takt=takt, ecken=0 if form == "dreh" else q.choice([0, 4]), regel="cut 1, get {m}" if form == "dreh" else "touch the light, get {m}")
    elif kind == "ringe":
        m, k = q.choice([(3, 9), (2, 13), (4, 7)])
        v.update(m=m, ringe=k, takt=12 / k - .1, r0=q.uniform(85, 110), voll=.62, regel="break a ring, x{m}")
    elif kind == "abprall":
        v.update(ecken=q.choice([0, 0, 4, 6]), m=q.choice([2, 3]), ende=q.choice([2600, 3400, 4200]), g=q.choice([900, 1300, 0]), hart=60, pause=q.choice([9, 12]), farbtakt=q.choice([.9, 1.1]), regel="every bounce, get {m}")
    elif kind == "flucht":
        m = q.choice([4, 5, 6])
        v.update(m=m, ende=q.choice([450, 600, 750]), r1=q.choice([19, 22]), dreh=q.choice([-1, 1]) * q.uniform(1.1, 1.6), start=0., luecke=q.choice([28, 32]), g=q.choice([1100, 1500]), regel="1 escapes, {m} appear")
    else:
        v.update(mult=q.choice([(10, 10, 5), (8, 8, 8), (6, 10, 10), (5, 10, 8)]), lagen=q.choice([8, 9, 10]), takt=q.choice([.95, 1.05]), breite=q.choice([640, 720, 800]),
                 g=q.choice([1200, 1500]), voll=.80, regel="1 ball in, {m} out")
    return v


class Lauf:
    """Simulation und Bild laufen gemeinsam, weil bis zu 90.000 Kugeln je Bild zu viel zum Zwischenspeichern sind."""
    def __init__(self, kind, farbwelt, v, seed, bild=True):
        self.ton, self.v = Ton(v), v
        self.cv = Leinwand(farbwelt, seed) if bild else None
        for i, n in enumerate((6, 8, 10)):                    # sofort hörbar, auch wenn noch nichts zusammenstößt
            self.ton(.03 + .09 * i, "note", CX + 80 * (i - 1), .55, n)
        if kind in ("flucht", "abprall"):                     # hier entscheidet der Zufall über den Anfang: einen zügigen suchen
            for i in range(60):
                try:
                    z = list(SCENES[kind](v, np.random.default_rng([seed, i]), Ton(v), None))
                except RuntimeError:
                    continue
                if len(z) > 240 and z[150] > 1 and z[240] >= 5 and 8 * FPS < len(z) < 17 * FPS and max(len(list(g)) for _, g in itertools.groupby(z[:-70])) < 130:
                    break
            else:
                raise RuntimeError("kein zügiger Ablauf gefunden")
            seed = [seed, i]
        self.g = SCENES[kind](v, np.random.default_rng(seed), self.ton, self.cv)


def video(kind, farbwelt, seed, out, v=None):
    """Rechnet und schreibt das Video; gibt die Endzahl der Kugeln zurück."""
    v = v or variante(kind, seed)
    l = Lauf(kind, farbwelt, v, seed)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                               "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
                               "-maxrate", "26M", "-bufsize", "52M", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(d / "v.mp4")], stdin=subprocess.PIPE)
        n, zahl = 0, 0
        try:
            for zahl in l.g:
                ff.stdin.write(l.cv.buf.data)
                n += 1
                if n > 30 * FPS:
                    raise RuntimeError("Szene endet nicht")
        finally:
            ff.stdin.close()
            code = ff.wait()
        if code:
            raise RuntimeError("ffmpeg")
        import soundfile as sf
        dur = n / FPS
        sf.write(d / "a.wav", l.ton.mischen(dur, np.random.default_rng(seed)), SR)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(d / "v.mp4"), "-i", str(d / "a.wav"), "-c:v", "copy",
                        "-af", "loudnorm=I=-15:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart", "-t", str(dur), str(out)], check=True)
    return zahl
