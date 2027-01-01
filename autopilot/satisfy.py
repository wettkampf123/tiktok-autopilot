"""Ruhige Videos ohne Sprache: echte Physik, Raytracing, Klang aus den tatsächlichen Aufprallen.
Testvideo: python -m autopilot demo domino ozean 7
Maße in cm (Pendel: dm), Zeit in s, echte Erdbeschleunigung, Echtzeit."""
import math
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from numba import njit

from . import trace as T
from .katalog import FARBEN

W, H, FPS, SR = 1080, 1920, 60, 48000
SKALEN = [(0, 2, 4, 7, 9), (0, 3, 5, 7, 10), (0, 2, 5, 7, 9), (0, 2, 3, 7, 9)]      # Fünftonleitern


def lch(h, L=.70, C=.165):
    """Gleich helle Farben rund um den Farbkreis (OKLCH -> lineares RGB), h in Grad."""
    a, b = C * math.cos(math.radians(h)), C * math.sin(math.radians(h))
    l, m, s = ((L + .3963377774 * a + .2158037573 * b) ** 3, (L - .1055613458 * a - .0638541728 * b) ** 3, (L - .0894841775 * a - 1.291485548 * b) ** 3)
    return np.clip([4.0767416621 * l - 3.3077115913 * m + .2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - .3413193965 * s,
                    -.0041960863 * l - .7034186147 * m + 1.707614701 * s], .004, 1)


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def note(i, base=57, skala=SKALEN[0]):
    return 440 * 2 ** ((base + 12 * (i // 5) + skala[i % 5] - 69) / 12)


def farbe(p, x, L, C):
    """Farbe der Farbwelt p an der Stelle x (0..1)"""
    return lch(p["h0"] + p["span"] * x, L + p.get("L", 0) + p.get("dl", 0) * (x - .5), C * p.get("C", 1))


# Die drei Szenen so, wie sie zuerst abgenommen wurden
ORIGINAL = dict(domino=dict(form="spirale", r0=29.5, arm=3.9, gap=2.05, skala=0, ton=0),
                murmeln=dict(form="glocke", n=280, seed=4, rand=.2, skala=0, ton=0),
                pendel=dict(n=13, cycle=20, k0=16, amp=32., skala=0, ton=0))


def variante(kind, seed):
    """Zu jedem Startwert gehört genau eine Spielart der Szene."""
    q = random.Random(f"{kind}-{seed}")
    v = dict(skala=q.randrange(len(SKALEN)), ton=q.choice([-3, -2, 0, 2, 3]))
    if kind == "domino":
        v.update(form=q.choice(["spirale", "doppel", "schlange", "blume"]), r0=q.uniform(28, 31), arm=q.uniform(3.9, 4.3), gap=q.uniform(1.95, 2.15),
                 zacken=q.choice([4, 5, 6, 7]), reihen=q.choice([11, 12, 13]))
    elif kind == "murmeln":
        form = q.choice(["glocke", "zwei", "schwenk"])
        v.update(form=form, n=q.randrange(235, 256) if form == "glocke" else q.randrange(260, 286), seed=q.randrange(1, 10 ** 6))
    else:
        c = q.choice([18, 20, 22, 24])
        v.update(n=q.choice([11, 12, 13, 14, 15]), cycle=c, k0=round(c / 1.25), amp=q.uniform(28, 33))
    return v


# ================================================================ Klang
def modal(freqs, decays, amps, rng, tick=.3, tick_ms=1.2, n=None):
    n = n or int(SR * min(3., 7 * max(decays)))
    t = np.arange(n) / SR
    y = sum(a * np.exp(-t / d) * np.sin(2 * np.pi * f * t + rng.uniform(0, .6)) for f, d, a in zip(freqs, decays, amps) if f < 17000)
    y = y * np.minimum(1, t / .0004)
    k = int(SR * .006)
    y[:k] += tick * rng.normal(size=k) * np.exp(-t[:k] * 1000 / tick_ms)
    y[-200:] *= np.linspace(1, 0, 200)
    return y


class Mix:
    def __init__(self, dur):
        self.b = np.zeros((int((dur + 4) * SR), 2))

    def add(self, t, y, amp, pan=0.):
        i = int(t * SR)
        if i < 0 or i >= len(self.b):
            return
        y = y[:len(self.b) - i]
        a = (np.clip(pan, -1, 1) + 1) * np.pi / 4
        d = int(abs(pan) * .0005 * SR)                      # Laufzeitunterschied zwischen den Ohren
        for c, g in ((0, math.cos(a)), (1, math.sin(a))):
            o = i + (d if (c == 0) == (pan > 0) else 0)
            z = y[:len(self.b) - o]
            self.b[o:o + len(z), c] += amp * g * z

    def finish(self, dur, rng, wet=.18, room=.9, fade=.6, loop=False):
        from scipy.signal import butter, fftconvolve, sosfilt
        n = int(SR * room * 2)
        t = np.arange(n) / SR
        ir = rng.normal(size=(n, 2)) * np.exp(-t / (room / 4.5))[:, None] * np.minimum(1, t / .012)[:, None]
        ir = sosfilt(butter(1, [250, 5200], 'band', fs=SR, output='sos'), ir, axis=0)
        ir /= np.sqrt((ir ** 2).sum(0))
        y = self.b + wet * np.stack([fftconvolve(self.b[:, c], ir[:, c])[:len(self.b)] for c in (0, 1)], 1)
        y = sosfilt(butter(2, 35, 'high', fs=SR, output='sos'), y, axis=0)
        k = int(dur * SR)
        if loop:                                            # Ausklang an den Anfang legen
            tail = y[k:2 * k]
            y = y[:k].copy()
            y[:len(tail)] += tail
        else:
            y = y[:k].copy()
            f = int(fade * SR)
            y[-f:] *= np.linspace(1, 0, f)[:, None] ** 1.5
        y /= np.percentile(np.abs(y), 99.9) + 1e-9
        return np.tanh(y * .9) * .8


# ================================================================ 1 Domino
def spirale(r0, arm, gap, eps=0., k=5):
    """Von außen zur Mitte; eps > 0 wellt die Bahn zur Blume."""
    pts, th, r = [], 0., r0
    while r > 3.0:
        e = eps * min(1., max(0., (r - 9.5) / 8))
        f = 1 + e * math.cos(k * th)
        pts.append((r * f * math.cos(th), r * f * math.sin(th)))
        b = (arm if r > 9.5 else min(14., arm + (9.5 - r) * 6)) / (2 * math.pi)     # am Ende zur Mitte hin
        ds = gap / math.hypot(r * f, b * f + r * e * k * math.sin(k * th))
        th += ds
        r -= b * ds
    return np.array(pts)


def gleichmaessig(p, gap):
    """Punkte im festen Abstand entlang einer fein abgetasteten Linie"""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    t = np.arange(0, s[-1], gap)
    return np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)


def domino_bahn(v):
    form, gap = v["form"], v["gap"]
    if form == "spirale":
        return spirale(v["r0"], v["arm"], gap)
    if form == "blume":
        return spirale(v["r0"] / 1.07, v["arm"] + .9, gap, .07, v["zacken"])
    bogen = lambda c, r, a, b: np.stack([c[0] + r * np.cos(np.linspace(a, b, 60)), c[1] + r * np.sin(np.linspace(a, b, 60))], 1)
    if form == "doppel":                                     # hinein, S-Bogen durch die Mitte, auf der zweiten Spur hinaus
        b, R = 2 * v["arm"] / (2 * math.pi), 7.4
        th = np.linspace(0, (v["r0"] - R) / b, 4000)
        ein = np.stack([(v["r0"] - b * th) * np.cos(th), (v["r0"] - b * th) * np.sin(th)], 1)
        A, w = ein[-1], th[-1]
        return gleichmaessig(np.concatenate([ein, bogen(A / 2, R / 2, w, w + math.pi)[1:], bogen(-A / 2, R / 2, w, w - math.pi)[1:], -ein[::-1][1:]]), gap)
    m, p, x = v["reihen"], 6.4, 13.5                         # Schlange: Reihen mit Kehren
    y0, teile = -(m - 1) * p / 2, []
    for i in range(m):
        y, sg = y0 + i * p, 1 if i % 2 == 0 else -1
        teile.append(np.array([(-sg * x, y), (sg * x, y)]))
        if i < m - 1:
            teile.append(bogen((sg * x, y + p / 2), p / 2, -math.pi / 2, sg * math.pi - math.pi / 2)[1:-1])
    return gleichmaessig(np.concatenate(teile), gap)


def domino_sim(v):
    import mujoco
    hx, hy, hz = .375, 1.2, 2.4                              # 7,5 x 24 x 48 mm
    pts = domino_bahn(v)
    d = np.gradient(pts[:, :2], axis=0)
    yaw = np.arctan2(d[:, 1], d[:, 0])
    n = len(pts)
    R = 1.9
    e = pts[-1, :2] + (hx + 1.75 + R) * d[-1] / np.linalg.norm(d[-1])
    body = "".join(f'<body pos="{x:.5f} {y:.5f} {hz}" euler="0 0 {a:.6f}"><freejoint/><geom type="box" size="{hx} {hy} {hz}" density="1.1"/></body>'
                   for (x, y), a in zip(pts, yaw))
    xml = f"""<mujoco><compiler angle="radian"/><option timestep="0.0005" gravity="0 0 -981" integrator="implicitfast" cone="elliptic" iterations="30"/>
    <size memory="400M"/><default><geom friction="0.35 0.01 0.005" solref="0.0015 0.7" solimp="0.95 0.99 0.005" condim="3"/></default>
    <worldbody><geom type="plane" size="100 100 1" friction="0.5 0.01 0.005"/>{body}
    <body pos="{e[0]:.4f} {e[1]:.4f} {R}"><freejoint/><geom type="sphere" size="{R}" density="6" condim="6" friction="0.5 0.02 0.03"/></body></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    m.opt.enableflags |= int(getattr(mujoco.mjtEnableBit, "mjENBL_SLEEP", 0))
    D = mujoco.MjData(m)
    mujoco.mj_forward(m, D)
    if (D.contact.geom[:, 0] > 0).any():
        raise RuntimeError('Steine überlappen beim Start')
    dt = m.opt.timestep
    per = round(1 / FPS / dt * 3) / 3
    P, Q = [], []
    ev, last = [], {}
    push = .3
    step = 0
    depth = 0.
    f, lag, neu, ruhe = -1, np.zeros(n, bool), 0, 0
    while ruhe < (3.1 * FPS if lag.all() else 1.5 * FPS):          # bis alles liegt oder die Kette stockt
        f += 1
        while step * dt < f / FPS - 1e-9:
            t = step * dt
            D.xfrc_applied[1] = 0
            if push < t < push + .05:                        # ein sanfter Fingertipp gegen den ersten Stein
                w = m.body_mass[1] * 620
                D.xfrc_applied[1, :3] = (w * math.cos(yaw[0]), w * math.sin(yaw[0]), 0)
                D.xfrc_applied[1, 3:] = np.cross((0, 0, hz * .8), D.xfrc_applied[1, :3])
            pre = D.qvel.copy()
            mujoco.mj_step(m, D)
            step += 1
            c = D.contact
            if D.ncon and t > push:
                g = c.geom
                k = np.nonzero((g[:, 0] > 0) | (np.abs(pre[(g[:, 1] - 1) * 6 + 2]) > 4))[0]
                depth = min(depth, float(c.dist.min()))
                for j in k:
                    a, b = sorted((int(g[j, 0]), int(g[j, 1])))
                    key = (a, b)
                    old = last.get(key, -1)
                    last[key] = t
                    if t - old < .03:
                        continue
                    def vel(i):
                        if i == 0:
                            return np.zeros(3)
                        q = pre[(i - 1) * 6:(i - 1) * 6 + 6]
                        M = D.xmat[i].reshape(3, 3)
                        return q[:3] + np.cross(M @ q[3:], c.pos[j] - D.xpos[i])
                    vn = abs(float((vel(b) - vel(a)) @ c.frame[j, :3]))
                    if vn > 3:
                        ev.append((t, a, b, vn, *c.pos[j]))
        P.append(D.xpos[1:].astype(np.float32))
        Q.append(D.xquat[1:].astype(np.float32))
        lag |= D.xmat[1:n + 1, 8] < .9
        ruhe = ruhe + 1 if lag.sum() == neu and f > push * FPS else 0
        neu = lag.sum()
    if not lag.all():
        raise RuntimeError(f'Die Kette stockt nach {lag.sum()} von {n} Steinen')
    P, Q = np.array(P), np.array(Q)
    return dict(P=P, Q=Q, ev=np.array(ev), n=n, R=R, half=(hx, hy, hz), depth=depth, yaw=yaw)


def quat(q):
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2).astype(np.float32)


class Domino:
    sim = staticmethod(domino_sim)

    def __init__(self, s, v, pal):
        self.s, self.v = s, v
        n = self.anzahl = s["n"]
        sc = self.sc = T.Scene(n + 1)
        sc.kind[:n] = T.BOX
        sc.h[:n] = s["half"]
        sc.h[n] = s["R"]
        sc.col[:n] = (.80, .76, .70)
        for i in range(n):
            sc.col2[i] = farbe(pal, i / n, .64, .18)
        sc.mat[n], sc.col[n] = T.METAL, (1., .70, .28)
        sc.pc[0], sc.pg[0] = pal["boden"], .55
        sc.pg[2], sc.pc[2] = 200., np.array(pal["boden"]) * .55
        sc.sun, sc.amb, sc.cell, sc.ao_len = 1.75, .38, 2.6, 4.
        sc.light[:] = (-45, -35, 85)
        up = quat(s["Q"].reshape(-1, 4))[:, 2, 2].reshape(len(s["Q"]), -1)[:, :n]
        self.tilt = np.array([np.argmax(up[:, i] < .9) if (up[:, i] < .9).any() else 10 ** 6 for i in range(n)])
        self.end = self.tilt.max() / FPS
        self.dur = round(self.end + 2.9, 1)
        if (np.diff(self.tilt) < -1).any():
            raise RuntimeError("Steine fallen nicht der Reihe nach")
        if not (s["ev"][:, 2] == n + 1).any():
            raise RuntimeError("Die goldene Kugel wird nicht getroffen")
        self.p0 = s["P"][0][0, :2].astype(float)

    def at(self, f):
        s, sc, n = self.s, self.sc, self.s["n"]
        sc.c[:], sc.R[:] = s["P"][f], quat(s["Q"][f])
        t = f / FPS
        # ruhige Fahrt: nah am ersten Stein beginnen, dann langsam über die Spirale steigen
        q, u = ease((t - .45) / (.7 * self.end)), t / self.dur
        if self.v["form"] == "schlange":
            hoch = 1.9 * (abs(self.p0[1]) + 6)
            near, far = np.array([self.p0[0] - 25, self.p0[1] - 9, 12]), np.array([4 * math.sin(1.5 * u), -.25 * hoch, hoch])
            eye, vor = near * (1 - q) + far * q, (3.5, 2.5)
        else:
            a = -.62 - .55 * u
            r, z = 46 * (1 - q) + 30 * q, 12 * (1 - q) + 106 * q * self.v["r0"] / 29.5
            eye, vor = np.array([r * math.cos(a), r * math.sin(a), z]), (-2.5, 3.5)
        look = np.array([self.p0[0] + vor[0], self.p0[1] + vor[1], 1.5]) * (1 - q) ** 1.6
        return T.camera(eye, look, 34, W), 1.15

    def sound(self, rng):
        s, mx, n = self.s, Mix(self.dur), self.s["n"]
        tones = [[modal([f * 2, f * 5.4, f * 8.9, 2900 * rng.uniform(.94, 1.06), 4700], [.034, .018, .011, .012, .007], [.75, .4, .25, .55, .4], rng, .4, .8)
                  for _ in range(4)] for f in (note(i, 57 + self.v["ton"], SKALEN[self.v["skala"]]) for i in range(15))]
        thud = [modal([190 * q, 430 * q, 1150 * q], [.03, .018, .008], [1, .5, .25], rng, .12, 2.) for q in (.9, 1, 1.1)]
        bell = modal([note(0, 84 + self.v["ton"]) * q for q in (.5, 1, 1.5, 2, 2.76, 4.1, 5.4)], [1.6, 1.3, .8, .7, .45, .25, .15], [.35, 1, .25, .45, .3, .2, .12], rng, .1)
        rang = False
        for t, a, b, v, x, y, z in s["ev"]:
            a, b = int(a), int(b)
            q = min(1.5, v / 60)
            if b == n + 1 and a > 0:
                if not rang:
                    mx.add(t, bell, 2.2); rang = True
            elif a == 0:
                mx.add(t, thud[b % 3], .22 * q, x / 45)
            else:
                mx.add(t, tones[int(14.9 * min(a, n) / n)][b % 4], .8 * q ** .8 + .05, x / 45)
        return mx.finish(self.dur, rng, .2, 1.1)


# ================================================================ 2 Murmelbrett
@njit(cache=True)
def marble_sim_(x0, v0, t0, r, pegs, pr, walls, wt, wtop, xw, yb, yf, dur, dt, fps, e_n, mu, maxev):
    """Kugeln mit Masse, Drehung, Reibung, Stoßzahl e_n; Feder-Dämpfer-Stoß, 1/dt Schritte je Sekunde."""
    n, m = len(x0), len(pegs)
    nw = len(walls)
    x, v, w = x0.copy(), v0.copy(), np.zeros((n, 3))
    frames = int(dur * fps)
    out = np.zeros((frames, n, 3), np.float32)
    touch = np.zeros((n, n + m + nw + 5), np.int32)
    ev = np.zeros((maxev, 6))
    ne = 0
    k = (math.pi / 6.5e-4) ** 2 * .5                        # Stoßdauer rund 0,65 ms bei Kugel gegen Kugel
    zeta = -math.log(e_n) / math.sqrt(math.pi ** 2 + math.log(e_n) ** 2)
    worst = 0.
    cs = 2 * r * 1.02
    gx, gz = int(2 * xw / cs) + 3, 90
    head = np.full((gx, gz), -1, np.int32)
    nxt = np.full(n, -1, np.int32)
    F, M = np.zeros((n, 3)), np.zeros((n, 3))
    energy = np.zeros(frames)
    I = .4 * r * r
    f, steps = 0, int(dur / dt)
    for st in range(steps):
        t = st * dt
        if t >= f / fps - 1e-9 and f < frames:
            for i in range(n):
                for a in range(3):
                    out[f, i, a] = x[i, a]
                if t >= t0[i]:
                    energy[f] += .5 * (v[i, 0] ** 2 + v[i, 1] ** 2 + v[i, 2] ** 2) + 981 * x[i, 2] + .5 * I * (w[i, 0] ** 2 + w[i, 1] ** 2 + w[i, 2] ** 2)
            f += 1
        head[:] = -1
        for i in range(n):
            F[i] = 0.; M[i] = 0.
            if t < t0[i]:
                continue
            F[i, 2] = -981.
            a, b = min(max(int((x[i, 0] + xw) / cs) + 1, 0), gx - 1), min(max(int(x[i, 2] / cs) + 1, 0), gz - 1)
            nxt[i] = head[a, b]; head[a, b] = i
        for i in range(n):
            if t < t0[i]:
                continue
            a0, b0 = min(max(int((x[i, 0] + xw) / cs) + 1, 0), gx - 1), min(max(int(x[i, 2] / cs) + 1, 0), gz - 1)
            # Partner: andere Kugeln, dann Stifte, Trennwände, Außenwände, Boden, Rückwand, Scheibe
            for part in range(3):
                cand = 0
                if part == 0:
                    lim = 9
                elif part == 1:
                    lim = m if x[i, 2] > wtop else 0
                else:
                    lim = nw + 5
                for q in range(lim):
                    j = -1
                    if part == 0:
                        a, b = a0 + q % 3 - 1, b0 + q // 3 - 1
                        if a < 0 or b < 0 or a >= gx or b >= gz:
                            continue
                        j = head[a, b]
                        if j < 0:
                            continue
                    while True:
                        ok = False
                        nx = ny = nz = 0.
                        d = 1.
                        key = 0
                        if part == 0:
                            if j > i:
                                nx, ny, nz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
                                l = math.sqrt(nx * nx + ny * ny + nz * nz)
                                d = l - 2 * r
                                key = j; ok = d < 0
                                if ok:
                                    nx /= l; ny /= l; nz /= l
                        elif part == 1:
                            nx, nz = x[i, 0] - pegs[q, 0], x[i, 2] - pegs[q, 1]
                            if abs(nz) < r + pr and abs(nx) < r + pr:
                                l = math.sqrt(nx * nx + nz * nz)
                                d = l - r - pr
                                key = n + q; ok = d < 0
                                if ok:
                                    nx /= l; nz /= l
                        else:
                            key = n + m + q
                            if q < nw:                       # Trennwand mit runder Oberkante
                                zz = min(x[i, 2], wtop)
                                nx, nz = x[i, 0] - walls[q], x[i, 2] - zz
                                if abs(nx) < r + wt and nz < r + wt:
                                    l = math.sqrt(nx * nx + nz * nz)
                                    d = l - r - wt
                                    ok = d < 0
                                    if ok:
                                        nx /= l; nz /= l
                            elif q == nw:
                                d = x[i, 2] - r; nz = 1.; ok = d < 0
                            elif q == nw + 1:
                                d = x[i, 0] + xw - r; nx = 1.; ok = d < 0
                            elif q == nw + 2:
                                d = xw - x[i, 0] - r; nx = -1.; ok = d < 0
                            elif q == nw + 3:
                                d = yb - x[i, 1] - r; ny = -1.; ok = d < 0
                            else:
                                d = x[i, 1] - yf - r; ny = 1.; ok = d < 0
                        if ok:
                            rx, ry, rz = -r * nx, -r * ny, -r * nz
                            ux = v[i, 0] + w[i, 1] * rz - w[i, 2] * ry
                            uy = v[i, 1] + w[i, 2] * rx - w[i, 0] * rz
                            uz = v[i, 2] + w[i, 0] * ry - w[i, 1] * rx
                            if part == 0:
                                ux -= v[j, 0] - (w[j, 1] * rz - w[j, 2] * ry)
                                uy -= v[j, 1] - (w[j, 2] * rx - w[j, 0] * rz)
                                uz -= v[j, 2] - (w[j, 0] * ry - w[j, 1] * rx)
                                me = .5
                            else:
                                me = 1.
                            un = ux * nx + uy * ny + uz * nz
                            worst = max(worst, -d)
                            if st - touch[i, key] > 60 and un < -4 and ne < maxev:
                                ev[ne, 0] = t; ev[ne, 1] = part if part < 2 else (2 if q <= nw + 2 else 3)
                                ev[ne, 2] = -un; ev[ne, 3] = x[i, 0]; ev[ne, 4] = x[i, 2]; ev[ne, 5] = i
                                ne += 1
                            touch[i, key] = st
                            fn = max(0., -k * d - 2 * zeta * math.sqrt(k * me) * un)
                            tx, ty, tz = ux - un * nx, uy - un * ny, uz - un * nz
                            ut = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12
                            fs = min((mu if part < 2 or q <= nw + 2 else .08) * fn, ut * me * .12 / dt) / ut      # Coulomb
                            fx, fy, fz = fn * nx - fs * tx, fn * ny - fs * ty, fn * nz - fs * tz
                            mx_, my_, mz_ = -(ry * tz - rz * ty) * fs, -(rz * tx - rx * tz) * fs, -(rx * ty - ry * tx) * fs
                            F[i, 0] += fx; F[i, 1] += fy; F[i, 2] += fz
                            M[i, 0] += mx_; M[i, 1] += my_; M[i, 2] += mz_
                            if part == 0:
                                F[j, 0] -= fx; F[j, 1] -= fy; F[j, 2] -= fz
                                M[j, 0] += mx_; M[j, 1] += my_; M[j, 2] += mz_
                        if part == 0:
                            j = nxt[j]
                            if j < 0:
                                break
                        else:
                            break
        for i in range(n):
            if t < t0[i]:
                continue
            for a in range(3):
                v[i, a] += F[i, a] * dt
                w[i, a] += M[i, a] / I * dt
                x[i, a] += v[i, a] * dt
    return out, ev[:ne], worst, energy


MB = dict(n=280, r=.42, pr=.4, s=2.0, rows=13, row=1.75, bins=14, wtop=18.5, wt=.1)


def marble_sim(v, dur=13.8, e=.3, mu=.22, dt=5e-5):
    b = {**MB, 'n': v['n']}
    rng = np.random.default_rng(v['seed'])
    xw = b["bins"] * b["s"] / 2
    pegs = []
    for q in range(b["rows"]):
        z = b["wtop"] + 2.6 + q * b["row"]
        off = 0 if q % 2 == 0 else .5
        for c in range(b["bins"] + 1):
            x = -xw + (c + off) * b["s"]
            if abs(x) < xw - v.get('rand', 1.2):             # enger am Rand würden Kugeln klemmen
                pegs.append((x, z))
    pegs = np.array(pegs)
    walls = np.array([-xw + i * b["s"] for i in range(1, b["bins"])])
    n = b["n"]
    u = np.linspace(0, 1, n)
    t0 = .15 + 10.8 * (u * .82 + .18 * np.sqrt(u))                          # erst einzelne, dann ein Strom
    top = pegs[:, 1].max() + 6
    mitte = dict(glocke=0 * t0, zwei=np.where(np.arange(n) % 2, 6.2, -6.2), schwenk=8 * np.sin(2 * np.pi * t0 / 3.7))[v['form']]
    x0 = np.stack([mitte + rng.uniform(-.35, .35, n), rng.uniform(-.15, .15, n), np.full(n, top)], 1)
    v0 = np.stack([rng.normal(0, 2, n), np.zeros(n), np.full(n, -45.)], 1)
    P, ev, worst, en = marble_sim_(x0, v0, t0, b["r"], pegs, b["pr"], walls, b["wt"], b["wtop"], xw, .6, -.6, dur, dt, FPS, e, mu, 200000)
    if worst > .25 * b['r'] or not np.isfinite(P).all():
        raise RuntimeError('Kugeln durchdringen sich')
    if P[-1][:, 2].max() > b['wtop'] - .3:
        raise RuntimeError(f"Ein Fach läuft über (Höhe {P[-1][:, 2].max():.1f}, Kugeln je Fach {np.bincount(((P[-1][:, 0] + xw) / b['s']).astype(int).clip(0))})")
    if np.abs(P[-1] - P[-24]).max() > .25:
        raise RuntimeError('Kugeln liegen am Ende noch nicht')
    return dict(P=P, ev=ev, pegs=pegs, walls=walls, xw=xw, worst=worst, t0=t0, energy=en, top=top)


class Murmeln:
    dur = 13.6
    sim = staticmethod(marble_sim)

    def __init__(self, s, v, pal):
        self.s, self.v, b = s, v, MB
        self.anzahl = v["n"]
        n, m, nw = v["n"], len(s["pegs"]), len(s["walls"])
        sc = self.sc = T.Scene(n + m + nw + 2)
        sc.h[:n] = b["r"]
        sc.mat[:n] = T.GLASS
        self.bin = np.clip(((s["P"][-1][:, 0] + s["xw"]) / b["s"]).astype(int), 0, b["bins"] - 1)
        cnt = np.bincount(self.bin, minlength=b["bins"])
        pos = (np.cumsum(cnt) - cnt / 2) / n
        for i in range(n):                                   # Farbe = Fach, in dem die Kugel wirklich landet
            sc.col[i] = farbe(pal, pos[self.bin[i]], .74, .17)
        yaxis = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
        a = slice(n, n + m)
        sc.kind[a], sc.mat[a], sc.col[a], sc.R[a] = T.CAP, T.METAL, pal["metall"], yaxis
        sc.c[a] = np.stack([s["pegs"][:, 0], np.zeros(m), s["pegs"][:, 1]], 1)
        sc.h[a] = (b["pr"], .6, 1)
        a = slice(n + m, n + m + nw)
        sc.kind[a] = T.BOX
        sc.c[a] = np.stack([s["walls"], np.zeros(nw), np.full(nw, (b["wtop"] + .1) / 2)], 1)
        sc.h[a] = (b["wt"], .6, (b["wtop"] + .1) / 2)
        sc.col[a] = sc.col2[a] = (.30, .17, .09)
        for q, sg in enumerate((-1, 1)):
            i = n + m + nw + q
            sc.kind[i], sc.c[i], sc.h[i] = T.BOX, (sg * (s["xw"] + .3), 0, 30), (.3, .6, 32)
            sc.col[i] = sc.col2[i] = (.30, .17, .09)
        sc.pd[1] = -.6
        sc.pc[1], sc.pg[1] = 2 * np.array(pal["boden"]), .0
        sc.pc[0], sc.pg[0] = pal["boden"], .5
        sc.sun, sc.amb, sc.cell, sc.ao_len = 2.3, .50, 1.1, 2.2
        sc.light[:], sc.light_r = (-38, -70, 105), 9
        self.n = n

    def at(self, f):
        s, sc = self.s, self.sc
        t = f / FPS
        sc.c[:self.n] = s["P"][f]
        late = s["t0"] > t
        k = np.arange(late.sum())                            # wartende Kugeln unsichtbar hinter der Rückwand
        sc.c[:self.n][late] = np.stack([k % 25 - 12., np.full(len(k), 2.5), 5. + 2 * (k // 25)], 1)
        q = ease((t - .5) / 3.6)
        zc = (s["top"] - 11) * (1 - q) + 22.2 * q
        breit = self.v["form"] != "glocke"                 # dann sind auch die Randfächer voll
        d = (56 if breit else 34) * (1 - q) + (72 if breit else 66) * q
        e = ease((t - 8.6) / 4)
        zc, d = zc * (1 - e) + 13.5 * e, d * (1 - e) + (70 if breit else 57) * e
        sway = 5 * math.sin(t * .35)
        return T.camera((sway, -d, zc + 5), (0, 0, zc), 23.5, W), 1.25

    def sound(self, rng):
        s, mx = self.s, Mix(self.dur)
        xw = s["xw"]
        ting = [[modal([f, f * 2.76, f * 5.4], [.16, .06, .025], [1, .4, .15], rng, .12, .6) for _ in range(3)] for f in (note(i, 69 + self.v["ton"], SKALEN[self.v["skala"]]) for i in range(15))]
        glas = [modal([q * 3300, q * 5600, q * 8100, q * 11200], [.016, .011, .007, .004], [1, .7, .45, .25], rng, .2, .5) for q in rng.uniform(.82, 1.25, 24)]
        holz = [modal([q * 620, q * 1480, q * 2700], [.028, .014, .007], [1, .55, .3], rng, .15, 1.) for q in rng.uniform(.9, 1.15, 12)]
        for t, k, v, x, z, i in s["ev"]:
            k = int(k); q = min(1.6, v / 90); pan = .8 * x / xw
            if k == 1:
                mx.add(t, ting[int(np.clip((x + xw) / (2 * xw) * 15, 0, 14))][int(i) % 3], .20 * q ** 2.2, pan)
            elif k == 0:
                mx.add(t, glas[rng.integers(24)], .75 * q ** 1.3, pan)
            elif k == 2:
                mx.add(t, holz[rng.integers(12)], .34 * q, pan)
            else:
                mx.add(t, glas[rng.integers(24)], .05 * q, pan)
        return mx.finish(self.dur, rng, .16, .8)


# ================================================================ 3 Pendelwelle
PN = dict(g=98.1, r=.46, low=1.0)


def pendulum_sim(v):
    from scipy.special import ellipk
    b = {**PN, **v, 'amp': math.radians(v['amp'])}
    dur = b['cycle']
    T_ = b["cycle"] / (b["k0"] + np.arange(b["n"]))
    L = b["g"] * (T_ / (4 * ellipk(math.sin(b["amp"] / 2) ** 2))) ** 2          # exakte Schwingungsdauer, nicht genähert
    sub = 40
    h = 1 / FPS / sub
    th, om = np.full(b["n"], b["amp"]), np.zeros(b["n"])
    n = int(dur * FPS)
    TH = np.zeros((n + 1, b["n"]))
    ev = []
    fn = lambda a: -b["g"] / L * np.sin(a)
    for f in range(n + 1):
        TH[f] = th
        for s in range(sub):
            k1, l1 = om, fn(th)
            k2, l2 = om + h / 2 * l1, fn(th + h / 2 * k1)
            k3, l3 = om + h / 2 * l2, fn(th + h / 2 * k2)
            k4, l4 = om + h * l3, fn(th + h * k3)
            new = th + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            om = om + h / 6 * (l1 + 2 * l2 + 2 * l3 + l4)
            for i in np.nonzero((th > 0) & (new <= 0))[0]:
                ev.append((f / FPS + (s + th[i] / (th[i] - new[i])) * h, i))
            th = new
    if np.abs(TH[-1] - TH[0]).max() > 1e-6:
        raise RuntimeError('Die Pendelschleife schließt nicht')
    return dict(TH=TH, L=L, ev=np.array(ev))


class Pendel:
    sim = staticmethod(pendulum_sim)

    def __init__(self, s, v, pal):
        self.s, self.v, b = s, v, PN
        self.dur = float(v["cycle"])
        n = self.n = self.anzahl = v["n"]
        sc = self.sc = T.Scene(3 * n + 4)
        self.y = np.arange(n) * 14.4 / (n - 1)
        self.top = b["low"] + s["L"][0]
        sc.h[:n] = b["r"]
        sc.mat[:n] = T.METAL
        for i in range(n):
            sc.col[i] = farbe(pal, i / (n - 1), .70, .17)
        a = slice(n, 3 * n)
        sc.kind[a], sc.h[a], sc.col[a] = T.CAP, (.018, 1, 1), (.75, .75, .78)
        y1 = self.y[-1]
        zb = self.top / 2
        for j, (c, h) in enumerate([((0, y1 / 2 + .3, self.top + .08), (.05, y1 / 2 + .9, .05)), ((-3.6, y1 + 1.3, zb), (.12, .12, zb + .2)),
                                    ((3.6, y1 + 1.3, zb), (.12, .12, zb + .2)), ((0, y1 + 1.3, self.top + .08), (3.6, .12, .12))]):
            i = 3 * n + j
            sc.kind[i], sc.c[i], sc.h[i] = T.BOX, c, h
            sc.col[i] = sc.col2[i] = (.17, .09, .045)
        sc.pc[0], sc.pg[0], sc.pg[2] = pal["boden"], .36, 40.
        sc.pc[2] = np.array(pal["boden"]) * .45
        sc.sun, sc.amb, sc.cell, sc.ao_len = 1.9, .42, 1.4, 2.5
        sc.light[:], sc.light_r = (-16, -22, 34), 4.
        self.hit = np.full((int(self.dur * FPS) + 1, n), 0.)
        fr = np.arange(len(self.hit)) / FPS
        for t, i in s["ev"]:
            d = (fr - t) % self.dur
            self.hit[:, int(i)] = np.maximum(self.hit[:, int(i)], np.exp(-d / .16))

    def at(self, f):
        sc, n, L = self.sc, self.n, self.s["L"]
        th = self.s["TH"][f]
        x, z = L * np.sin(th), self.top - L * np.cos(th)
        sc.c[:n] = np.stack([x, self.y, z], 1)
        sc.emit[:n] = .9 * self.hit[f]
        for k, sx in enumerate((-.28, .28)):                 # zwei Fäden in Y halten die Bahn in einer Ebene
            a, b = sc.c[:n].astype(float), np.stack([np.zeros(n), self.y + sx, np.full(n, self.top)], 1)
            d = b - a
            l = np.linalg.norm(d, axis=1)
            u = d / l[:, None]
            v = np.cross(u, (1., 0, 0)); v /= np.linalg.norm(v, axis=1)[:, None]
            w = np.cross(u, v)
            s = slice(n * (1 + k), n * (2 + k))
            sc.c[s] = (a + b) / 2
            sc.h[s, 1] = l / 2
            sc.R[s] = np.stack([v, u, w], 2)
        t = f / FPS
        ph = 2 * math.pi * t / self.dur                      # Kamera kehrt zum Start zurück: nahtlos
        eye = (1.3 * math.sin(ph), -9.6 + .8 * math.cos(ph), 11.2)
        return T.camera(eye, (0, 4.6, 1.9), 30, W), 1.2

    def sound(self, rng):
        mx = Mix(self.dur + 2)
        n = self.n
        bars = []
        for i in range(n):
            f = note(i, 62 + self.v["ton"], SKALEN[self.v["skala"]])
            bars.append(modal([f, f * 2.0, f * 3.0, f * 5.4, f * 8.9], [.75 - .025 * i, .35, .18, .07, .03], [1, .22, .10, .14, .05], rng, .05, 1.5))
        for t, i in self.s["ev"]:
            i = int(i)
            mx.add(t, bars[i], .42 * (1 - .022 * i), .55 * math.sin(i * 1.3))
        return mx.finish(self.dur, rng, .3, 1.8, loop=True)


SCENES = dict(domino=Domino, murmeln=Murmeln, pendel=Pendel)


def bauen(kind, farbwelt, v):
    """Simulieren, prüfen und die Szene aufbauen; RuntimeError, wenn die Physik nichts Brauchbares liefert."""
    c = SCENES[kind]
    return c(c.sim(v), v, FARBEN[farbwelt])


def video(sc, out, seed=1):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "v.mp4"
        frames(sc, 0, round(sc.dur * FPS), p)
        join(sc, [p], out, seed)


def still(sc, t, out):
    from PIL import Image
    (cam, foc), ex = sc.at(int(t * FPS))
    o = np.zeros((H, W, 4), np.uint8)
    T.shoot(sc.sc, cam, foc, W, H, o, ex)
    Image.fromarray(o[:, :, [2, 1, 0]]).save(out)


def frames(sc, a, b, out):
    """Bilder a..b als verlustarmes Teilstück (die Teile lassen sich nahtlos aneinanderhängen)."""
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    o = np.zeros((H, W, 4), np.uint8)
    for f in range(a, b):
        (cam, foc), ex = sc.at(f)
        T.shoot(sc.sc, cam, foc, W, H, o, ex)
        ff.stdin.write(o.tobytes())
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg")


def join(sc, parts, out, seed=1):
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        sf.write(d / "a.wav", sc.sound(np.random.default_rng(seed)), SR)
        (d / "l.txt").write_text("".join(f"file '{Path(p).resolve()}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(d / "l.txt"), "-i", str(d / "a.wav"),
                        "-vf", "scale=1080:1920:flags=lanczos", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-maxrate", "24M", "-bufsize", "48M", "-pix_fmt", "yuv420p",
                        "-af", "loudnorm=I=-15:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
                        "-movflags", "+faststart", "-t", str(sc.dur), str(out)], check=True)
