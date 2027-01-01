"""Kleiner Raytracer (Numba, nur CPU): Kugeln, Quader, Kapseln, zwei Ebenen.
Weiche Flächenlicht-Schatten, Umgebungsverdeckung, Spiegelungen, Glas mit Brechung."""
import math

import numpy as np
from numba import njit, prange

SPH, BOX, CAP = 0, 1, 2
MATT, GLASS, METAL = 0, 1, 2
F = np.float32
fast = dict(cache=True, fastmath=True, nogil=True)


class Scene:
    """Felder je Objekt: kind, c (Mitte), R (Achsen als Spalten), h (Halbmaße), col, col2 (Seite -x), mat, emit."""
    def __init__(self, n):
        self.kind = np.zeros(n, np.int32)
        self.c = np.zeros((n, 3), F)
        self.R = np.tile(np.eye(3, dtype=F), (n, 1, 1))
        self.h = np.ones((n, 3), F)
        self.col = np.ones((n, 3), F)
        self.col2 = np.ones((n, 3), F)
        self.mat = np.zeros(n, np.int32)
        self.emit = np.zeros(n, F)
        # Ebenen: Normale, Abstand, Farbe, Spiegelanteil
        self.pn = np.array([[0, 0, 1], [0, -1, 0]], F)
        self.pd = np.array([0, -1e6], F)
        self.pc = np.array([[.8, .8, .8], [.8, .8, .8], [.01, .012, .02]], F)      # dritte Zeile: Hintergrund
        self.pg = np.array([.25, 0.0, 1e6], F)      # dritter Wert: Entfernung, in der der Boden verschwimmt
        self.light = np.array([-30, -40, 90], F)
        self.light_r = 12.0
        self.sun = 2.6
        self.amb = .75
        self.ao_len = 4.0
        self.cell = 2.5

    def bound(self):
        r = np.linalg.norm(self.h, axis=1)
        r = np.where(self.kind == SPH, self.h[:, 0], np.where(self.kind == CAP, self.h[:, 0] + self.h[:, 1], r))
        return r.astype(F)

    def extent(self):
        """Halbe Kantenlängen der achsparallelen Hülle je Objekt"""
        g = self.h.copy()
        k = self.kind == SPH
        g[k] = self.h[k, :1]
        k = self.kind == CAP
        g[k] = np.stack([self.h[k, 0], self.h[k, 0] + self.h[k, 1], self.h[k, 0]], 1)
        e = np.einsum("nak,nk->na", np.abs(self.R), g)
        e[self.kind == SPH] = self.h[self.kind == SPH, :1]
        return e.astype(F)


@njit(**fast)
def hit_one(S, j, ox, oy, oz, dx, dy, dz, tmax):
    """-> (t, nx, ny, nz); t<0: kein Treffer"""
    kind, c, R, h = S[0][j], S[1], S[2], S[3]
    px, py, pz = ox - c[j, 0], oy - c[j, 1], oz - c[j, 2]
    if kind == 0:
        b = px * dx + py * dy + pz * dz
        q = px * px + py * py + pz * pz - h[j, 0] * h[j, 0]
        D = b * b - q
        if D <= 0:
            return -1., 0., 0., 0.
        t = -b - math.sqrt(D)
        if t < 1e-3 or t > tmax:
            return -1., 0., 0., 0.
        i = 1 / h[j, 0]
        return t, (px + t * dx) * i, (py + t * dy) * i, (pz + t * dz) * i
    if kind == 1:
        t0, t1, ax = -1e9, 1e9, 0
        lo = (px * R[j, 0, 0] + py * R[j, 1, 0] + pz * R[j, 2, 0], px * R[j, 0, 1] + py * R[j, 1, 1] + pz * R[j, 2, 1], px * R[j, 0, 2] + py * R[j, 1, 2] + pz * R[j, 2, 2])
        ld = (dx * R[j, 0, 0] + dy * R[j, 1, 0] + dz * R[j, 2, 0], dx * R[j, 0, 1] + dy * R[j, 1, 1] + dz * R[j, 2, 1], dx * R[j, 0, 2] + dy * R[j, 1, 2] + dz * R[j, 2, 2])
        for a in range(3):
            d = ld[a] if abs(ld[a]) > 1e-9 else 1e-9
            u, v = (-h[j, a] - lo[a]) / d, (h[j, a] - lo[a]) / d
            if u > v:
                u, v = v, u
            if u > t0:
                t0, ax = u, a
            t1 = min(t1, v)
        if t0 > t1 or t0 < 1e-3 or t0 > tmax:
            return -1., 0., 0., 0.
        # Kanten optisch abrunden: Normale kippt am Rand
        bev = .22 * min(h[j, 0], h[j, 1], h[j, 2])
        q0, q1, q2 = lo[0] + t0 * ld[0], lo[1] + t0 * ld[1], lo[2] + t0 * ld[2]
        e0, e1, e2 = max(0., abs(q0) - h[j, 0] + bev), max(0., abs(q1) - h[j, 1] + bev), max(0., abs(q2) - h[j, 2] + bev)
        if ax == 0:
            e0 = bev
        elif ax == 1:
            e1 = bev
        else:
            e2 = bev
        i = 1 / math.sqrt(e0 * e0 + e1 * e1 + e2 * e2)
        a, b, g = math.copysign(e0 * i, q0), math.copysign(e1 * i, q1), math.copysign(e2 * i, q2)
        return (t0, R[j, 0, 0] * a + R[j, 0, 1] * b + R[j, 0, 2] * g, R[j, 1, 0] * a + R[j, 1, 1] * b + R[j, 1, 2] * g, R[j, 2, 0] * a + R[j, 2, 1] * b + R[j, 2, 2] * g)
    # Kapsel entlang der zweiten Achse
    ux, uy, uz = R[j, 0, 1], R[j, 1, 1], R[j, 2, 1]
    L, r = h[j, 1], h[j, 0]
    du, pu = dx * ux + dy * uy + dz * uz, px * ux + py * uy + pz * uz
    A = 1 - du * du
    B = px * dx + py * dy + pz * dz - pu * du
    C = px * px + py * py + pz * pz - pu * pu - r * r
    D = B * B - A * C
    if A > 1e-6:
        if D < 0:
            return -1., 0., 0., 0.
        t = (-B - math.sqrt(D)) / A
        y = pu + t * du
    else:
        t, y = 0., (-L - 1 if du > 0 else L + 1)
    if abs(y) > L:
        y = L if y > L else -L
        qx, qy, qz = px - ux * y, py - uy * y, pz - uz * y
        b = qx * dx + qy * dy + qz * dz
        D = b * b - (qx * qx + qy * qy + qz * qz - r * r)
        if D <= 0:
            return -1., 0., 0., 0.
        t = -b - math.sqrt(D)
    if t < 1e-3 or t > tmax:
        return -1., 0., 0., 0.
    i = 1 / r
    return t, (px + t * dx - ux * y) * i, (py + t * dy - uy * y) * i, (pz + t * dz - uz * y) * i


# ------------------------------------------------------------ Gitter für Sekundärstrahlen
@njit(**fast)
def build_grid(c, r, cell):
    lo = np.zeros(3, F)
    hi = np.zeros(3, F)
    for a in range(3):
        lo[a] = (c[:, a] - r[:, a]).min() - 1e-3
        hi[a] = (c[:, a] + r[:, a]).max() + 1e-3
    while True:
        dim = np.array([max(1, int((hi[a] - lo[a]) / cell) + 1) for a in range(3)])
        if dim[0] * dim[1] * dim[2] < 400000:
            break
        cell *= 1.3
    n = dim[0] * dim[1] * dim[2]
    cnt = np.zeros(n + 1, np.int32)
    for step in range(2):
        if step == 1:
            for i in range(n):
                cnt[i + 1] += cnt[i]
            idx = np.zeros(max(1, cnt[n]), np.int32)
            pos = cnt[:-1].copy()
        for i in range(len(c)):
            a0, a1 = int((c[i, 0] - r[i, 0] - lo[0]) / cell), int((c[i, 0] + r[i, 0] - lo[0]) / cell)
            b0, b1 = int((c[i, 1] - r[i, 1] - lo[1]) / cell), int((c[i, 1] + r[i, 1] - lo[1]) / cell)
            g0, g1 = int((c[i, 2] - r[i, 2] - lo[2]) / cell), int((c[i, 2] + r[i, 2] - lo[2]) / cell)
            for a in range(a0, min(a1, dim[0] - 1) + 1):
                for b in range(b0, min(b1, dim[1] - 1) + 1):
                    for g in range(g0, min(g1, dim[2] - 1) + 1):
                        k = (g * dim[1] + b) * dim[0] + a
                        if step == 0:
                            cnt[k + 1] += 1
                        else:
                            idx[pos[k]] = i
                            pos[k] += 1
    return lo, dim, cell, cnt, idx


@njit(**fast)
def walk(G, S, ox, oy, oz, dx, dy, dz, tmax, skip, shadow):
    """Nächster Treffer (shadow=False) oder Lichtdurchlass (shadow=True, farbig durch Glas)."""
    lo, dim, cell, cnt, idx = G
    kind, c, R, h, col, mat = S
    best, bi, bx, by, bz = tmax, -1, 0., 0., 0.
    tr, tg, tb = 1., 1., 1.
    o, d = (ox, oy, oz), (dx, dy, dz)
    t0, t1 = 0., tmax
    for a in range(3):
        q = d[a] if abs(d[a]) > 1e-9 else 1e-9
        u, v = (lo[a] - o[a]) / q, (lo[a] + dim[a] * cell - o[a]) / q
        if u > v:
            u, v = v, u
        t0, t1 = max(t0, u), min(t1, v)
    if t0 >= t1:
        return best, bi, bx, by, bz, tr, tg, tb
    q0, q1, q2 = (dx if abs(dx) > 1e-9 else 1e-9), (dy if abs(dy) > 1e-9 else 1e-9), (dz if abs(dz) > 1e-9 else 1e-9)
    te = t0 + 1e-4
    i0 = min(max(int((ox + q0 * te - lo[0]) / cell), 0), dim[0] - 1)
    i1 = min(max(int((oy + q1 * te - lo[1]) / cell), 0), dim[1] - 1)
    i2 = min(max(int((oz + q2 * te - lo[2]) / cell), 0), dim[2] - 1)
    s0, s1, s2 = (1 if q0 > 0 else -1), (1 if q1 > 0 else -1), (1 if q2 > 0 else -1)
    d0, d1, d2 = cell / abs(q0), cell / abs(q1), cell / abs(q2)
    n0 = (lo[0] + (i0 + (1 if q0 > 0 else 0)) * cell - ox) / q0
    n1 = (lo[1] + (i1 + (1 if q1 > 0 else 0)) * cell - oy) / q1
    n2 = (lo[2] + (i2 + (1 if q2 > 0 else 0)) * cell - oz) / q2
    l0, l1 = -1, -1
    while True:
        k = (i2 * dim[1] + i1) * dim[0] + i0
        for j in range(cnt[k], cnt[k + 1]):
            i = idx[j]
            if i == skip or i == l0 or i == l1:
                continue
            t, nx, ny, nz = hit_one(S, i, ox, oy, oz, dx, dy, dz, best)
            if t > 0:
                if shadow:
                    if mat[i] != 1:
                        return t, i, nx, ny, nz, 0., 0., 0.
                    e = abs(nx * dx + ny * dy + nz * dz)          # Glas: Mitte hell, Rand dunkel
                    w = .25 + .95 * e * e
                    tr *= w * (.25 + .75 * col[i, 0]); tg *= w * (.25 + .75 * col[i, 1]); tb *= w * (.25 + .75 * col[i, 2])
                    l1, l0 = l0, i
                else:
                    best, bi, bx, by, bz = t, i, nx, ny, nz
        lim = min(best, t1)
        if n0 < n1 and n0 < n2:
            i0 += s0
            if n0 > lim or i0 < 0 or i0 >= dim[0]:
                break
            n0 += d0
        elif n1 < n2:
            i1 += s1
            if n1 > lim or i1 < 0 or i1 >= dim[1]:
                break
            n1 += d1
        else:
            i2 += s2
            if n2 > lim or i2 < 0 or i2 >= dim[2]:
                break
            n2 += d2
    return best, bi, bx, by, bz, tr, tg, tb


@njit(**fast)
def env(dx, dy, dz):
    """Fotostudio: dunkler Raum mit großer Lichtwanne oben und zwei Lichtstreifen."""
    u = .5 + .5 * dz
    r, g, b = .10 + .42 * u * u, .11 + .44 * u * u, .14 + .50 * u * u
    if dz > .05:
        x, y = dx / dz + .25, dy / dz + .45
        q = max(abs(x) / .85, abs(y) / .55)
        w = 1 / (1 + math.exp(min(40., (q - 1) * 16)))
        r += 5.2 * w; g += 5.0 * w; b += 4.7 * w
    a = math.atan2(dx, -dy)
    for c0, wd, s in ((1.15, .13, 2.2), (-1.5, .2, 1.1)):
        w = 1 / (1 + math.exp(min(40., (abs(a - c0) / wd - 1) * 9))) / (1 + math.exp(min(40., (abs(dz - .25) / .65 - 1) * 12)))
        r += s * w; g += s * w * 1.02; b += s * w * 1.1
    return r, g, b


@njit(**fast)
def plane_hit(P, ox, oy, oz, dx, dy, dz, tmax):
    pn, pd = P[0], P[1]
    best, bi = tmax, -1
    for k in range(2):
        dn = dx * pn[k, 0] + dy * pn[k, 1] + dz * pn[k, 2]
        if dn < -1e-5:
            t = (pd[k] - ox * pn[k, 0] - oy * pn[k, 1] - oz * pn[k, 2]) / dn
            if 1e-3 < t < best:
                best, bi = t, k
    return best, bi


@njit(**fast)
def albedo(i, S, col2, nx, ny, nz):
    kind, c, R, h, col, mat = S
    if kind[i] == 1 and nx * R[i, 0, 0] + ny * R[i, 1, 0] + nz * R[i, 2, 0] < -.75:
        return col2[i, 0], col2[i, 1], col2[i, 2]
    return col[i, 0], col[i, 1], col[i, 2]


@njit(**fast)
def cheap(G, S, P, col2, emit, Lp, sun, amb, ox, oy, oz, dx, dy, dz, skip, dim):
    """Farbe entlang eines Sekundärstrahls, ohne weitere Strahlen (Schatten nur auf Ebenen)."""
    tp, k = plane_hit(P, ox, oy, oz, dx, dy, dz, 1e5)
    t, i, nx, ny, nz, _, _, _ = walk(G, S, ox, oy, oz, dx, dy, dz, tp, skip, False)
    if i >= 0:
        k = -1
    if k < 0 and i < 0:
        r, g, b = env(dx, dy, dz)
        if dim:                                           # Boden spiegelt Dinge, nicht die Lampen
            r, g, b = .02 + .012 * min(r, 1.5), .022 + .012 * min(g, 1.5), .03 + .013 * min(b, 1.5)
        return r, g, b
    vr = vg = vb = 1.
    if k >= 0:
        pn, pd, pc, pg = P
        t, nx, ny, nz = tp, pn[k, 0], pn[k, 1], pn[k, 2]
        r, g, b, e = pc[k, 0], pc[k, 1], pc[k, 2], 0.
    else:
        r, g, b = albedo(i, S, col2, nx, ny, nz)
        e = emit[i]
    x, y, z = ox + t * dx, oy + t * dy, oz + t * dz
    lx, ly, lz = Lp[0] - x, Lp[1] - y, Lp[2] - z
    q = 1 / math.sqrt(lx * lx + ly * ly + lz * lz)
    lx *= q; ly *= q; lz *= q
    nl = max(0., nx * lx + ny * ly + nz * lz)
    if k >= 0:
        _, _, _, _, _, vr, vg, vb = walk(G, S, x + nx * .02, y + ny * .02, z + nz * .02, lx, ly, lz, 1e5, -1, True)
    a = amb * (.55 + .45 * nz)
    if i >= 0 and k < 0 and S[5][i] != 0:                 # Glas/Metall im Spiegelbild
        f = 2 * (dx * nx + dy * ny + dz * nz)
        er, eg, eb = env(dx - f * nx, dy - f * ny, dz - f * nz)
        w = .8 if S[5][i] == 2 else .22
        return r * (a * .6 + er * w) + e * r, g * (a * .6 + eg * w) + e * g, b * (a * .6 + eb * w) + e * b
    return r * (a + sun * nl * vr + e), g * (a + sun * nl * vg + e), b * (a + sun * nl * vb + e)


@njit(**fast)
def colour(G, S, P, col2, emit, Lp, sun, amb, dx, dy, dz, x, y, z, nx, ny, nz, i, k, vr, vg, vb, ao, cx, cy, cz):
    """Endfarbe eines sichtbaren Punkts. vr..: Lichtdurchlass, ao: Umgebungsverdeckung."""
    if i < 0 and k < 0:
        return float(P[2][2, 0]), float(P[2][2, 1]), float(P[2][2, 2])
    lx, ly, lz = Lp[0] - x, Lp[1] - y, Lp[2] - z
    q = 1 / math.sqrt(lx * lx + ly * ly + lz * lz)
    nl = max(0., (nx * lx + ny * ly + nz * lz) * q)
    dn = dx * nx + dy * ny + dz * nz
    rx, ry, rz = dx - 2 * dn * nx, dy - 2 * dn * ny, dz - 2 * dn * nz
    fr = (1 - min(1., abs(dn))) ** 5
    a = amb * (.55 + .45 * nz) * ao
    ex, ey, ez = x + nx * .01, y + ny * .01, z + nz * .01
    if k >= 0:
        pn, pd, pc, pg = P
        r, g, b = pc[k, 0] * (a + sun * nl * vr), pc[k, 1] * (a + sun * nl * vg), pc[k, 2] * (a + sun * nl * vb)
        if pg[k] > 0:
            f = pg[k] * (.35 + .65 * fr) + .6 * fr * pg[k]
            er, eg, eb = cheap(G, S, P, col2, emit, Lp, sun, amb, ex, ey, ez, rx, ry, rz, -1, True)
            r += f * er; g += f * eg; b += f * eb
        t = math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2) / pg[2]
        q = math.exp(-t ** 4)
        return r * q + pc[2, 0] * (1 - q), g * q + pc[2, 1] * (1 - q), b * q + pc[2, 2] * (1 - q)
    r, g, b = albedo(i, S, col2, nx, ny, nz)
    e = emit[i]
    m = S[5][i]
    er, eg, eb = cheap(G, S, P, col2, emit, Lp, sun, amb, ex, ey, ez, rx, ry, rz, i, False)
    if m == 2:
        o = .45 + .55 * ao
        return r * (er * o + .12 * a) + e * r, g * (eg * o + .12 * a) + e * g, b * (eb * o + .12 * a) + e * b
    if m == 1:                                            # Glas: zweimal brechen, farbig dämpfen
        f = .05 + .95 * fr
        eta = 1 / 1.5
        s = math.sqrt(max(0., 1 - eta * eta * (1 - dn * dn)))
        tx, ty, tz = eta * dx + (-eta * dn - s) * nx, eta * dy + (-eta * dn - s) * ny, eta * dz + (-eta * dn - s) * nz
        R = S[3][i, 0]
        L = 2 * R * s
        qx, qy, qz = x + tx * L, y + ty * L, z + tz * L
        mx, my, mz = -(qx - S[1][i, 0]) / R, -(qy - S[1][i, 1]) / R, -(qz - S[1][i, 2]) / R
        c1 = tx * mx + ty * my + tz * mz
        s2 = math.sqrt(max(0., 1 - 2.25 * (1 - c1 * c1)))
        ux, uy, uz = 1.5 * tx + (-1.5 * c1 - s2) * mx, 1.5 * ty + (-1.5 * c1 - s2) * my, 1.5 * tz + (-1.5 * c1 - s2) * mz
        ir, ig, ib = cheap(G, S, P, col2, emit, Lp, sun, amb, qx, qy, qz, ux, uy, uz, i, False)
        w = L / (2 * R) * 1.25
        # heller Lichtfleck gegenüber der Lampe, wie bei echten Murmeln
        ca = max(0., -(mx * lx + my * ly + mz * lz) * q)
        glow = .55 * a + 1.3 * sun * ca ** 4 * (vr + vg + vb) / 3 + .10 * sun * nl
        return (f * er + (1 - f) * (ir * r ** w + glow * r), f * eg + (1 - f) * (ig * g ** w + glow * g), f * eb + (1 - f) * (ib * b ** w + glow * b))
    f = .035 + .45 * fr
    return (r * (a + sun * nl * vr + e) + f * er * ao, g * (a + sun * nl * vg + e) + f * eg * ao, b * (a + sun * nl * vb + e) + f * eb * ao)


TS = 24


@njit(**fast)
def tiles(c, r, ext, cam, foc, W, H):
    """Welche Objekte können in welcher Bildkachel liegen?"""
    tw, th = (W + TS - 1) // TS, (H + TS - 1) // TS
    o, X, Y, Z = cam[0], cam[1], cam[2], cam[3]
    cnt = np.zeros(tw * th + 1, np.int32)
    bb = np.full((len(c), 4), -1, np.int32)
    for i in range(len(c)):
        px, py, pz = c[i, 0] - o[0], c[i, 1] - o[1], c[i, 2] - o[2]
        z = px * Z[0] + py * Z[1] + pz * Z[2]
        if z < r[i] * 1.02 + .05:
            if z > -r[i]:
                bb[i] = np.array([0, tw - 1, 0, th - 1], np.int32)
            else:
                continue
        else:
            x, y = px * X[0] + py * X[1] + pz * X[2], px * Y[0] + py * Y[1] + pz * Y[2]
            e = r[i] * foc / math.sqrt(max(1e-6, z * z - r[i] * r[i])) * math.sqrt(1 + (x * x + y * y) / (z * z)) * 1.05 + 2
            u, v = W / 2 + foc * x / z, H / 2 - foc * y / z
            u0, u1, v0, v1 = u - e, u + e, v - e, v + e
            m0, m1, n0, n1 = 1e9, -1e9, 1e9, -1e9          # engere Hülle aus den acht Ecken
            ok = True
            for q in range(8):
                ax, ay, az = px + ext[i, 0] * (1 if q & 1 else -1), py + ext[i, 1] * (1 if q & 2 else -1), pz + ext[i, 2] * (1 if q & 4 else -1)
                w = ax * Z[0] + ay * Z[1] + az * Z[2]
                if w < .1:
                    ok = False
                    break
                fu, fv = W / 2 + foc * (ax * X[0] + ay * X[1] + az * X[2]) / w, H / 2 - foc * (ax * Y[0] + ay * Y[1] + az * Y[2]) / w
                m0, m1, n0, n1 = min(m0, fu), max(m1, fu), min(n0, fv), max(n1, fv)
            if ok:
                u0, u1, v0, v1 = max(u0, m0 - 1), min(u1, m1 + 1), max(v0, n0 - 1), min(v1, n1 + 1)
            a, b = int(max(0, u0 // TS)), int(min(tw - 1, u1 // TS))
            d, f = int(max(0, v0 // TS)), int(min(th - 1, v1 // TS))
            if u1 < 0 or v1 < 0 or a > b or d > f:
                continue
            bb[i] = np.array([a, b, d, f], np.int32)
        for v in range(bb[i, 2], bb[i, 3] + 1):
            for u in range(bb[i, 0], bb[i, 1] + 1):
                cnt[v * tw + u + 1] += 1
    for k in range(tw * th):
        cnt[k + 1] += cnt[k]
    idx, pos = np.zeros(max(1, cnt[-1]), np.int32), cnt[:-1].copy()
    for i in range(len(c)):
        if bb[i, 0] >= 0:
            for v in range(bb[i, 2], bb[i, 3] + 1):
                for u in range(bb[i, 0], bb[i, 1] + 1):
                    idx[pos[v * tw + u]] = i
                    pos[v * tw + u] += 1
    return tw, cnt, idx


@njit(**fast)
def primary(S, P, T, cam, foc, W, H, u, v):
    X, Y, Z = cam[1], cam[2], cam[3]
    a, b = (u - W / 2) / foc, (H / 2 - v) / foc
    dx, dy, dz = a * X[0] + b * Y[0] + Z[0], a * X[1] + b * Y[1] + Z[1], a * X[2] + b * Y[2] + Z[2]
    q = 1 / math.sqrt(dx * dx + dy * dy + dz * dz)
    dx *= q; dy *= q; dz *= q
    ox, oy, oz = cam[0, 0], cam[0, 1], cam[0, 2]
    tw, cnt, idx = T
    k = (min(max(int(v), 0), H - 1) // TS) * tw + min(max(int(u), 0), W - 1) // TS
    best, bi, nx, ny, nz = 1e5, -1, 0., 0., 0.
    for j in range(cnt[k], cnt[k + 1]):
        i = idx[j]
        t, a, b, c = hit_one(S, i, ox, oy, oz, dx, dy, dz, best)
        if t > 0:
            best, bi, nx, ny, nz = t, i, a, b, c
    tp, pk = plane_hit(P, ox, oy, oz, dx, dy, dz, best)
    if pk >= 0:
        best, bi = tp, -1
        nx, ny, nz = P[0][pk, 0], P[0][pk, 1], P[0][pk, 2]
    return dx, dy, dz, best, bi, pk, nx, ny, nz


@njit(**fast)
def lift(vis, ids, gb, u, v, me, nx, ny, nz):
    """Licht aus dem halben Raster holen, nur von Punkten derselben Fläche."""
    h2, w2, _ = vis.shape
    a = b = c = d = ws = 0.
    u0, v0 = u // 2, v // 2
    for q in range(max(0, v0 - 1), min(h2, v0 + 3)):
        for p in range(max(0, u0 - 1), min(w2, u0 + 3)):
            if ids[2 * q, 2 * p] != me:
                continue
            g = gb[2 * q, 2 * p]
            n = max(0., g[0] * nx + g[1] * ny + g[2] * nz)
            w = max(0., 1 - abs(u / 2 - p) / 1.6) * max(0., 1 - abs(v / 2 - q) / 1.6) * n ** 16 + 1e-6
            x = vis[q, p]
            a += w * x[0]; b += w * x[1]; c += w * x[2]; d += w * x[3]; ws += w
    if ws > 0:
        return a / ws, b / ws, c / ws, d / ws
    return .6, .6, .6, .6


@njit(parallel=True, **fast)
def render(G, S, P, T, col2, emit, Lp, Lr, sun, amb, aol, cam, foc, W, H, aa):
    o = cam[0]
    ids = np.empty((H, W), np.int32)
    gb = np.empty((H, W, 4), F)               # Normale + Tiefe
    h2, w2 = H // 2, W // 2
    vis = np.empty((h2, w2, 4), F)            # Licht in halber Auflösung, später kantentreu vergrößert
    for v_ in prange(H):
        v = np.int64(v_)
        for u in range(W):
            dx, dy, dz, t, i, k, nx, ny, nz = primary(S, P, T, cam, foc, W, H, u + .5, v + .5)
            ids[v, u] = i if i >= 0 else (-2 - k if k >= 0 else -1)
            gb[v, u, 0], gb[v, u, 1], gb[v, u, 2], gb[v, u, 3] = nx, ny, nz, t
    for v_ in prange(h2):
        vh = np.int64(v_)
        v = 2 * vh
        for uh in range(w2):
            u = 2 * uh
            i = ids[v, u]
            vis[vh, uh] = 1
            if i == -1:
                continue
            dx, dy, dz, t, i, k, nx, ny, nz = primary(S, P, T, cam, foc, W, H, u + .5, v + .5)
            x, y, z = o[0] + t * dx + nx * .015, o[1] + t * dy + ny * .015, o[2] + t * dz + nz * .015
            n1 = (52.9829189 * ((.06711056 * uh + .00583715 * vh) % 1.)) % 1.
            n2 = (52.9829189 * ((.06711056 * (vh + 37) + .00583715 * (uh + 17)) % 1.)) % 1.
            sr = sg = sb = ao = 0.
            lx, ly, lz = Lp[0] - x, Lp[1] - y, Lp[2] - z
            for s in range(2):
                ph, rr = 6.2831853 * ((n1 + s * .5) % 1.), Lr * math.sqrt((n2 + s * .618) % 1.)
                ax, ay, az = lx + rr * math.cos(ph), ly + rr * math.sin(ph), lz
                q = 1 / math.sqrt(ax * ax + ay * ay + az * az)
                if (ax * nx + ay * ny + az * nz) > 0:
                    _, _, _, _, _, a, b, c = walk(G, S, x, y, z, ax * q, ay * q, az * q, 1 / q, i, True)
                    sr += a; sg += b; sb += c
                ph, rr = 6.2831853 * ((n2 + s * .5) % 1.), math.sqrt((n1 + s * .618) % 1.)
                hx, hy, hz = math.cos(ph) * rr, math.sin(ph) * rr, math.sqrt(max(0., 1 - rr * rr))
                sgn = 1. if nz >= 0 else -1.                      # Orthonormalbasis nach Duff u. a.
                A = -1 / (sgn + nz); B = nx * ny * A
                wx = (1 + sgn * nx * nx * A) * hx + B * hy + nx * hz
                wy = sgn * B * hx + (sgn + ny * ny * A) * hy + ny * hz
                wz = -sgn * nx * hx - ny * hy + nz * hz
                t2, j, _, _, _, _, _, _ = walk(G, S, x, y, z, wx, wy, wz, aol, i, False)
                tp, pk = plane_hit(P, x, y, z, wx, wy, wz, t2)
                ao += min(1., tp / aol) ** .7 if (j >= 0 or pk >= 0) else 1.
            vis[vh, uh, 0], vis[vh, uh, 1], vis[vh, uh, 2], vis[vh, uh, 3] = sr / 2, sg / 2, sb / 2, ao / 2
    # kantentreues Glätten der wenigen Zufallsstrahlen
    for step in (1, 2, 3):
        out = np.empty_like(vis)
        for v_ in prange(h2):
            v = np.int64(v_)
            for u in range(w2):
                i0, t0 = ids[2 * v, 2 * u], gb[2 * v, 2 * u, 3]
                n0, n1, n2 = gb[2 * v, 2 * u, 0], gb[2 * v, 2 * u, 1], gb[2 * v, 2 * u, 2]
                s0 = s1 = s2 = s3 = ws = F(0)
                for b in range(-2, 3):
                    q = v + b * step
                    if q < 0 or q >= h2:
                        continue
                    for a in range(-2, 3):
                        p = u + a * step
                        if p < 0 or p >= w2 or ids[2 * q, 2 * p] != i0:
                            continue
                        dn = n0 * gb[2 * q, 2 * p, 0] + n1 * gb[2 * q, 2 * p, 1] + n2 * gb[2 * q, 2 * p, 2]
                        if dn < .85 or abs(gb[2 * q, 2 * p, 3] - t0) > .04 * t0:
                            continue
                        w = F((3 - abs(a)) * (3 - abs(b)))
                        s0 += w * vis[q, p, 0]; s1 += w * vis[q, p, 1]; s2 += w * vis[q, p, 2]; s3 += w * vis[q, p, 3]; ws += w
                if ws > 0:
                    out[v, u, 0], out[v, u, 1], out[v, u, 2], out[v, u, 3] = s0 / ws, s1 / ws, s2 / ws, s3 / ws
                else:
                    out[v, u] = vis[v, u]
        vis = out
    img = np.empty((H, W, 3), F)
    for v_ in prange(H):
        v = np.int64(v_)
        for u in range(W):
            i, t = ids[v, u], gb[v, u, 3]
            edge = False
            if aa:
                for eu, ev in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    mu, mv = u + eu, v + ev
                    if 0 <= mu < W and 0 <= mv < H:
                        if ids[mv, mu] != i or gb[v, u, 0] * gb[mv, mu, 0] + gb[v, u, 1] * gb[mv, mu, 1] + gb[v, u, 2] * gb[mv, mu, 2] < .93:
                            edge = True
            r = g = b_ = 0.
            n = 4 if edge else 1
            for s in range(n):
                fu = .5 if n == 1 else (.375, .875, .125, .625)[s]
                fv = .5 if n == 1 else (.125, .375, .625, .875)[s]
                dx, dy, dz, t, j, k, nx, ny, nz = primary(S, P, T, cam, foc, W, H, u + fu, v + fv)
                me = j if j >= 0 else (-2 - k if k >= 0 else -1)
                su, sv = u, v
                if me != i:                               # Licht vom passenden Nachbarn nehmen
                    for eu, ev in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)):
                        if 0 <= u + eu < W and 0 <= v + ev < H and ids[v + ev, u + eu] == me:
                            su, sv = u + eu, v + ev
                            break
                w = lift(vis, ids, gb, su, sv, me, nx, ny, nz)
                c = colour(G, S, P, col2, emit, Lp, sun, amb, dx, dy, dz, o[0] + t * dx, o[1] + t * dy, o[2] + t * dz, nx, ny, nz, j, k, w[0], w[1], w[2], w[3], o[0], o[1], o[2])
                # Spitzen vor dem Mitteln begrenzen, sonst flimmern Glanzlichter
                r += min(c[0], 6.); g += min(c[1], 6.); b_ += min(c[2], 6.)
            img[v, u, 0], img[v, u, 1], img[v, u, 2] = r / n, g / n, b_ / n
    return img


@njit(parallel=True, **fast)
def develop(img, expo, out):
    """Überstrahlung, Filmkurve, Vignette -> BGRA"""
    H, W, _ = img.shape
    s = 8
    h, w = H // s, W // s
    sm = np.zeros((h, w, 3), F)
    for y_ in prange(h):
        y = np.int64(y_)
        for x in range(w):
            for c in range(3):
                q = F(0)
                for b in range(s):
                    for a in range(s):
                        q += max(F(0), img[y * s + b, x * s + a, c] - F(1.1))
                sm[y, x, c] = q / (s * s)
    for _ in range(3):
        for ax in range(2):
            t = np.zeros_like(sm)
            for y_ in prange(h):
                y = np.int64(y_)
                for x in range(w):
                    for d in range(-3, 4):
                        yy, xx = (min(max(y + d, 0), h - 1), x) if ax else (y, min(max(x + d, 0), w - 1))
                        for c in range(3):
                            t[y, x, c] += sm[yy, xx, c] / 7
            sm = t
    for y_ in prange(H):
        y = np.int64(y_)
        for x in range(W):
            fy, fx = min(max((y - 3.5) / s, 0.), h - 1.001), min(max((x - 3.5) / s, 0.), w - 1.001)
            iy, ix = int(fy), int(fx)
            fy -= iy; fx -= ix
            vg = 1 - .28 * (((x / W - .5) ** 2) * 1.2 + ((y / H - .5) ** 2) * 1.6)
            for c in range(3):
                bl = (sm[iy, ix, c] * (1 - fx) + sm[iy, ix + 1, c] * fx) * (1 - fy) + (sm[iy + 1, ix, c] * (1 - fx) + sm[iy + 1, ix + 1, c] * fx) * fy
                q = (img[y, x, c] + .35 * bl) * expo * vg
                q = (q * (2.51 * q + .03)) / (q * (2.43 * q + .59) + .14)
                q = min(max(q, 0.), 1.) ** (1 / 2.2)
                n = ((52.9829189 * ((.06711056 * x + .00583715 * y) % 1.)) % 1.) - .5        # gegen Farbstufen
                out[y, x, 2 - c] = int(min(max(q * 255 + .5 + n, 0.), 255.))
            out[y, x, 3] = 255


def camera(eye, look, fov, W, up=(0, 0, 1)):
    """fov: waagerechter Bildwinkel in Grad"""
    e, l = np.array(eye, float), np.array(look, float)
    z = (l - e) / np.linalg.norm(l - e)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, z)
    return np.array([e, x, y, z], F), W / 2 / math.tan(math.radians(fov) / 2)


def shoot(sc, cam, foc, W, H, out, expo=1.0, aa=True):
    b, e = sc.bound(), sc.extent()
    G = build_grid(sc.c, e, sc.cell)
    S = (sc.kind, sc.c, sc.R, sc.h, sc.col, sc.mat)
    P = (sc.pn, sc.pd, sc.pc, sc.pg)
    T = tiles(sc.c, b, e, cam, foc, W, H)
    img = render(G, S, P, T, sc.col2, sc.emit, sc.light, sc.light_r, sc.sun, sc.amb, sc.ao_len, cam, foc, W, H, aa)
    develop(img, expo, out)
