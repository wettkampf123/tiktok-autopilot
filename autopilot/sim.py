"""Physik der drei Spielformen. Liefert Bild-Zustände, Ereignisse und Ergebnis.

Rückgabe von simulate(): dict mit
  frames   Liste von Zuständen (ein Eintrag je Bild)
  events   [(t, art, team, wert)]   art: raus | fuehrung | ziel | joker | sieg
  hits     [(t, team, staerke)]     für Geräusche
  ranking  Teams vom Ersten zum Letzten
  end      Zeitpunkt der Entscheidung in Sekunden
"""
import math
import random

import pymunk

FPS = 60
W, H = 1080, 1920
NACHLAUF = 6.0            # Sekunden Siegerbild nach der Entscheidung
MIN_END, MAX_END = 57.0, 92.0


def simulate(mode, n, seed):
    return {"ring": _ring, "rennen": _race, "gebiet": _territory}[mode](n, random.Random(seed))


def find_good(mode, n, seed, candidates=4, max_tries=80):
    """Erzeugt mehrere gültige Läufe und nimmt den spannendsten."""
    best, valid = None, 0
    for k in range(max_tries):
        r = simulate(mode, n, seed * 1000 + k)
        if r is None or not MIN_END <= r["end"] <= MAX_END:
            continue
        valid += 1
        if best is None or r["drama"] > best["drama"]:
            best = r
        if valid >= candidates:
            break
    if best is None:
        raise RuntimeError(f"Keine gültige Simulation für {mode}, Seed {seed}")
    return best


# ---------------------------------------------------------------- Ring
RING_C, RING_R = (540, 930), 440


def _ring(n, rng):
    cx, cy = RING_C
    r = 44 if n <= 12 else 39
    P = []
    while len(P) < n:
        a, d = rng.uniform(0, math.tau), RING_R * 0.8 * math.sqrt(rng.random())
        x, y = cx + d * math.cos(a), cy + d * math.sin(a)
        if all((x - q[0]) ** 2 + (y - q[1]) ** 2 > (2 * r + 2) ** 2 for q in P):
            b, v = rng.uniform(0, math.tau), rng.uniform(350, 550)
            P.append([x, y, v * math.cos(b), v * math.sin(b)])
    alive = [True] * n
    outside = [False] * n
    order, frames, events, hits = [], [], [], []
    ang, spin = rng.uniform(0, math.tau), rng.choice([-1, 1]) * rng.uniform(0.5, 0.8)
    last_exit, t, end = 3.0, 0.0, None
    sub = 4
    dt = 1 / (FPS * sub)
    while True:
        for _ in range(sub):
            t += dt
            ang += spin * dt
            # Tor: nach jedem Ausscheiden kurz zu, dann langsam weiter offen
            gap = 0.0 if end else max(0.0, min(1.3, 0.30 + 0.10 * (t - last_exit - 1.5))) if t > last_exit + 1.5 else 0.0
            for i, p in enumerate(P):
                if not alive[i] and not outside[i]:
                    continue
                p[3] += 420 * dt
                p[0] += p[2] * dt
                p[1] += p[3] * dt
                if outside[i]:
                    continue
                dx, dy = p[0] - cx, p[1] - cy
                d = math.hypot(dx, dy)
                if d > RING_R - r:
                    diff = (math.atan2(dy, dx) - ang + math.pi) % math.tau - math.pi
                    if abs(diff) < gap / 2 - 0.4 * r / RING_R or d > RING_R + r * 0.3:
                        if d > RING_R + r * 0.3:
                            alive[i], outside[i] = False, True
                            order.append(i)
                            last_exit = t
                            events.append((t, "raus", i, sum(alive)))
                            if sum(alive) == 1:
                                end = t
                                events.append((t, "sieg", alive.index(True), 0))
                    else:
                        nx, ny = dx / d, dy / d
                        vn = p[2] * nx + p[3] * ny
                        if vn > 0:
                            p[2] -= 2 * vn * nx
                            p[3] -= 2 * vn * ny
                            # leichte Streuung, damit keine Bahn einrastet
                            j = rng.uniform(-0.12, 0.12)
                            c, s = math.cos(j), math.sin(j)
                            p[2], p[3] = p[2] * c - p[3] * s, p[2] * s + p[3] * c
                            hits.append((t, i, min(1, vn / 700)))
                        p[0], p[1] = cx + nx * (RING_R - r), cy + ny * (RING_R - r)
                v = math.hypot(p[2], p[3])
                lo, hi = 380, 820
                if v < lo or v > hi:
                    f = (lo if v < lo else hi) / max(v, 1e-6)
                    p[2] *= f
                    p[3] *= f
            for i in range(n):
                if not alive[i]:
                    continue
                for k in range(i + 1, n):
                    if not alive[k]:
                        continue
                    a, b = P[i], P[k]
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    d2 = dx * dx + dy * dy
                    if 0 < d2 < 4 * r * r:
                        d = math.sqrt(d2)
                        nx, ny = dx / d, dy / d
                        rel = (a[2] - b[2]) * nx + (a[3] - b[3]) * ny
                        if rel > 0:
                            a[2] -= rel * nx; a[3] -= rel * ny
                            b[2] += rel * nx; b[3] += rel * ny
                            hits.append((t, i, min(1, rel / 1100)))
                        o = (2 * r - d) / 2
                        a[0] -= o * nx; a[1] -= o * ny
                        b[0] += o * nx; b[1] += o * ny
        frames.append(dict(pos=[(p[0], p[1]) for p in P], show=[alive[i] or P[i][1] < H + 100 for i in range(n)],
                           alive=alive[:], ang=ang, gap=gap))
        if end and t > end + NACHLAUF:
            break
        if t > MAX_END + NACHLAUF + 5:
            return None
    ranking = [alive.index(True)] + order[::-1]
    # Spannung: Abstand der letzten Entscheidungen, viele Kontakte
    out = [e[0] for e in events if e[1] == "raus"]
    drama = (out[-1] - out[-2]) + 0.5 * (out[-2] - out[-3])
    return dict(frames=frames, events=events, hits=hits, ranking=ranking, end=end, drama=drama, radius=r)


# ---------------------------------------------------------------- Rennen
LEFT, RIGHT = 50, 1030


def _race(n, rng):
    sp = pymunk.Space()
    sp.gravity = (0, 620)
    sp.iterations = 12
    r = 30
    st = sp.static_body
    static, spinners = [], []      # Zeichenlisten

    def seg(x1, y1, x2, y2, w=9):
        s = pymunk.Segment(st, (x1, y1), (x2, y2), w)
        s.elasticity, s.friction = 0.45, 0.25
        sp.add(s)
        static.append(("seg", x1, y1, x2, y2, w))

    def peg(x, y, rad, el=0.75):
        s = pymunk.Circle(st, rad, (x, y))
        s.elasticity, s.friction = el, 0.2
        sp.add(s)
        static.append(("peg" if el < 1 else "bump", x, y, rad))

    def spinner(x, y, length, speed):
        b = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        b.position, b.angular_velocity = (x, y), speed
        sh = [pymunk.Segment(b, (-length, 0), (length, 0), 10), pymunk.Segment(b, (0, -length), (0, length), 10)]
        for s in sh:
            s.elasticity, s.friction = 0.6, 0.3
        sp.add(b, *sh)
        spinners.append((b, length))

    y = 930
    names = ["pegs", "zigzag", "spinner", "funnel", "bumper"]
    prev = None
    for _ in range(rng.randint(12, 14)):
        kind = rng.choice([k for k in names if k != prev])
        prev = kind
        if kind == "pegs":
            for row in range(7):
                off = 70 if row % 2 else 0
                for x in range(LEFT + 70 + off, RIGHT - 40, 140):
                    peg(x + rng.uniform(-8, 8), y + row * 130, 14)
            y += 7 * 130 + 60
        elif kind == "zigzag":
            side = rng.choice([0, 1])
            for _k in range(4):
                if side:
                    seg(LEFT, y, RIGHT - 190, y + 150)
                else:
                    seg(RIGHT, y, LEFT + 190, y + 150)
                side ^= 1
                y += 290
            y += 60
        elif kind == "spinner":
            d = rng.choice([-1, 1])
            for x, yy, s in ((300, 150, d), (780, 150, -d), (540, 480, d), (200, 760, -d), (880, 760, d)):
                spinner(x, y + yy, 125, s * rng.uniform(1.6, 2.6))
            y += 960
        elif kind == "funnel":
            g = 105
            seg(LEFT, y, 540 - g, y + 330)
            seg(RIGHT, y, 540 + g, y + 330)
            spinner(540, y + 560, 120, rng.choice([-1, 1]) * 2.0)
            y += 800
        else:
            for row in range(3):
                for x in ((270, 540, 810) if row % 2 == 0 else (160, 405, 675, 920)):
                    peg(x, y + 60 + row * 230, 42, 1.15)
            y += 740
    finish = y + 80
    seg(LEFT, -900, LEFT, finish + 1500, 12)
    seg(RIGHT, -900, RIGHT, finish + 1500, 12)
    seg(LEFT, finish + 900, RIGHT, finish + 900, 12)

    idx = list(range(n))
    rng.shuffle(idx)
    balls = [None] * n
    for k, i in enumerate(idx):
        b = pymunk.Body(1, pymunk.moment_for_circle(1, 0, r))
        b.position = (150 + (k % 8) * 110 + rng.uniform(-6, 6), 680 - (k // 8) * 90)
        s = pymunk.Circle(b, r)
        s.elasticity, s.friction = 0.5, 0.25
        s.collision_type = 1
        s.team = i
        sp.add(b, s)
        balls[i] = b
    hits, now = [], [0.0]

    def post(arb, _space, _data):
        imp = arb.total_impulse.length
        if arb.is_first_contact and imp > 90:
            for s in arb.shapes:
                if hasattr(s, "team"):
                    hits.append((now[0], s.team, min(1, imp / 900)))
                    break
    sp.on_collision(1, None, post_solve=post)

    frames, events, done = [], [], []
    leader, lead_since, changes = None, 0.0, 0
    ref = [(b.position.y, 0.0) for b in balls]
    cam, end, t, sub = 0.0, None, 0.0, 4
    while True:
        lead_y = max(b.position.y for b in balls)
        for _ in range(sub):
            for b in balls:                 # Windschatten: Rückstand gibt etwas mehr Schub
                b.force = (0, 620 * min(0.45, max(0, lead_y - b.position.y - 120) / 2200))
            sp.step(1 / (FPS * sub))
            t += 1 / (FPS * sub)
            now[0] = t
            for i, b in enumerate(balls):
                v = b.velocity.length
                if v > 900:
                    b.velocity = b.velocity * (900 / v)
                if i not in done and b.position.y > finish:
                    done.append(i)
                    if len(done) <= 3:
                        events.append((t, "ziel", i, len(done)))
                    if len(done) == 1:
                        end = t
                        events.append((t, "sieg", i, 0))
        for i, b in enumerate(balls):       # Festhänger anstoßen
            if b.position.y > ref[i][0] + 25:
                ref[i] = (b.position.y, t)
            elif t - ref[i][1] > 1.6 and i not in done:
                b.apply_impulse_at_local_point((rng.uniform(-420, 420), -rng.uniform(100, 380)))
                ref[i] = (b.position.y, t)
        first = max((i for i in range(n)), key=lambda i: balls[i].position.y)
        if not end and first != leader:
            if leader is None or balls[first].position.y > balls[leader].position.y + 45:
                if leader is not None:
                    changes += 1 + t / 30         # späte Wechsel sind spannender
                    if t - lead_since > 1.5:
                        events.append((t, "fuehrung", first, 0))
                leader, lead_since = first, t
        top = done[0] if done else (leader if leader is not None else first)
        goal = min(balls[top].position.y - 1050, finish - 1200) if t > 0.8 else 0
        cam += (max(goal, 0) - cam) * 0.07
        rest = sorted((i for i in range(n) if i not in done), key=lambda i: -balls[i].position.y)
        frames.append(dict(pos=[(b.position.x, b.position.y) for b in balls], rot=[b.angle for b in balls], cam=cam,
                           spin=[b.angle for b, _ in spinners], order=done + rest))
        if end and t > end + NACHLAUF:
            break
        if t > MAX_END + NACHLAUF + 5:
            return None
    f = [e for e in events if e[1] == "ziel"]
    close = 6 - (f[1][0] - f[0][0]) if len(f) > 1 else 0
    return dict(frames=frames, events=events, hits=hits, ranking=frames[-1]["order"], end=end,
                drama=min(changes, 40) + 3 * close, radius=r, static=static,
                spinners=[(b.position.x, b.position.y, l) for b, l in spinners], finish=finish)


# ---------------------------------------------------------------- Gebiet
COLS, ROWS, CELL = 27, 30, 36
GX, GY = 54, 390


def _territory(n, rng):
    seeds = []
    while len(seeds) < n:
        c = (rng.uniform(1, COLS - 1), rng.uniform(1, ROWS - 1))
        if all((c[0] - s[0]) ** 2 + (c[1] - s[1]) ** 2 > 22 for s in seeds):
            seeds.append(c)
    grid = [min(range(n), key=lambda i: (x + .5 - seeds[i][0]) ** 2 + (y + .5 - seeds[i][1]) ** 2)
            for y in range(ROWS) for x in range(COLS)]
    count = [grid.count(i) for i in range(n)]
    balls = []

    def add(i, x, y):
        a = rng.uniform(0.35, 1.2) + rng.randrange(4) * math.pi / 2
        balls.append([i, x, y, math.cos(a), math.sin(a)])
    for i, s in enumerate(seeds):
        add(i, s[0], s[1])
    end = 60.0
    jokers = [12.0, 24.0, 36.0, 47.0]
    frames, events, hits, dead = [], [], [], []
    leader, changes, last_change = None, 0, -9.0
    t, sub = 0.0, 3
    while t < end + NACHLAUF:
        for _ in range(sub):
            t += 1 / (FPS * sub)
            if t >= end:
                continue
            speed = (20 + 18 * t / end) / (FPS * sub)
            if jokers and t > jokers[0]:
                jokers.pop(0)
                alive = [i for i in range(n) if i not in dead]
                alive.sort(key=lambda i: count[i])
                i = rng.choice(alive[:max(3, len(alive) // 2)])
                cells = [k for k, g in enumerate(grid) if g == i]
                k = rng.choice(cells)
                add(i, k % COLS + .5, k // COLS + .5)
                events.append((t, "joker", i, 0))
            for b in balls:
                i = b[0]
                for ax in (1, 2):
                    v = b[ax + 2]
                    new = b[ax] + v * speed
                    edge = new + (0.4 if v > 0 else -0.4)
                    lim = COLS if ax == 1 else ROWS
                    if edge < 0 or edge >= lim:
                        b[ax + 2] = -v
                        continue
                    cx, cy = (int(edge), int(b[2])) if ax == 1 else (int(b[1]), int(edge))
                    k = cy * COLS + cx
                    g = grid[k]
                    if g != i:
                        grid[k] = i
                        count[i] += 1
                        count[g] -= 1
                        b[ax + 2] = -v
                        hits.append((t, i, 0.35))
                        if count[g] == 0 and g not in dead:
                            dead.append(g)
                            events.append((t, "raus", g, n - len(dead)))
                    else:
                        b[ax] = new
                # minimale Drehung gegen Endlosschleifen
                j = rng.uniform(-0.01, 0.01)
                c, s = math.cos(j), math.sin(j)
                b[3], b[4] = b[3] * c - b[4] * s, b[3] * s + b[4] * c
                for ax in (3, 4):
                    if abs(b[ax]) < 0.25:
                        b[ax] = math.copysign(0.27, b[ax])
            balls[:] = [b for b in balls if b[0] not in dead]
        order = sorted((i for i in range(n) if i not in dead), key=lambda i: -count[i]) + dead[::-1]
        if order[0] != leader and t < end:
            if leader is None or count[order[0]] > count[leader] + 2:
                if leader is not None:
                    changes += 1
                    if t - last_change > 2:
                        events.append((t, "fuehrung", order[0], 0))
                        last_change = t
                leader = order[0]
        frames.append(dict(grid=bytes(grid), balls=[(b[0], b[1], b[2]) for b in balls], count=count[:],
                           order=order, left=max(0.0, end - t)))
    if count[order[0]] == count[order[1]]:
        return None                                  # kein Unentschieden
    events.append((end, "sieg", order[0], 0))
    events.sort(key=lambda e: e[0])
    lead = count[order[0]] - count[order[1]]
    return dict(frames=frames, events=events, hits=hits, ranking=order, end=end,
                drama=changes + 2 * len(dead) - lead / 15, radius=CELL * 0.62)
