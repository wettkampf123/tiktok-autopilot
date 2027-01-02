"""Folgen planen, rendern, prüfen und auswerten."""
import json
import random
import re
import statistics
import subprocess
import tempfile
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import soundfile

from . import audio, fusion, render, sim
from .katalog import ANTEIL, FARBEN, RUHIG, SZENEN
from .themes import MODES, PUNKTE, THEMES

ROOT = Path(__file__).parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text())
STATE = ROOT / "state.json"
VIDEOS = ROOT / "videos"


def formate():
    """Was der Kanal gerade zeigt: (Szenen, Themen). Umschaltbar in config.json."""
    return {"fusion": (fusion.ARENEN, fusion.ALLE), "ruhig": (SZENEN, FARBEN), "kampf": (MODES, THEMES)}[CONFIG["format"]]


def load():
    return json.loads(STATE.read_text()) if STATE.exists() else {"folgen": []}


def save(state):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1) + "\n")
    tmp.replace(STATE)


def now():
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------- Termine
def slots(t0, cfg=CONFIG):
    tz = ZoneInfo(cfg["zeitzone"])
    day, out = t0.astimezone(tz).date(), []
    for d in range(4):
        for s in cfg["slots"]:
            h, m = map(int, s.split(":"))
            t = datetime.combine(day + timedelta(days=d), time(h, m), tz).astimezone(timezone.utc)
            if t0 + timedelta(minutes=30) < t <= t0 + timedelta(hours=cfg["vorlauf_stunden"]):
                out.append(t)
    return sorted(out)


def free_slots(state, t0, cfg=CONFIG):
    taken = {f["slot"] for f in state["folgen"] if f.get("slot")}
    waiting = sum(1 for f in state["folgen"] if f["status"] == "geplant" and f["slot"] > t0.isoformat())
    return [s for s in slots(t0, cfg) if s.isoformat() not in taken][:max(0, cfg["max_warteschlange"] - waiting)]


# ---------------------------------------------------------------- Auswahl
def weights(state, key, names, t0):
    """Was besser läuft, kommt öfter dran; jeder Eintrag behält eine Mindestchance."""
    old = [f for f in state["folgen"] if f.get("views") is not None and f.get("slot")
           and datetime.fromisoformat(f["slot"]) < t0 - timedelta(hours=48)]
    old = [f for f in old if f[key] in names]
    med = statistics.median([f["views"] for f in old]) if len(old) >= 6 else 0
    out = {}
    for n in names:
        rel = [min(5, f["views"] / med) for f in old if f[key] == n] if med else []
        out[n] = max(0.25, ((sum(rel) + 3) / (len(rel) + 3)) ** 1.5)
    return out


def veraltet(state, t0):
    """Noch nicht erschienene Beiträge aus einem Format, das der Kanal nicht mehr zeigt"""
    ab = (t0 + timedelta(minutes=30)).isoformat()
    return [f for f in state["folgen"] if f["status"] == "geplant" and f["slot"] > ab and f["modus"] not in formate()[0]]


def choose(state, nr, t0):
    rng = random.Random(f"wahl-{nr}")
    modi, themen = formate()
    gezeigt = [f for f in state["folgen"] if f["status"] != "ersetzt"]
    letzte = [f["thema"] for f in gezeigt[-2:]]
    if themen is fusion.ALLE:                  # jedes feste Thema pausiert mindestens 15 Videos, der immer andere Mix nur vier
        letzte = [f["thema"] for f in gezeigt[-15:] if f["thema"] != "mix"] + [f["thema"] for f in gezeigt[-4:]]
    # Abwechslung: eine Szene kommt frühestens nach vier anderen wieder (bei den drei alten Formaten nach einer)
    pause = [f["modus"] for f in gezeigt][-(4 if len(modi) > 5 else 1):]
    if set(pause[-2:]) & set(RUHIG):           # nach einer 3D-Szene kommen mindestens zwei Kugelschwärme
        pause += RUHIG
    m = {k: v * ANTEIL.get(k, 1) for k, v in weights(state, "modus", list(modi), t0).items() if k not in pause}
    t = {k: v for k, v in weights(state, "thema", list(themen), t0).items() if k not in letzte}
    if "mix" in t:                             # etwa jedes fünfte Video
        t["mix"] *= 4
    pick = lambda d: rng.choices(list(d), list(d.values()))[0]
    return pick(m), pick(t)


def table(state, thema, ranking, before):
    n = len(THEMES[thema]["teams"])
    pts = [0] * n
    for f in state["folgen"]:
        if f["thema"] == thema and f["nr"] < before:
            for i, p in zip(f["ranking"], PUNKTE):
                pts[i] += p
    plus = {i: p for i, p in zip(ranking, PUNKTE)}
    rows = [(i, pts[i] + plus.get(i, 0), plus.get(i, 0)) for i in range(n)]
    return sorted(rows, key=lambda r: (-r[1], ranking.index(r[0])))


def caption(f):
    if f["modus"] in fusion.ARENEN:
        return fusion.text(f)
    if f["modus"] in SZENEN:
        sz = SZENEN[f["modus"]]
        zeile = random.Random(f"text-{f['nr']}").choice(sz["zeilen"]).format(n=f["anzahl"])
        art = "3D simulation" if f["modus"] in RUHIG else "physics simulation"
        return f"{zeile}\n{sz['titel']} No. {f['nr']} · {art}\n\n#satisfying #oddlysatisfying #asmr {sz['tags']}"
    th, mo = THEMES[f["thema"]], MODES[f["modus"]]
    rng = random.Random(f"text-{f['nr']}")
    frage = th["frage"].format(verb=mo["verb"])
    ruf = rng.choice([f"Schreib {th['dein']} in die Kommentare!", f"Wie weit kommt {_nominativ(th['dein'])}?",
                      "Wer ist dein Favorit?", "Hättest du damit gerechnet?"])
    return f"{frage} {ruf}\n{mo['titel']} · Folge {f['nr']} · Simulation mit KI-Stimme\n\n{th['tags']} {mo['tags']}"


def _nominativ(s):
    return {"deinen Geburtsmonat": "dein Geburtsmonat", "deinen Namen": "dein Anfangsbuchstabe"}.get(s, s)


# ---------------------------------------------------------------- Rendern
def path(f):
    return VIDEOS / f"folge-{f['nr']:05d}.mp4"


def render_ruhig(f):
    VIDEOS.mkdir(exist_ok=True)
    out, tmp = path(f), path(f).with_suffix(".tmp.mp4")
    if f["modus"] in RUHIG:
        from . import satisfy                  # erst hier: lädt Numba und MuJoCo
        v = satisfy.ORIGINAL[f["modus"]] if f.get("original") else satisfy.variante(f["modus"], f["seed"])
        sc = satisfy.bauen(f["modus"], f["thema"], v)
        f["anzahl"] = int(sc.anzahl)
        satisfy.video(sc, tmp, f["seed"])
    else:
        from . import schwarm
        f["anzahl"] = int(schwarm.video(f["modus"], f["thema"], f["seed"], tmp))
    check_video(tmp, 8, 60)
    tmp.replace(out)
    return out


def render_episode(state, f):
    """Gleiche Folge -> gleiche Simulation. Füllt f['ranking'] bzw. f['anzahl'] und schreibt das geprüfte Video."""
    if f["modus"] in fusion.ARENEN:
        VIDEOS.mkdir(exist_ok=True)
        tmp = path(f).with_suffix(".tmp.mp4")
        f["anzahl"] = fusion.video(f, tmp)
        check_video(tmp, 61.5, 82)
        tmp.replace(path(f))
        return path(f)
    if f["modus"] in SZENEN:
        return render_ruhig(f)
    th, mo = THEMES[f["thema"]], MODES[f["modus"]]
    n = len(th["teams"])
    res = sim.find_good(f["modus"], n, f["seed"])
    total = len(res["frames"]) / sim.FPS
    plan = audio.commentary(res, th, mo, f["nr"], random.Random(f["seed"]))
    y, subs = audio.mix(res, n, plan, total, f["seed"])
    f["ranking"] = res["ranking"]
    p = render.Painter(f["modus"], res, th, mo, f["nr"], subs, table(state, f["thema"], res["ranking"], f["nr"]), f["seed"])
    VIDEOS.mkdir(exist_ok=True)
    out, tmp = path(f), path(f).with_suffix(".tmp.mp4")
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "a.wav"
        soundfile.write(wav, y, audio.SR)
        render.write_video(p, wav, tmp)
    check_video(tmp)
    tmp.replace(out)
    return out


def check_video(p, kurz=61.5, lang=110):
    """Bricht ab, wenn das Video nicht TikTok-tauglich ist."""
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(p)],
                                     capture_output=True, text=True, check=True).stdout)
    v = [s for s in info["streams"] if s["codec_type"] == "video"]
    a = [s for s in info["streams"] if s["codec_type"] == "audio"]
    dur, size = float(info["format"]["duration"]), int(info["format"]["size"])
    bad = []
    if len(v) != 1 or (v[0]["codec_name"], v[0]["width"], v[0]["height"], v[0]["pix_fmt"], v[0]["r_frame_rate"]) != ("h264", 1080, 1920, "yuv420p", "60/1"):
        bad.append("Bildformat falsch")
    if len(a) != 1 or a[0]["codec_name"] != "aac":
        bad.append("Tonspur fehlt")
    if not kurz <= dur <= lang:
        bad.append(f"Länge {dur:.1f} s (erlaubt: {kurz:g} bis {lang:g})")
    if size > 95e6:
        bad.append(f"Datei zu groß ({size / 1e6:.0f} MB)")
    log = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(p), "-vf", "scale=270:-2,freezedetect=n=-60dB:d=3,blackdetect=d=0.5",
                          "-af", "volumedetect,silencedetect=n=-45dB:d=2", "-f", "null", "-"], capture_output=True, text=True)
    if log.returncode:
        bad.append("Datei beschädigt")
    for word, msg in (("freeze_start", "Bild steht still"), ("black_start", "schwarzes Bild"), ("silence_start", "Stille im Ton")):
        if word in log.stderr:
            bad.append(msg)
    m = re.search(r"mean_volume: (-?[\d.]+)", log.stderr)
    if not m or not -26 <= float(m[1]) <= -8:
        bad.append(f"Lautstärke {m and m[1]} dB")
    if bad:
        raise RuntimeError(f"{p.name}: " + ", ".join(bad))
    return dict(dauer=dur, mb=size / 1e6, lautstaerke=float(m[1]))


def new_episode(state, t0):
    nr = max([f["nr"] for f in state["folgen"]], default=0) + 1
    modus, thema = choose(state, nr, t0)
    orig = [m for m in RUHIG if not any(x["modus"] == m for x in state["folgen"])] if CONFIG["format"] == "ruhig" else []
    if orig:                                   # zuerst die drei abgenommenen Videos
        modus, thema = orig[0], "regenbogen"
    if CONFIG["format"] == "fusion":           # zuerst die fünf abgenommenen Videos
        orig = [x for x in fusion.ERSTE if not any(f["thema"] == x and f["modus"] in fusion.ARENEN for f in state["folgen"])]
        if orig:
            modus, thema = fusion.THEMEN[orig[0]]["original"]["modus"], orig[0]
    for versuch in range(5):
        f = dict(nr=nr, modus=modus, thema=thema, seed=nr * 100 + versuch, status="fertig", slot=None)
        if orig and versuch == 0:
            f["original"] = True
        try:
            render_episode(state, f)
            break
        except RuntimeError as e:
            print(f"Folge {nr}, Versuch {versuch + 1}: {e}")
            if versuch == 4:
                raise
    state["folgen"].append(f)
    return f


# ---------------------------------------------------------------- Bericht
def report(state, t0, cfg=CONFIG):
    since = (t0 - timedelta(days=30)).isoformat()
    recent = [f for f in state["folgen"] if f.get("slot") and since < f["slot"] <= t0.isoformat() and f["status"] == "gesendet"]
    views = sum(f.get("views") or 0 for f in recent)
    goal = cfg["ziel_euro_pro_monat"] / cfg["rpm_euro_annahme"] * 1000
    lines = ["## TikTok-Autopilot", "",
             f"- Folgen gesamt: {len(state['folgen'])}, veröffentlicht in 30 Tagen: {len(recent)}",
             f"- Aufrufe dieser Folgen: {views:,.0f}".replace(",", "."),
             f"- Für {cfg['ziel_euro_pro_monat']} € nötig (Annahme {cfg['rpm_euro_annahme']} € je 1.000 vergütete Aufrufe): {goal:,.0f}".replace(",", ".")]
    for key, names in zip(("modus", "thema"), formate()):
        w = weights(state, key, list(names), t0)
        s = sum(w.values())
        lines.append(f"- Gewichtung {key}: " + ", ".join(f"{k} {100 * v / s:.0f} %" for k, v in sorted(w.items(), key=lambda x: -x[1])))
    return "\n".join(lines)
