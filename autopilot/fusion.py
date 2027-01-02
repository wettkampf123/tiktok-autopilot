"""Fusionsvideos: Gleiches verschmilzt zum Nächstgrößeren, das letzte kleinste Objekt löst die Kettenreaktion bis zum Endgegner aus.

Physik (sim.js), Bild (page.html, render.js) und Ton (ton.py) liegen in fusion/, hier wird ausgewählt und zusammengesetzt.
"""
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ORT = Path(__file__).parent.parent / "fusion"
THEMEN = {p.stem: json.loads(p.read_text()) for p in sorted((ORT / "themen").glob("*.json"))}
ALLE = [*THEMEN, "mix"]                          # mix: neun zufällige Objekte quer durch alle Themen
ERSTE = ["chaos", "ozean", "food", "planeten", "katzen"]     # die fünf abgenommenen Videos, kommen zuerst

# form: 0 = Kreis, sonst Anzahl Ecken; dreh: Umdrehung in rad/s; grav: Richtung der Schwerkraft
ARENEN = {
    "kreis": dict(form=0, dreh=0, grav="down"),
    "sechseck": dict(form=6, dreh=.22, grav="down"),
    "fuenfeck": dict(form=5, dreh=-.2, grav="down"),
    "orbit": dict(form=0, dreh=0, grav="center"),
    "stroemung": dict(form=0, dreh=0, grav="wasser"),
    "achteck": dict(form=8, dreh=.3, grav="down"),
}
MIX_TITEL = [("What is the LAST fusion?", "100% random things"), ("This makes NO sense", "but you will watch till the end"),
             ("Guess the FINAL boss", "nobody gets this right"), ("Random things FUSE", "only one survives")]
RUFE = [("What should fuse NEXT?", "comment below"), ("Did you guess it?", "be honest"), ("Which one was your favorite?", "tell me below"),
        ("Next fusion?", "you decide")]
ZEILEN = ["{a} → {b} → {c} → ... you will NOT guess the last one 😳", "One last {a} changes everything. Wait for the chain reaction 🔥",
          "{a} first, something HUGE at the end. Watch it grow 👀", "Can you guess the final fusion before it happens? 👇",
          "{b} + {b} = {c}. But what comes at the very end? 🤯", "Sound on for the chain reaction 🔊"]


def auftrag(modus, thema, nr):
    """Alles, was Physik, Bild und Ton über ein Video wissen müssen. Gleiche Nummer -> gleicher Auftrag."""
    rng = random.Random(f"fusion-{nr}")
    if thema == "mix":
        quellen = rng.sample(list(THEMEN), 9)
        teile = [(q, rng.randrange(9)) for q in quellen]
        boss, kulisse = rng.choice([t for t in THEMEN if t not in quellen[:3]]), rng.choice(list(THEMEN))
        titel, hook = rng.choice(MIX_TITEL)
        k = THEMEN[kulisse]
        t = dict(k, id="mix", titel=titel, hook=hook, vox=rng.choice(["boing", "robo", "mampf", "kristall"]), fuell={},
                 namen=[THEMEN[q]["namen"][i] for q, i in teile] + [THEMEN[boss]["namen"][9]], orben=[1] * 9 + [0])
        bilder = [(q, f"{i + 1}g", i) for q, i in teile] + [(boss, "10", 9)]
    else:
        kulisse, t = thema, dict(THEMEN[thema])
        t["orben"] = [t["orb"]] * 9 + [0]
        bilder = [(thema, str(i + 1), i) for i in range(10)]
    farben = {q: json.loads((ORT / "bilder" / q / "farben.json").read_text()) for q, _, _ in bilder}
    t.update(ARENEN[modus], bilder=[str(ORT / "bilder" / q / f"{n}.webp") for q, n, _ in bilder], bildfarben=[farben[q][i] for q, _, i in bilder],
             hintergrund=str(ORT / "bilder" / kulisse / "bg.webp"))
    t["ruf"], t["ruf2"] = rng.choice(RUFE)
    return t


def text(f):
    t = auftrag(f["modus"], f["thema"], f["nr"])
    a, b, c = (x.lower() for x in t["namen"][:3])
    art = "random" if f["thema"] == "mix" else t["tags"].split()[0][1:]
    return (random.Random(f"text-{f['nr']}").choice(ZEILEN).format(a=a, b=b, c=c)
            + f"\n{art} fusion No. {f['nr']} · physics simulation\n\n#fusion #satisfying #simulation #asmr {t['tags'] if f['thema'] != 'mix' else '#random #weird'}")


def _lauf(*cmd, zeit=120):
    env = dict(os.environ)
    if not (ORT / "node_modules").exists() and "NODE_PATH" not in env:       # Claude-Sitzung: Playwright ist global installiert
        env["NODE_PATH"] = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True).stdout.strip()
    try:
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=zeit, env=env)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{Path(str(cmd[1])).name}: Zeitlimit von {zeit} s erreicht") from None
    if r.returncode:
        raise RuntimeError(f"{Path(str(cmd[1])).name}: {(r.stderr or r.stdout).strip()[-600:]}")
    return r.stdout


def waehlen(job, seed):
    """Rechnet viele Abläufe und nimmt den mit der kürzesten Leerlaufzeit: (Startwert, Takt)."""
    def eins(x):
        try:
            return json.loads(_lauf("node", ORT / "sim.js", job, x[0], "", x[1], zeit=40).splitlines()[-1])
        except RuntimeError:                     # ein festgefahrener Ablauf zählt einfach nicht
            return dict(ok=False)
    for runde in range(3):
        liste = [(seed * 50 + runde * 8 + i, k) for i in range(8) for k in (.46, .54, .62)]
        with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
            gut = [r for r in ex.map(eins, liste) if r["ok"]]
        if gut:
            b = min(gut, key=lambda r: r["pause"])
            return b["seed"], b["takt"]
    raise RuntimeError("keine brauchbare Simulation gefunden")


def video(f, ziel):
    """Schreibt das fertige Video nach `ziel` und gibt die Zahl der Fusionen zurück."""
    t = auftrag(f["modus"], f["thema"], f["nr"])
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        job = d / "auftrag.json"
        job.write_text(json.dumps(t))
        o = t.get("original") if f.get("original") else None
        seed, takt = (o["seed"], o["takt"]) if o else waehlen(job, f["seed"])
        _lauf("node", ORT / "sim.js", job, seed, d / "sim.json", takt)
        _lauf(sys.executable, ORT / "ton.py", d / "sim.json", d / "ton.wav", zeit=300)
        _lauf("node", ORT / "render.js", d / "sim.json", d / "bild.mp4", zeit=2400)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", d / "bild.mp4", "-i", d / "ton.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=44100", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                        d / "fertig.mp4"], check=True)
        shutil.move(d / "fertig.mp4", ziel)
        return sum(e["k"] == "merge" for e in json.loads((d / "sim.json").read_text())["ev"])
