"""Ton: Kommentarstimme (Thorsten, CC0, offline), Musik und Geräusche – alles selbst erzeugt."""
import os
import random
from pathlib import Path

import numpy as np

SR = 44100
MODEL = Path(os.environ.get("TTS_MODEL_DIR", Path(__file__).parent.parent / "models" / "vits-piper-de_DE-thorsten-high"))
_tts = None


def speak(text):
    """Text -> Mono-Signal mit 44,1 kHz."""
    global _tts
    if _tts is None:
        import sherpa_onnx as so
        onnx = MODEL / "de_DE-thorsten-high.onnx"
        if not onnx.exists():
            raise FileNotFoundError(f"Stimmmodell fehlt: {onnx} (scripts/setup.sh ausführen)")
        _tts = so.OfflineTts(so.OfflineTtsConfig(model=so.OfflineTtsModelConfig(
            vits=so.OfflineTtsVitsModelConfig(model=str(onnx), tokens=str(MODEL / "tokens.txt"),
                                              data_dir=str(MODEL / "espeak-ng-data")), num_threads=2)))
    a = _tts.generate(text, sid=0, speed=1.12)
    x = np.asarray(a.samples, dtype=np.float32)
    if len(x) < a.sample_rate * 0.1:
        raise RuntimeError(f"Sprachausgabe leer für: {text}")
    n = int(len(x) * SR / a.sample_rate)
    x = np.interp(np.arange(n) * a.sample_rate / SR, np.arange(len(x)), x).astype(np.float32)
    return x / max(0.05, np.abs(x).max()) * 0.85


def commentary(res, theme, mode_info, episode, rng):
    """Wählt Sätze passend zu den Ereignissen; nie überlappend. -> [(t, text, wichtig)]"""
    T = theme["teams"]
    name = lambda i: ("die " if T[i]["name"] in ("Türkei", "Schweiz") else "") + T[i]["name"]

    def satz(x):        # Anrede ohne Artikel, Satzanfang groß
        x = x.replace(", die ", ", ")
        return x[0].upper() + x[1:]
    frage = theme["frage"].format(verb=mode_info["verb"])
    intro = f"{frage} {mode_info['regel']}"
    pool = {
        "raus": ["{x} ist raus!", "Und tschüss, {x}!", "Das war's für {x}!", "{x} fliegt raus!", "Aus für {x}!"],
        "fuehrung": ["{x} geht in Führung!", "{x} zieht vorbei!", "Neuer Spitzenreiter: {x}!", "Jetzt führt {x}!"],
        "joker": ["Verstärkung für {x}!", "Extra-Kugel für {x}!", "{x} bekommt Hilfe!"],
    }
    last = {}

    def line(kind, i):
        opts = [p for p in pool[kind] if p != last.get(kind)]
        last[kind] = rng.choice(opts)
        return last[kind].format(x=name(i))
    out = [(0.15, intro, True)]
    kommentar = f"Schreib {theme['dein']} in die Kommentare!"
    told = False
    for t, kind, i, v in res["events"]:
        if kind == "sieg":
            out.append((t + 0.1, f"{name(i)} gewinnt!", True))
        elif kind == "raus":
            if v == 1:                      # der letzte Rauswurf ist der Sieg
                continue
            text = line("raus", i)
            if v in (5, 3):
                text += {5: " Nur noch fünf!", 3: " Nur noch drei!"}[v]
            elif v == 2 and len(res["ranking"]) > 2:
                text += " Finale!"
            out.append((t, text, v in (5, 3, 2)))
        elif kind != "ziel":
            out.append((t, line(kind, i), kind == "joker"))
        if not told and t > 14:
            out.append((t + 2.5, kommentar, True))
            told = True
    if not told:
        out.append((16.0, kommentar, True))
    # Stille Strecken füllen, damit der Kommentar nie länger als rund 8 s schweigt
    def order_at(t):
        f = res["frames"][min(len(res["frames"]) - 1, int(t * 60))]
        return f.get("order") or [i for i in range(len(T)) if f["alive"][i]]
    t, used = 5.0, set()
    while t < res["end"] - 7:
        near = [e for e in out if -4.0 < e[0] - t < 3.5]
        if near:
            t = max(e[0] for e in near) + 4.1
            continue
        o = order_at(t)
        if "order" in res["frames"][0]:
            opts = [f"{name(o[0])} führt, dahinter lauert {name(o[1])}!", f"{name(o[1])} macht Druck!",
                    f"Kann {name(o[2])} noch angreifen?", f"{name(o[0])} liegt vorne, noch ist nichts entschieden!",
                    f"Dranbleiben, {name(o[3])}!", f"Wer stoppt {name(o[0])}?"]
        else:
            opts = [f"Noch sind {len(o)} im Rennen!", "Das wird eng!", f"{name(rng.choice(o))} hält sich gut!",
                    "Gleich öffnet sich die Lücke!", f"Glück gehabt, {name(rng.choice(o))}!"] if len(o) > 2 else ["Jetzt zählt es!", "Nur einer bleibt!"]
        fresh = [x for x in opts if x not in used] or opts
        pick = rng.choice(fresh)
        used.add(pick)
        out.append((t, pick, False))
        t += 6.5
    out.append((res["end"] + 2.3, "Folge für die nächste Runde!", True))
    return [(t, satz(x), w) for t, x, w in sorted(out, key=lambda e: e[0])]


def build_voice(plan, total, end):
    """Setzt Sätze auf die Zeitachse. Verpasste unwichtige Sätze entfallen."""
    track = np.zeros(int(total * SR), np.float32)
    subs, free = [], 0.0
    for t, text, important in plan:
        start = max(t, free)
        if start - t > (2.2 if important else 0.5) and t < end:
            continue
        x = speak(text)
        dur = len(x) / SR
        if t < end and start + dur > end:   # Entscheidung nie übertönen
            continue
        if start + dur > total - 0.1:
            continue
        a = int(start * SR)
        track[a:a + len(x)] += x
        subs.append((start, start + dur, text))
        free = start + dur + 0.12
    return track, subs


def _pluck(f, dur=0.22, bright=0.35):
    t = np.arange(int(dur * SR)) / SR
    return ((np.sin(2 * np.pi * f * t) + bright * np.sin(4 * np.pi * f * t)) * np.exp(-t * 18)).astype(np.float32)


def effects(res, n, total):
    out = np.zeros(int(total * SR) + SR, np.float32)
    scale = [0, 3, 5, 7, 10]
    bank = [_pluck(220 * 2 ** ((scale[i % 5] + 12 * (i // 5)) / 12)) for i in range(n)]
    last = -1.0
    for t, i, s in res["hits"]:
        if t - last < 0.035 or t >= total:
            continue
        last = t
        a = int(t * SR)
        out[a:a + len(bank[i])] += bank[i] * (0.12 + 0.35 * s)
    for t, kind, i, v in res["events"]:
        a = int(t * SR)
        if kind == "raus":
            tt = np.arange(int(0.35 * SR)) / SR
            x = np.sin(2 * np.pi * (420 * tt - 480 * tt ** 2)) * np.exp(-tt * 7) * 0.5
        elif kind == "sieg":
            x = np.concatenate([_pluck(f, 0.5, .5) [:int(.13 * SR)] if k < 3 else _pluck(f, 1.0, .5)
                                for k, f in enumerate((523, 659, 784, 1047))]) * 0.7
        elif kind == "joker":
            x = np.concatenate([_pluck(f, .1) for f in (660, 880, 1320)]) * 0.5
        else:
            continue
        x = x[:len(out) - a]
        out[a:a + len(x)] += x
    return out[:int(total * SR)]


def music(total, end, rng):
    """Treibender Loop in Moll, zieht zum Ende hin an."""
    n = int(total * SR)
    out = np.zeros(n + 2 * SR, np.float32)
    beat = 60 / rng.choice([122, 126, 130])
    root = rng.choice([45, 47, 48, 50])
    chords = rng.choice([[0, -4, 3, -2], [0, 3, -2, -4], [0, -5, -4, -2]])
    arp = rng.choice([[0, 7, 12, 15], [0, 12, 7, 15], [12, 7, 3, 7]])
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    tk = np.arange(int(.22 * SR)) / SR
    kick = np.sin(2 * np.pi * (48 * tk + 9 * (1 - np.exp(-tk * 30)))) * np.exp(-tk * 14)
    g = np.random.default_rng(rng.randrange(2 ** 32))
    hat = g.normal(size=int(.05 * SR)) * np.exp(-np.arange(int(.05 * SR)) / SR * 90)
    hat = np.diff(hat, prepend=0)

    def add(t, x, v):
        a = int(t * SR)
        if a < n:
            out[a:a + len(x)] += (x * v)[:len(out) - a].astype(np.float32)
    k = 0
    while k * beat / 4 < total:
        t = k * beat / 4
        c = root + chords[(k // 16) % 4]
        hot = t > end * 0.55
        if k % 4 == 0 and t > 4 * beat:
            add(t, kick, .8)
        if k % 4 == 2 and t > 8 * beat:
            add(t, hat, .25)
        if hot and k % 2 == 1:
            add(t, hat, .12)
        if k % 2 == 0:
            tb = np.arange(int(beat / 2 * .9 * SR)) / SR
            f = hz(c - 12)
            add(t, np.tanh(2 * np.sin(2 * np.pi * f * tb)) * np.exp(-tb * 5), .30)
        add(t, _pluck(hz(c + 12 + arp[k % 4] + (12 if hot and k % 8 > 5 else 0)), .25, .2), .16)
        k += 1
    return out[:n]


def mix(res, n, plan, total, seed):
    rng = random.Random(seed)
    voice, subs = build_voice(plan, total, res["end"])
    # Musik und Effekte unter der Stimme absenken
    win = int(.15 * SR)
    env = np.convolve(np.abs(voice), np.ones(win) / win, "same")
    duck = 1 - 0.6 * np.clip(env / 0.05, 0, 1)
    bed = 0.5 * music(total, res["end"], rng) + 0.55 * effects(res, n, total)
    y = 1.0 * voice + bed * duck
    fade = int(.4 * SR)
    y[-fade:] *= np.linspace(1, 0, fade)
    y = np.tanh(y * 0.9)
    return y.astype(np.float32), subs
