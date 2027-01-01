"""Befehle: demo | pruefen | auswerten | rendern | seite | posten | bericht"""
import os
import shutil
import sys
import time as clock
from datetime import datetime, timedelta

import requests

from . import core
from .buffer_api import Buffer, BufferError, Unklar


def connect():
    b = Buffer(os.environ.get("BUFFER_API_KEY"), os.environ.get("BUFFER_API_URL") or "https://api.buffer.com")
    ch = b.tiktok_channel(os.environ.get("TIKTOK_CHANNEL_ID") or None)
    for w in b.check_schema():
        print("::warning::" + w)
    return b, ch["id"], ch["name"]


def pruefen():
    b, ch, name = connect()
    print(f"Verbunden mit TikTok-Konto {name}. Beiträge in der Warteschlange: {len(b.posts(ch, 'scheduled', 'id'))}")


def auswerten():
    b, ch, _ = connect()
    st, t0 = core.load(), core.now()
    for f in st["folgen"]:
        if f["status"] == "geplant" and datetime.fromisoformat(f["slot"]) < t0:
            try:
                p = b.post_status(f["post"])
            except BufferError as e:
                print(f"::warning::Folge {f['nr']}: Status nicht lesbar ({e})")
                continue
            if p["status"] == "sent":
                f["status"] = "gesendet"
            elif p["status"] == "error":
                f["status"] = "fehler"
                print(f"::warning::Folge {f['nr']} wurde nicht veröffentlicht: {(p.get('error') or {}).get('message')}")
    try:
        v = b.views(ch)
        for f in st["folgen"]:
            if f.get("post") in v:
                f["views"] = v[f["post"]]
    except BufferError as e:
        print(f"::warning::Aufrufzahlen nicht verfügbar ({e}); Auswahl bleibt unverändert.")
    core.save(st)
    done = [f["status"] for f in st["folgen"] if f["status"] in ("gesendet", "fehler")]
    if done[-3:] == ["fehler"] * 3:
        raise BufferError("Die letzten drei Beiträge sind fehlgeschlagen. Bitte TikTok-Verbindung in Buffer erneuern.")


def rendern():
    st, t0 = core.load(), core.now()
    ready = sum(f["status"] == "fertig" for f in st["folgen"])
    alt = len(core.veraltet(st, t0))
    need = min(max(0, len(core.free_slots(st, t0)) + alt - ready), core.CONFIG["max_pro_lauf"])
    print(f"{need} neue Folge(n) nötig, {ready} noch nicht eingeplant, {alt} im alten Format zu ersetzen.")
    for _ in range(need):
        t = clock.time()
        f = core.new_episode(st, t0)
        core.save(st)
        print(f"Folge {f['nr']} ({f['modus']}/{f['thema']}) fertig und geprüft in {clock.time() - t:.0f} s")


def seite():
    """Stellt alle Videos bereit, die Buffer noch abholen muss."""
    base, st = os.environ.get("MEDIA_BASE_URL", "").rstrip("/"), core.load()
    keep = (core.now() - timedelta(hours=24)).isoformat()
    site = core.ROOT / "_site"
    shutil.rmtree(site, ignore_errors=True)
    site.mkdir()
    (site / "index.html").write_text("<!doctype html><meta name=robots content=noindex><title>Medien</title>")
    for f in st["folgen"]:
        if not (f["status"] == "fertig" or f["status"] == "geplant" and f["slot"] > keep):
            continue
        p = core.path(f)
        if not p.exists() and base:
            r = requests.get(f"{base}/{p.name}", timeout=120)
            if r.ok and r.headers.get("content-type") == "video/mp4":
                p.parent.mkdir(exist_ok=True)
                p.write_bytes(r.content)
        if not p.exists():
            print(f"Folge {f['nr']} wird aus dem Startwert neu erzeugt")
            try:
                core.render_episode(st, f)
            except RuntimeError as e:
                if f["status"] == "fertig":           # noch nirgends eingeplant: einfach durch eine andere ersetzen
                    f["status"] = "verworfen"
                print(f"::warning::Folge {f['nr']} nicht wiederherstellbar: {e}")
                core.save(st)
                continue
        shutil.copy(p, site / p.name)
    print("Bereitgestellt:", ", ".join(sorted(x.name for x in site.glob("*.mp4"))) or "nichts")


def wait_online(url, size, tries=20, pause=15):
    for _ in range(tries):
        try:
            r = requests.head(url, timeout=30, allow_redirects=True)
            if r.ok and r.headers.get("content-type") == "video/mp4" and int(r.headers.get("content-length", 0)) == size:
                return
        except requests.RequestException:
            pass
        clock.sleep(pause)
    raise RuntimeError(f"Video nicht öffentlich abrufbar: {url}")


def ersetzen(b, ch, st, n):
    """Nimmt höchstens n eigene, noch nicht erschienene Beiträge des alten Formats aus der Warteschlange."""
    for f in core.veraltet(st, core.now())[:n]:
        try:
            b.delete(ch, f["post"])
        except BufferError as e:
            print(f"::warning::Folge {f['nr']} (altes Format) bleibt eingeplant: {e}")
            continue
        f.update(status="ersetzt", slot=None, alter_slot=f["slot"])
        core.save(st)
        print(f"Folge {f['nr']} (altes Format) aus der Warteschlange genommen")


def posten():
    base = os.environ["MEDIA_BASE_URL"].rstrip("/")
    st = core.load()
    todo = [f for f in st["folgen"] if f["status"] == "fertig"]
    if not todo:
        return print("Nichts zu posten.")
    b, ch, _ = connect()
    for f in todo:
        wait_online(f"{base}/{core.path(f).name}", core.path(f).stat().st_size)
    ersetzen(b, ch, st, len(todo) - len(core.free_slots(st, core.now())))
    for f in todo:
        free = core.free_slots(st, core.now())
        if not free:
            break
        url = f"{base}/{core.path(f).name}"
        slot = free[0]
        pid = b.find_episode(ch, f["nr"])
        if pid:
            print(f"Folge {f['nr']} ist bei Buffer schon vorhanden, kein zweiter Beitrag.")
        else:
            try:
                pid = b.create(ch, core.caption(f), url, slot.strftime("%Y-%m-%dT%H:%M:%S.000Z"), core.CONFIG["ki_kennzeichnung"])
            except Unklar:
                clock.sleep(float(os.environ.get("UNKLAR_PAUSE", 20)))
                pid = b.find_episode(ch, f["nr"])
                if not pid:
                    raise
        f.update(status="geplant", slot=slot.isoformat(), post=pid)
        core.save(st)
        print(f"Folge {f['nr']} eingeplant für {slot.isoformat()}")


def bericht():
    text = core.report(core.load(), core.now())
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as fh:
            fh.write(text + "\n")


def demo():
    """demo [modus] [thema] [nr] – ein Video ohne Zugangsdaten und ohne Statusänderung."""
    a = sys.argv[2:]
    nr = int(a[2]) if len(a) > 2 else 1
    st = {"folgen": []}
    m, th = core.choose(st, nr, core.now())
    f = dict(nr=nr, modus=a[0] if a else m, thema=a[1] if len(a) > 1 else th, seed=nr * 100)
    p = core.render_episode(st, f)
    print(p, core.check_video(p))
    print(core.caption(f))


if __name__ == "__main__":
    cmds = dict(demo=demo, pruefen=pruefen, auswerten=auswerten, rendern=rendern, seite=seite, posten=posten, bericht=bericht)
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    try:
        cmds[sys.argv[1]]()
    except (BufferError, RuntimeError) as e:
        print(f"::error::{e}")
        sys.exit(1)
