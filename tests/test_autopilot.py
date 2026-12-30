"""Kompletter Ablauf gegen einen nachgebauten Buffer-Server."""
import json
import random
import shutil
import threading
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from autopilot import __main__ as cli
from autopilot import audio, core, sim
from autopilot.buffer_api import Buffer, BufferError
from autopilot.themes import MODES, THEMES

T0 = datetime(2026, 12, 30, 4, 17, tzinfo=timezone.utc)


class Fake:
    """Merkt sich Beiträge; `fault` löst beim nächsten createPost eine Störung aus."""
    def __init__(self):
        self.posts, self.fault, self.creates, self.key = [], None, 0, "geheim"
        self.services = ["instagram", "tiktok"]

    def answer(self, h, body):
        q, v = body["query"], body["variables"]
        if h.headers["Authorization"] != f"Bearer {self.key}":
            return 401, {"errors": [{"message": "Access token is not valid"}]}
        if "__type(" in q:
            f = lambda *n: {"inputFields": [{"name": x} for x in n]}
            return 200, {"data": {"a": f("channelId", "text", "schedulingType", "mode", "dueAt", "assets", "metadata", "needsApproval"),
                                  "b": f("title", "isAiGenerated"),
                                  "q": {"fields": [{"name": "posts", "args": [{"name": "input", "type": {"name": None, "ofType": {"name": "PostsInput"}}}]}]}}}
        if "organizations" in q:
            return 200, {"data": {"account": {"organizations": [{"id": "org"}]}}}
        if "channels(" in q:
            return 200, {"data": {"channels": [{"id": f"c{i}", "name": s, "service": s} for i, s in enumerate(self.services)]}}
        if "createPost" in q:
            self.creates += 1
            fault, self.fault = self.fault, None
            i = v["input"]
            if fault == "abgelehnt":
                return 200, {"data": {"createPost": {"__typename": "LimitReachedError", "message": "Limit erreicht"}}}
            if fault == "500 ohne Beitrag":
                return 500, {}
            p = dict(id=f"p{len(self.posts)}", status="scheduled", **i)
            self.posts.append(p)
            if fault == "500 mit Beitrag":
                return 500, {}
            return 200, {"data": {"createPost": {"post": {"id": p["id"], "status": "scheduled", "dueAt": i["dueAt"]}}}}
        if "posts(" in q:
            flt = v["input"]["filter"]
            return 200, {"data": {"posts": {"edges": [{"node": {**p, "metrics": [{"type": "views", "name": "Views", "value": p.get("views", 0)}]}}
                                                      for p in self.posts if p["status"] in flt["status"] and p["channelId"] in flt["channelIds"]]}}}
        if "post(" in q:
            p = next(p for p in self.posts if p["id"] == v["input"]["id"])
            return 200, {"data": {"post": {"id": p["id"], "status": p["status"], "sentAt": None, "error": {"message": "Token"} if p["status"] == "error" else None}}}
        return 400, {"errors": [{"message": "unbekannt"}]}


def serve(handler):
    s = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_port}"


@pytest.fixture
def world(tmp_path, monkeypatch):
    fake = Fake()

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            code, out = fake.answer(self, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            data = json.dumps(out).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    class F(SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    (tmp_path / "live").mkdir()
    api, api_url = serve(H)
    web, web_url = serve(partial(F, directory=str(tmp_path / "live")))
    for k, v in dict(BUFFER_API_KEY="geheim", BUFFER_API_URL=api_url, MEDIA_BASE_URL=web_url, UNKLAR_PAUSE="0").items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("TIKTOK_CHANNEL_ID", raising=False)
    monkeypatch.setattr(core, "ROOT", tmp_path)
    monkeypatch.setattr(core, "STATE", tmp_path / "state.json")
    monkeypatch.setattr(core, "VIDEOS", tmp_path / "videos")
    fake.clock = T0
    monkeypatch.setattr(core, "now", lambda: fake.clock)
    fake.rendered = []

    def quick(state, f):       # echtes Rendern prüft der Demo-Lauf
        f["ranking"] = random.Random(f["seed"]).sample(range(len(THEMES[f["thema"]]["teams"])), len(THEMES[f["thema"]]["teams"]))
        core.VIDEOS.mkdir(exist_ok=True)
        core.path(f).write_bytes(b"v" * (1000 + f["nr"]))
        fake.rendered.append(f["nr"])
    monkeypatch.setattr(core, "render_episode", quick)
    yield fake
    api.shutdown()
    web.shutdown()


def bereitstellen():
    """seite + das, was deploy-pages tut: die öffentliche Seite komplett ersetzen."""
    cli.seite()
    live = core.ROOT / "live"
    for f in live.glob("*"):
        f.unlink()
    for f in (core.ROOT / "_site").glob("*"):
        shutil.copy(f, live)


def day():
    cli.pruefen(); cli.auswerten(); cli.rendern(); bereitstellen(); cli.posten(); cli.bericht()


def test_ablauf_ueber_mehrere_tage(world):
    for d in range(12):
        world.clock = T0 + timedelta(days=d)
        for p in world.posts:
            if p["dueAt"] < world.clock.strftime("%Y-%m-%dT%H:%M:%S"):
                p["status"], p["views"] = "sent", 5000 if "Murmelrennen" in p["text"] else 500
        for f in core.VIDEOS.glob("*") if core.VIDEOS.exists() else []:
            f.unlink()                       # jeder Lauf startet auf einem leeren Rechner
        day()
        day()                                # zweiter Lauf am Tag darf nichts verdoppeln
    st = core.load()
    due = [p["dueAt"] for p in world.posts]
    assert len(due) == len(set(due)) == 12 * 3 + 1 and due == sorted(due)
    assert len({p["text"].split("Folge ")[1].split(" ")[0] for p in world.posts}) == len(world.posts)
    assert len(world.rendered) == len(set(world.rendered)) == len(world.posts)
    p = world.posts[0]
    assert p["channelId"] == "c1" and p["mode"] == "customScheduled" and p["schedulingType"] == "automatic"
    assert p["metadata"] == {"tiktok": {"isAiGenerated": True}} and p["saveToDraft"] is False
    assert p["dueAt"] == "2026-12-30T11:15:00.000Z"          # 12:15 Uhr Berlin
    # Gelernt: Rennen läuft besser und wird häufiger gewählt
    w = core.weights(st, "modus", list(MODES), world.clock)
    assert w["rennen"] > 2 * w["ring"]
    assert all(a["modus"] != b["modus"] for a, b in zip(st["folgen"], st["folgen"][1:]))


def test_abbruch_nach_anlage_erzeugt_keinen_doppelpost(world):
    world.fault = "500 mit Beitrag"
    day()
    nr = [p["text"].split("Folge ")[1].split(" ")[0] for p in world.posts]
    assert len(nr) == len(set(nr)) == len(core.load()["folgen"])


@pytest.mark.parametrize("fault", ["abgelehnt", "500 ohne Beitrag"])
def test_fehler_wird_gemeldet_und_spaeter_nachgeholt(world, fault):
    world.fault = fault
    with pytest.raises(BufferError):
        day()
    assert not world.posts
    for f in core.VIDEOS.glob("*"):
        f.unlink()                           # neuer Rechner: Video kommt von der Medienseite
    n = len(world.rendered)
    day()
    assert len(world.posts) == len(core.load()["folgen"]) == n == len(world.rendered)


def test_verlorener_status_nach_posten(world):
    cli.rendern()
    before = core.STATE.read_text()
    bereitstellen(); cli.posten()
    n = len(world.posts)
    core.STATE.write_text(before)            # Speichern des Status schlug fehl
    cli.posten()
    assert len(world.posts) == n


def test_falscher_schluessel_und_fehlendes_konto(world, monkeypatch):
    monkeypatch.setenv("BUFFER_API_KEY", "falsch")
    with pytest.raises(BufferError, match="API-Schlüssel"):
        cli.pruefen()
    monkeypatch.setenv("BUFFER_API_KEY", "geheim")
    world.services = ["instagram"]
    with pytest.raises(BufferError, match="Kein TikTok"):
        cli.pruefen()
    world.services = ["tiktok", "tiktok"]
    with pytest.raises(BufferError, match="Mehrere"):
        cli.pruefen()
    monkeypatch.setenv("TIKTOK_CHANNEL_ID", "c1")
    cli.pruefen()


def test_drei_fehlschlaege_schlagen_alarm(world):
    day()
    for p in world.posts:
        p["status"] = "error"
    world.clock = T0 + timedelta(days=2)
    with pytest.raises(BufferError, match="letzten drei"):
        cli.auswerten()


def test_sommerzeit():
    s = core.slots(datetime(2027, 3, 27, 20, 0, tzinfo=timezone.utc))
    assert [x.strftime("%d %H:%M") for x in s] == ["28 10:15", "28 15:45", "28 18:30"]


def test_texte_und_wertung():
    for th in THEMES.values():
        assert len({t["short"] for t in th["teams"]}) == len(th["teams"])
        assert len({t["name"] for t in th["teams"]}) == len(th["teams"])
    for nr in range(1, 60):
        for m in MODES:
            for t in THEMES:
                c = core.caption(dict(nr=nr, modus=m, thema=t))
                assert f"Folge {nr} " in c and len(c) < 400 and "{" not in c and "KI-Stimme" in c
    st = {"folgen": [dict(nr=1, thema="essen", ranking=[3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11])]}
    rows = core.table(st, "essen", [0, 3, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], 2)
    assert rows[:3] == [(0, 17, 10), (3, 17, 7), (1, 10, 5)]


@pytest.mark.parametrize("mode", list(MODES))
@pytest.mark.parametrize("n", [12, 16])
def test_simulation(mode, n):
    a, b = sim.find_good(mode, n, 11, 1), sim.find_good(mode, n, 11, 1)
    assert a["ranking"] == b["ranking"] and a["end"] == b["end"]       # wiederholbar
    assert sorted(a["ranking"]) == list(range(n))
    win = [e for e in a["events"] if e[1] == "sieg"]
    assert len(win) == 1 and win[0][2] == a["ranking"][0]
    assert 61.5 <= len(a["frames"]) / sim.FPS <= 110
    th = next(t for t in THEMES.values() if len(t["teams"]) == n)
    plan = audio.commentary(a, th, MODES[mode], 1, random.Random(1))
    gaps = [y[0] - x[0] for x, y in zip(plan, plan[1:])]
    assert max(gaps) < 11 and any("Kommentare" in p[1] for p in plan)
