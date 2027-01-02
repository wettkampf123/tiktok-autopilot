"""Kompletter Ablauf gegen einen nachgebauten Buffer-Server."""
import json
import random
import re
import shutil
import threading
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import BaseHTTPRequestHandler, SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from autopilot import __main__ as cli
from autopilot import audio, core, fusion, sim
from autopilot.buffer_api import Buffer, BufferError
from autopilot.katalog import FARBEN, RUHIG, SZENEN
from autopilot.themes import MODES, THEMES

T0 = datetime(2026, 12, 30, 4, 17, tzinfo=timezone.utc)


class Fake:
    """Merkt sich Beiträge; `fault` löst beim nächsten createPost eine Störung aus."""
    def __init__(self):
        self.posts, self.fault, self.creates, self.key = [], None, 0, "geheim"
        self.can_delete, self.n = True, 0
        self.services = ["instagram", "tiktok"]

    def answer(self, h, body):
        q, v = body["query"], body["variables"]
        if h.headers["Authorization"] != f"Bearer {self.key}":
            return 401, {"errors": [{"message": "Access token is not valid"}]}
        if '"Mutation"' in q:
            arg = {"name": "input", "type": {"name": None, "kind": "NON_NULL", "ofType": {"name": "DeletePostInput", "kind": "INPUT_OBJECT"}}}
            return 200, {"data": {"__type": {"fields": [{"name": "deletePost", "args": [arg], "type": {}}] if self.can_delete else []}}}
        if "deletePost(" in q:
            fault, self.fault = self.fault, None
            if fault == "löschen abgelehnt":
                return 200, {"data": {"deletePost": {"__typename": "X", "message": "nein"}}}
            self.posts = [p for p in self.posts if p["id"] != v["x"]["id"]]
            return (500, {}) if fault == "500 nach löschen" else (200, {"data": {"deletePost": {"__typename": "DeletePostSuccess"}}})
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
            p = dict(id=f"p{self.n}", status="scheduled", **i)
            self.n += 1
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
        if f["modus"] in fusion.ARENEN:
            assert f["thema"] in fusion.ALLE
            f["anzahl"] = 100
        elif f["modus"] in SZENEN:
            assert f["thema"] in FARBEN
            f["anzahl"] = 280
        else:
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


@pytest.fixture(params=["fusion", "ruhig", "kampf"])
def format(request, monkeypatch):
    monkeypatch.setitem(core.CONFIG, "format", request.param)
    return request.param


def nummer(p):
    return re.search(r"\b(?:Folge|No\.) (\d+)\b", p["text"])[1]


def test_ablauf_ueber_mehrere_tage(world, format):
    gut, schwach = {"kampf": ("rennen", "ring"), "ruhig": ("ringe", "glas"), "fusion": ("orbit", "kreis")}[format]
    for d in range(12):
        world.clock = T0 + timedelta(days=d)
        for p in world.posts:
            if p["dueAt"] < world.clock.strftime("%Y-%m-%dT%H:%M:%S"):
                art = next(f["modus"] for f in core.load()["folgen"] if f["nr"] == int(nummer(p)))
                p["status"], p["views"] = "sent", 5000 if art == gut else 500
        for f in core.VIDEOS.glob("*") if core.VIDEOS.exists() else []:
            f.unlink()                       # jeder Lauf startet auf einem leeren Rechner
        day()
        day()                                # zweiter Lauf am Tag darf nichts verdoppeln
    st = core.load()
    due = [p["dueAt"] for p in world.posts]
    assert len(due) == len(set(due)) == 12 * len(core.CONFIG["slots"]) + 2 and due == sorted(due)
    assert len({nummer(p) for p in world.posts}) == len(world.posts)
    assert len(world.rendered) == len(set(world.rendered)) == len(world.posts)
    p = world.posts[0]
    assert p["channelId"] == "c1" and p["mode"] == "customScheduled" and p["schedulingType"] == "automatic"
    assert p["metadata"] == {"tiktok": {"isAiGenerated": True}} and p["saveToDraft"] is False
    assert p["dueAt"] == "2026-12-30T11:15:00.000Z"          # 12:15 Uhr Berlin
    # Gelernt: Rennen läuft besser und wird häufiger gewählt
    w = core.weights(st, "modus", list(core.formate()[0]), world.clock)
    assert w[gut] > 2 * w[schwach]
    if format == "ruhig":                                    # Mischung: nie zwei 3D-Szenen in drei Folgen, keine Szene zweimal in fünf
        m = [f["modus"] for f in st["folgen"]][3:]
        assert all(sum(x in RUHIG for x in m[i:i + 3]) <= 1 for i in range(len(m) - 2))
        assert all(len(set(m[i:i + 5])) == 5 for i in range(len(m) - 4)) and len(set(m)) == len(SZENEN)
    if format == "fusion":                                   # erst die fünf abgenommenen, dann kein Thema zu früh wieder, jede Arena kommt vor
        t = [f["thema"] for f in st["folgen"]]
        assert t[:5] == fusion.ERSTE and "mix" in t and len(set(t)) > 20
        assert all(len(set(x for x in t[i:i + 15] if x != "mix")) == sum(x != "mix" for x in t[i:i + 15]) for i in range(len(t) - 14))
        assert {f["modus"] for f in st["folgen"]} == set(fusion.ARENEN)
    assert all(a["modus"] != b["modus"] for a, b in zip(st["folgen"], st["folgen"][1:]))


def test_abbruch_nach_anlage_erzeugt_keinen_doppelpost(world, format):
    world.fault = "500 mit Beitrag"
    day()
    nr = [nummer(p) for p in world.posts]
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


@pytest.mark.parametrize("fault", [None, "500 nach löschen", "löschen abgelehnt", "kein löschen", "ein video zu wenig"])
def test_umstellung_ersetzt_nur_kuenftige_alte_beitraege(world, monkeypatch, fault):
    monkeypatch.setitem(core.CONFIG, "format", "kampf")
    monkeypatch.setitem(core.CONFIG, "max_pro_lauf", 5)
    monkeypatch.setitem(core.CONFIG, "slots", ["12:15", "17:45", "20:30"])
    day()
    alt = list(world.posts)
    world.clock = T0 + timedelta(hours=8)                    # der erste Beitrag ist erschienen
    alt[0]["status"] = "sent"
    monkeypatch.setitem(core.CONFIG, "format", "ruhig")
    world.fault, world.can_delete = fault, fault != "kein löschen"
    if fault == "ein video zu wenig":
        monkeypatch.setitem(core.CONFIG, "max_pro_lauf", 2)
    day()
    deutsch = [p for p in world.posts if "Folge" in p["text"]]
    due = [p["dueAt"] for p in world.posts]
    assert len(due) == len(set(due)) and alt[0] in world.posts       # Erschienenes bleibt, kein Termin doppelt
    offen = len(alt) - 1
    assert len(deutsch) == 1 + {"kein löschen": offen, "löschen abgelehnt": 1, "ein video zu wenig": offen - 2 + 1}.get(fault, 0) or fault == "ein video zu wenig"
    world.fault, world.can_delete = None, True
    monkeypatch.setitem(core.CONFIG, "max_pro_lauf", 5)
    day()
    assert [p for p in world.posts if "Folge" in p["text"]] == [alt[0]]
    due = [p["dueAt"] for p in world.posts]
    assert len(due) == len(set(due)) and set(p["dueAt"] for p in alt) <= set(due)           # keine Lücke
    st = core.load()
    assert [f["modus"] for f in st["folgen"] if f.get("original")] == list(RUHIG)


def test_umstellung_auf_fusion(world, monkeypatch):
    """Geplante Videos des vorigen Formats werden ersetzt, ihre Termine bleiben besetzt, und es kommen zwei Termine dazu."""
    monkeypatch.setitem(core.CONFIG, "format", "ruhig")
    monkeypatch.setitem(core.CONFIG, "slots", ["12:15", "17:45", "20:30"])
    day()
    alt = [p["dueAt"] for p in world.posts]
    monkeypatch.setitem(core.CONFIG, "format", "fusion")
    monkeypatch.setitem(core.CONFIG, "slots", ["12:15", "15:15", "17:45", "20:30", "22:45"])
    day()
    day()
    due = [p["dueAt"] for p in world.posts]
    assert len(due) == len(set(due)) and set(alt) <= set(due) and len(due) == 7
    assert all("fusion No." in p["text"] for p in world.posts)


def test_fusion_auftraege():
    import numpy as np
    from PIL import Image
    assert len(fusion.THEMEN) >= 25
    for name, t in fusion.THEMEN.items():
        assert len(t["namen"]) == 10 and len(t["farben"]) == 4 and len(t["titel"]) <= 32, name
    for nr in range(1, 120):
        for thema in ("mix", list(fusion.THEMEN)[nr % len(fusion.THEMEN)]):
            f = dict(nr=nr, modus=list(fusion.ARENEN)[nr % 6], thema=thema, anzahl=100)
            t = fusion.auftrag(f["modus"], thema, nr)
            assert t == fusion.auftrag(f["modus"], thema, nr) and len(t["bilder"]) == len(t["bildfarben"]) == len(t["orben"]) == 10
            assert len(set(t["bilder"])) == 10 and all(fusion.Path(p).exists() for p in [*t["bilder"], t["hintergrund"]])
            c = core.caption(f)
            assert f"No. {nr} " in c and "{" not in c and len(c) < 300 and not re.search("[äöüß]|Folge", c)
    for p in (fusion.ORT / "bilder" / "dinos").glob("[0-9]*.webp"):            # freigestellt: Ecken sind durchsichtig
        assert np.array(Image.open(p).convert("RGBA"))[0, 0, 3] == 0


@pytest.mark.parametrize("modus", list(fusion.ARENEN))
def test_fusion_ablauf(modus, tmp_path):
    """Jede Arena liefert einen Ablauf, der bei genau einem Endgegner endet; der Ton passt zur Länge."""
    import soundfile
    job = tmp_path / "a.json"
    thema = dict(kreis="hunde", sechseck="roboter", fuenfeck="edelsteine", orbit="dinos", stroemung="ozean", achteck="mix")[modus]
    job.write_text(json.dumps(fusion.auftrag(modus, thema, 7)))
    seed, takt = fusion.waehlen(job, 7)
    fusion._lauf("node", fusion.ORT / "sim.js", job, seed, tmp_path / "s.json", takt)
    s = json.loads((tmp_path / "s.json").read_text())
    assert [c[1] for c in s["frames"][-1]] == [10] and 63 <= len(s["frames"]) / 60 <= 79
    merges = [e["t"] for e in s["ev"] if e["k"] == "merge"]
    assert len(merges) > 70 and merges == sorted(merges)
    for bild in s["frames"][::40]:                                 # niemand verlässt die Arena
        assert all((c[2] - 540) ** 2 + (c[3] - 850) ** 2 < (s["RO"] + 25) ** 2 for c in bild)
    fusion._lauf(fusion.sys.executable, fusion.ORT / "ton.py", tmp_path / "s.json", tmp_path / "t.wav")
    y, sr = soundfile.read(tmp_path / "t.wav")
    assert abs(len(y) / sr - s["dauer"]) < .5 and .3 < abs(y).max() <= .95


def test_sommerzeit():
    s = core.slots(datetime(2027, 3, 27, 20, 0, tzinfo=timezone.utc))
    assert [x.strftime("%d %H:%M") for x in s] == ["27 21:45", "28 10:15", "28 13:15", "28 15:45", "28 18:30", "28 20:45"]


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


def test_ruhige_texte():
    for m, sz in SZENEN.items():
        for nr in range(1, 40):
            c = core.caption(dict(nr=nr, modus=m, thema="ozean", anzahl=280))
            assert f"No. {nr} " in c and "{" not in c and len(c) < 300 and not re.search("[äöüß]|Folge", c)


def test_ruhige_varianten():
    import numpy as np
    from autopilot import satisfy
    formen = set()
    for seed in range(60):
        for m in RUHIG:
            v = satisfy.variante(m, seed)
            assert v == satisfy.variante(m, seed)
            formen.add((m, v.get("form")))
            if m == "domino":
                p = satisfy.domino_bahn(v)
                d = np.linalg.norm(p[:, None] - p[None], axis=2)
                i, j = np.indices(d.shape)
                assert 130 < len(p) < 420 and d[abs(i - j) == 1].min() > 1.6 and d[abs(i - j) > 6].min() > 2.6, v
    assert len(formen) == 8


@pytest.mark.parametrize("m", ["pendel", "murmeln"])
def test_ruhige_physik(m):
    import numpy as np
    from autopilot import satisfy
    sc = satisfy.bauen(m, "ozean", satisfy.ORIGINAL[m])
    y = sc.sound(np.random.default_rng(1))
    assert len(y) == round(sc.dur * satisfy.SR) and .2 < abs(y).max() < .95
    if m == "pendel":                          # nahtlos in Bewegung und Ton
        assert abs(y[0] - y[-1]).max() < .05
    else:                                      # nach dem letzten Einwurf kommt keine Energie dazu
        e = sc.s["energy"][int(sc.s["t0"].max() * 60) + 2:]
        assert np.diff(e).max() < 1e-3 * e[0] * 1e-3


def test_schwarm_varianten():
    from autopilot import schwarm
    assert set(schwarm.SCENES) == set(SZENEN) - set(RUHIG)
    for m in schwarm.SCENES:
        v = [schwarm.variante(m, seed) for seed in range(40)]
        assert v == [schwarm.variante(m, seed) for seed in range(40)]
        assert len({(x["klang"], x["schluss"], x["ecken"], x.get("m"), x.get("form")) for x in v}) > 6


def test_schwarm_stoesse_erhalten_impuls_und_energie():
    """Ohne Wand und Schwerkraft: Teilen und elastische Stöße ändern den Gesamtimpuls nicht."""
    import numpy as np
    from autopilot import schwarm
    rng = np.random.default_rng(3)
    w = schwarm.Welt(rng, 400, 9e5)
    w.ziel = lambda w: np.full(w.n, 8., np.float32)
    k = 300
    w.neu_kugel(540 + rng.normal(0, 120, k), 950 + rng.normal(0, 120, k), rng.normal(0, 200, k), rng.normal(0, 200, k), 0, 8.)
    for _ in range(40):                                       # Startüberlappungen auflösen
        w.weiter((540, 950, 0, 0, 0, 0, 0), e=1., druck=0.)
    p = lambda: np.array([w.vx[:w.n].sum(dtype=float), w.vy[:w.n].sum(dtype=float)])
    e = lambda: float((w.vx[:w.n].astype(float) ** 2 + w.vy[:w.n].astype(float) ** 2).sum())
    p0, e0 = p(), e()
    for _ in range(60):
        w.weiter((540, 950, 0, 0, 0, 0, 0), e=1., druck=0.)
    assert abs(p() - p0).max() < 1e-3 * np.sqrt(e0 * k) and abs(e() / e0 - 1) < 1e-3
    f0, q0 = float((w.r[:w.n] ** 2).sum()), np.array([(w.vx[:w.n] * w.r[:w.n] ** 2).sum(), (w.vy[:w.n] * w.r[:w.n] ** 2).sum()])
    w.teilen(np.arange(10), 5, 1, 100)
    assert w.n == k + 40 and abs((w.r[:w.n] ** 2).sum() / f0 - 1) < 1e-4
    assert abs(np.array([(w.vx[:w.n] * w.r[:w.n] ** 2).sum(), (w.vy[:w.n] * w.r[:w.n] ** 2).sum()]) - q0).max() < 1e-3 * np.sqrt(e0 * k) * 64


@pytest.mark.parametrize("m", ["ringe", "abprall", "flucht", "glas"])
def test_schwarm_ablauf(m):
    """Zähler stimmt, alles bleibt im Rahmen, Länge passt, Ton ist da."""
    import numpy as np
    from autopilot import schwarm
    v = schwarm.variante(m, 1)
    l = schwarm.Lauf(m, "ozean", v, 1, False)
    z = list(l.g)
    assert 8 <= len(z) / 60 <= 20 and z[0] == 1 and z[-1] > 400
    if m == "ringe":
        assert z[-1] == v["m"] ** v["ringe"]
    if m == "glas":
        assert z[-1] == np.prod(v["mult"]) * v["lagen"]
    if m in ("ringe", "abprall"):
        assert all(b >= a for a, b in zip(z, z[1:]))
    y = l.ton.mischen(len(z) / 60, np.random.default_rng(1))
    assert len(y) == round(len(z) / 60 * 48000) and .2 < abs(y).max() < .95
