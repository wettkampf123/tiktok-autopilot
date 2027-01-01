"""Kleiner Client für die Buffer-API (GraphQL). Buffer veröffentlicht für uns auf TikTok."""
import re
import time

import requests

URL = "https://api.buffer.com"

CREATE = """mutation CreatePost($input: CreatePostInput!) {
  createPost(input: $input) {
    __typename
    ... on PostActionSuccess { post { id status dueAt } }
    ... on MutationError { message }
  }
}"""


class BufferError(RuntimeError):
    pass


class Unklar(BufferError):
    """Keine eindeutige Antwort – der Beitrag könnte angelegt worden sein."""


class Buffer:
    def __init__(self, key, url=URL, pause=5):
        if not key:
            raise BufferError("BUFFER_API_KEY fehlt.")
        self.key, self.url, self.pause = key.strip(), url, pause
        self.org = None
        self.posts_type = "PostsInput"

    def call(self, query, variables=None, mutation=False):
        for attempt in range(4):
            try:
                r = requests.post(self.url, json={"query": query, "variables": variables or {}},
                                  headers={"Authorization": f"Bearer {self.key}"}, timeout=60)
            except requests.RequestException as e:
                if mutation:
                    raise Unklar(f"Verbindung abgebrochen: {type(e).__name__}") from None
                r = None
            if r is not None and r.status_code in (401, 403):
                raise BufferError("Buffer lehnt den API-Schlüssel ab. Neuen Schlüssel unter publish.buffer.com/settings/api anlegen "
                                  "und als Secret BUFFER_API_KEY speichern.")
            if r is not None and r.status_code >= 500 and mutation:
                raise Unklar(f"Buffer HTTP {r.status_code}")
            if r is None or r.status_code == 429 or r.status_code >= 500:
                time.sleep(self.pause * 2 ** attempt)
                continue
            try:
                body = r.json()
            except ValueError:
                raise (Unklar if mutation else BufferError)(f"Buffer HTTP {r.status_code}: keine JSON-Antwort") from None
            if body.get("errors"):
                raise BufferError("; ".join(e.get("message", "?") for e in body["errors"]))
            if r.status_code >= 400 or body.get("data") is None:
                raise BufferError(f"Buffer HTTP {r.status_code}: {r.text[:200]}")
            return body["data"]
        raise BufferError("Buffer nicht erreichbar oder Anfragelimit erreicht.")

    def tiktok_channel(self, wanted=None):
        found = []
        for org in self.call("query { account { organizations { id } } }")["account"]["organizations"]:
            chans = self.call("query GetChannels($input: ChannelsInput!) { channels(input: $input) { id name service } }",
                              {"input": {"organizationId": org["id"]}})["channels"]
            found += [(org["id"], c) for c in chans or [] if str(c["service"]).lower() == "tiktok"]
        if wanted:
            found = [f for f in found if f[1]["id"] == wanted]
        if not found:
            raise BufferError("Kein TikTok-Konto in Buffer verbunden.")
        if len(found) > 1:
            raise BufferError("Mehrere TikTok-Konten in Buffer: bitte TIKTOK_CHANNEL_ID setzen. Zur Auswahl: "
                              + ", ".join(f"{c['name']}={c['id']}" for _, c in found))
        self.org = found[0][0]
        return found[0][1]

    def check_schema(self):
        """Prüft vor dem ersten Beitrag, ob die benutzten Felder noch existieren."""
        q = """query { a: __type(name: "CreatePostInput") { inputFields { name } }
                       b: __type(name: "TikTokPostMetadataInput") { inputFields { name } }
                       q: __type(name: "Query") { fields { name args { name type { name ofType { name } } } } } }"""
        try:
            d = self.call(q)
        except BufferError as e:
            return [f"Schema nicht prüfbar ({e}); fahre mit bekanntem Stand fort."]
        for f in (d.get("q") or {}).get("fields") or []:
            for a in f["args"] if f["name"] == "posts" else []:
                if a["name"] == "input":
                    self.posts_type = a["type"]["name"] or (a["type"].get("ofType") or {}).get("name") or self.posts_type
        have = lambda t: {f["name"] for f in (d.get(t) or {}).get("inputFields") or []}
        if d.get("a"):
            missing = {"channelId", "text", "schedulingType", "mode", "dueAt", "assets", "metadata"} - have("a")
            if missing:
                raise BufferError(f"Buffer hat seine API geändert, es fehlt: {', '.join(sorted(missing))}")
        if d.get("b") and "isAiGenerated" not in have("b"):
            raise BufferError("Buffer bietet das KI-Kennzeichen für TikTok nicht mehr an.")
        return []

    def posts(self, channel, status, fields, first=50):
        q = (f"query Posts($first: Int, $input: {self.posts_type}!) {{ posts(first: $first, input: $input) "
             f"{{ edges {{ node {{ {fields} }} }} }} }}")
        d = self.call(q, {"first": first, "input": {"organizationId": self.org,
                                                    "filter": {"status": [status], "channelIds": [channel]}}})
        return [e["node"] for e in d["posts"]["edges"]]

    def find_episode(self, channel, nr):
        """Schutz vor Doppelposts: ist diese Folge schon eingeplant oder gesendet?"""
        for status in ("scheduled", "sent"):
            for p in self.posts(channel, status, "id text"):
                if re.search(rf"\b(?:Folge|No\.) {nr}\b", p.get("text") or ""):
                    return p["id"]
        return None

    def create(self, channel, text, video_url, due_iso, ai_label):
        inp = dict(channelId=channel, text=text, schedulingType="automatic", mode="customScheduled", dueAt=due_iso,
                   needsApproval=False, saveToDraft=False, assets=[{"video": {"url": video_url}}])
        if ai_label:
            inp["metadata"] = {"tiktok": {"isAiGenerated": True}}
        res = self.call(CREATE, {"input": inp}, mutation=True)["createPost"]
        if not (res or {}).get("post"):
            raise BufferError(f"Buffer hat den Beitrag abgelehnt: {(res or {}).get('message', res)}")
        return res["post"]["id"]

    def delete(self, channel, pid):
        """Löscht einen noch nicht erschienenen Beitrag und prüft, dass er wirklich weg ist."""
        q = """query { __type(name: "Mutation") { fields { name args { name type { name kind ofType { name kind } } } type { name kind ofType { name kind } } } } }"""
        felder = {f["name"]: f for f in (self.call(q).get("__type") or {}).get("fields") or []}
        if "deletePost" not in felder:
            raise BufferError("Buffer bietet kein Löschen über die API an")
        a = felder["deletePost"]["args"][0]
        typ = a["type"]["name"] or a["type"]["ofType"]["name"]
        wert = {"id": pid} if typ.endswith("Input") else pid
        if pid not in [p["id"] for p in self.posts(channel, "scheduled", "id")]:
            raise BufferError("Beitrag ist nicht mehr in der Warteschlange")
        try:
            erg = self.call(f"mutation Del($x: {typ}!) {{ deletePost({a['name']}: $x) {{ __typename ... on MutationError {{ message }} }} }}", {"x": wert}, mutation=True)["deletePost"]
        except Unklar as e:                # die Warteschlange zeigt gleich, was wirklich gilt
            erg = str(e)
        if pid in [p["id"] for p in self.posts(channel, "scheduled", "id")]:
            raise BufferError(f"Löschen abgelehnt: {erg.get('message', erg) if isinstance(erg, dict) else erg}")

    def post_status(self, pid):
        return self.call("query Post($input: PostInput!) { post(input: $input) { id status sentAt error { message } } }",
                         {"input": {"id": pid}})["post"]

    def views(self, channel):
        """Post-ID -> Aufrufe. Buffer nennt die Kennzahlen je Netzwerk etwas anders."""
        out = {}
        for p in self.posts(channel, "sent", "id metrics { type name value }", first=100):
            for want in ("views", "videoviews", "plays", "impressions", "reach"):
                hit = [m["value"] for m in p.get("metrics") or [] if m.get("value") is not None
                       and want in (str(m.get("type")).lower(), str(m.get("name")).lower().replace(" ", ""))]
                if hit:
                    out[p["id"]] = float(hit[0])
                    break
        return out
