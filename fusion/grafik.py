"""Erzeugt die Grafiken eines Themas: python3 fusion/grafik.py <thema> [--neu]   (nur beim Anlegen neuer Themen nötig, braucht OPENAI_API_KEY)

Ein Thema kostet drei Bilder (Bogen mit neun Objekten, Endgegner, Hintergrund), zusammen etwa 5 Cent.
"""
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

HIER = Path(__file__).parent


def erzeugen(prompt, ziel, groesse, hintergrund):
    daten = dict(model="gpt-image-2.5-flare", prompt=prompt, size=groesse, quality="medium", background=hintergrund, output_format="png", n=1)
    for versuch in range(4):
        r = urllib.request.Request("https://api.openai.com/v1/images/generations", json.dumps(daten).encode(),
                                   {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "sk-dummy")})
        try:
            ziel.write_bytes(base64.b64decode(json.load(urllib.request.urlopen(r, timeout=280))["data"][0]["b64_json"]))
            return
        except urllib.error.HTTPError as e:
            text = e.read().decode()[:300]
            if e.code not in (429, 500, 502, 503) or versuch == 3:
                raise RuntimeError(f"{ziel.name}: HTTP {e.code} {text}") from None
            time.sleep(8 * 2 ** versuch)


def umkreis(a):
    ys, xs = np.nonzero(a > 60)
    p = np.stack([xs, ys], 1).astype(float)[::max(1, len(xs) // 20000)]
    c = (p.min(0) + p.max(0)) / 2
    for i in range(300):
        d = p - c
        c += d[(d ** 2).sum(1).argmax()] * (.5 / (i + 2))
    return c, np.sqrt(((p - c) ** 2).sum(1)).max()


def thema(tid, neu=False):
    t = json.loads((HIER / "themen" / f"{tid}.json").read_text())
    roh, ziel = HIER / "roh" / tid, HIER / "bilder" / tid
    roh.mkdir(parents=True, exist_ok=True)
    ziel.mkdir(parents=True, exist_ok=True)
    liste = ", ".join(f"{i + 1} {x}" for i, x in enumerate(t["items"]))
    jobs = [(f"Sprite sheet, strict 3x3 grid, nine separate objects, each centered in its own equal cell with generous empty margin, nothing touching or crossing cell borders, all the same visual size. {t['stil']}. Left to right, top to bottom: {liste}. No text, no numbers, no ground shadows, fully transparent background.", roh / "bogen.png", "1536x1536", "transparent"),
            (f"Single centered object with empty margin on all sides: {t['final']}. {t['stil'].split(', each with')[0]}. No text, no ground shadow, fully transparent background.", roh / "final.png", "1024x1024", "transparent"),
            (f"Vertical background wallpaper: {t['bg']}. Very dark, low contrast, calm empty center, atmospheric, no characters, no text.", roh / "bg.png", "1024x1536", "opaque")]
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda j: erzeugen(*j), [j for j in jobs if neu or not j[1].exists()]))
    a = np.array(Image.open(roh / "bogen.png").convert("RGBA"))
    w = a.shape[0] // 3
    lab, n = ndimage.label(a[..., 3] > 40)     # zusammenhängende Teile gehören zu der Zelle, in der ihr Schwerpunkt liegt
    idx = np.arange(1, n + 1)
    eins = np.ones_like(lab)
    gr, mitte = ndimage.sum_labels(eins, lab, idx), ndimage.center_of_mass(eins, lab, idx)
    teile = []
    for k in range(9):
        eigen = [i + 1 for i in range(n) if gr[i] > 150 and int(mitte[i][0] // w) * 3 + int(mitte[i][1] // w) == k]
        b = a.copy()
        b[~ndimage.binary_dilation(np.isin(lab, eigen), iterations=3)] = 0
        im = Image.fromarray(b)
        bb = im.getbbox()
        if not bb or max(bb[2] - bb[0], bb[3] - bb[1]) > w * 1.2:
            raise RuntimeError(f"{tid}: Objekt {k + 1} fehlt oder ist mit dem Nachbarn verschmolzen, bitte mit --neu wiederholen")
        teile.append(im)
    teile.append(Image.open(roh / "final.png").convert("RGBA"))
    farben = []
    for i, c in enumerate(teile):
        b = np.array(c)
        m, r = umkreis(b[..., 3])
        r, (x, y) = int(np.ceil(r)) + 2, map(int, m)
        o = Image.new("RGBA", (2 * r, 2 * r))
        o.paste(c, (r - x, r - y))
        px = 1000 if i == 9 else max(150, int(4 * 32 * (290 / 32) ** (i / 9)))
        o.resize((px, px), Image.LANCZOS).save(ziel / f"{i + 1}.webp", quality=90, method=6)
        if i < 9:                                # große Fassung für den Mix, in dem jedes Objekt jede Stufe haben kann
            o.resize((480, 480), Image.LANCZOS).save(ziel / f"{i + 1}g.webp", quality=86, method=6)
        farben.append([int(v) for v in np.median(b[b[..., 3] > 200][:, :3], 0)])
    Image.open(roh / "bg.png").convert("RGB").save(ziel / "bg.webp", quality=82, method=6)
    (ziel / "farben.json").write_text(json.dumps(farben))
    print(tid, "fertig")


if __name__ == "__main__":
    thema(sys.argv[1], "--neu" in sys.argv)
