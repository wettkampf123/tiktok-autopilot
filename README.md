# TikTok-Autopilot

Erzeugt jeden Tag fünf Fusionsvideos (63 bis 80 Sekunden, ohne Sprache): Gleiches verschmilzt zum Nächstgrößeren, das letzte kleinste Objekt
löst die Kettenreaktion bis zum Endgegner aus. Physik und Klang sind berechnet, die Figuren liegen fertig im Projekt.
Die Automatik prüft die Videos und plant sie über Buffer auf TikTok ein. Ablauf: `.github/workflows/autopilot.yml`.

## Einmalige Einrichtung

1. **TikTok:** persönliches Konto (kein Business-Konto, sonst keine Vergütung), öffentlich.
2. **Buffer:** kostenloses Konto auf buffer.com anlegen, dort TikTok verbinden,
   unter publish.buffer.com/settings/api einen API-Schlüssel erstellen.
3. **GitHub:** dieses Projekt in ein **öffentliches** Repository legen (kostenlose Rechenzeit, und Buffer muss die Videos abrufen können).
   - Settings → Pages → Source: **GitHub Actions**
   - Settings → Secrets and variables → Actions → Secret `BUFFER_API_KEY` mit dem Schlüssel
4. Actions → TikTok-Autopilot → **Run workflow**. Danach läuft alles allein.

Der Schlüssel gehört nur in das Secret, nie in eine Datei oder einen Chat.

## Was läuft automatisch

- Fehlende Termine der nächsten 34 Stunden werden gefüllt (12:15, 15:15, 17:45, 20:30, 22:45 Uhr, änderbar in `config.json`).
- Jedes Video wird geprüft: Format, Länge, Ton, Lautstärke, Standbild, Schwarzbild.
- Doppelposts werden über die Folgennummer verhindert, Fehler beim nächsten Lauf nachgeholt.
- Fusion: 25 Themen in sechs Arenen, dazu der Mix mit zufälligen Objekten aus allen Themen. Ein Thema pausiert mindestens 15 Videos,
  die Arena wechselt jedes Mal. Aus 24 Abläufen wird der mit dem wenigsten Leerlauf gewählt.
- Format `ruhig`: Jede Szene kommt frühestens nach vier anderen wieder, nach einer 3D-Szene folgen mindestens zwei Kugelschwärme
  (`ANTEIL` in `autopilot/katalog.py`). Form, Farbwelt, Klang und Ablauf wechseln ebenfalls; unsaubere Simulationen werden verworfen.
- Szenen und Farbwelten mit mehr Aufrufen kommen häufiger dran.
- Schlägt etwas fehl, wird der Lauf rot und GitHub schickt eine E-Mail.

Pause: Actions → TikTok-Autopilot → „Disable workflow“.

## Befehle

    scripts/setup.sh                                  # einrichten
    python -m autopilot demo orbit planeten 7         # Testvideo ohne Zugangsdaten: Arena, Thema (oder mix), Nummer
    python -m autopilot demo domino ozean 7           # 3D-Szene
    python -m autopilot demo glas regenbogen 15       # Kugelschwarm
    python -m pytest -q                               # Tests

## Format wechseln

`"format"` in `config.json`: `fusion` (Standard), `ruhig` (neun Szenen ohne Sprache, 8 bis 24 Sekunden, englische Texte) oder `kampf`
(die früheren deutschen Folgen mit Kommentar, über eine Minute). Noch nicht erschienene Beiträge des anderen Formats
werden beim nächsten Lauf ersetzt, erschienene bleiben unberührt.

## Neues Fusionsthema

1. Datei in `fusion/themen/` kopieren und anpassen: zehn Namen (`namen`), neun Objekte und der Endgegner als englische Bildbeschreibung,
   vier Farben, `vox` = boing, space, wasser, mampf, miau, kristall, robo, monster oder wuff.
2. `python3 fusion/grafik.py <thema>` erzeugt die Figuren (drei Bilder über die OpenAI-API, etwa 5 Cent). Der tägliche Betrieb braucht keinen OpenAI-Schlüssel.
3. Ergebnis in `fusion/bilder/<thema>/` ansehen und mit einspielen.

## Hinweise

- Beiträge tragen das KI-Kennzeichen (`ki_kennzeichnung`).
- Murmeln: Die Farbe jeder Kugel richtet sich nach dem Fach, in dem sie laut Simulation landet; der Weg ist unverändert.
- Nur Format `kampf`: Aus mehreren berechneten Läufen wird der spannendste gewählt, und beim Rennen haben Zurückliegende etwas Windschatten.
  Nicht als „reiner Zufall“ bewerben und keine Wetten oder Gewinnspiele daran knüpfen.
- Stimme (nur `kampf`): Thorsten-Voice (CC0). Schriften: Inter und Noto Color Emoji (SIL OFL). Figuren: mit einem Bildmodell erzeugt. Musik und Geräusche werden selbst erzeugt.
