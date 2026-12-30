# TikTok-Autopilot

Erzeugt jeden Tag drei Simulations-Videos (Ring, Murmelrennen, Gebietskampf) mit deutschem Kommentar,
prüft sie und plant sie über Buffer auf TikTok ein. Ablauf: `.github/workflows/autopilot.yml`.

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

- Fehlende Termine der nächsten 34 Stunden werden gefüllt (12:15, 17:45, 20:30 Uhr, änderbar in `config.json`).
- Jedes Video wird geprüft: Format, Länge über einer Minute, Ton, Lautstärke, Standbild, Schwarzbild.
- Doppelposts werden über die Folgennummer verhindert, Fehler beim nächsten Lauf nachgeholt.
- Formate und Themen mit mehr Aufrufen kommen häufiger dran.
- Schlägt etwas fehl, wird der Lauf rot und GitHub schickt eine E-Mail.

Pause: Actions → TikTok-Autopilot → „Disable workflow“.

## Befehle

    scripts/setup.sh                                  # einrichten
    python -m autopilot demo rennen laender 5         # Testvideo ohne Zugangsdaten
    python -m pytest -q                               # Tests

## Hinweise

- Beiträge werden als KI-generiert gekennzeichnet, weil die Stimme synthetisch ist (`ki_kennzeichnung`).
- Aus mehreren berechneten Läufen wird der spannendste gewählt, und beim Rennen haben Zurückliegende etwas Windschatten.
  Nicht als „reiner Zufall“ bewerben und keine Wetten oder Gewinnspiele daran knüpfen.
- Stimme: Thorsten-Voice (CC0). Schriften: Inter und Noto Color Emoji (SIL OFL). Musik und Geräusche werden selbst erzeugt.
