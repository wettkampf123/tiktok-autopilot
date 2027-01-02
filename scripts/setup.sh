#!/usr/bin/env bash
# Richtet einen frischen Ubuntu-Rechner ein (GitHub Actions oder Claude-Sitzung).
set -euo pipefail
cd "$(dirname "$0")/.."
SUDO=$([ "$(id -u)" = 0 ] && echo "" || echo sudo)
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq ffmpeg libegl1 libgl1 >/dev/null
python3 -m pip install -q -r requirements.txt
if [ -n "${GITHUB_ACTIONS:-}" ]; then            # in Claude-Sitzungen sind Playwright und Chromium schon da
  (cd fusion && npm ci --silent --no-audit --no-fund && npx playwright install --with-deps --only-shell chromium >/dev/null)
fi
M=vits-piper-de_DE-thorsten-high
if [ ! -f "models/$M/de_DE-thorsten-high.onnx" ]; then
  mkdir -p models
  curl -fsSL --retry 4 -o models/m.tar.bz2 "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/$M.tar.bz2"
  echo "dd4ed1b0d42c30a1a4862fc2b243e8044d52b8889c9ff3d1e99e92028888bc4a  models/m.tar.bz2" | sha256sum -c -
  tar xjf models/m.tar.bz2 -C models
  rm models/m.tar.bz2
fi
