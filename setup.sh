#!/usr/bin/env bash
# 仮想環境を作り、依存とモデルファイルを用意する。
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
if [ ! -d .venv ]; then
  echo "仮想環境を作る (.venv)"
  "$PYTHON" -m venv .venv
fi

echo "依存を入れる"
./.venv/bin/pip install --quiet --upgrade pip
./.venv/bin/pip install --quiet -r requirements.txt

echo "モデルファイルを確認する"
./.venv/bin/python -c "from handpointer.face import ensure_model; print('  ', ensure_model())"
./.venv/bin/python -c "from handpointer.hand_tracker import ensure_model; print('  ', ensure_model())"

echo
echo "準備できた。初回は学習から始まる:"
echo "  ./run.sh --dry-run"
