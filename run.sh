#!/usr/bin/env bash
# handpointer を起動する。引数はそのまま渡す。
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "先に ./setup.sh を実行する" >&2
  exit 1
fi
exec ./.venv/bin/python -m handpointer "$@"
