#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
umask 077
if [[ "$(uname -s)" != Linux ]]; then
  echo "Khusus terminal Linux ModelScope. Gunakan npm start untuk simulasi di laptop." >&2
  exit 2
fi
if ! command -v python3 >/dev/null || ! python3 -c 'import sys; sys.exit(sys.version_info < (3,10))'; then
  echo "Diperlukan Python 3.10 atau lebih baru." >&2
  exit 2
fi
exec python3 -u launch.py "$@"
