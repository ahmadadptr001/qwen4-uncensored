#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if (( $# != 0 )); then
  echo "Jalankan bash run.sh tanpa argumen." >&2
  exit 2
fi

echo "[1/3] Menyiapkan konfigurasi Qwen Uncensored"
bash ./modelscope.sh init

echo "[2/3] Memeriksa GPU, ruang disk, dan ketersediaan model"
bash ./modelscope.sh check

echo "[3/3] Menyiapkan model dan menjalankan API"
exec bash ./modelscope.sh start
