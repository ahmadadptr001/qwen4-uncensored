# Qwen Uncensored API

Backend chat untuk **Qwen4-35B-A3B Uncensored** di Notebook Linux ModelScope dengan satu NVIDIA A10 24 GB. Sumber yang dikonfigurasi adalah [chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF). Nama *Uncensored* mengikuti nama varian model dari penerbit.

Backend berdiri sendiri. Aplikasi web, klien terminal, atau layanan lain dapat memanggil API melalui HTTP dengan kunci Bearer. Repositori ini hanya memuat backend dan dokumentasinya.

## Manfaat

- **Hemat penyimpanan.** Server memilih satu varian GGUF berdasarkan VRAM bebas. Manifes mencatat revisi dan semua bagian yang diperlukan.
- **Unduhan terverifikasi.** Skrip memeriksa ukuran, header GGUF, serta SHA-256 setiap berkas sebelum menyalakan inferensi.
- **Akses terpisah.** Hanya API yang ditampilkan lewat tunnel. Proses llama.cpp memakai kunci internal berbeda dan mendengarkan di loopback.
- **Konteks terukur.** Server memakai tokenizer model untuk memangkas giliran lama secara utuh. Instruksi sistem dan pesan terakhir dipertahankan.

## Mulai di ModelScope

Gunakan terminal Linux pada instance **NVIDIA A10 24 GB**. Siapkan Python 3.10+, modul `venv` dan `pip`, akses internet, serta ruang untuk satu varian model dan build CUDA. Untuk kompilasi, gunakan image CUDA *devel* yang menyediakan `nvcc`, `git`, `cmake`, `make`, dan compiler C++. Jika sudah ada binary CUDA yang kompatibel, isi `LLAMA_SERVER` di `backend/.env`.

Dari direktori proyek yang berisi README ini, jalankan di terminal pertama.

```bash
cd backend
bash modelscope.sh init
bash modelscope.sh check
```

`check` memasang dependensi Python ke `.runtime/venv` saat pertama kali diperlukan, memeriksa GPU, membaca metadata repositori dan akses berkas, lalu mencetak ukuran dan pilihan yang muat. Pemeriksaan ini tidak mengunduh bobot. Ketersediaan model dan kompatibilitas arsitektur baru dapat dipastikan di server.

Setelah pemeriksaan berhasil, jalankan perintah berikut di direktori yang sama.

```bash
bash modelscope.sh start
```

Perintah ini memeriksa ulang pilihan, menyiapkan [llama.cpp v1.3.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.3.0) dengan CUDA, mengambil bobot dari satu revisi, lalu menguji inferensi, template chat, dan tokenizer sebelum membuka API. Tunggu pesan **API siap**. Biarkan terminal ini aktif. Tekan Ctrl+C untuk menghentikannya.

Di terminal kedua, dari direktori proyek, tampilkan kunci pribadi lalu jalankan Quick Tunnel.

```bash
cd backend
bash modelscope.sh key
bash modelscope.sh tunnel
```

Simpan kunci dan URL HTTPS yang dicetak tunnel di konfigurasi server klien. Jangan membagikan kunci atau menaruhnya di JavaScript browser. Nama domain Quick Tunnel berubah saat proses diulang. Hentikan tunnel dengan Ctrl+C ketika selesai.

| Pengaturan klien | Nilai |
| --- | --- |
| `BASE_URL` | Origin tunnel, misalnya `https://nama-acak.trycloudflare.com` |
| `API_KEY` | Nilai dari `bash modelscope.sh key` |
| `STREAM` | `auto` pada web Qwen Uncensored, atau `false` untuk Quick Tunnel |

[Quick Tunnel](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/do-more-with-tunnels/trycloudflare/) tidak mendukung SSE. Gunakan `stream: false` dan batasi panjang jawaban. Untuk streaming atau URL tetap, buat [Cloudflare Tunnel bernama](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/get-started/create-remote-tunnel/) dengan origin `http://127.0.0.1:8000`. Pertahankan kunci Bearer. Jangan arahkan tunnel ke port internal `8081`. Tunnel membawa isi percakapan melalui infrastruktur Cloudflare.

## API

Semua endpoint selain `/health` mewajibkan `Authorization: Bearer <API_KEY>`. Gunakan `Content-Type: application/json` untuk POST.

| Metode | Path | Kegunaan |
| --- | --- | --- |
| GET | `/health` | Kesiapan inferensi. Mengembalikan `200` atau `503` selama API berjalan. |
| GET | `/v1/models` | Daftar model. ID yang digunakan adalah `Qwen4-35B-A3B`. |
| GET | `/v1/status` | Status siap atau sibuk, GPU, VRAM dalam MiB, beban dalam persen, suhu °C, kuantisasi, konteks, revisi dan berkas. |
| POST | `/v1/chat/completions` | Chat teks bergaya OpenAI, respons JSON atau SSE. |

### Contoh penggunaan

Di direktori `backend` pada server yang sedang aktif, uji API langsung. Untuk akses jarak jauh, ganti `BASE_URL` dengan URL HTTPS tunnel dan ambil `API_KEY` dari penyimpanan rahasia klien.

```bash
BASE_URL=http://127.0.0.1:8000
API_KEY="$(bash modelscope.sh key)"

curl -sS "$BASE_URL/health"
curl -sS "$BASE_URL/v1/models" -H "Authorization: Bearer $API_KEY"
curl -sS "$BASE_URL/v1/status" -H "Authorization: Bearer $API_KEY"

curl -sS "$BASE_URL/v1/chat/completions" \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Jelaskan GPU dalam satu kalimat."}],
    "temperature": 0.7,
    "top_p": 0.9,
    "max_tokens": 256,
    "thinking": false,
    "stream": false
  }'
```

Teks jawaban JSON ada di `choices[0].message.content`. Untuk streaming langsung atau lewat tunnel bernama, gunakan `curl -N` dan ubah `stream` ke `true`. Gabungkan `choices[0].delta.content` pada setiap event hingga `data: [DONE]`. Tangani event `error` jika inferensi terputus.

### Parameter chat

| Bidang | Aturan |
| --- | --- |
| `messages` | Wajib. Maksimal 80 pesan teks, ditambah satu `system` opsional di awal. Giliran `user` dan `assistant` bergantian, diakhiri `user`. Maksimal 24.000 karakter per pesan. |
| `model` | Opsional. Default `Qwen4-35B-A3B`. |
| `temperature` | 0–2, default 0,7. |
| `top_p` | 0,05–1, default 0,9. |
| `max_tokens` | 1 hingga nilai terkecil antara 4.096 dan separuh konteks. Default 1.024. |
| `thinking` | Boolean, default `false`. Diteruskan ke template model sebagai `enable_thinking`. Efeknya bergantung pada template. |
| `stream` | Boolean, default `false`. |

Batas body 512 KiB. Server tidak memelihara sesi percakapan. Klien menyertakan riwayat pada setiap permintaan. Header `X-Context-Trimmed: 1` berarti sebagian giliran lama dilewati. Satu GPU melayani satu generasi dalam satu waktu.

| Kode | Tindakan |
| --- | --- |
| `400` / `415` | Periksa JSON, tipe konten, role dan parameter. |
| `401` | Cocokkan kunci Bearer dengan nilai di server. |
| `413` / `422` | Pendekkan pesan, riwayat, atau batas token. |
| `429` | Tunggu slot GPU tersedia. Perhatikan header `Retry-After`. |
| `502` / `503` / `504` | Periksa log CUDA, kompatibilitas model, kesiapan inferensi, dan batas waktu. |

## Operasi dan konfigurasi

| Perintah dari direktori `backend` | Fungsi |
| --- | --- |
| `bash modelscope.sh init` | Membuat `.env` dan kunci acak sekali. |
| `bash modelscope.sh key` | Menampilkan kunci di terminal pribadi. |
| `bash modelscope.sh check` | Memeriksa metadata dan kapasitas tanpa mengunduh bobot. |
| `bash modelscope.sh build` | Menyiapkan dan memeriksa binary CUDA saja. |
| `bash modelscope.sh download` | Mengunduh dan memverifikasi satu varian saja. |
| `bash modelscope.sh start` | Pemeriksaan, persiapan, verifikasi, dan layanan API. |
| `bash modelscope.sh serve` | Memakai manifes, binary, dan bobot lokal yang sudah disiapkan di server, tanpa memeriksa Hub. |
| `bash modelscope.sh tunnel` | Memeriksa kesiapan API dan membuka Quick Tunnel. Jika belum terpasang, mengunduh [cloudflared Linux amd64](https://github.com/cloudflare/cloudflared/releases/tag/2026.12.2) dan memeriksa SHA-256. |

[backend/.env.examples](backend/.env.examples) memuat contoh lengkap dan opsi manual. Perintah `init` memakai [backend/.env.example](backend/.env.example) dengan nilai awal yang sama. Simpan rahasia hanya di `backend/.env`. Variabel lingkungan proses memiliki prioritas lebih tinggi. Mulai ulang backend setelah mengubah nilai.

- `PORT=8000` untuk API, `ENGINE_PORT=8081` untuk llama.cpp. Keduanya hanya di `127.0.0.1`.
- `GPU_INDEX=0`, `CONTEXT_SIZE=8192` dan `BUILD_JOBS=4`. Jika memori terbatas, coba konteks `4096` atau kurangi paralelisme kompilasi.
- `VRAM_RESERVE_MIB=auto` menyisihkan 3.072 MiB pada konteks awal. Nilai manual 1.536–8.192 MiB mengubah estimasi ruang yang bisa dipakai bobot. Verifikasi akhir tetap memakai uji inferensi.
- `GGUF_QUANT=auto` mengutamakan `Q4_K_M` jika tersedia dan muat. `GGUF_FILE` memilih nama persis dari hasil `check` dan memiliki prioritas lebih tinggi. Untuk varian terbagi, pilih bagian pertama.
- `MODEL_DIR=.runtime/models` dapat diarahkan ke volume persisten. Sediakan ruang tambahan untuk build dan cache.
- `HF_TOKEN` hanya diperlukan bila repositori meminta izin. Jika memakai `HF_ENDPOINT` alternatif, gunakan origin HTTPS tepercaya tanpa token. Kepercayaan pada checksum bergantung pada sumber metadata.
- Jika Hub menolak akses, berkas tidak lengkap, atau tidak ada varian yang muat, proses berhenti. Periksa nama repositori, jaringan, izin dan kapasitas sebelum mencoba kembali.

## Pengujian tanpa GPU

Gunakan Python 3.10+ dengan `aiohttp` dari [requirements.txt](backend/requirements.txt). Jalankan dari direktori `backend`.

```bash
python -m unittest discover -s tests -b
```

Tes menggunakan metadata, byte contoh, dan proses inferensi tiruan di loopback. Pengujian ini tidak memverifikasi ketersediaan model atau kemampuan A10 menjalankan bobot sebenarnya.
