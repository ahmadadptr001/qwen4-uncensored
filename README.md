# Qwen Uncensored API

Backend chat untuk **Qwen4-35B-A3B Uncensored** di Notebook Linux ModelScope dengan satu NVIDIA A10 24 GB. Sumber yang dikonfigurasi adalah [chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF). Nama *Uncensored* mengikuti nama varian model dari penerbit.

Backend berdiri sendiri. Aplikasi web, klien terminal, atau layanan lain dapat memanggil API melalui HTTP dengan kunci Bearer. Repositori ini hanya memuat backend dan dokumentasinya.

## Jalankan di ModelScope

Web tetap di laptop. Backend menggunakan **`https://ai.syntra.fun`** melalui Cloudflare Named Tunnel. Konektor di notebook meneruskan lalu lintas ke `http://127.0.0.1:8000`. Port internal `8081` hanya untuk llama.cpp. Bila menggunakan domain sendiri, ubah `TUNNEL_HOSTNAME` dan `TUNNEL_NAME` di `backend/.env` sebelum memulai.

Buka terminal pribadi di folder `backend` pada server ModelScope. Cukup jalankan satu perintah.

```bash
python server.py
```

Skrip membuat `backend/.env` dan kunci acak jika diperlukan. Kunci yang sudah ada tetap dipakai. Pada berkas yang masih menggunakan template lama dengan `CONTEXT_SIZE=8192`, nilai bawaan itu diperbarui sekali ke `1048576`. Berkas kustom dan nilai lain dipertahankan. Setelah menyiapkan dependensi di `.runtime/venv`, skrip memeriksa GPU, port, ruang disk, dan ketersediaan berkas di Hub.

### Memperbarui instalasi lama

Di folder `backend` ModelScope jalankan `git pull --ff-only origin main`, lalu `python server.py`. Skrip mengganti hostname bawaan lama `api.syntra.fun` di `backend/.env` dengan `ai.syntra.fun` bila tidak ada token konektor manual dan nama tunnel masih `qwen-syntra` atau `syntra`. API key, bobot, dan cache token lama tetap tersimpan. Cache token lama tidak digunakan untuk domain baru.

Gunakan tunnel khusus `qwen-syntra`. Jika `TUNNEL_TOKEN` lama terisi, kosongkan nilai itu di konfigurasi atau lingkungan sebelum migrasi. Pastikan tidak ada variabel lingkungan yang memaksa hostname lama. Jangan menyalin token dari tunnel bersama. Gunakan User API Token terbatas pada penyiapan pertama untuk membuat tunnel dan CNAME baru. Skrip tidak memindahkan alamat lama.

### Penyiapan Cloudflare pertama kali

Pilih salah satu cara berikut di terminal privat. Jangan tempelkan password Cloudflare, token, maupun API key ke chat atau GitHub.

**Jika sudah ada tunnel khusus untuk API ini**, buka [Networking → Tunnels](https://dash.cloudflare.com/?to=/:account/tunnels). Pilih tunnel dan periksa tab **Routes**. Pastikan hanya ada satu aplikasi dengan hostname `ai.syntra.fun`, path kosong, dan Service URL `http://127.0.0.1:8000`. Jika memakai port kustom, sesuaikan dengan `PORT`.

- Di **Overview → Tunnel token**, klik **Copy**. Tempel seluruh [Tunnel Token](https://developers.cloudflare.com/tunnel/reference/tunnel-tokens/) berawalan `eyJ…` pada prompt pertama di ModelScope. Jika dashboard menampilkan perintah instalasi, ambil hanya nilai tokennya.
- Skrip menjalankan konektor tanpa akses API pengelolaan. Token ini tidak bisa dipakai skrip untuk memeriksa atau mengubah daftar rute. Periksa daftar tersebut dulu di dashboard. Menjalankan konektor untuk tunnel yang dipakai beberapa aplikasi dapat meneruskan trafik aplikasi lain ke notebook.
- Status [Down](https://developers.cloudflare.com/tunnel/observability/) menunjukkan konektor terputus. Periksa rute sebelum memulai konektor di notebook. Pertahankan DNS dan rute aplikasi lain.

**Jika perlu menyiapkan DNS dan tunnel otomatis**, gunakan [User API Tokens](https://dash.cloudflare.com/?to=/:account/settings/profile/api-tokens). Pilih **Create token → Start from scratch**. Tambahkan satu kebijakan Account untuk akun pemilik domain dan satu kebijakan Zone khusus `syntra.fun`. Pilih hanya tiga izin berikut untuk [mencari zona](https://developers.cloudflare.com/api/zones/methods/list/) dan [menyiapkan tunnel serta DNS](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/get-started/create-remote-tunnel-api/).

| Lingkup | Izin | Akses |
| --- | --- | --- |
| Account | Cloudflare Tunnel | Edit |
| Zone | Zone | Read |
| Zone | DNS | Edit |

Pilih masa berlaku singkat, lalu **Continue to summary → Create token → Copy**. Tempel nilai lengkap `cfut_…` di prompt pertama. [Token hanya ditampilkan sekali](https://developers.cloudflare.com/fundamentals/api/get-started/create-token/). Terminal menyembunyikan input. Skrip [memeriksa status User API Token](https://developers.cloudflare.com/api/user/tokens/methods/verify/), mencari ID akun dan zona, lalu membaca DNS khusus `ai.syntra.fun`.

- Bila DNS sudah berupa [CNAME Proxied ke `<UUID>.cfargotunnel.com`](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/routing-to-tunnel/dns/), skrip memeriksa UUID dan konfigurasi rutenya. Untuk `ai.syntra.fun`, nama tunnel harus sesuai dengan `TUNNEL_NAME`. Bila namanya berbeda atau ada aplikasi lain di tunnel tersebut, skrip berhenti sebelum mengambil token konektor.
- Bila DNS belum ada, skrip mencari tunnel `qwen-syntra` lalu membuatnya jika diperlukan. Skrip mengisi rute kosong ke API lokal, memakai aturan terakhir `http_status:404`, dan membuat CNAME Proxied jika belum ada.
- Bila ada record lain, rute untuk aplikasi lain, atau tujuan yang berbeda, skrip berhenti. Periksa **DNS → Records** dan **Networking → Tunnels → Routes**. Periksa pemilik dan fungsi record lama sebelum mengubahnya. Skrip tidak menghapus record, mengganti nameserver, atau mengalihkan alamat utama `syntra.fun`.

Untuk kedua jalur interaktif, hanya token konektor yang disimpan di `backend/.runtime/<hostname>-<port>.token` dengan izin Linux `0600`. Setelah penyiapan berhasil, token API Cloudflare yang dipakai khusus untuk inisialisasi dapat dicabut. Jaga kerahasiaan token konektor. Orang yang memilikinya dapat menjalankan konektor tunnel tersebut.

#### Jika penyiapan Cloudflare gagal

Pesan kegagalan mencantumkan tahap, status HTTP dan kode numerik Cloudflare bila tersedia. Cukup bagikan baris kegagalan tanpa token. Hindari menambah semua izin untuk mengatasi HTTP 403.

| Tahap | Yang perlu diperiksa |
| --- | --- |
| Memeriksa User API Token | Periksa nilai dari **Copy** dan masa berlaku. ID token, akun atau zona tidak bisa dipakai sebagai token. |
| Mencari zona | Pastikan kebijakan zona mencakup `syntra.fun` dan izin Zone Read. |
| Membaca DNS atau membuat CNAME | Periksa DNS Edit untuk zona itu dan apakah record `ai` sudah dipakai. |
| Membaca atau membuat tunnel, rute, atau mengambil Tunnel Token | Periksa Cloudflare Tunnel Edit pada akun tempat zona dan tunnel berada. |
| User API Token aktif tetapi permintaan berikutnya ditolak | Periksa [Client IP address filtering](https://developers.cloudflare.com/fundamentals/api/how-to/restrict-tokens/) untuk IP keluar ModelScope. Filter IP tidak diterapkan pada endpoint verifikasi token. |

Jalankan `python server.py` lagi setelah koreksi. Jika ingin mengulang penyiapan tanpa memuat model, gunakan `python server.py --setup`. Opsi ini dapat membuat rute dan DNS saat memakai token API. Verifikasi publik baru berjalan saat server menyala.

### Hubungkan web lokal

Skrip menyiapkan [llama.cpp dengan CUDA](https://github.com/ggml-org/llama.cpp/releases/tag/v1.3.0), mengunduh bobot yang diperlukan, dan memverifikasi ukuran, header GGUF, serta SHA-256. Konektor mulai berjalan setelah model menghasilkan token dan uji template serta tokenizer berhasil. Backend membandingkan `X-Qwen-Instance` pada respons `/health` lokal dan publik tanpa mengirim API key. Tunggu **Tunnel terverifikasi**.

Salin tiga baris dari terminal ke `frontend/.env` di laptop. Gunakan nilai `API_KEY` milik backend. Kedua token Cloudflare tetap di server.

```dotenv
BASE_URL=https://ai.syntra.fun
API_KEY=ganti-dengan-kunci-dari-terminal-server
STREAM=auto
```

Biarkan terminal tetap terbuka. **Ctrl+C** menghentikan tunnel, API, dan proses inferensi. Kunci tampil di terminal pribadi. Jangan bagikan tangkapan layar atau log yang memuat kunci, dan jangan menaruhnya di JavaScript browser.

Setelah notebook dimulai ulang, jalankan kembali `python server.py`. Selama `.runtime` dan `.env` dipertahankan, terminal menggunakan kembali kredensial tanpa meminta token. Alamat tetap sama setelah restart. Saat notebook mati, API tidak dapat diakses.

Jika konektor terputus, skrip mencobanya kembali tanpa memuat ulang model. Bila verifikasi tertunda, periksa status tunnel, DNS Proxied, alamat tujuan, dan [koneksi keluar port 7844](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/get-started/create-remote-tunnel/). Pastikan `/health` mengembalikan `{"status":"ok"}` tanpa pengalihan. [Status Healthy](https://developers.cloudflare.com/tunnel/observability/) memastikan konektor mencapai Cloudflare. Pengujian `/health` juga memeriksa rute ke API notebook ini.

## Persyaratan dan penggunaan memori

- Gunakan Linux dengan NVIDIA A10 24 GB, Python 3.10+, `venv`, `pip`, dan koneksi internet. Pilih image CUDA *devel* dengan `nvcc`, `git`, `cmake`, `make` dan compiler C++. Jika sudah ada binary CUDA yang kompatibel, isi `LLAMA_SERVER` di `backend/.env`.
- Sediakan ruang disk sebesar unduhan ditambah minimal 1 GiB, serta ruang untuk kompilasi dan cache. Untuk GGUF 33,53 GiB yang belum tersedia, pemeriksaan unduhan membutuhkan setidaknya 34,53 GiB kosong.
- **GGUF yang melebihi anggaran VRAM tetap dicoba.** Dalam contoh A10 pada konteks 8.192 token dengan VRAM bebas 22,18 GiB dan anggaran bobot 19,18 GiB, berkas 33,53 GiB berselisih 14,35 GiB. [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/v1.3.0/tools/server/README.md) menentukan pembagian GPU dan RAM saat pemuatan. Selisih ini hanya perkiraan. RAM aktual juga bergantung pada arsitektur, konteks, cache, dan batas memori kontainer. Penggunaan RAM dapat memperlambat inferensi.
- **Target awal 1M membutuhkan banyak memori.** Jika server kehabisan memori, coba `CONTEXT_SIZE=262144 python server.py`, lalu `65536` atau `8192` bila diperlukan. Jika proses menerima `SIGKILL`, periksa batas RAM dan log OOM di ModelScope.

## Konteks dan panjang jawaban

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) mendukung konteks bawaan **1.048.576 token**. Angka ini tercantum di [konfigurasi asli](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) sebagai `max_position_embeddings`. [chatrlabs](https://huggingface.co/chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF) memakai model dasar tersebut dan memberi contoh `-c 16384` untuk chat teks. Kemampuan perangkat menjalankan konteks penuh bergantung pada memori yang tersedia untuk bobot, cache dan inferensi.

- **Konteks** mencakup template, instruksi, riwayat, pesan terbaru, teks berpikir, dan jawaban akhir. Target awal dan batas tertinggi adalah `CONTEXT_SIZE=1048576`. Nilai yang diterima 2.048–1.048.576 token.
- **Batas keluaran** `max_tokens` berlaku untuk satu generasi. Qwen menyarankan anggaran terpisah hingga 262.144 token untuk berpikir dan 131.072 untuk jawaban akhir pada sistem yang mendukungnya dengan konteks 1M. API ini memakai satu anggaran gabungan.
- **Batas efektif** dihitung dengan tokenizer setelah template chat diterapkan. Misalnya, pada konteks 1.048.576 token, masukan 1.000.000 token serta cadangan 16 token menyisakan 48.560 token untuk keluaran. Model bisa berhenti lebih awal.

`python server.py` meminta satu slot penuh dengan `--ctx-size 1048576`. Jika memakai `.env` kustom, ubah `CONTEXT_SIZE` di sana atau jalankan `CONTEXT_SIZE=1048576 python server.py` untuk satu sesi. Pada terminal, periksa baris **Konteks API** lalu lihat `GET /v1/status`. Keberhasilan memuat model dan menghasilkan token pendek belum membuktikan kemampuan memproses masukan 1M pada A10.

| Bidang status | Makna |
| --- | --- |
| `context_requested` | Konteks yang diminta saat startup. |
| `context_train` | Kapasitas dari metadata GGUF yang dilaporkan [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/v1.3.0/tools/server/server-context.cpp), atau `null` jika tidak tersedia. |
| `context` | Jendela yang dipakai API. Dibatasi konfigurasi, ukuran slot dan kapasitas GGUF yang diketahui. |
| `kv_cache_type` | Format cache K dan V untuk inferensi. |
| `context_source` | `llama.cpp` jika ukuran slot tersedia, `config` jika hanya konfigurasi yang bisa dipakai. |
| `max_output_tokens` | Nilai maksimum yang boleh diminta sebelum menghitung panjang masukan. |
| `max_message_chars` dan `max_body_bytes` | Batas karakter per pesan dan jumlah byte per permintaan. |

## Manfaat

- **Satu perintah** untuk menyiapkan model dan membuka URL API. Server mengunduh satu varian dan memakai kembali berkas yang sudah terverifikasi.
- **Akses terpisah.** Hanya API yang ditampilkan lewat tunnel. Proses llama.cpp memakai kunci internal berbeda dan mendengarkan di loopback.
- **Konteks terukur.** Server memakai tokenizer model untuk memangkas giliran lama secara utuh. Instruksi sistem dan pesan terakhir dipertahankan.

[Quick Tunnel](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) memakai alamat sementara dan tidak mendukung SSE. Dengan `STREAM=auto`, web memakai [WebSocket](https://developers.cloudflare.com/cloudflare-one/faq/cloudflare-tunnels-faq/) untuk Quick Tunnel dan SSE untuk koneksi langsung atau domain tetap. Matikan **Stream** untuk menerima jawaban sekaligus sebagai JSON. Jika koneksi WebSocket gagal sebelum pesan dikirim, web dapat memakai JSON tanpa mengirim permintaan dua kali.

Mode bawaan `named` tidak beralih ke alamat sementara bila terjadi kesalahan. Untuk memakai Quick Tunnel secara sengaja, jalankan `TUNNEL_MODE=quick python server.py`. Hanya arahkan tunnel ke API terautentikasi. Isi percakapan melewati infrastruktur Cloudflare.

## API

Semua endpoint selain `/health` mewajibkan `Authorization: Bearer <API_KEY>`. Gunakan `Content-Type: application/json` untuk POST.

| Metode | Path | Kegunaan |
| --- | --- | --- |
| GET | `/health` | Kesiapan inferensi. Mengembalikan `200` atau `503` selama API berjalan. |
| GET | `/v1/models` | Daftar model. ID yang digunakan adalah `Qwen4-35B-A3B`. |
| GET | `/v1/status` | Status siap atau sibuk, GPU, VRAM dalam MiB, beban dalam persen, suhu °C, kuantisasi, konteks, revisi dan berkas. |
| POST | `/v1/chat/completions` | Chat teks bergaya OpenAI, respons JSON atau SSE. |
| GET dengan Upgrade | `/v1/chat/stream` | WebSocket terautentikasi untuk streaming satu jawaban. |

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

### Berpikir dan Stream

Aktifkan **Berpikir** atau kirim `"thinking": true`. Jika template model mendukungnya, [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/v1.3.0/tools/server/README.md) mengirim teks tambahan di `choices[0].message.reasoning_content` untuk JSON dan `choices[0].delta.reasoning_content` untuk streaming. Jawaban akhir tetap di `content`. Keduanya memakai batas `max_tokens` yang sama. Jika jawaban terpotong saat berpikir, naikkan batas token atau matikan **Berpikir**.

`GET /v1/status` menampilkan `"streaming": ["sse", "websocket"]` pada backend ini. Untuk klien WebSocket, gunakan langkah berikut dari proses yang dapat menyimpan kunci dengan aman.

1. Buka `wss://<host>/v1/chat/stream` dengan header `Authorization: Bearer <API_KEY>` saat handshake. Jangan masukkan API key ke URL.
2. Kirim satu pesan teks JSON dengan parameter chat yang sama seperti contoh di atas, `"stream": true`, dalam 12 detik. Batas byte mengikuti `max_body_bytes`.
3. Baca pesan pembuka `{"type":"start","trimmed":false,"max_tokens":256}` dan setiap potongan JSON berikutnya. Gabungkan `delta.reasoning_content` dan `delta.content` secara terpisah hingga pesan teks `[DONE]`. Nilai `trimmed` menunjukkan apakah riwayat dipangkas dan `max_tokens` menunjukkan batas efektif.
4. Jika ada objek `error` atau koneksi ditutup sebelum `[DONE]`, anggap respons terputus. Untuk membatalkan generasi, tutup soket. Buka koneksi baru untuk giliran berikutnya.

### Parameter chat

| Bidang | Aturan |
| --- | --- |
| `messages` | Wajib. Maksimal 80 pesan teks, ditambah satu `system` opsional di awal. Giliran `user` dan `assistant` bergantian, diakhiri `user`. Batas karakter per pesan adalah nilai terbesar antara 24.000 dan empat kali konteks aktif. |
| `model` | Opsional. Default `Qwen4-35B-A3B`. |
| `temperature` | 0–2, default 0,7. |
| `top_p` | 0,05–1, default 0,9. |
| `max_tokens` | 1 hingga `max_output_tokens` dari `/v1/status`. Default 1.024, otomatis disesuaikan dengan sisa konteks. |
| `thinking` | Boolean, default `false`. Diteruskan ke template model sebagai `enable_thinking`. Efeknya bergantung pada template. |
| `stream` | Boolean, default `false`. |

Batas body adalah nilai terbesar antara 512 KiB dan delapan kali `CONTEXT_SIZE` dalam byte. Server tidak memelihara sesi percakapan. Klien menyertakan riwayat pada setiap permintaan. Satu GPU melayani satu generasi dalam satu waktu.

Backend menyisakan ruang hingga 1.024 token untuk keluaran, atau kurang bila `max_tokens` lebih kecil. Jika perlu, giliran lama dipangkas secara utuh. Instruksi sistem dan pesan terbaru selalu dipertahankan. Sisa ruang dapat digunakan hingga `max_tokens`. Bila tidak ada ruang untuk satu token keluaran pun, API mengirim `422`. Pada JSON dan SSE, `X-Context-Trimmed: 1` menandakan pemangkasan riwayat dan `X-Max-Tokens-Effective` memberi batas keluaran efektif.

| Kode | Tindakan |
| --- | --- |
| `400` / `415` | Periksa JSON, tipe konten, role dan parameter. |
| `401` | Cocokkan kunci Bearer dengan nilai di server. |
| `413` / `422` | Pendekkan pesan atau instruksi sistem dan periksa batas ukuran permintaan. |
| `429` | Tunggu slot GPU tersedia. Perhatikan header `Retry-After`. |
| `502` / `503` / `504` | Periksa log CUDA, kompatibilitas model, kesiapan inferensi, dan batas waktu. |

## Operasi dan konfigurasi

Untuk pemakaian biasa cukup `python server.py`. Perintah Bash tersedia bila ingin memeriksa satu tahap atau menjalankan API lokal secara terpisah.

| Perintah dari direktori `backend` | Fungsi |
| --- | --- |
| `python server.py` | Menyiapkan backend dan tunnel, lalu menampilkan URL serta API key setelah verifikasi domain tetap. |
| `python server.py --setup` | Mengulang penyiapan Named Tunnel dan mengganti token konektor tersimpan setelah berhasil. Dapat membuat rute dan DNS. Tidak memuat GPU, model, atau menjalankan server. |
| `bash run.sh` | Menjalankan `init`, `check`, lalu `start` untuk API lokal saja. |
| `bash modelscope.sh init` | Membuat `.env` dan kunci acak sekali. |
| `bash modelscope.sh key` | Menampilkan kunci di terminal pribadi. |
| `bash modelscope.sh check` | Memeriksa metadata dan kapasitas tanpa mengunduh bobot. |
| `bash modelscope.sh build` | Menyiapkan dan memeriksa binary CUDA saja. |
| `bash modelscope.sh download` | Mengunduh dan memverifikasi satu varian saja. |
| `bash modelscope.sh start` | Pemeriksaan, persiapan, verifikasi, dan layanan API. |
| `bash modelscope.sh serve` | Memakai manifes, binary, dan bobot lokal yang sudah disiapkan di server, tanpa memeriksa Hub. |
| `bash modelscope.sh tunnel` | Memeriksa API yang berjalan di terminal lain dan membuka jenis tunnel yang dipilih. Jika belum terpasang, mengunduh [cloudflared Linux amd64](https://github.com/cloudflare/cloudflared/releases/tag/2026.12.2) dan memeriksa SHA-256. |

[backend/.env.examples](backend/.env.examples) memuat contoh lengkap dan opsi manual. Kedua cara menjalankan server memakai [backend/.env.example](backend/.env.example) dengan nilai awal yang sama. Jangan menyimpan rahasia di berkas contoh. Gunakan input tersembunyi, secret lingkungan, atau `backend/.env` lokal sesuai jenis kunci. Variabel lingkungan proses memiliki prioritas lebih tinggi. Mulai ulang backend setelah mengubah nilai.

- `PORT=8000` untuk API, `ENGINE_PORT=8081` untuk llama.cpp. Keduanya hanya di `127.0.0.1`.
- `TUNNEL_MODE=named`, `TUNNEL_HOSTNAME=ai.syntra.fun` dan `TUNNEL_NAME=qwen-syntra` menjadi nilai bawaan untuk instalasi baru dan lama. Gunakan satu subdomain langsung dari zona Cloudflare, tanpa protokol, path, atau port. Konektor berjalan langsung tanpa `systemd`.
- Untuk pemakaian tanpa prompt, sediakan `CLOUDFLARE_API_TOKEN` lewat secret lingkungan saat penyiapan pertama saja. Untuk rute yang sudah siap, `TUNNEL_TOKEN` dari lingkungan atau `backend/.env` mengambil prioritas atas cache dan menonaktifkan konfigurasi otomatis. Kosongkan nilai itu sebelum menggunakan `--setup` untuk mengulang penyiapan otomatis.
- `GPU_INDEX=0`, `CONTEXT_SIZE=1048576` dan `BUILD_JOBS=4`.
- `KV_CACHE_TYPE=auto` memilih `q8_0` dengan Flash Attention untuk konteks mulai 131.072 token dan `f16` di bawahnya. Pada konteks panjang, `--cache-ram 0` menonaktifkan penyimpanan salinan prompt lama di RAM. [Opsi llama.cpp](https://github.com/ggml-org/llama.cpp/blob/v1.3.0/tools/server/README.md) juga dapat dipilih manual dengan `KV_CACHE_TYPE=q8_0`, `q4_0`, atau `f16`. Kuantisasi cache mengurangi kebutuhan memori dan dapat mengubah hasil. Kuantisasi bobot GGUF tetap terpisah.
- `GPU_LAYERS=auto` mengaktifkan `--fit on`. Nilai ini juga berlaku untuk `.env` lama. Untuk membatasi jumlah layer GPU secara manual, isi bilangan bulat 1–1.024, misalnya `GPU_LAYERS=16`. Mode manual menonaktifkan `--fit`.
- `VRAM_RESERVE_MIB=auto` memperkirakan kebutuhan cache dan ruang kerja sesuai konteks serta format K/V. Estimasi ini hanya untuk pemilihan berkas. Saat memuat, llama.cpp memperhitungkan alokasi aktual dengan target sisa VRAM 1.536 MiB. Nilai manual 1.536–8.192 MiB diterapkan pada estimasi dan target `--fit`.
- `GGUF_QUANT=auto` mengutamakan `Q4_K_M` jika muat. Jika semua pilihan otomatis melebihi anggaran VRAM, skrip mencoba yang terkecil dari daftar kuantisasi yang didukung. `GGUF_FILE` memilih nama persis dari hasil `check` dan memiliki prioritas lebih tinggi. Untuk varian terbagi, pilih bagian pertama.
- `MODEL_DIR=.runtime/models` dapat diarahkan ke volume persisten. Sediakan ruang tambahan untuk build dan cache.
- `HF_TOKEN` hanya diperlukan bila repositori meminta izin. Jika memakai `HF_ENDPOINT` alternatif, gunakan origin HTTPS tepercaya tanpa token. Kepercayaan pada checksum bergantung pada sumber metadata.
- Jika Hub menolak akses, berkas tidak lengkap, atau pemeriksaan integritas gagal, proses berhenti. Periksa nama repositori, jaringan, izin dan kapasitas sebelum mencoba kembali.

## Pengujian tanpa GPU

Gunakan Python 3.10+ dengan `aiohttp` dari [requirements.txt](backend/requirements.txt). Jalankan dari direktori `backend`.

```bash
python -m unittest discover -s tests -b
```

Tes memakai metadata, byte contoh, proses inferensi tiruan, respons Cloudflare tiruan, dan simulasi tunnel di loopback. Pengujian ini tidak mengubah DNS dan tidak memverifikasi koneksi Cloudflare publik, ketersediaan model atau kemampuan A10 menjalankan bobot sebenarnya.
