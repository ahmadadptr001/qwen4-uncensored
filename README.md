# Venix Uncensored API

Layanan chat untuk **Qwen4 Uncensored** dengan satu saldo untuk web, OpenCode, dan klien MCP. Paket ini berisi kode server, skema akun, contoh konfigurasi, dan tes. Web dijalankan secara terpisah.

## Manfaat

- Pengguna dapat mencoba chat tanpa akun, lalu membuat API key pribadi setelah mendaftar. Pembuatan kunci gratis setelah verifikasi email.
- Chat mendukung streaming SSE dan WebSocket, masukan gambar saat tersedia, pemanggilan fungsi, dan jawaban JSON.
- OpenCode dapat memakai Qwen sebagai model sekaligus mengakses alat MCP. Konsumsi masukan dan jawaban ditagihkan ke kuota yang sama.
- Admin dapat meninjau saldo dan mengelola peran. Isi ulang melalui pembayaran terverifikasi dan pencatatan transaksi yang tahan duplikasi.

## Menjalankan server

Gunakan Linux dengan Python 3.10+, `venv`, `pip`, NVIDIA A10 24 GB, CUDA, RAM dan ruang kosong untuk bobot model. Siapkan `nvcc`, `git`, `cmake`, `make` dan kompiler C++ atau atur `LLAMA_SERVER` ke binary yang kompatibel.

Untuk memperbarui instalasi, jalankan `git pull --ff-only origin main` dari folder utama. Setelah konfigurasi pertama selesai, cukup satu perintah dari direktori `backend`.

```bash
cd backend
python server.py
```

### Konfigurasi pertama

1. Siapkan `backend/.env` dengan menyalin [contoh konfigurasi](backend/.env.examples). Pertahankan `.env` jika sudah ada. Peluncur juga dapat membuat file yang belum ada dan menambahkan pengaturan baru.
2. Jalankan [skema akun](backend/supabase.sql) di SQL Editor proyek Supabase. Aktifkan [login email](https://supabase.com/docs/guides/auth/passwords), konfirmasi email, dan Site URL yang sesuai. Isi `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY` dan `SUPABASE_SECRET_KEY` dari [pengaturan proyek](https://supabase.com/docs/guides/api/api-keys).
3. Biarkan `IP_HASH_SECRET` kosong saat inisialisasi pertama untuk membuat nilai acak. Pertahankan nilai ini saat memindahkan atau memulai ulang layanan agar jatah IP tetap konsisten.
4. Gunakan domain milik Anda untuk `TUNNEL_HOSTNAME` dan tunnel khusus untuk API. Pilih `TUNNEL_NAME` yang sesuai. Untuk [tunnel yang sudah dikonfigurasi](https://developers.cloudflare.com/tunnel/reference/tunnel-tokens/), gunakan token konektor khusus di terminal privat. Untuk penyiapan awal otomatis, gunakan token sementara dengan izin Cloudflare Tunnel Edit pada akun, Zone Read dan DNS Edit pada zona yang dituju. Periksa bahwa rute hanya melayani API ini.
5. Jalankan `python server.py --check-accounts` untuk memeriksa akun, skema dan konfigurasi pembayaran tanpa memuat model. Kemudian jalankan `python server.py`. Proses memeriksa sumber model, menyiapkan bobot, menguji respons, dan menampilkan URL publik setelah verifikasi.

Simpan kredensial hanya di lingkungan server atau `backend/.env`. Jangan menaruh nilai rahasia di file contoh. Kunci bersama `API_KEY` dari instalasi lama tidak lagi memberi akses. Kunci pribadi diterbitkan lewat akun.

- `CONTEXT_SIZE` menerima 2.048 hingga 1.048.576 token. Ketersediaan aktual mengikuti kapasitas perangkat. Jika memori tidak cukup, kurangi ukuran konteks, misalnya `CONTEXT_SIZE=65536 python server.py`. Periksa nilai `context` dari `/v1/status`.
- `GPU_LAYERS=auto` mencoba membagi bobot antara GPU dan RAM. Memori yang tersedia menentukan apakah pemuatan berhasil.
- `VISION=auto` menyiapkan dukungan gambar bila tersedia. Periksa `vision` dari `/v1/status` sebelum mengirim gambar.
- `python server.py --setup` mengulangi penyiapan domain tanpa memuat model. Opsi ini dapat membuat rute dan DNS. Hentikan layanan dengan **Ctrl+C**.

## Akun, kuota, dan hak akses

Setiap IP mendapat **6.000 token gratis satu kali**. Jatah tidak direset setiap hari. Pengguna pada jaringan dengan IP publik yang sama berbagi jatah gratis. Pindah IP dapat menghasilkan jatah lain. Server membentuk HMAC alamat IP untuk tabel kuota. Pertahankan pengaturan proxy tepercaya untuk mencegah pemalsuan alamat.

- **Tamu** dapat mengobrol sampai kuota IP habis.
- **User** terverifikasi dapat membuat hingga sepuluh API key aktif melalui **Pengaturan → API Key**. Setiap kunci ditampilkan satu kali dan disimpan sebagai hash. Cabut kunci yang hilang atau bocor. Login dan kunci baru tidak menambah jatah IP.
- **Admin** dapat melihat akun dan mengubah peran pengguna lain. Metadata yang dikirim saat pendaftaran tidak menentukan peran. Admin juga memakai kuota.
- **Setiap inferensi** menghitung input setelah template diterapkan, termasuk riwayat, tool dan gambar. Backend memesan kuota secara atomik di PostgreSQL, memakai jatah gratis lebih dulu, lalu saldo akun. Setelah selesai, pemakaian aktual mencakup input dan output, termasuk proses berpikir dan tool call. Sisa reservasi dikembalikan. Saat pemrosesan terputus, server mencoba menghitung bagian yang sudah dihasilkan. Pemeriksaan status, kuota, dan jumlah token tidak mengurangi saldo.
- **HTTP 402** berarti saldo tidak cukup untuk masukan dan minimal satu token keluaran. Persingkat riwayat atau masuk dan isi saldo. Permintaan OpenCode dapat membawa prompt sistem, definisi tool, serta permintaan judul yang memakai kuota tersendiri.

### Verifikasi email saat mendaftar

Aktifkan penyedia **Email**, pendaftaran pengguna baru dan **Confirm email** di Supabase Auth. Gunakan SMTP yang sudah terhubung. Pastikan [email konfirmasi pendaftaran](https://supabase.com/docs/guides/auth/auth-email-templates) memuat kode `{{ .Token }}`. Venix tidak mengubah pengaturan pengiriman maupun isi email.

1. Di **Daftar**, masukkan email dan kata sandi. Venix meminta Supabase mengirim kode lewat SMTP. Respons `202` menandakan permintaan diterima. Akun belum mendapat sesi web.
2. Masukkan kode pada **Verifikasi email**. Pertahankan angka nol di depan. Setelah verifikasi berhasil, web membuka halaman yang dituju. Pengguna bisa membuat kunci pribadi tanpa isi ulang.
3. Jika tab tertutup, pilih **Sudah punya kode verifikasi?** pada halaman masuk. Jika email belum diterima, cek folder spam dan pilih **Kirim ulang** setelah 60 detik. Pakai kode terbaru. Server membatasi verifikasi hingga lima percobaan per menit per alamat.

Jalankan `python server.py --check-accounts` untuk memeriksa konfigurasi. Uji pengiriman menggunakan alamat email milik sendiri. Status API tidak membuktikan email tiba di kotak masuk. Jika pengiriman gagal, periksa log Auth dan SMTP tanpa membagikan kode OTP, kata sandi, atau token sesi.

### Menetapkan admin pertama

Daftar dan masukkan kode verifikasi dari email. Ganti alamat contoh dengan email pemilik yang sudah diverifikasi. Jalankan di SQL Editor sebagai pemilik proyek, lalu muat ulang web. Pastikan hasilnya satu baris. Jangan membagikan Secret key kepada admin web.

```sql
insert into qwen_private.profiles (user_id, role)
select id, 'admin' from auth.users
where lower(email) = lower('pemilik@example.com')
  and email_confirmed_at is not null and deleted_at is null
on conflict (user_id) do update set role = 'admin'
returning user_id, role;
```

Tabel di skema `qwen_private` memakai RLS. Fungsi `public.qwen_*` hanya untuk layanan backend. Jangan membuka akses penulisan tabel atau fungsi tersebut untuk `anon` dan `authenticated`. Skema dapat dijalankan ulang. Jika koneksi database putus selama penyelesaian kuota, log backend mencatat ID reservasi dan jumlah token untuk rekonsiliasi. Setelah diperiksa, pemilik dapat mengulang `select public.qwen_finish('ID_RESERVASI'::uuid, TOKEN_INPUT, TOKEN_OUTPUT);`. Pengulangan untuk reservasi yang selesai tidak mendebit ulang.

## Isi ulang Midtrans

Satu paket **Rp10.000 untuk 1.000.000 token**. Harga dan jumlah token ditentukan oleh server dan database. Dashboard menggunakan halaman pembayaran [Snap](https://docs.midtrans.com/docs/snap-snap-integration-guide).

1. Mulai dari `MIDTRANS_ENV=sandbox`. Di [Access Keys](https://docs.midtrans.com/docs/access-keys) ambil **Server Key** sandbox dan **Signature Secret Key** dari lingkungan yang sama. Isi `MIDTRANS_SERVER_KEY` dan `MIDTRANS_SIGNATURE_SECRET_KEY` di server. Jika Server Key tidak cocok dengan mode, tombol isi ulang dinonaktifkan.
2. Di pengaturan notifikasi Midtrans, isi **Payment Notification URL** dengan `https://<domain-api>/v1/payments/midtrans/webhook`. Gunakan hostname sendiri bila mengubah domain. Pastikan URL dapat menerima POST HTTPS tanpa pengalihan atau tantangan browser.
3. Masuk ke **Pengaturan → Akun → Isi ulang** dan selesaikan pembayaran uji di sandbox. Saldo bertambah hanya setelah [verifikasi notifikasi](https://docs.midtrans.com/docs/https-notification-webhooks) dan [pemeriksaan status transaksi](https://docs.midtrans.com/reference/get-transaction-status). Backend mencocokkan pesanan, ID transaksi, nominal, mata uang IDR, status sukses dan hasil pemeriksaan fraud. Redirect browser tidak memberikan saldo.
4. Periksa riwayat dan saldo. Pengiriman ulang webhook tidak menggandakan kredit. Jika layanan mati saat notifikasi tiba, hidupkan kembali server dan gunakan tombol pemeriksaan transaksi untuk membaca status resmi. Refund dan chargeback yang terverifikasi menyesuaikan saldo. Pengembalian dana atas token yang sudah terpakai dapat mengurangi isi ulang berikutnya.
5. Untuk menerima uang nyata, gunakan `MIDTRANS_ENV=production` beserta kedua kunci produksi, atur URL notifikasi produksi, dan mulai ulang server setelah pengujian. Saldo sandbox dan produksi terpisah.

## OpenCode dan MCP

Pasang [OpenCode v2](https://opencode.ai/docs/). Di beranda web, buka **API Key**, masuk atau daftar dan verifikasi email, lalu pilih **Buat kunci**. Salin alamat dasar di **Docs → OpenCode → Siapkan API key** ke `VENIX_BASE_URL`. Simpan kunci pribadi sebagai variabel lingkungan `VENIX_API_KEY` di terminal yang menjalankan OpenCode. Untuk Bash, input berikut tidak menampilkan kunci di layar atau menyimpannya dalam riwayat perintah.

```bash
read -rsp "API key pribadi " VENIX_API_KEY
echo
export VENIX_API_KEY
read -rp "Base URL Venix tanpa /v1 dan tanpa garis miring akhir > " VENIX_BASE_URL
export VENIX_BASE_URL
curl -fsS "$VENIX_BASE_URL/v1/quota" -H "Authorization: Bearer $VENIX_API_KEY"
```

Di **Docs → OpenCode**, unduh `opencode.json` yang memuat provider dan MCP. Letakkan di folder proyek yang dibuka dengan OpenCode. Jika sudah punya konfigurasi, gabungkan bagian `providers.venix` dan `mcp.servers.venix`. Sebagai alternatif, unduh dari API ke nama berkas terpisah lalu gabungkan.

```bash
curl -fsS "$VENIX_BASE_URL/v1/opencode.json?mode=all" \
  -H "Authorization: Bearer $VENIX_API_KEY" -o opencode.venix.json
# Gunakan opencode.json di folder proyek setelah meninjau konfigurasi
opencode models
opencode mcp list
opencode run -m venix/Qwen4-35B-A3B "Jawab singkat dalam bahasa Indonesia."
```

- **Provider** memakai [format OpenCode v2](https://opencode.ai/docs/providers/), `@opencode/ai/providers/openai-compatible`, base URL `{env:VENIX_BASE_URL}/v1` dan ID `venix/Qwen4-35B-A3B`. Server menerima Chat Completions. OpenCode menjalankan tool di lingkungan klien sesuai izin pengguna. Backend hanya mengirim definisi, panggilan, dan hasilnya ke model.
- **MCP** menggunakan [server remote](https://opencode.ai/docs/mcp-servers/) `{env:VENIX_BASE_URL}/mcp` dengan Bearer dari `{env:VENIX_API_KEY}`. Tool `qwen_status` memeriksa kesiapan, `qwen_quota` membaca saldo, dan `qwen_chat` melakukan inferensi berbayar sesuai kuota. Server mendukung discovery, inisialisasi versi lama, ping, daftar tool, dan eksekusi tool lewat POST JSON-RPC.
- **Verifikasi** dengan `opencode mcp list` di proyek yang sama dan minta agen menggunakan `venix_qwen_quota`. Pada OpenCode 2.6.7, proses `mcp list --standalone` sekali jalan dapat melaporkan daftar kosong. Periksa koneksi pada server OpenCode yang sedang dipakai. Muat ulang aplikasi setelah mengatur variabel lingkungan.
- **Kompatibilitas** diuji dengan CLI OpenCode 2.6.7 dan mesin inferensi tiruan di loopback. Pengujian tidak membuktikan kualitas pemilihan tool oleh model asli. Klien lain dapat memakai protokol Chat Completions dan MCP secara terpisah.

## API

Gunakan `Content-Type: application/json` untuk body JSON. Header `Authorization: Bearer <token>` menerima sesi Supabase yang terverifikasi atau API key pribadi sesuai tabel. Web lokal hanya menggunakan cookie sesi dari proxy laptop. Untuk endpoint bertanda **Tamu** tanpa Bearer, sertakan `X-Qwen-Guest: 1`. Kunci tidak boleh dikirim lewat URL.

| Metode | Endpoint | Akses dan fungsi |
| --- | --- | --- |
| GET | `/health` | Publik. Status kesiapan model, 200 atau 503 |
| POST | `/v1/auth/register` | Publik. `email` dan `password`. Berhasil dengan HTTP 202, `confirmation_required: true` dan `resend_after: 60`. Tanpa sesi |
| POST | `/v1/auth/verify` | Publik. `email` dan `code` berupa string angka. Kode pendaftaran yang valid menghasilkan sesi |
| POST | `/v1/auth/resend` | Publik. `email`. Meminta kode pendaftaran baru setelah 60 detik. HTTP 202 tanpa sesi |
| POST | `/v1/auth/login` | Publik. `email` dan `password` menghasilkan sesi jika email terverifikasi. HTTP 403 jika masih perlu konfirmasi |
| POST | `/v1/auth/refresh` | `refresh_token` memperbarui sesi |
| POST | `/v1/auth/logout` | Sesi. Keluar dari sesi aktif |
| GET | `/v1/account` | Tamu atau sesi. Profil, peran, saldo, dan paket |
| GET | `/v1/quota` | Tamu, sesi atau kunci. Token gratis, isi ulang dan total |
| GET, POST | `/v1/keys` | Sesi. Daftar atau buat kunci dengan body `{"name":"OpenCode"}` |
| DELETE | `/v1/keys/{id}` | Sesi. Cabut kunci milik sendiri |
| GET | `/v1/models` | Tamu, sesi atau kunci. Daftar model |
| GET | `/v1/models/Qwen4-35B-A3B` | Sesi atau kunci. Model, konteks, dan kemampuan |
| GET | `/v1/status` | Tamu, sesi atau kunci. Kesiapan, batas efektif, dan `vision` |
| GET | `/v1/opencode.json` | Tamu, sesi atau kunci. `mode=provider`, `mode=mcp` atau `mode=all` |
| POST | `/v1/chat/completions/input_tokens` | Tamu, sesi atau kunci. Hitung masukan dan skema tool sebelum inferensi |
| POST | `/v1/chat/completions` | Tamu, sesi atau kunci. Chat JSON atau SSE, termasuk tool |
| WS | `/v1/chat/stream` | Tamu, sesi atau kunci. Satu permintaan per WebSocket |
| POST | `/mcp` | Sesi atau kunci. MCP melalui Streamable HTTP |
| GET, POST | `/v1/payments` | Sesi. Riwayat 20 pesanan atau buat checkout dengan `request_id` UUID yang dipakai ulang saat mencoba ulang |
| POST | `/v1/payments/{id}/refresh` | Sesi. Verifikasi ulang transaksi milik sendiri |
| POST | `/v1/payments/midtrans/webhook` | Notifikasi bertanda tangan dari Midtrans |
| GET | `/v1/admin/users?offset=0` | Sesi admin. Daftar 20 akun per halaman, peran, saldo dan statistik |
| PATCH | `/v1/admin/users/{id}/role` | Sesi admin. Isi `role` dengan `user` atau `admin` untuk akun lain |

### Contoh chat

```bash
curl -N "$VENIX_BASE_URL/v1/chat/completions" \
  -H "Authorization: Bearer $VENIX_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role":"user","content":"Jelaskan API dalam satu kalimat."}],
    "stream": true,
    "stream_options": {"include_usage":true},
    "max_completion_tokens": 256
  }'
```

- `stream=true` mengirim SSE hingga `data: [DONE]`. Baca `choices[0].delta.content` dan, jika ada, `delta.reasoning_content` serta `delta.tool_calls`. Klien API dapat memakai `stream=false` untuk satu respons JSON. Web selalu meminta streaming. Pada WebSocket, autentikasi saat handshake, kirim satu frame JSON, lalu baca frame metadata, potongan JSON dan `[DONE]`.
- `messages` menerima `system` atau `developer` di awal, diikuti giliran `user`, `assistant` dan `tool`. Pesan pengguna dapat memuat bagian `text` dan `image_url`. Gunakan `{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,..."}}`. Hanya JPEG atau PNG inline hingga 2 MiB per gambar, sisi maksimum 4.096 piksel, luas maksimum 8.388.608 piksel dan enam gambar per permintaan. Tautan gambar eksternal ditolak.
- Pilih `max_tokens` **atau** `max_completion_tokens`. Nilai awal 1.024. `temperature` menerima 0–2, `top_p` 0–1. Tersedia `thinking`, `reasoning_effort`, `stop`, `seed`, `frequency_penalty`, `presence_penalty`, `tools`, `tool_choice`, `parallel_tool_calls`, `response_format` dan `stream_options.include_usage`. Server hanya menghasilkan satu pilihan dan tidak mendukung `store=true`.
- Sertakan definisi fungsi sebagai `tools`. Jika model mengirim `tool_calls`, kirim ulang giliran assistant tersebut bersama satu hasil ber-role `tool` per `tool_call_id`. Mode `response_format` menerima `text`, `json_object` dan `json_schema`.
- Periksa `X-Max-Tokens-Effective`, `X-Context-Trimmed` dan `usage`. Batas efektif mengikuti panjang masukan, kuota dan konteks. Giliran lama dipangkas utuh bila perlu.
- **Kesalahan umum** mencakup 400/415 untuk format permintaan, 401 untuk sesi atau kunci, 402 untuk kuota, 403 untuk izin, 409 untuk batas kunci, 413 untuk ukuran lampiran, 422 untuk konteks atau input visual, 429 untuk antrean atau batas permintaan, serta 502/503/504 untuk layanan yang bermasalah. Periksa status sebelum mengulangi permintaan berbayar.

## Pengujian tanpa GPU

Siapkan Python 3.10+ dengan dependensi [requirements.txt](backend/requirements.txt) lalu jalankan dari direktori `backend`.

```bash
python -m unittest discover -s tests -b
```

Tes memakai layanan tiruan. Setelah layanan dijalankan, uji login, pembuatan kunci, kuota bersama, dan transaksi sandbox sebelum menerima pembayaran nyata.
