# OpenCaption

[English](README.md) · Bahasa Indonesia

**Caption langsung dan terjemahan real-time untuk desktop.**

OpenCaption adalah aplikasi desktop lintas platform untuk transkripsi suara dan caption bilingual secara real-time. Aplikasi ini menangkap audio mikrofon dan audio sistem pada platform yang mendukung, memberi label pembicara, lalu menampilkan teks asli dan terjemahan di jendela caption mengambang yang bisa diubah ukuran dan selalu berada di atas jendela lain.

## Fitur

- **Speech-to-text langsung:** Jalankan pengenalan suara secara lokal dengan model Whisper atau Parakeet yang dikelola dari aplikasi.
- **Caption bilingual:** Tampilkan transkrip asli dan terjemahan kalimat, dengan arti per kata opsional.
- **Floating caption:** Pin caption di atas aplikasi lain, ubah ukuran jendela, sesuaikan skala teks, dan scroll caption panjang.
- **Audio mikrofon dan sistem:** Tangkap satu atau kedua sumber audio sesuai dukungan sistem operasi dan izin perangkat.
- **Label pembicara:** Pisahkan pembicara menggunakan informasi kanal audio dan speaker diarization berbasis ONNX.
- **Riwayat transkrip:** Simpan teks caption dan terjemahan secara lokal di SQLite, buka sesi sebelumnya, dan ekspor subtitle WebVTT.
- **Antarmuka English dan Indonesia:** Ganti bahasa UI secara terpisah dari bahasa sumber dan target caption.
- **Aplikasi desktop native:** Dibangun dengan Rust dan Slint, tanpa runtime Python atau WebView.

OpenCaption berfokus pada caption langsung dan peninjauan transkrip.

## Platform

Aplikasi native menargetkan **macOS, Windows, dan Linux**. Dukungan audio sistem dan kebutuhan izin berbeda di tiap platform. Model speech recognition diunduh melalui model manager dalam aplikasi dan tidak disertakan di repository ini.

## Build dan jalankan

Pasang stable Rust, lalu jalankan perintah dari root repository:

```bash
cargo build --manifest-path native/Cargo.toml --release -p mn-app
cargo run --manifest-path native/Cargo.toml --release -p mn-app
```

Untuk memeriksa startup aplikasi dan perangkat audio:

```bash
cargo run --manifest-path native/Cargo.toml -p mn-app -- --check
```

Backend terjemahan opsional CTranslate2 dapat diaktifkan dengan feature `ct2-translate` dan memerlukan dependensi build native:

```bash
cargo run --manifest-path native/Cargo.toml --release -p mn-app --features mn-inference/ct2-translate
```

Lihat [`native/README.md`](native/README.md) untuk struktur workspace dan perintah pengembangan.
