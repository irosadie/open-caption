# Open Caption Native Workspace

The `native/` directory contains the Rust and Slint desktop application. It is organized as a Cargo workspace with separate crates for caption processing, audio capture, speech recognition, translation, local history, and the desktop UI.

## Workspace crates

- `mn-core` — caption domain, audio segmentation, speaker tracking, and the live transcription pipeline.
- `mn-audio` — microphone and system-audio capture adapters, plus audio resampling.
- `mn-inference` — Whisper and Parakeet speech recognition, model management, and translation backends.
- `mn-storage` — SQLite session and caption history, speaker metadata, and WebVTT export.
- `mn-app` — Slint desktop interface, application controller, settings, and floating caption window.

## Build and run

Run these commands from the repository root with a stable Rust toolchain installed:

```bash
# Build the desktop app
cargo build --manifest-path native/Cargo.toml --release -p mn-app

# Launch the desktop app
cargo run --manifest-path native/Cargo.toml --release -p mn-app

# Check startup, audio devices, and model catalog
cargo run --manifest-path native/Cargo.toml -p mn-app -- --check
```

Offline translation with CTranslate2 (the `ct2-translate` feature) is enabled by default and requires its native build dependencies. Build without it, as is required on Windows:

```bash
cargo build --manifest-path native/Cargo.toml --release -p mn-app --no-default-features
```

The app loads ONNX Runtime at run time: set `ORT_DYLIB_PATH` to the library file (version 1.31, or 1.23.2 on Intel Macs) when running from source.

Model weights are managed separately from the source tree and downloaded through the app's model manager.

## Release packages

Push a tag matching v* to build and publish release assets for macOS Apple silicon, macOS Intel, Windows x64, and Linux x64. GitHub Actions creates:

- macOS ZIP files containing an .app bundle.
- A Windows ZIP with the executable and ONNX Runtime DLL.
- A Linux tar.gz with the executable and ONNX Runtime shared library.

The macOS release targets version 14 or newer on Apple silicon and 13.4 or newer on Intel. The Linux release targets x86_64 GNU/Linux and requires the host desktop's audio and windowing libraries. macOS release bundles are unsigned and may need the user's first-open approval.
