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

For optional offline translation with CTranslate2, enable the `ct2-translate` feature. It requires the native CTranslate2 build dependencies:

```bash
cargo build --manifest-path native/Cargo.toml --release -p mn-app --features mn-inference/ct2-translate
```

Model weights are managed separately from the source tree and downloaded through the app's model manager.

## Release packages

Push a tag matching v* to build and publish release assets for macOS Apple silicon, macOS Intel, Windows x64, and Linux x64. GitHub Actions creates:

- macOS ZIP files containing an .app bundle.
- A Windows ZIP with the executable and ONNX Runtime DLLs.
- A Linux tar.gz with the executable and ONNX Runtime shared libraries.

The macOS release targets version 13.4 or newer. The Linux release targets x86_64 GNU/Linux and requires the host desktop's audio and windowing libraries. macOS release bundles are unsigned and may need the user's first-open approval.
