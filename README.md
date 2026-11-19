# OpenCaption

English · [Bahasa Indonesia](README.id.md)

**Real-time live captions and translation for desktop.**

OpenCaption is a cross-platform desktop app for real-time speech-to-text captions and bilingual translation. It turns microphone and supported system audio into readable captions, labels speakers, and displays original and translated text in a resizable, always-on-top floating window.

## Features

- **Live speech-to-text:** Run speech recognition locally with Whisper or Parakeet models managed from the app.
- **Bilingual captions:** Show the original transcript with its sentence translation, with optional word-level glosses.
- **Floating caption overlay:** Keep captions above other windows, resize the overlay, scale text to fit, and scroll through long captions.
- **Microphone and system audio:** Capture one or both audio sources where supported by the operating system and its permissions.
- **Speaker labels:** Separate speakers with audio-channel information and ONNX-based speaker diarization.
- **Transcript history:** Store caption text and translations locally in SQLite, browse older sessions, and export WebVTT subtitles.
- **English and Indonesian interface:** Switch the app UI language independently from caption source and target languages.
- **Native desktop app:** Built with Rust and Slint, with no Python runtime or WebView.

OpenCaption focuses on live captions and transcript review.

## Platforms

The native app targets **macOS, Windows, and Linux**. System-audio capture and permission requirements vary by platform. Speech models are downloaded separately through the in-app model manager and are not included in this repository.

## Build and run

Install the stable Rust toolchain, then build and launch the desktop app from the repository root:

```bash
cargo build --manifest-path native/Cargo.toml --release -p mn-app
cargo run --manifest-path native/Cargo.toml --release -p mn-app
```

To check app startup and available audio devices:

```bash
cargo run --manifest-path native/Cargo.toml -p mn-app -- --check
```

The optional CTranslate2 translation backend is enabled with the `ct2-translate` feature and requires its native build dependencies:

```bash
cargo run --manifest-path native/Cargo.toml --release -p mn-app --features mn-inference/ct2-translate
```

See [`native/README.md`](native/README.md) for workspace structure and developer commands.
