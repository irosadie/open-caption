# Open Caption

**Local, real-time live captions and bilingual translation for desktop — powered by on-device AI.**

https://github.com/user-attachments/assets/e55c517c-34de-4d5b-afcf-0c5659af2df2

Open Caption is a cross-platform native desktop app that runs local speech recognition directly on your computer with built-in noise canceling. Because it captures **system audio** and microphone input at the OS level, it works with **Google Meet, Zoom, Microsoft Teams**, and other meeting tools — as well as **YouTube, podcasts, online courses, movies, and livestreams**.

It supports both **natural full-sentence (free) translation** and **word-by-word interlinear translation** underneath each caption, making it ideal both for following live conversations and for learning a new language.

## Features

- **Local on-device AI models:** Run speech-to-text locally on your own computer using **Whisper (GGML)** or **Parakeet (ONNX)** models managed directly inside the app — plus local ONNX speaker diarization and optional offline CTranslate2 translation.
- **Built-in noise canceling:** Neural noise suppression (RNNoise) and voice activity detection reduce background noise for cleaner speech capture and more accurate captions.
- **Works with any meeting app or media source:** Captures system audio (and microphone) without browser extensions or meeting bots — works seamlessly with **Google Meet, Zoom, Microsoft Teams, Discord**, as well as **YouTube, podcasts, lectures, and any desktop audio**.
- **Word-by-word & full-sentence translation:** Show **full-sentence (free) translation** for natural comprehension, and toggle **word-by-word translations** underneath the original caption — great for language learners picking up new vocabulary and sentence structure in real time.
- **Always-on-top floating caption overlay:** Keep captions floating above every window, drag to reposition, resize freely with automatic font scaling, scroll through long captions, and display word-by-word translations inside the overlay when enabled.
- **Speaker labels:** Separate speakers using audio-channel detection (microphone vs. system audio) and local ONNX speaker diarization.
- **Local transcript history & WebVTT export:** Store captions and translations locally in SQLite, browse past sessions, and export `.vtt` subtitle files.
- **Native Rust + Slint app:** Fast, lightweight desktop interface with English and Indonesian UI localization (independent of caption languages), with no Python runtime or WebView.

## Works Everywhere via System Audio

Because Open Caption listens directly to your computer's system audio and microphone (where supported by OS permissions), you can use it across almost any app or workflow:

- **Online meetings & calls:** Google Meet, Zoom, Microsoft Teams, Discord, Slack, Webex, and more.
- **Media & language learning:** YouTube, podcasts, livestreams, online courses, webinars, audiobooks, and local video players.

## Model Selection & Hardware Performance

Because speech recognition (and optional offline translation) runs **locally on your computer**, **the model you choose and your computer's hardware specifications (CPU, RAM, and GPU such as Apple Silicon Metal) directly affect caption accuracy, translation quality, and latency.**

- **Smaller models** load quickly, use less memory, and deliver **lower latency** on modest hardware, with slightly lower transcription accuracy on heavy accents or noisy audio.
- **Larger models** deliver **higher transcription accuracy** and better multilingual handling, but require more RAM and faster CPU/GPU hardware to stay low-latency in real time.

| Model | Size | Best For |
| --- | --- | --- |
| **Whisper Tiny** (`tiny` / `tiny.en`) | ~75 MB | Ultra-lightweight laptops, lowest latency, quick testing |
| **Whisper Base** (`base` / `base.en`) | ~148 MB | Low-RAM or CPU-only machines needing fast real-time captions |
| **Whisper Small** (`small` / `small.en`) | ~488 MB | Balanced accuracy and responsiveness for everyday meetings & media |
| **Whisper Large v3 Turbo Q5_0** | ~574 MB | High multilingual accuracy with fast speed (great on Apple Silicon / modern CPUs) |
| **Parakeet TDT 0.6B v3 (ONNX INT8)** | ~670 MB | Very fast, low-latency on-device transcription |
| **Whisper Large v3 Q5_0** | ~1.08 GB | Maximum multilingual accuracy on capable hardware |
| **Whisper Medium / Large v3 Turbo F16** | ~1.53–1.62 GB | High-spec machines with ample RAM / GPU acceleration |

**Translation modes:** Online translation works out of the box (zero extra download, broad language coverage), together with local glossary/word-by-word lookup. The macOS and Linux releases also support fully offline translation (CTranslate2) once you download a translation model in the app. The Windows release uses online translation only.

> **Tip:** If captions feel delayed on your machine, switch to a smaller quantized model (such as `Whisper Small` or `Whisper Base`) in the in-app Model Manager, or enable GPU acceleration where supported.

## Platforms

The native app targets **macOS 14 or newer on Apple silicon, macOS 13.4 or newer on Intel, Windows x64, and Linux x64**. System-audio capture and OS permission requirements vary by platform (for example, Screen & System Audio Recording permission on macOS). AI models are downloaded separately through the in-app Model Manager and are not bundled in this repository.

## Download

Prebuilt desktop releases are available on the [GitHub Releases page](https://github.com/irosadie/open-caption/releases/latest):

- **macOS Apple silicon:** ZIP containing the Open Caption app.
- **macOS Intel:** ZIP containing the Open Caption app.
- **Windows x64:** portable ZIP. Needs the [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe), which most PCs already have.
- **Linux x64:** tar.gz with the app binary and ONNX Runtime library. Built and checked on Ubuntu 24.04.

AI models are downloaded in the app after installation. Linux system-audio capture depends on a loopback or monitor input exposed by the audio system. macOS builds are not Developer ID signed or notarized; macOS may ask you to approve the app the first time it opens.

## Build and Run

Install the stable Rust toolchain, then build and launch the desktop app from the repository root:

```bash
cargo build --manifest-path native/Cargo.toml --release -p mn-app
cargo run --manifest-path native/Cargo.toml --release -p mn-app
```

To check app startup and available audio devices:

```bash
cargo run --manifest-path native/Cargo.toml -p mn-app -- --check
```

Offline translation (CTranslate2) is enabled by default and needs its native build dependencies. Add `--no-default-features` to build without it, which is required on Windows.

The app loads ONNX Runtime at run time. For source builds, download it from the [ONNX Runtime releases](https://github.com/microsoft/onnxruntime/releases) (version 1.31, or 1.23.2 on Intel Macs) and set `ORT_DYLIB_PATH` to the library file.

See [`native/README.md`](native/README.md) for workspace structure and developer commands.
