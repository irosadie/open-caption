pub mod storage;

use anyhow::Result;

use crate::domain::{AudioDeviceDescriptor, ChannelRole, GlossEntry, SpokenWord};
pub use storage::HistoryRepositoryPort;

/// Callback invoked for each captured raw 16 kHz mono block.
pub type AudioFrameCallback = Box<dyn FnMut(ChannelRole, &[f32]) + Send>;

/// Port for OS-native audio capture backends (cpal, WASAPI loopback, macOS ScreenCaptureKit).
pub trait AudioCapturePort: Send {
    fn list_devices(&self) -> Result<Vec<AudioDeviceDescriptor>>;
    fn start(
        &mut self,
        primary_device_id: Option<&str>,
        secondary_device_id: Option<&str>,
        on_frame: AudioFrameCallback,
    ) -> Result<()>;
    fn stop(&mut self);
}

/// Port for local Speech-to-Text engines (Whisper, Parakeet ONNX, mock).
pub trait SpeechEnginePort: Send + Sync {
    fn model_name(&self) -> &str;
    fn transcribe_words(
        &self,
        audio: &[f32],
        language: &str,
        offset_sec: f64,
    ) -> Result<Vec<SpokenWord>>;
}

/// Port for sentence translation and interlinear word/phrase lookup.
pub trait TranslatorPort: Send + Sync {
    fn provider_name(&self) -> &str;
    fn translate(&self, text: &str, source_lang: &str, target_lang: &str) -> Result<String>;
    /// Optional faster translation path for live partial captions (e.g., tighter timeout, no slow fallback).
    fn translate_partial(
        &self,
        text: &str,
        source_lang: &str,
        target_lang: &str,
    ) -> Result<String> {
        self.translate(text, source_lang, target_lang)
    }
    fn translate_token(
        &self,
        token: &str,
        source_lang: &str,
        target_lang: &str,
    ) -> Result<String> {
        self.translate(token, source_lang, target_lang)
    }
    /// Returns true if this translator natively accelerates batched token lookups
    /// (e.g., single HTTP round-trip or single CTranslate2 batch pass).
    fn supports_batch_tokens(&self) -> bool {
        false
    }
    /// Translate a batch of individual gloss tokens in order.
    fn translate_tokens_batch(
        &self,
        tokens: &[&str],
        source_lang: &str,
        target_lang: &str,
    ) -> Result<Vec<String>> {
        Ok(tokens
            .iter()
            .map(|token| {
                self.translate_token(token, source_lang, target_lang)
                    .unwrap_or_default()
            })
            .collect())
    }
    fn gloss(&self, text: &str, source_lang: &str, target_lang: &str) -> Vec<GlossEntry>;
}

/// Port for ONNX speaker embedding extraction.
pub trait SpeakerEmbedderPort: Send + Sync {
    fn model_id(&self) -> &str;
    fn extract(&self, samples: &[f32]) -> Result<Vec<f32>>;
    fn extract_windows(
        &self,
        samples: &[f32],
        window_sec: f64,
        hop_sec: f64,
        sample_rate: usize,
    ) -> Result<Vec<(f64, f64, Vec<f32>)>>;
}
