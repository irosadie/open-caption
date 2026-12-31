mod ort_runtime;
pub mod registry;
pub mod speaker_onnx;
pub mod stt;
pub mod translate;

use anyhow::Result;
use mn_core::domain::SpokenWord;
use mn_core::ports::SpeechEnginePort;

pub use registry::{
    ActiveModelSelection, ModelCatalogEntry, ModelKind, ModelRegistry, PARAKEET_MODEL_ID,
};
pub use ort_runtime::check_onnx_runtime;
pub use speaker_onnx::OnnxSpeakerEmbedder;
pub use stt::{ParakeetOnnxEngine, WhisperEngine};
pub use translate::OnlineTranslator;

/// Graceful fallback speech engine when no GGML Whisper model is downloaded yet.
pub struct UnloadedSpeechEngine {
    label: String,
}

impl UnloadedSpeechEngine {
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
        }
    }
}

impl SpeechEnginePort for UnloadedSpeechEngine {
    fn model_name(&self) -> &str {
        &self.label
    }

    fn transcribe_words(
        &self,
        _audio: &[f32],
        _language: &str,
        _offset_sec: f64,
    ) -> Result<Vec<SpokenWord>> {
        Ok(Vec::new())
    }
}
