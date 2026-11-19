use std::path::Path;

use anyhow::Result;
use mn_core::ports::SpeakerEmbedderPort;
use mn_core::speaker::{N_MELS, compute_fbank80, l2_normalize};
use ort::session::Session;
use ort::value::Tensor;
use parking_lot::Mutex;

use crate::ort_runtime::shared_ort_env;

pub struct OnnxSpeakerEmbedder {
    model_id: String,
    session: Mutex<Session>,
    input_name: String,
    output_name: String,
}

impl OnnxSpeakerEmbedder {
    pub fn load(model_path: &Path, model_id: impl Into<String>) -> Result<Self> {
        let env = shared_ort_env()?;
        let session = Session::builder(env)
            .map_err(|e| anyhow::anyhow!("Failed to create ORT session builder: {e}"))?
            .with_intra_threads(2)
            .map_err(|e| anyhow::anyhow!("Failed to set ORT intra threads: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| {
                anyhow::anyhow!(
                    "Failed to load ONNX speaker model {}: {e}",
                    model_path.display()
                )
            })?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "feats".to_string());
        let output_name = session
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .unwrap_or_else(|| "embs".to_string());
        Ok(Self {
            model_id: model_id.into(),
            session: Mutex::new(session),
            input_name,
            output_name,
        })
    }
}

impl SpeakerEmbedderPort for OnnxSpeakerEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn extract(&self, samples: &[f32]) -> Result<Vec<f32>> {
        let (frames, feats) = compute_fbank80(samples);
        let tensor = Tensor::from_array(([1usize, frames, N_MELS], feats))
            .map_err(|e| anyhow::anyhow!("Failed to build input tensor: {e}"))?;
        let mut session = self.session.lock();
        let outputs = session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| anyhow::anyhow!("ORT inference failed: {e}"))?;
        let (_, slice) = outputs[self.output_name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract speaker embedding tensor: {e}"))?;
        Ok(l2_normalize(slice))
    }

    fn extract_windows(
        &self,
        samples: &[f32],
        window_sec: f64,
        hop_sec: f64,
        sample_rate: usize,
    ) -> Result<Vec<(f64, f64, Vec<f32>)>> {
        let total_sec = samples.len() as f64 / sample_rate as f64;
        let win_samples = (window_sec * sample_rate as f64) as usize;
        let hop_samples = ((hop_sec * sample_rate as f64) as usize).max(1);
        if samples.len() <= win_samples {
            return Ok(vec![(0.0, total_sec, self.extract(samples)?)]);
        }

        let mut windows = Vec::new();
        let mut pos = 0usize;
        while pos + win_samples <= samples.len() {
            let end = pos + win_samples;
            let vec = self.extract(&samples[pos..end])?;
            windows.push((
                pos as f64 / sample_rate as f64,
                end as f64 / sample_rate as f64,
                vec,
            ));
            pos += hop_samples;
        }

        let last_end = windows
            .last()
            .map(|w| (w.1 * sample_rate as f64) as usize)
            .unwrap_or(0);
        if samples.len().saturating_sub(last_end) >= (0.45 * sample_rate as f64) as usize {
            let start = samples.len() - win_samples;
            if start > pos.saturating_sub(hop_samples) {
                let vec = self.extract(&samples[start..])?;
                windows.push((start as f64 / sample_rate as f64, total_sec, vec));
            }
        }

        Ok(windows)
    }
}
