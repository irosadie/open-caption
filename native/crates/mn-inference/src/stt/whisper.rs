use std::path::Path;

use anyhow::{Context, Result};
use mn_core::domain::SpokenWord;
use mn_core::ports::SpeechEnginePort;
use parking_lot::Mutex;
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

pub struct WhisperEngine {
    model_name: String,
    state: Mutex<WhisperState>,
    n_threads: i32,
}

impl WhisperEngine {
    pub fn load(model_path: &Path, model_name: impl Into<String>) -> Result<Self> {
        let mut params = WhisperContextParameters::default();
        #[cfg(target_os = "macos")]
        {
            params.use_gpu = true;
        }
        let path_str = model_path
            .to_str()
            .context("Whisper model path is not valid UTF-8")?;
        let ctx = WhisperContext::new_with_params(path_str, params)
            .map_err(|e| anyhow::anyhow!("Failed to load whisper model: {e}"))?;
        let state = ctx
            .create_state()
            .map_err(|e| anyhow::anyhow!("Failed to create whisper state: {e}"))?;
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 8) as i32)
            .unwrap_or(4);
        Ok(Self {
            model_name: model_name.into(),
            state: Mutex::new(state),
            n_threads,
        })
    }
}

impl SpeechEnginePort for WhisperEngine {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn transcribe_words(
        &self,
        audio: &[f32],
        language: &str,
        offset_sec: f64,
    ) -> Result<Vec<SpokenWord>> {
        if audio.is_empty() {
            return Ok(Vec::new());
        }
        let mut state = self.state.lock();

        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_n_threads(self.n_threads);
        params.set_translate(false);
        params.set_token_timestamps(true);
        params.set_no_context(true);
        params.set_single_segment(audio.len() <= 10 * 16_000);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        if self.model_name.ends_with(".en") {
            params.set_language(Some("en"));
        } else if language == "auto" {
            params.set_language(None);
        } else if language.starts_with("zh") {
            params.set_language(Some("zh"));
        } else {
            params.set_language(Some(language));
        }

        state
            .full(params, audio)
            .map_err(|e| anyhow::anyhow!("Whisper inference failed: {e}"))?;

        let mut words = Vec::new();
        for seg in state.as_iter() {
            let token_count = seg.n_tokens();
            if token_count <= 0 {
                let txt = seg.to_str_lossy().unwrap_or_default().to_string();
                if !txt.trim().is_empty() {
                    words.push(SpokenWord {
                        start: offset_sec + (seg.start_timestamp() as f64 / 100.0),
                        end: offset_sec + (seg.end_timestamp() as f64 / 100.0),
                        text: txt,
                    });
                }
                continue;
            }

            let mut cur_text = String::new();
            let mut cur_start: Option<f64> = None;
            let mut cur_end = offset_sec;

            for tok_idx in 0..token_count {
                let Some(tok) = seg.get_token(tok_idx) else {
                    continue;
                };
                let piece = tok.to_str_lossy().unwrap_or_default().to_string();
                if piece.starts_with("[_") || piece.is_empty() {
                    continue;
                }
                let data = tok.token_data();
                let t0 = offset_sec + (data.t0 as f64 / 100.0);
                let t1 = offset_sec + (data.t1 as f64 / 100.0).max(data.t0 as f64 / 100.0 + 0.04);

                if piece.starts_with(' ') && !cur_text.is_empty() {
                    words.push(SpokenWord {
                        start: cur_start.unwrap_or(t0),
                        end: cur_end.max(cur_start.unwrap_or(t0) + 0.02),
                        text: std::mem::take(&mut cur_text),
                    });
                    cur_start = None;
                }
                if cur_start.is_none() {
                    cur_start = Some(t0);
                }
                cur_end = t1;
                cur_text.push_str(&piece);
            }
            if !cur_text.trim().is_empty() {
                let st = cur_start.unwrap_or(offset_sec);
                words.push(SpokenWord {
                    start: st,
                    end: cur_end.max(st + 0.02),
                    text: cur_text,
                });
            }
        }

        Ok(words)
    }
}
