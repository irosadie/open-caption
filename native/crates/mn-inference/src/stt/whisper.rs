use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use mn_core::domain::SpokenWord;
use mn_core::ports::SpeechEnginePort;
use parking_lot::Mutex;
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

thread_local! {
    /// `FullParams::set_language` leaks its C string on every call, so build the decode parameters
    /// once per `(language, threads)` and clone them for each decode instead.
    static DECODE_PARAMS: RefCell<HashMap<(Option<String>, i32), FullParams<'static, 'static>>> =
        RefCell::new(HashMap::new());
}

/// Whisper always encodes a 30 s window (1500 frames of 20 ms), although captions are cut at about
/// 6 s. Encoding only the part that holds audio makes each decode more than twice as fast.
///
/// Shortened windows must be multiples of 256 frames: with flash attention whisper.cpp rounds the
/// window up to 256 and attends to the padding without clearing it, so any other size mixes in
/// leftovers of an earlier decode and produces garbage.
const ENCODER_FRAMES_FULL: usize = 1500;
const ENCODER_FRAMES_STEP: usize = 256;
const ENCODER_FRAMES_MIN: usize = 3 * ENCODER_FRAMES_STEP;
/// Used to redo a decode that [`repeats_itself`], which shorter windows occasionally provoke.
const ENCODER_FRAMES_RETRY: usize = 5 * ENCODER_FRAMES_STEP;
const ENCODER_FRAMES_MARGIN: usize = 256;
const SAMPLES_PER_ENCODER_FRAME: usize = 320;

fn encoder_frames(samples: usize) -> usize {
    let frames = (samples.div_ceil(SAMPLES_PER_ENCODER_FRAME) + ENCODER_FRAMES_MARGIN)
        .max(ENCODER_FRAMES_MIN)
        .next_multiple_of(ENCODER_FRAMES_STEP);
    if frames > ENCODER_FRAMES_RETRY {
        ENCODER_FRAMES_FULL
    } else {
        frames
    }
}

/// True if the text contains the same phrase twice in a row, or starts over from its beginning.
/// Compares letters rather than words so it also works for languages written without spaces.
fn repeats_itself(words: &[SpokenWord]) -> bool {
    const PHRASE_MIN: usize = 6;
    const RESTART_MIN: usize = 10;
    let chars: Vec<char> = words
        .iter()
        .flat_map(|w| w.text.chars())
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    let n = chars.len();
    let doubled = (PHRASE_MIN..=n / 2).any(|period| {
        let mut run = 0;
        (0..n - period).any(|i| {
            run = if chars[i] == chars[i + period] { run + 1 } else { 0 };
            run >= period
        })
    });
    doubled
        || (1..n.saturating_sub(RESTART_MIN - 1)).any(|start| chars[start..] == chars[..n - start])
}

fn decode_params(language: Option<&str>, n_threads: i32) -> FullParams<'static, 'static> {
    DECODE_PARAMS.with(|cache| {
        cache
            .borrow_mut()
            .entry((language.map(str::to_string), n_threads))
            .or_insert_with(|| {
                let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
                params.set_n_threads(n_threads);
                params.set_translate(false);
                params.set_token_timestamps(true);
                params.set_no_context(true);
                params.set_print_special(false);
                params.set_print_progress(false);
                params.set_print_realtime(false);
                params.set_print_timestamps(false);
                // The cached params outlive this call, so they need a `'static` language code.
                let code: Option<&'static str> =
                    language.map(|code| &*Box::leak(code.to_string().into_boxed_str()));
                params.set_language(code);
                params
            })
            .clone()
    })
}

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
            // Same output, about 25% faster on Metal.
            params.flash_attn(true);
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

        let decode_language = if self.model_name.ends_with(".en") {
            Some("en")
        } else if language == "auto" {
            None
        } else if language.starts_with("zh") {
            Some("zh")
        } else {
            Some(language)
        };
        let mut params = decode_params(decode_language, self.n_threads);
        params.set_single_segment(audio.len() <= 10 * 16_000);

        let frames = encoder_frames(audio.len());
        let words = decode_words(&mut state, params.clone(), frames, audio, offset_sec)?;
        if frames < ENCODER_FRAMES_RETRY && repeats_itself(&words) {
            return decode_words(&mut state, params, ENCODER_FRAMES_RETRY, audio, offset_sec);
        }
        Ok(words)
    }
}

fn decode_words(
    state: &mut WhisperState,
    mut params: FullParams<'static, 'static>,
    encoder_frames: usize,
    audio: &[f32],
    offset_sec: f64,
) -> Result<Vec<SpokenWord>> {
    params.set_audio_ctx(encoder_frames as i32);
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

        // Accumulate raw bytes: BPE tokens can split a multi-byte character (Japanese,
        // Chinese, Korean, Arabic), so decoding token by token would corrupt the text.
        let mut cur_text: Vec<u8> = Vec::new();
        let mut cur_start: Option<f64> = None;
        let mut cur_end = offset_sec;

        for tok_idx in 0..token_count {
            let Some(tok) = seg.get_token(tok_idx) else {
                continue;
            };
            let piece = tok.to_bytes().unwrap_or_default();
            if piece.starts_with(b"[_") || piece.is_empty() {
                continue;
            }
            let data = tok.token_data();
            let t0 = offset_sec + (data.t0 as f64 / 100.0);
            let t1 = offset_sec + (data.t1 as f64 / 100.0).max(data.t0 as f64 / 100.0 + 0.04);

            if piece.starts_with(b" ") && !cur_text.is_empty() {
                words.push(SpokenWord {
                    start: cur_start.unwrap_or(t0),
                    end: cur_end.max(cur_start.unwrap_or(t0) + 0.02),
                    text: String::from_utf8_lossy(&std::mem::take(&mut cur_text)).into_owned(),
                });
                cur_start = None;
            }
            if cur_start.is_none() {
                cur_start = Some(t0);
            }
            cur_end = t1;
            cur_text.extend_from_slice(piece);
        }
        let cur_text = String::from_utf8_lossy(&cur_text).into_owned();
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

#[cfg(test)]
mod tests {
    use super::*;

    fn repeats(text: &str) -> bool {
        let words: Vec<SpokenWord> = text
            .split_inclusive(' ')
            .map(|w| SpokenWord {
                start: 0.0,
                end: 0.0,
                text: w.to_string(),
            })
            .collect();
        repeats_itself(&words)
    }

    #[test]
    fn detects_repeated_sentences_only() {
        assert!(repeats("Let me show you. Let me show you."));
        assert!(repeats("We need to finish this before Friday. We need to finish"));
        assert!(repeats("So yes, thank you all, thank you all for joining"));
        assert!(repeats("今日は会議です。今日は会議です。"));

        assert!(!repeats(""));
        assert!(!repeats("Yes, yes."));
        assert!(!repeats("We need to ship the update before we need to scale."));
        assert!(!repeats("Terima kasih atas bantuan kalian semua."));
    }

    #[test]
    fn encoder_window_always_covers_the_audio() {
        for secs in 0..=30 {
            let frames = encoder_frames(secs * 16_000);
            assert!(frames >= secs * 50 && frames <= ENCODER_FRAMES_FULL);
            assert!(frames % ENCODER_FRAMES_STEP == 0 || frames == ENCODER_FRAMES_FULL);
        }
        assert_eq!(encoder_frames(6 * 16_000), ENCODER_FRAMES_MIN);
        assert_eq!(encoder_frames(60 * 16_000), ENCODER_FRAMES_FULL);
    }
}
