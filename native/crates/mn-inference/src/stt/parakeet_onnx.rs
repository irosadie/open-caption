use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use mn_core::domain::SpokenWord;
use mn_core::ports::SpeechEnginePort;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use parking_lot::Mutex;

use crate::ort_runtime::shared_ort_env;

const PREPROCESSOR_FILE: &str = "nemo128.onnx";
const ENCODER_FILE: &str = "encoder-model.int8.onnx";
const DECODER_JOINT_FILE: &str = "decoder_joint-model.int8.onnx";
const VOCAB_FILE: &str = "vocab.txt";

const MIN_AUDIO_SAMPLES: usize = 320;
const DECODER_LAYERS: usize = 2;
const DECODER_HIDDEN: usize = 640;
const TDT_DURATIONS: [usize; 5] = [0, 1, 2, 3, 4];
const MAX_SYMBOLS_PER_STEP: usize = 10;
const ENCODER_FRAME_STRIDE_SEC: f64 = 0.08;

pub struct ParakeetOnnxEngine {
    model_name: String,
    vocab: Vocab,
    sessions: Mutex<ParakeetSessions>,
}

struct ParakeetSessions {
    preprocessor: Session,
    encoder: Session,
    decoder_joint: Session,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Vocab {
    tokens: Vec<String>,
    blank_id: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EmittedToken {
    token_id: usize,
    start_frame: usize,
    end_frame: usize,
}

impl ParakeetOnnxEngine {
    pub fn load(model_dir: &Path, model_name: impl Into<String>) -> Result<Self> {
        if !model_dir.is_dir() {
            return Err(anyhow!(
                "Folder model Parakeet ONNX tidak ditemukan: {}",
                model_dir.display()
            ));
        }

        let preproc_path = model_dir.join(PREPROCESSOR_FILE);
        let encoder_path = model_dir.join(ENCODER_FILE);
        let decoder_path = model_dir.join(DECODER_JOINT_FILE);
        let vocab_path = model_dir.join(VOCAB_FILE);

        for path in [&preproc_path, &encoder_path, &decoder_path, &vocab_path] {
            if !path.is_file() {
                return Err(anyhow!(
                    "Berkas Parakeet ONNX tidak lengkap (hilang {}): {}",
                    path.file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("unknown"),
                    path.display()
                ));
            }
        }

        let vocab_text = fs::read_to_string(&vocab_path)
            .with_context(|| format!("Gagal membaca vocab Parakeet: {}", vocab_path.display()))?;
        let vocab = parse_vocab(&vocab_text)?;

        let env = shared_ort_env()?;
        let encoder_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 6))
            .unwrap_or(4);

        let preprocessor = Session::builder(env)
            .map_err(|e| anyhow!("Gagal membuat ORT builder preprocessor: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Gagal mengatur level optimasi preprocessor: {e}"))?
            .with_intra_threads(2)
            .map_err(|e| anyhow!("Gagal mengatur thread preprocessor: {e}"))?
            .commit_from_file(&preproc_path)
            .map_err(|e| {
                anyhow!(
                    "Gagal memuat preprocessor Parakeet {}: {e}",
                    preproc_path.display()
                )
            })?;

        let encoder = Session::builder(env)
            .map_err(|e| anyhow!("Gagal membuat ORT builder encoder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Gagal mengatur level optimasi encoder: {e}"))?
            .with_intra_threads(encoder_threads)
            .map_err(|e| anyhow!("Gagal mengatur thread encoder: {e}"))?
            .commit_from_file(&encoder_path)
            .map_err(|e| {
                anyhow!(
                    "Gagal memuat encoder Parakeet {}: {e}",
                    encoder_path.display()
                )
            })?;

        let decoder_joint = Session::builder(env)
            .map_err(|e| anyhow!("Gagal membuat ORT builder decoder/joint: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Gagal mengatur level optimasi decoder/joint: {e}"))?
            .with_intra_threads(2)
            .map_err(|e| anyhow!("Gagal mengatur thread decoder/joint: {e}"))?
            .commit_from_file(&decoder_path)
            .map_err(|e| {
                anyhow!(
                    "Gagal memuat decoder/joint Parakeet {}: {e}",
                    decoder_path.display()
                )
            })?;

        Ok(Self {
            model_name: model_name.into(),
            vocab,
            sessions: Mutex::new(ParakeetSessions {
                preprocessor,
                encoder,
                decoder_joint,
            }),
        })
    }
}

impl SpeechEnginePort for ParakeetOnnxEngine {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn transcribe_words(
        &self,
        audio: &[f32],
        _language: &str,
        offset_sec: f64,
    ) -> Result<Vec<SpokenWord>> {
        if audio.len() < MIN_AUDIO_SAMPLES {
            return Ok(Vec::new());
        }

        let mut sessions = self.sessions.lock();
        let ParakeetSessions {
            preprocessor,
            encoder,
            decoder_joint,
        } = &mut *sessions;

        // 1. Preprocessor: waveform [1, N] -> mel features [1, 128, T] (zero-copy views)
        let wav_lens = [audio.len() as i64];
        let waveforms = TensorRef::from_array_view(([1usize, audio.len()], audio))
            .map_err(|e| anyhow!("Gagal membuat tensor waveform Parakeet: {e}"))?;
        let waveforms_lens = TensorRef::from_array_view(([1usize], wav_lens.as_slice()))
            .map_err(|e| anyhow!("Gagal membuat tensor panjang waveform Parakeet: {e}"))?;

        let pre_out = preprocessor
            .run(ort::inputs![
                "waveforms" => waveforms,
                "waveforms_lens" => waveforms_lens,
            ])
            .map_err(|e| anyhow!("Inferensi preprocessor Parakeet gagal: {e}"))?;

        let (feat_shape, feat_slice) = pre_out
            .get("features")
            .context("Output 'features' preprocessor Parakeet tidak ditemukan")?
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Gagal mengekstrak tensor 'features': {e}"))?;
        if feat_shape.len() != 3 {
            return Err(anyhow!(
                "Bentuk tensor 'features' tidak valid: {:?}",
                &**feat_shape
            ));
        }
        let feat_bins = usize::try_from(feat_shape[1]).context("Dimensi fitur negatif")?;
        let feat_frames = usize::try_from(feat_shape[2]).context("Jumlah frame fitur negatif")?;
        if feat_frames == 0 {
            return Ok(Vec::new());
        }

        let (_, feat_lens_slice) = pre_out
            .get("features_lens")
            .context("Output 'features_lens' preprocessor Parakeet tidak ditemukan")?
            .try_extract_tensor::<i64>()
            .map_err(|e| anyhow!("Gagal mengekstrak tensor 'features_lens': {e}"))?;
        let feat_len = (*feat_lens_slice.first().unwrap_or(&(feat_frames as i64))).max(0);
        if feat_len == 0 {
            return Ok(Vec::new());
        }

        // 2. Encoder: audio_signal [1, 128, T] -> outputs [1, D, T'] (zero-copy view into pre_out)
        let feat_len_arr = [feat_len];
        let audio_signal =
            TensorRef::from_array_view(([1usize, feat_bins, feat_frames], feat_slice))
                .map_err(|e| anyhow!("Gagal membuat tensor audio_signal Parakeet: {e}"))?;
        let signal_length = TensorRef::from_array_view(([1usize], feat_len_arr.as_slice()))
            .map_err(|e| anyhow!("Gagal membuat tensor length encoder Parakeet: {e}"))?;

        let enc_out = encoder
            .run(ort::inputs![
                "audio_signal" => audio_signal,
                "length" => signal_length,
            ])
            .map_err(|e| anyhow!("Inferensi encoder Parakeet gagal: {e}"))?;
        drop(pre_out);

        let (enc_shape, enc_slice) = enc_out
            .get("outputs")
            .context("Output 'outputs' encoder Parakeet tidak ditemukan")?
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow!("Gagal mengekstrak tensor 'outputs' encoder: {e}"))?;
        if enc_shape.len() != 3 {
            return Err(anyhow!(
                "Bentuk tensor encoder 'outputs' tidak valid: {:?}",
                &**enc_shape
            ));
        }
        let enc_dim = usize::try_from(enc_shape[1]).context("Dimensi encoder negatif")?;
        let enc_total_frames = usize::try_from(enc_shape[2]).context("Frame encoder negatif")?;

        let (_, enc_lens_slice) = enc_out
            .get("encoded_lengths")
            .context("Output 'encoded_lengths' encoder Parakeet tidak ditemukan")?
            .try_extract_tensor::<i64>()
            .map_err(|e| anyhow!("Gagal mengekstrak tensor 'encoded_lengths': {e}"))?;
        let enc_len = usize::try_from((*enc_lens_slice.first().unwrap_or(&0)).max(0))
            .unwrap_or(0)
            .min(enc_total_frames);
        if enc_len == 0 {
            return Ok(Vec::new());
        }

        // 3. TDT greedy decode across encoder frames (zero-copy TensorRef views per frame)
        let state_len = DECODER_LAYERS * DECODER_HIDDEN;
        let mut state1 = vec![0.0f32; state_len];
        let mut state2 = vec![0.0f32; state_len];
        let mut last_token = self.vocab.blank_id;
        let mut emitted = Vec::new();
        let mut frame = 0usize;
        let mut symbols_on_frame = 0usize;
        let mut frame_buf = vec![0.0f32; enc_dim];
        let target_len_arr = [1i32];

        while frame < enc_len {
            for (d, slot) in frame_buf.iter_mut().enumerate() {
                *slot = enc_slice[d * enc_total_frames + frame];
            }

            let target_arr = [last_token as i32];
            let enc_frame =
                TensorRef::from_array_view(([1usize, enc_dim, 1usize], frame_buf.as_slice()))
                    .map_err(|e| anyhow!("Gagal membuat tensor encoder_outputs: {e}"))?;
            let targets =
                TensorRef::from_array_view(([1usize, 1usize], target_arr.as_slice()))
                    .map_err(|e| anyhow!("Gagal membuat tensor targets: {e}"))?;
            let target_length =
                TensorRef::from_array_view(([1usize], target_len_arr.as_slice()))
                    .map_err(|e| anyhow!("Gagal membuat tensor target_length: {e}"))?;
            let in_state1 = TensorRef::from_array_view((
                [DECODER_LAYERS, 1usize, DECODER_HIDDEN],
                state1.as_slice(),
            ))
            .map_err(|e| anyhow!("Gagal membuat tensor input_states_1: {e}"))?;
            let in_state2 = TensorRef::from_array_view((
                [DECODER_LAYERS, 1usize, DECODER_HIDDEN],
                state2.as_slice(),
            ))
            .map_err(|e| anyhow!("Gagal membuat tensor input_states_2: {e}"))?;

            let dec_out = decoder_joint
                .run(ort::inputs![
                    "encoder_outputs" => enc_frame,
                    "targets" => targets,
                    "target_length" => target_length,
                    "input_states_1" => in_state1,
                    "input_states_2" => in_state2,
                ])
                .map_err(|e| anyhow!("Inferensi decoder/joint Parakeet gagal: {e}"))?;

            let (_, logits) = dec_out
                .get("outputs")
                .context("Output 'outputs' decoder/joint Parakeet tidak ditemukan")?
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("Gagal mengekstrak tensor logits Parakeet: {e}"))?;

            let (token_id, dur_step) =
                select_tdt_token_and_duration(logits, self.vocab.tokens.len())?;

            if token_id != self.vocab.blank_id {
                let (_, next_s1) = dec_out
                    .get("output_states_1")
                    .context("Output 'output_states_1' Parakeet tidak ditemukan")?
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow!("Gagal mengekstrak output_states_1: {e}"))?;
                let (_, next_s2) = dec_out
                    .get("output_states_2")
                    .context("Output 'output_states_2' Parakeet tidak ditemukan")?
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow!("Gagal mengekstrak output_states_2: {e}"))?;
                if next_s1.len() != state_len || next_s2.len() != state_len {
                    return Err(anyhow!(
                        "Dimensi state LSTM Parakeet tidak sesuai: {} / {}",
                        next_s1.len(),
                        next_s2.len()
                    ));
                }
                state1.copy_from_slice(next_s1);
                state2.copy_from_slice(next_s2);
                last_token = token_id;
            }

            let transition = advance_tdt_cursor(
                frame,
                enc_len,
                token_id,
                self.vocab.blank_id,
                dur_step,
                symbols_on_frame,
            );
            if let Some(emitted_tok) = transition.emitted {
                emitted.push(emitted_tok);
            }
            frame = transition.next_frame;
            symbols_on_frame = transition.next_symbols_on_frame;
        }
        drop(enc_out);

        Ok(tokens_to_words(
            &emitted,
            &self.vocab,
            offset_sec,
            ENCODER_FRAME_STRIDE_SEC,
        ))
    }
}

fn parse_vocab(contents: &str) -> Result<Vocab> {
    let mut tokens = Vec::new();
    let mut blank_id = None;

    for raw_line in contents.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        let token = if let Some((tok, idx_str)) = line.rsplit_once(' ')
            && idx_str.parse::<usize>().is_ok()
        {
            tok.to_string()
        } else {
            line.to_string()
        };
        if token == "<blk>" {
            blank_id = Some(tokens.len());
        }
        tokens.push(token);
    }

    if tokens.len() < 2 {
        return Err(anyhow!("Berkas vocab.txt Parakeet kosong atau tidak valid"));
    }
    let blank_id = blank_id.unwrap_or(tokens.len() - 1);
    Ok(Vocab { tokens, blank_id })
}

fn argmax(slice: &[f32]) -> Option<usize> {
    let mut best_idx = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in slice.iter().enumerate() {
        if val.is_nan() {
            continue;
        }
        if best_idx.is_none() || val > best_val {
            best_val = val;
            best_idx = Some(idx);
        }
    }
    best_idx
}

fn select_tdt_token_and_duration(logits: &[f32], vocab_size: usize) -> Result<(usize, usize)> {
    let min_len = vocab_size + TDT_DURATIONS.len();
    if logits.len() < min_len {
        return Err(anyhow!(
            "Panjang logit decoder/joint Parakeet ({}) lebih kecil dari vocab + durasi ({min_len})",
            logits.len()
        ));
    }
    let token_id = argmax(&logits[..vocab_size])
        .ok_or_else(|| anyhow!("Logit token Parakeet seluruhnya NaN"))?;
    let dur_idx = argmax(&logits[vocab_size..vocab_size + TDT_DURATIONS.len()])
        .ok_or_else(|| anyhow!("Logit durasi TDT Parakeet seluruhnya NaN"))?;
    Ok((token_id, TDT_DURATIONS[dur_idx]))
}

struct TdtTransition {
    emitted: Option<EmittedToken>,
    next_frame: usize,
    next_symbols_on_frame: usize,
}

fn advance_tdt_cursor(
    frame: usize,
    enc_len: usize,
    token_id: usize,
    blank_id: usize,
    dur_step: usize,
    symbols_on_frame: usize,
) -> TdtTransition {
    if token_id == blank_id {
        return TdtTransition {
            emitted: None,
            next_frame: frame + dur_step.max(1),
            next_symbols_on_frame: 0,
        };
    }

    let end_frame = (frame + dur_step.max(1)).min(enc_len);
    let emitted = Some(EmittedToken {
        token_id,
        start_frame: frame,
        end_frame,
    });

    if dur_step > 0 {
        TdtTransition {
            emitted,
            next_frame: frame + dur_step,
            next_symbols_on_frame: 0,
        }
    } else if symbols_on_frame + 1 >= MAX_SYMBOLS_PER_STEP {
        TdtTransition {
            emitted,
            next_frame: frame + 1,
            next_symbols_on_frame: 0,
        }
    } else {
        TdtTransition {
            emitted,
            next_frame: frame,
            next_symbols_on_frame: symbols_on_frame + 1,
        }
    }
}

fn is_special_token(token: &str) -> bool {
    token == "<blk>"
        || token == "<unk>"
        || token == "<pad>"
        || (token.starts_with("<|") && token.ends_with("|>"))
}

fn tokens_to_words(
    emitted: &[EmittedToken],
    vocab: &Vocab,
    offset_sec: f64,
    frame_stride_sec: f64,
) -> Vec<SpokenWord> {
    let mut words: Vec<SpokenWord> = Vec::new();
    let mut cur_text = String::new();
    let mut cur_start: Option<f64> = None;
    let mut cur_end = offset_sec;
    let mut last_start = offset_sec;
    let mut last_end = offset_sec;
    let mut pending_space = false;

    let flush_word = |words: &mut Vec<SpokenWord>,
                      cur_text: &mut String,
                      cur_start: &mut Option<f64>,
                      cur_end: f64,
                      last_start: &mut f64,
                      last_end: &mut f64| {
        if let Some(raw_start) = cur_start.take() {
            let text = std::mem::take(cur_text);
            if !text.trim().is_empty() {
                let start = raw_start.max(offset_sec).max(*last_start);
                let end = cur_end.max(start).max(*last_end);
                *last_start = start;
                *last_end = end;
                words.push(SpokenWord { start, end, text });
            }
        } else {
            cur_text.clear();
        }
    };

    for tok in emitted {
        let Some(raw_piece) = vocab.tokens.get(tok.token_id) else {
            continue;
        };
        if is_special_token(raw_piece) {
            continue;
        }

        let t0 = offset_sec + (tok.start_frame as f64 * frame_stride_sec);
        let t1 = offset_sec + (tok.end_frame.max(tok.start_frame) as f64 * frame_stride_sec);

        let starts_new_word = raw_piece.starts_with('\u{2581}');
        let cleaned = raw_piece.replace('\u{2581}', " ");
        let trimmed_start = cleaned.trim_start_matches(' ');

        if starts_new_word {
            flush_word(
                &mut words,
                &mut cur_text,
                &mut cur_start,
                cur_end,
                &mut last_start,
                &mut last_end,
            );
            if trimmed_start.is_empty() {
                pending_space = true;
                continue;
            }
            cur_start = Some(t0);
            cur_end = t1;
            if !words.is_empty() || pending_space {
                cur_text.push(' ');
            }
            cur_text.push_str(trimmed_start);
            pending_space = false;
        } else {
            if cleaned.trim().is_empty() {
                continue;
            }
            if cur_start.is_none() {
                cur_start = Some(t0);
                if (!words.is_empty() || pending_space) && !cleaned.starts_with(' ') {
                    cur_text.push(' ');
                }
                pending_space = false;
            }
            cur_end = cur_end.max(t1);
            cur_text.push_str(&cleaned);
        }
    }

    flush_word(
        &mut words,
        &mut cur_text,
        &mut cur_start,
        cur_end,
        &mut last_start,
        &mut last_end,
    );

    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn sample_vocab() -> Vocab {
        parse_vocab(
            "<unk> 0\n\
             <|en|> 1\n\
             \u{2581}Hello 2\n\
             \u{2581}meet 3\n\
             ing 4\n\
             , 5\n\
             \u{2581}team 6\n\
             <blk> 7\n",
        )
        .expect("vocab should parse")
    }

    #[test]
    fn parses_vocab_with_ids_and_blank_token() {
        let vocab = sample_vocab();
        assert_eq!(vocab.tokens.len(), 8);
        assert_eq!(vocab.blank_id, 7);
        assert_eq!(vocab.tokens[2], "\u{2581}Hello");
        assert_eq!(vocab.tokens[4], "ing");
    }

    #[test]
    fn merges_sentencepiece_subwords_into_monotonic_words() {
        let vocab = sample_vocab();
        let emitted = vec![
            EmittedToken {
                token_id: 1, // <|en|> special token ignored
                start_frame: 0,
                end_frame: 1,
            },
            EmittedToken {
                token_id: 2, // ▁Hello
                start_frame: 2,
                end_frame: 4,
            },
            EmittedToken {
                token_id: 3, // ▁meet
                start_frame: 5,
                end_frame: 7,
            },
            EmittedToken {
                token_id: 4, // ing
                start_frame: 7,
                end_frame: 9,
            },
            EmittedToken {
                token_id: 5, // ,
                start_frame: 9,
                end_frame: 10,
            },
            EmittedToken {
                token_id: 6, // ▁team
                start_frame: 12,
                end_frame: 15,
            },
        ];

        let words = tokens_to_words(&emitted, &vocab, 1.5, 0.08);
        assert_eq!(words.len(), 3);
        assert_eq!(words[0].text, "Hello");
        assert_eq!(words[1].text, " meeting,");
        assert_eq!(words[2].text, " team");

        for (idx, word) in words.iter().enumerate() {
            assert!(word.start >= 1.5);
            assert!(word.end >= word.start);
            if idx > 0 {
                assert!(word.start >= words[idx - 1].start);
                assert!(word.end >= words[idx - 1].end);
            }
        }
        assert!((words[1].start - (1.5 + 5.0 * 0.08)).abs() < 1e-6);
        assert!((words[1].end - (1.5 + 10.0 * 0.08)).abs() < 1e-6);
    }

    #[test]
    fn tdt_step_advances_frame_and_caps_zero_duration_loops() {
        let vocab = sample_vocab();
        let mut logits = vec![-5.0f32; vocab.tokens.len() + TDT_DURATIONS.len()];
        logits[3] = 2.5; // token 3
        logits[vocab.tokens.len() + 2] = 4.0; // duration 2
        let (tok, dur) = select_tdt_token_and_duration(&logits, vocab.tokens.len()).unwrap();
        assert_eq!((tok, dur), (3, 2));

        let step = advance_tdt_cursor(4, 20, tok, vocab.blank_id, dur, 0);
        assert_eq!(step.next_frame, 6);
        assert_eq!(step.next_symbols_on_frame, 0);
        assert_eq!(
            step.emitted,
            Some(EmittedToken {
                token_id: 3,
                start_frame: 4,
                end_frame: 6,
            })
        );

        // Blank always advances by at least 1 even if duration index 0 wins.
        let blank_step = advance_tdt_cursor(6, 20, vocab.blank_id, vocab.blank_id, 0, 3);
        assert_eq!(blank_step.next_frame, 7);
        assert_eq!(blank_step.next_symbols_on_frame, 0);
        assert!(blank_step.emitted.is_none());

        // Zero-duration non-blank increments symbol counter until cap forces frame advance.
        let capped = advance_tdt_cursor(6, 20, 3, vocab.blank_id, 0, MAX_SYMBOLS_PER_STEP - 1);
        assert_eq!(capped.next_frame, 7);
        assert_eq!(capped.next_symbols_on_frame, 0);
    }

    #[test]
    fn load_rejects_missing_model_directory_and_incomplete_files() {
        let missing = Path::new("/tmp/mn-parakeet-onnx-does-not-exist-12345");
        let err = ParakeetOnnxEngine::load(missing, "parakeet-tdt-0.6b-v3")
            .err()
            .expect("missing directory should error");
        assert!(err.to_string().contains("tidak ditemukan"));

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let partial_dir = std::env::temp_dir().join(format!("mn-parakeet-partial-{nanos}"));
        fs::create_dir_all(&partial_dir).unwrap();
        fs::write(partial_dir.join(PREPROCESSOR_FILE), b"stub").unwrap();
        let err = ParakeetOnnxEngine::load(&partial_dir, "parakeet-tdt-0.6b-v3")
            .err()
            .expect("incomplete files should error");
        let _ = fs::remove_dir_all(&partial_dir);
        assert!(err.to_string().contains("tidak lengkap"));
    }
}
