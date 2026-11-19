use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::audio::denoiser::NeuralDenoiser;
use crate::domain::{AudioSlice, ChannelRole, SAMPLE_RATE};

pub const ECHO_WINDOW: Duration = Duration::from_millis(150);
const PREROLL_BLOCKS: usize = 5;

#[derive(Debug, Clone)]
pub struct SegmenterConfig {
    pub energy_threshold: f32,
    pub silence_samples: usize,
    pub minimum_samples: usize,
    pub maximum_samples: usize,
    pub first_partial_samples: usize,
    pub partial_samples: usize,
    pub vad_onset_threshold: f32,
}

impl Default for SegmenterConfig {
    fn default() -> Self {
        Self {
            energy_threshold: 0.005,
            silence_samples: (0.42 * SAMPLE_RATE as f64) as usize,
            minimum_samples: (0.24 * SAMPLE_RATE as f64) as usize,
            maximum_samples: 6 * SAMPLE_RATE,
            first_partial_samples: (0.45 * SAMPLE_RATE as f64) as usize,
            partial_samples: (0.65 * SAMPLE_RATE as f64) as usize,
            vad_onset_threshold: 0.35,
        }
    }
}

#[derive(Debug, Clone)]
struct ChannelState {
    role: ChannelRole,
    cursor: usize,
    preroll: VecDeque<(usize, Vec<f32>)>,
    chunks: Vec<(usize, Vec<f32>)>,
    speech_start: Option<usize>,
    speech_end: usize,
    next_partial: usize,
    continued: bool,
}

impl ChannelState {
    fn new(role: ChannelRole) -> Self {
        Self {
            role,
            cursor: 0,
            preroll: VecDeque::with_capacity(PREROLL_BLOCKS + 1),
            chunks: Vec::new(),
            speech_start: None,
            speech_end: 0,
            next_partial: 0,
            continued: false,
        }
    }

    fn reset(&mut self) {
        self.cursor = 0;
        self.preroll.clear();
        self.chunks.clear();
        self.speech_start = None;
        self.speech_end = 0;
        self.next_partial = 0;
        self.continued = false;
    }

    fn build_slice(&self, r#final: bool) -> Option<AudioSlice> {
        let speech_start = self.speech_start?;
        let first = self.chunks.first()?;
        let total: usize = self.chunks.iter().map(|(_, a)| a.len()).sum();
        let mut samples = Vec::with_capacity(total);
        for (_, chunk) in &self.chunks {
            samples.extend_from_slice(chunk);
        }
        Some(AudioSlice {
            speech_start,
            audio_start: first.0,
            speech_end: self.speech_end,
            samples,
            r#final,
            continued: self.continued,
            channel_role: self.role,
        })
    }
}

/// Pure-Rust dual-input audio segmenter with neural noise cancellation,
/// hybrid RNN-VAD and loopback echo-leak suppression.
pub struct DualAudioSegmenter {
    config: SegmenterConfig,
    noise_canceling_enabled: AtomicBool,
    inner: Mutex<SegmenterInner>,
}

struct SegmenterInner {
    primary: ChannelState,
    secondary: ChannelState,
    primary_denoiser: NeuralDenoiser,
    secondary_denoiser: NeuralDenoiser,
    loopback_history: VecDeque<(usize, f32, Instant)>,
    echo_suppressed_blocks: usize,
}

#[derive(Debug, Clone)]
pub struct SegmentEvent {
    pub started_at_sample: Option<(usize, ChannelRole)>,
    pub slices: Vec<AudioSlice>,
    pub rms: f32,
    pub vad_prob: f32,
}

impl DualAudioSegmenter {
    pub fn new(config: SegmenterConfig, primary_role: ChannelRole) -> Self {
        Self {
            config,
            noise_canceling_enabled: AtomicBool::new(true),
            inner: Mutex::new(SegmenterInner {
                primary: ChannelState::new(primary_role),
                secondary: ChannelState::new(ChannelRole::Mic),
                primary_denoiser: NeuralDenoiser::new(),
                secondary_denoiser: NeuralDenoiser::new(),
                loopback_history: VecDeque::with_capacity(24),
                echo_suppressed_blocks: 0,
            }),
        }
    }

    pub fn set_noise_canceling_enabled(&self, enabled: bool) {
        let prev = self.noise_canceling_enabled.swap(enabled, Ordering::SeqCst);
        if prev != enabled {
            let mut inner = self.inner.lock();
            inner.primary_denoiser.reset();
            inner.secondary_denoiser.reset();
        }
    }

    pub fn noise_canceling_enabled(&self) -> bool {
        self.noise_canceling_enabled.load(Ordering::SeqCst)
    }

    pub fn reset(&self, primary_role: ChannelRole) {
        let mut inner = self.inner.lock();
        inner.primary = ChannelState::new(primary_role);
        inner.secondary.reset();
        inner.primary_denoiser.reset();
        inner.secondary_denoiser.reset();
        inner.loopback_history.clear();
        inner.echo_suppressed_blocks = 0;
    }

    /// Reconfigure primary channel role (e.g., switching between single and dual input
    /// mid-recording), flushing any in-progress speech slices and preserving the sample cursor.
    pub fn reconfigure(&self, primary_role: ChannelRole) -> Vec<AudioSlice> {
        let mut guard = self.inner.lock();
        let inner = &mut *guard;
        let mut flushed = Vec::new();
        for ch in [&mut inner.primary, &mut inner.secondary] {
            if let Some(slice) = ch.build_slice(true) {
                flushed.push(slice);
            }
        }
        let cursor = inner.primary.cursor.max(inner.secondary.cursor);
        inner.primary = ChannelState::new(primary_role);
        inner.primary.cursor = cursor;
        inner.secondary.reset();
        inner.secondary.cursor = cursor;
        inner.primary_denoiser.reset();
        inner.secondary_denoiser.reset();
        inner.loopback_history.clear();
        flushed
    }

    pub fn echo_suppressed_blocks(&self) -> usize {
        self.inner.lock().echo_suppressed_blocks
    }

    pub fn sample_cursor(&self) -> usize {
        let inner = self.inner.lock();
        inner.primary.cursor.max(inner.secondary.cursor)
    }

    pub fn push_block(&self, role: ChannelRole, samples: &[f32]) -> SegmentEvent {
        if samples.is_empty() {
            return SegmentEvent {
                started_at_sample: None,
                slices: Vec::new(),
                rms: 0.0,
                vad_prob: 0.0,
            };
        }

        let raw_rms = compute_rms(samples);
        let now = Instant::now();
        let mut inner = self.inner.lock();
        let SegmenterInner {
            primary,
            secondary,
            primary_denoiser,
            secondary_denoiser,
            loopback_history,
            echo_suppressed_blocks,
        } = &mut *inner;

        let max_sample_diff = (0.15 * SAMPLE_RATE as f64) as usize;

        if role == ChannelRole::Loopback && raw_rms > self.config.energy_threshold {
            if loopback_history.len() >= 24 {
                loopback_history.pop_front();
            }
            loopback_history.push_back((primary.cursor, raw_rms, now));
        }

        let is_mic_echo = if role == ChannelRole::Mic && raw_rms > self.config.energy_threshold {
            let mut matched_rms = 0.0f32;
            let mic_start = secondary.cursor;
            for (lb_start, lb_rms, lb_time) in loopback_history.iter().rev() {
                if now.saturating_duration_since(*lb_time) > ECHO_WINDOW * 2 {
                    continue;
                }
                if mic_start.abs_diff(*lb_start) <= max_sample_diff {
                    matched_rms = matched_rms.max(*lb_rms);
                }
            }
            if matched_rms > self.config.energy_threshold {
                let local_threshold = (self.config.energy_threshold * 2.5).max(matched_rms * 1.4);
                raw_rms <= local_threshold
            } else {
                false
            }
        } else {
            false
        };

        let nc_on = self.noise_canceling_enabled.load(Ordering::SeqCst);
        let should_denoise = nc_on && !is_mic_echo && (role == ChannelRole::Mic || role == ChannelRole::Mixed);

        let (denoised_pcm, vad_prob) = if should_denoise {
            let denoiser = if role == ChannelRole::Mic {
                secondary_denoiser
            } else {
                primary_denoiser
            };
            denoiser.process_exact_length(samples)
        } else {
            (samples.to_vec(), 0.0)
        };

        let processed_samples = if should_denoise { &denoised_pcm[..] } else { samples };
        let rms = compute_rms(processed_samples);

        let ch = if role == ChannelRole::Mic {
            secondary
        } else {
            primary
        };

        // Hybrid RNN-VAD and Energy Thresholding:
        let voiced = if is_mic_echo {
            false
        } else if should_denoise {
            if ch.speech_start.is_some() || ch.continued {
                rms > (self.config.energy_threshold * 0.5) || vad_prob >= 0.25
            } else {
                (rms > self.config.energy_threshold && vad_prob >= self.config.vad_onset_threshold)
                    || (rms > self.config.energy_threshold * 2.2 && vad_prob >= 0.18)
            }
        } else {
            let threshold = if ch.speech_start.is_some() || ch.continued {
                self.config.energy_threshold * 0.5
            } else {
                self.config.energy_threshold
            };
            rms > threshold
        };

        let (voiced, block_audio): (bool, Vec<f32>) = if is_mic_echo {
            *echo_suppressed_blocks += 1;
            (false, vec![0.0; samples.len()])
        } else {
            (voiced, processed_samples.to_vec())
        };

        let start = ch.cursor;
        let end = start + block_audio.len();
        ch.cursor = end;

        let mut started_at_sample = None;
        let mut slices = Vec::new();

        if ch.speech_start.is_none() {
            if !voiced {
                if ch.preroll.len() >= PREROLL_BLOCKS {
                    ch.preroll.pop_front();
                }
                ch.preroll.push_back((start, block_audio));
                return SegmentEvent {
                    started_at_sample,
                    slices,
                    rms,
                    vad_prob,
                };
            }
            ch.speech_start = Some(start);
            ch.chunks.clear();
            ch.chunks.extend(ch.preroll.drain(..));
            ch.next_partial = start + self.config.first_partial_samples;
            started_at_sample = Some((start, ch.role));
        }

        ch.chunks.push((start, block_audio));
        if voiced {
            ch.speech_end = end;
        }

        let speech_start = ch.speech_start.unwrap_or(start);
        let silence = end.saturating_sub(ch.speech_end);
        let duration = end.saturating_sub(speech_start);
        let at_limit = duration >= self.config.maximum_samples
            || (duration >= (self.config.maximum_samples * 55) / 100
                && silence >= (0.18 * SAMPLE_RATE as f64) as usize)
            || (duration >= (self.config.maximum_samples * 75) / 100
                && silence >= (0.10 * SAMPLE_RATE as f64) as usize);

        if silence >= self.config.silence_samples || at_limit {
            if let Some(slice) = ch.build_slice(true) {
                slices.push(slice);
            }
            let keep_from = ch.chunks.len().saturating_sub(PREROLL_BLOCKS);
            ch.preroll.clear();
            for item in ch.chunks[keep_from..].iter().cloned() {
                ch.preroll.push_back(item);
            }
            ch.continued = at_limit && silence < self.config.silence_samples;
            ch.speech_start = None;
            ch.chunks.clear();
        } else if end >= ch.next_partial
            && ch.speech_end.saturating_sub(speech_start) >= self.config.minimum_samples
        {
            if let Some(slice) = ch.build_slice(false) {
                slices.push(slice);
            }
            ch.next_partial = end + self.config.partial_samples;
        }

        SegmentEvent {
            started_at_sample,
            slices,
            rms,
            vad_prob,
        }
    }

    pub fn flush(&self) -> Vec<AudioSlice> {
        let mut guard = self.inner.lock();
        let inner = &mut *guard;
        let mut out = Vec::new();
        for ch in [&mut inner.primary, &mut inner.secondary] {
            if let Some(slice) = ch.build_slice(true) {
                out.push(slice);
                ch.speech_start = None;
                ch.chunks.clear();
            }
        }
        out
    }
}

pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_noise_does_not_trigger_segment_when_nc_enabled() {
        let segmenter = DualAudioSegmenter::new(SegmenterConfig::default(), ChannelRole::Mixed);
        segmenter.set_noise_canceling_enabled(true);

        // Synthetic noise of amplitude ~0.02 (higher than energy_threshold 0.005)
        let mut seed = 123456789u32;
        let mut events = Vec::new();
        for _ in 0..10 {
            let mut block = Vec::with_capacity(1024);
            for _ in 0..1024 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                block.push(((seed >> 16) as f32 / 65535.0 - 0.5) * 0.02);
            }
            let evt = segmenter.push_block(ChannelRole::Mic, &block);
            events.push(evt);
        }

        // After initial adaptation, stationary noise should be attenuated
        // and vad_prob should remain low, so no speech segment is started
        let segments_started: usize = events.iter().filter(|e| e.started_at_sample.is_some()).count();
        assert_eq!(segments_started, 0, "Stationary noise should not start speech segment");
    }

    #[test]
    fn speech_tone_triggers_segment() {
        let segmenter = DualAudioSegmenter::new(SegmenterConfig::default(), ChannelRole::Mixed);
        segmenter.set_noise_canceling_enabled(true);

        let mut started = false;
        for i in 0..12 {
            let mut block = Vec::with_capacity(1024);
            for j in 0..1024 {
                let t = (i * 1024 + j) as f32 / 16_000.0;
                // 400 Hz tone at 0.4 amplitude
                block.push((2.0 * std::f32::consts::PI * 400.0 * t).sin() * 0.4);
            }
            let evt = segmenter.push_block(ChannelRole::Mic, &block);
            if evt.started_at_sample.is_some() {
                started = true;
                break;
            }
        }
        assert!(started, "Speech tone should trigger segment start");
    }

    #[test]
    fn toggle_bypass_restores_raw_energy_trigger() {
        let segmenter = DualAudioSegmenter::new(SegmenterConfig::default(), ChannelRole::Mixed);
        segmenter.set_noise_canceling_enabled(false);
        assert!(!segmenter.noise_canceling_enabled());

        // Synthetic noise of amplitude ~0.02 (higher than energy_threshold 0.005)
        let mut seed = 123456789u32;
        let mut started = false;
        for _ in 0..4 {
            let mut block = Vec::with_capacity(1024);
            for _ in 0..1024 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                block.push(((seed >> 16) as f32 / 65535.0 - 0.5) * 0.02);
            }
            let evt = segmenter.push_block(ChannelRole::Mic, &block);
            if evt.started_at_sample.is_some() {
                started = true;
                break;
            }
        }
        assert!(started, "Bypassing NC should trigger based purely on energy threshold");
    }

    #[test]
    fn reconfigure_switches_primary_role_flushes_and_preserves_cursor() {
        let segmenter = DualAudioSegmenter::new(SegmenterConfig::default(), ChannelRole::Mixed);
        segmenter.set_noise_canceling_enabled(false);

        let loud = vec![0.25f32; 1024];
        for _ in 0..8 {
            segmenter.push_block(ChannelRole::Mixed, &loud);
        }
        let cursor_before = segmenter.sample_cursor();
        assert!(cursor_before >= 8 * 1024);

        let flushed = segmenter.reconfigure(ChannelRole::Loopback);
        assert_eq!(flushed.len(), 1);
        assert_eq!(flushed[0].channel_role, ChannelRole::Mixed);
        assert_eq!(segmenter.sample_cursor(), cursor_before);

        let evt = segmenter.push_block(ChannelRole::Loopback, &loud);
        assert_eq!(evt.started_at_sample, Some((cursor_before, ChannelRole::Loopback)));
    }
}
