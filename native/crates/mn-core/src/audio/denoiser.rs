use std::f32::consts::PI;

use nnnoiseless::DenoiseState;

/// Internal sample rate for RNNoise (48 kHz).
pub const RNNOISE_SAMPLE_RATE: usize = 48_000;
/// Fixed frame size in samples expected by RNNoise (10 ms @ 48 kHz).
pub const RNNOISE_FRAME_SIZE: usize = 480;

/// Frame size in 16 kHz samples corresponding to 10 ms (160 samples).
pub const SAMPLES_16K_PER_FRAME: usize = 160;

/// 2nd order Butterworth High-Pass Biquad Filter.
#[derive(Debug, Clone)]
pub struct BiquadHighPass {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl BiquadHighPass {
    /// Create a high-pass filter for the given cutoff frequency and sample rate.
    pub fn new(cutoff_hz: f32, sample_rate: f32) -> Self {
        let w0 = 2.0 * PI * cutoff_hz / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * std::f32::consts::FRAC_1_SQRT_2);

        let a0 = 1.0 + alpha;
        let b0 = ((1.0 + cos_w0) / 2.0) / a0;
        let b1 = (-(1.0 + cos_w0)) / a0;
        let b2 = ((1.0 + cos_w0) / 2.0) / a0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }

    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }
}

/// Pure-Rust Neural Denoiser wrapping `nnnoiseless::DenoiseState`
/// with 16 kHz ↔ 48 kHz 10 ms frame adaptation, 75 Hz high-pass pre-filtering,
/// and amplitude scaling.
pub struct NeuralDenoiser {
    state: Box<DenoiseState<'static>>,
    high_pass: BiquadHighPass,
    buffer_16k: Vec<f32>,
    /// Denoised samples waiting for `process_exact_length`, primed with one frame of silence so
    /// every block can be returned at full length without padding the denoiser input.
    pending_out: Vec<f32>,
    frame_48k_in: [f32; RNNOISE_FRAME_SIZE],
    frame_48k_out: [f32; RNNOISE_FRAME_SIZE],
    last_16k_sample: f32,
    latest_vad_prob: f32,
}

impl NeuralDenoiser {
    pub fn new() -> Self {
        Self {
            state: DenoiseState::new(),
            high_pass: BiquadHighPass::new(75.0, RNNOISE_SAMPLE_RATE as f32),
            buffer_16k: Vec::with_capacity(SAMPLES_16K_PER_FRAME * 2),
            pending_out: vec![0.0; SAMPLES_16K_PER_FRAME],
            frame_48k_in: [0.0; RNNOISE_FRAME_SIZE],
            frame_48k_out: [0.0; RNNOISE_FRAME_SIZE],
            last_16k_sample: 0.0,
            latest_vad_prob: 0.0,
        }
    }

    pub fn latest_vad_prob(&self) -> f32 {
        self.latest_vad_prob
    }

    pub fn reset(&mut self) {
        self.state = DenoiseState::new();
        self.high_pass.reset();
        self.buffer_16k.clear();
        self.pending_out.clear();
        self.pending_out.resize(SAMPLES_16K_PER_FRAME, 0.0);
        self.frame_48k_in.fill(0.0);
        self.frame_48k_out.fill(0.0);
        self.last_16k_sample = 0.0;
        self.latest_vad_prob = 0.0;
    }

    /// Process a 16 kHz mono block of arbitrary length.
    ///
    /// Returns `(denoised_samples, mean_vad_probability)`.
    /// When the input has not filled a full 10 ms sub-frame (160 samples),
    /// buffered samples are carried over and the returned slice will have length
    /// matching the completed sub-frames. To guarantee 1:1 input/output length for
    /// standard segmenter blocks, any remaining samples are passed through directly
    /// or processed on flush.
    pub fn process_16k(&mut self, input: &[f32]) -> (Vec<f32>, f32) {
        if input.is_empty() {
            return (Vec::new(), self.latest_vad_prob);
        }

        self.buffer_16k.extend_from_slice(input);

        let mut output = Vec::with_capacity(input.len());
        let mut vad_sum = 0.0f32;
        let mut vad_count = 0usize;

        while self.buffer_16k.len() >= SAMPLES_16K_PER_FRAME {
            let chunk: Vec<f32> = self.buffer_16k.drain(..SAMPLES_16K_PER_FRAME).collect();

            // 1. Upsample 160 samples @ 16 kHz -> 480 samples @ 48 kHz (3x linear interpolation)
            // with 75 Hz high-pass biquad filtering and scaling to 16-bit PCM [-32768, 32767].
            let mut prev = self.last_16k_sample;
            for (i, &curr) in chunk.iter().enumerate() {
                let diff = curr - prev;
                let s0 = prev + diff * (1.0 / 3.0);
                let s1 = prev + diff * (2.0 / 3.0);
                let s2 = curr;

                let hp0 = self.high_pass.process(s0) * 32767.0;
                let hp1 = self.high_pass.process(s1) * 32767.0;
                let hp2 = self.high_pass.process(s2) * 32767.0;

                self.frame_48k_in[i * 3] = hp0.clamp(-32768.0, 32767.0);
                self.frame_48k_in[i * 3 + 1] = hp1.clamp(-32768.0, 32767.0);
                self.frame_48k_in[i * 3 + 2] = hp2.clamp(-32768.0, 32767.0);

                prev = curr;
            }
            self.last_16k_sample = prev;

            // 2. Run RNNoise inference
            let vad = self.state.process_frame(&mut self.frame_48k_out, &self.frame_48k_in);
            vad_sum += vad;
            vad_count += 1;
            self.latest_vad_prob = vad;

            // 3. Downsample 480 samples @ 48 kHz -> 160 samples @ 16 kHz
            // and rescale from 16-bit PCM back to [-1.0, 1.0].
            const INV_SCALE: f32 = 1.0 / 32767.0;
            for i in 0..SAMPLES_16K_PER_FRAME {
                let s = (self.frame_48k_out[i * 3]
                    + self.frame_48k_out[i * 3 + 1]
                    + self.frame_48k_out[i * 3 + 2])
                    * (1.0 / 3.0)
                    * INV_SCALE;
                output.push(s.clamp(-1.0, 1.0));
            }
        }

        let mean_vad = if vad_count > 0 {
            vad_sum / vad_count as f32
        } else {
            self.latest_vad_prob
        };

        (output, mean_vad)
    }

    /// Process a block of 16 kHz audio and return an equal-length output vector.
    ///
    /// Sub-10ms remainders stay buffered until the next block completes them, so the denoiser
    /// always sees the original continuous signal. The output is delayed by one 10ms frame.
    pub fn process_exact_length(&mut self, input: &[f32]) -> (Vec<f32>, f32) {
        if input.is_empty() {
            return (Vec::new(), self.latest_vad_prob);
        }

        let (denoised, vad) = self.process_16k(input);
        self.pending_out.extend_from_slice(&denoised);
        let out: Vec<f32> = self.pending_out.drain(..input.len()).collect();
        (out, vad)
    }

    /// Flush any remaining samples in the buffer.
    pub fn flush(&mut self) -> Vec<f32> {
        if self.buffer_16k.is_empty() {
            return Vec::new();
        }
        let needed = SAMPLES_16K_PER_FRAME - self.buffer_16k.len();
        let pad = vec![0.0; needed];
        let original_len = self.buffer_16k.len();
        let (out, _) = self.process_16k(&pad);
        out.into_iter().take(original_len).collect()
    }
}

impl Default for NeuralDenoiser {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attenuates_synthetic_white_noise() {
        let mut denoiser = NeuralDenoiser::new();

        // Generate synthetic stationary noise (small random float jitter, rms ~0.02)
        let mut noise = Vec::with_capacity(16_000);
        let mut seed = 123456789u32;
        for _ in 0..16_000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let val = ((seed >> 16) as f32 / 65535.0 - 0.5) * 0.04;
            noise.push(val);
        }

        let input_rms = {
            let sum_sq: f32 = noise.iter().map(|s| s * s).sum();
            (sum_sq / noise.len() as f32).sqrt()
        };

        let mut output = Vec::new();
        for chunk in noise.chunks(1024) {
            let (denoised, _) = denoiser.process_exact_length(chunk);
            output.extend_from_slice(&denoised);
        }

        // Drop the first 100ms (1600 samples) adaptation period
        let steady_output = &output[1600..];
        let output_rms = {
            let sum_sq: f32 = steady_output.iter().map(|s| s * s).sum();
            (sum_sq / steady_output.len() as f32).sqrt()
        };

        assert!(
            output_rms < input_rms * 0.7,
            "Expected noise reduction: input_rms={input_rms}, output_rms={output_rms}"
        );
    }

    #[test]
    fn preserves_sine_speech_tone() {
        let mut denoiser = NeuralDenoiser::new();

        // 500 Hz tone (typical human vowel formant range) with high amplitude
        let mut tone = Vec::with_capacity(8_000);
        for i in 0..8_000 {
            let t = i as f32 / 16_000.0;
            tone.push((2.0 * PI * 500.0 * t).sin() * 0.4);
        }

        let (out, vad) = denoiser.process_exact_length(&tone);
        assert_eq!(out.len(), tone.len());

        let out_rms = {
            let sum_sq: f32 = out.iter().map(|s| s * s).sum();
            (sum_sq / out.len() as f32).sqrt()
        };

        // Speech tone should remain clearly audible
        assert!(out_rms > 0.1, "Speech tone should be preserved: out_rms={out_rms}");
        assert!(vad >= 0.0, "VAD probability should be valid: {vad}");
    }

    #[test]
    fn blocks_not_aligned_to_frames_lose_no_audio() {
        // 1024-sample capture blocks are not a multiple of the 160-sample denoiser frame.
        let signal: Vec<f32> = (0..1024 * 20)
            .map(|i| {
                let t = i as f32 / 16_000.0;
                (2.0 * PI * 220.0 * t).sin() * 0.3 * (2.0 * PI * 3.0 * t).sin().abs()
            })
            .collect();

        let (continuous, _) = NeuralDenoiser::new().process_16k(&signal);
        let mut blockwise_denoiser = NeuralDenoiser::new();
        let mut blockwise = Vec::new();
        for block in signal.chunks(1024) {
            let (out, _) = blockwise_denoiser.process_exact_length(block);
            assert_eq!(out.len(), block.len());
            blockwise.extend(out);
        }

        let delayed = &blockwise[SAMPLES_16K_PER_FRAME..];
        let shared = delayed.len().min(continuous.len());
        assert_eq!(delayed[..shared], continuous[..shared]);
        assert!(blockwise_denoiser.pending_out.len() <= SAMPLES_16K_PER_FRAME);
    }

    #[test]
    fn reset_clears_internal_state() {
        let mut denoiser = NeuralDenoiser::new();
        let chunk = vec![0.1f32; 800];
        let _ = denoiser.process_exact_length(&chunk);
        assert!(denoiser.latest_vad_prob() >= 0.0);

        denoiser.reset();
        assert_eq!(denoiser.latest_vad_prob(), 0.0);
        assert_eq!(denoiser.buffer_16k.len(), 0);
    }
}
