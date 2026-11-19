use mn_core::domain::SAMPLE_RATE;

/// Converts interleaved multi-channel PCM into mono 16 kHz f32 frames.
pub struct MonoResampler {
    source_rate: usize,
    channels: usize,
    phase: f64,
    prev_sample: f32,
    pending: Vec<f32>,
}

impl MonoResampler {
    pub fn new(source_rate: u32, channels: usize) -> Self {
        Self {
            source_rate: (source_rate as usize).max(8000),
            channels: channels.max(1),
            phase: 0.0,
            prev_sample: 0.0,
            pending: Vec::with_capacity(2048),
        }
    }

    pub fn push_interleaved(&mut self, interleaved: &[f32]) -> Vec<f32> {
        let frames = interleaved.len() / self.channels;
        if frames == 0 {
            return Vec::new();
        }
        let mut mono = Vec::with_capacity(frames);
        for frame in interleaved.chunks_exact(self.channels) {
            let sum: f32 = frame.iter().copied().sum();
            mono.push(sum / (self.channels as f32));
        }
        self.push_mono(&mono)
    }

    pub fn push_mono(&mut self, mono: &[f32]) -> Vec<f32> {
        if mono.is_empty() {
            return Vec::new();
        }
        if self.source_rate == SAMPLE_RATE {
            return mono.to_vec();
        }

        let step = self.source_rate as f64 / SAMPLE_RATE as f64;
        self.pending.clear();
        let mut pos = self.phase;
        let len = mono.len() as f64;

        while pos < len {
            let idx = pos.floor() as isize;
            let frac = (pos - (idx as f64)) as f32;
            let s0 = if idx < 0 {
                self.prev_sample
            } else {
                mono[idx as usize]
            };
            let s1 = if (idx + 1) as usize >= mono.len() {
                mono[mono.len() - 1]
            } else {
                mono[(idx + 1) as usize]
            };
            self.pending.push(s0 + (s1 - s0) * frac);
            pos += step;
        }

        self.phase = pos - len;
        self.prev_sample = *mono.last().unwrap_or(&0.0);
        self.pending.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::MonoResampler;

    #[test]
    fn downsamples_48k_stereo_to_16k_mono() {
        let mut resampler = MonoResampler::new(48_000, 2);
        let input = vec![0.5f32; 4800 * 2]; // 0.1s @ 48kHz stereo
        let out = resampler.push_interleaved(&input);
        assert_eq!(out.len(), 1600);
        assert!((out[0] - 0.5).abs() < 1e-4);
    }
}
