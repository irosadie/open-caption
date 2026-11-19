use std::f64::consts::PI;
use std::sync::OnceLock;

use rustfft::num_complex::Complex;
use rustfft::FftPlanner;

use crate::domain::SAMPLE_RATE;

const FRAME_LENGTH: usize = 400; // 25 ms at 16 kHz
const FRAME_STEP: usize = 160; // 10 ms at 16 kHz
const N_FFT: usize = 512;
pub const N_MELS: usize = 80;
const LOW_FREQ: f64 = 20.0;
const HIGH_FREQ: f64 = 7600.0;
const PREEMPH: f32 = 0.97;

fn hz_to_mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

fn mel_to_hz(mel: f64) -> f64 {
    700.0 * ((mel / 1127.0).exp() - 1.0)
}

fn mel_filterbank() -> &'static Vec<[f32; N_MELS]> {
    static FB: OnceLock<Vec<[f32; N_MELS]>> = OnceLock::new();
    FB.get_or_init(|| {
        let num_bins = N_FFT / 2 + 1;
        let mel_low = hz_to_mel(LOW_FREQ);
        let mel_high = hz_to_mel(HIGH_FREQ);
        let mut hz_points = Vec::with_capacity(N_MELS + 2);
        for i in 0..=(N_MELS + 1) {
            let m = mel_low + (mel_high - mel_low) * (i as f64) / ((N_MELS + 1) as f64);
            hz_points.push(mel_to_hz(m));
        }

        let mut fb = vec![[0.0f32; N_MELS]; num_bins];
        for (bin, row) in fb.iter_mut().enumerate() {
            let freq = (bin as f64) * (SAMPLE_RATE as f64 / 2.0) / ((num_bins - 1) as f64);
            for m in 0..N_MELS {
                let left = hz_points[m];
                let center = hz_points[m + 1];
                let right = hz_points[m + 2];
                let mut val = 0.0f64;
                if center > left && freq >= left && freq <= center {
                    val = (freq - left) / (center - left);
                }
                if right > center && freq > center && freq <= right {
                    val = val.max((right - freq) / (right - center));
                }
                row[m] = val as f32;
            }
        }
        fb
    })
}

fn povey_window() -> &'static [f32; FRAME_LENGTH] {
    static WIN: OnceLock<[f32; FRAME_LENGTH]> = OnceLock::new();
    WIN.get_or_init(|| {
        let mut w = [0.0f32; FRAME_LENGTH];
        for (i, slot) in w.iter_mut().enumerate() {
            let hann = 0.5 * (1.0 - (2.0 * PI * (i as f64) / ((FRAME_LENGTH - 1) as f64)).cos());
            *slot = hann.powf(0.85) as f32;
        }
        w
    })
}

/// Extract Kaldi/WeSpeaker-compatible 80-bin Log-Mel Fbank with utterance CMN.
/// Returns `(num_frames, flattened [frame_0_mel_0..79, frame_1_mel_0..79, ...])`.
pub fn compute_fbank80(samples: &[f32]) -> (usize, Vec<f32>) {
    let mut pcm: Vec<f32> = if samples.len() < FRAME_LENGTH {
        let mut padded = vec![0.0f32; FRAME_LENGTH];
        padded[..samples.len()].copy_from_slice(samples);
        padded
    } else {
        samples.to_vec()
    };

    let max_abs = pcm.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if max_abs <= 2.5 {
        for v in &mut pcm {
            *v *= 32768.0;
        }
    }

    let num_frames = ((pcm.len() - FRAME_LENGTH) / FRAME_STEP) + 1;
    let window = povey_window();
    let fb = mel_filterbank();

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let mut buffer = vec![Complex::new(0.0f32, 0.0f32); N_FFT];
    let mut feats = vec![0.0f32; num_frames * N_MELS];
    let mut frame_buf = [0.0f32; FRAME_LENGTH];
    let mut mel_means = [0.0f64; N_MELS];

    for frame_idx in 0..num_frames {
        let start = frame_idx * FRAME_STEP;
        let slice = &pcm[start..start + FRAME_LENGTH];
        let mean = slice.iter().map(|&v| v as f64).sum::<f64>() / FRAME_LENGTH as f64;

        for i in 0..FRAME_LENGTH {
            frame_buf[i] = slice[i] - mean as f32;
        }
        for i in (1..FRAME_LENGTH).rev() {
            frame_buf[i] -= PREEMPH * frame_buf[i - 1];
        }
        frame_buf[0] *= 1.0 - PREEMPH;

        for (i, slot) in buffer.iter_mut().enumerate() {
            let re = if i < FRAME_LENGTH {
                frame_buf[i] * window[i]
            } else {
                0.0
            };
            *slot = Complex::new(re, 0.0);
        }

        fft.process(&mut buffer);

        let num_bins = N_FFT / 2 + 1;
        let out_row = &mut feats[frame_idx * N_MELS..(frame_idx + 1) * N_MELS];
        for (bin, c) in buffer[..num_bins].iter().enumerate() {
            let power = c.re * c.re + c.im * c.im;
            if power == 0.0 {
                continue;
            }
            let weights = &fb[bin];
            for m in 0..N_MELS {
                out_row[m] += power * weights[m];
            }
        }
        for m in 0..N_MELS {
            let logged = out_row[m].max(1e-10).ln();
            out_row[m] = logged;
            mel_means[m] += logged as f64;
        }
    }

    let inv_frames = 1.0 / (num_frames as f64);
    for frame_idx in 0..num_frames {
        let row = &mut feats[frame_idx * N_MELS..(frame_idx + 1) * N_MELS];
        for m in 0..N_MELS {
            row[m] -= (mel_means[m] * inv_frames) as f32;
        }
    }

    (num_frames, feats)
}
