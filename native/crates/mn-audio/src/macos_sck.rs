use anyhow::{anyhow, Context, Result};
use mn_core::domain::{ChannelRole, BLOCK_SIZE};
use parking_lot::Mutex;
use screencapturekit::prelude::*;

use crate::cpal_input::SharedFrameCallback;
use crate::resampler::MonoResampler;

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGPreflightScreenCaptureAccess() -> bool;
    fn CGRequestScreenCaptureAccess() -> bool;
}

pub fn has_screen_capture_permission() -> bool {
    unsafe { CGPreflightScreenCaptureAccess() }
}

/// Triggers macOS's Screen Recording permission dialog (if not yet decided) and returns whether
/// access is currently granted.
pub fn request_screen_capture_permission() -> bool {
    unsafe { CGRequestScreenCaptureAccess() }
}

struct SckAudioHandler {
    role: ChannelRole,
    resampler: Mutex<MonoResampler>,
    accumulator: Mutex<Vec<f32>>,
    callback: SharedFrameCallback,
}

impl SCStreamOutputTrait for SckAudioHandler {
    fn did_output_sample_buffer(&self, sample: CMSampleBuffer, output_type: SCStreamOutputType) {
        if !matches!(output_type, SCStreamOutputType::Audio) {
            return;
        }
        let Ok(audio_list) = sample.audio_buffer_list() else {
            return;
        };
        let buffers: Vec<Vec<f32>> = audio_list
            .iter()
            .filter_map(|buf| {
                let bytes = buf.data();
                if bytes.len() < 4 {
                    return None;
                }
                Some(
                    bytes
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                )
            })
            .collect();

        if buffers.is_empty() {
            return;
        }

        let mono: Vec<f32> = if buffers.len() == 1 {
            buffers[0].clone()
        } else {
            let frames = buffers.iter().map(|b| b.len()).min().unwrap_or(0);
            let inv = 1.0 / (buffers.len() as f32);
            (0..frames)
                .map(|i| buffers.iter().map(|b| b[i]).sum::<f32>() * inv)
                .collect()
        };

        let resampled = self.resampler.lock().push_mono(&mono);
        if resampled.is_empty() {
            return;
        }

        let mut acc = self.accumulator.lock();
        acc.extend_from_slice(&resampled);
        while acc.len() >= BLOCK_SIZE {
            let block: Vec<f32> = acc.drain(..BLOCK_SIZE).collect();
            let mut cb = self.callback.lock();
            cb(self.role, &block);
        }
    }
}

pub struct ScreenCaptureAudioStream {
    stream: SCStream,
}

impl ScreenCaptureAudioStream {
    pub fn start(role: ChannelRole, callback: SharedFrameCallback) -> Result<Self> {
        let content = SCShareableContent::get()
            .map_err(|e| anyhow!("ScreenCaptureKit memerlukan izin Screen Recording: {e:?}"))?;
        let display = content
            .displays()
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("Tidak ada display aktif untuk ScreenCaptureKit"))?;

        let filter = SCContentFilter::create()
            .with_display(&display)
            .with_excluding_windows(&[])
            .build()
            .map_err(|e| anyhow!("Gagal membuat filter ScreenCaptureKit: {e:?}"))?;

        let config = SCStreamConfiguration::new()
            .with_width(64)
            .with_height(64)
            .with_captures_audio(true)
            .with_excludes_current_process_audio(true)
            .with_sample_rate(48_000)
            .with_channel_count(2);

        let handler = SckAudioHandler {
            role,
            resampler: Mutex::new(MonoResampler::new(48_000, 1)),
            accumulator: Mutex::new(Vec::with_capacity(BLOCK_SIZE * 2)),
            callback,
        };

        let mut stream = SCStream::new(&filter, &config)
            .map_err(|e| anyhow!("Gagal membuat SCStream: {e:?}"))?;
        stream
            .add_output_handler(handler, SCStreamOutputType::Audio)
            .map_err(|e| anyhow!("Gagal mendaftarkan output handler SCStream: {e:?}"))?;
        stream
            .start_capture()
            .context("Gagal memulai ScreenCaptureKit audio capture")?;

        Ok(Self { stream })
    }

    pub fn stop(self) {
        let _ = self.stream.stop_capture();
    }
}
