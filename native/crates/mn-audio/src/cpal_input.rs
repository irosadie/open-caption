use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use mn_core::domain::{ChannelRole, BLOCK_SIZE};
use parking_lot::Mutex;

use crate::resampler::MonoResampler;

pub type SharedFrameCallback = Arc<Mutex<Box<dyn FnMut(ChannelRole, &[f32]) + Send>>>;

pub fn open_cpal_stream(
    device_id: Option<&str>,
    role: ChannelRole,
    callback: SharedFrameCallback,
) -> Result<Stream> {
    let host = cpal::default_host();

    let (device, is_output_loopback) = if let Some(id_uri) = device_id {
        if let Some(raw_id) = id_uri.strip_prefix("cpal-wasapi-loopback://") {
            let dev = host
                .output_devices()?
                .find(|d| d.id().ok().is_some_and(|id| id.to_string() == raw_id))
                .ok_or_else(|| anyhow!("Output loopback device not found: {raw_id}"))?;
            (dev, true)
        } else if let Some(raw_id) = id_uri.strip_prefix("cpal-in://") {
            let dev = host
                .input_devices()?
                .find(|d| d.id().ok().is_some_and(|id| id.to_string() == raw_id))
                .ok_or_else(|| anyhow!("Input device not found: {raw_id}"))?;
            (dev, false)
        } else {
            let dev = host
                .input_devices()?
                .find(|d| d.id().ok().is_some_and(|id| id.to_string() == id_uri))
                .or_else(|| host.default_input_device())
                .ok_or_else(|| anyhow!("No audio input device available"))?;
            (dev, false)
        }
    } else {
        let dev = host
            .default_input_device()
            .ok_or_else(|| anyhow!("No default audio input device available"))?;
        (dev, false)
    };

    let (sample_format, stream_config): (SampleFormat, StreamConfig) = if is_output_loopback {
        let cfg = device
            .default_output_config()
            .context("Failed to read default output config for WASAPI loopback")?;
        (cfg.sample_format(), cfg.into())
    } else {
        let cfg = device
            .default_input_config()
            .context("Failed to read default input config")?;
        (cfg.sample_format(), cfg.into())
    };

    let channels = stream_config.channels as usize;
    let rate = stream_config.sample_rate;
    let mut resampler = MonoResampler::new(rate, channels);
    let mut accumulator: Vec<f32> = Vec::with_capacity(BLOCK_SIZE * 2);

    let err_fn = move |err| {
        tracing::warn!("cpal stream error ({role:?}): {err}");
    };

    let stream = match sample_format {
        SampleFormat::F32 => device.build_input_stream(
            stream_config,
            move |data: &[f32], _| {
                let resampled = resampler.push_interleaved(data);
                emit_blocks(role, &resampled, &mut accumulator, &callback);
            },
            err_fn,
            None,
        )?,
        SampleFormat::I16 => device.build_input_stream(
            stream_config,
            move |data: &[i16], _| {
                let f32_buf: Vec<f32> = data.iter().map(|&s| s as f32 / 32768.0).collect();
                let resampled = resampler.push_interleaved(&f32_buf);
                emit_blocks(role, &resampled, &mut accumulator, &callback);
            },
            err_fn,
            None,
        )?,
        SampleFormat::U16 => device.build_input_stream(
            stream_config,
            move |data: &[u16], _| {
                let f32_buf: Vec<f32> = data
                    .iter()
                    .map(|&s| (s as f32 - 32768.0) / 32768.0)
                    .collect();
                let resampled = resampler.push_interleaved(&f32_buf);
                emit_blocks(role, &resampled, &mut accumulator, &callback);
            },
            err_fn,
            None,
        )?,
        other => return Err(anyhow!("Unsupported sample format: {other:?}")),
    };

    stream.play()?;
    Ok(stream)
}

fn emit_blocks(
    role: ChannelRole,
    samples: &[f32],
    accumulator: &mut Vec<f32>,
    callback: &SharedFrameCallback,
) {
    if samples.is_empty() {
        return;
    }
    accumulator.extend_from_slice(samples);
    while accumulator.len() >= BLOCK_SIZE {
        let block: Vec<f32> = accumulator.drain(..BLOCK_SIZE).collect();
        let mut cb = callback.lock();
        cb(role, &block);
    }
}
