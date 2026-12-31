use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, FromSample, Sample, SampleFormat, SizedSample, Stream, StreamConfig, I24, U24};
use mn_core::domain::{ChannelRole, BLOCK_SIZE};
use parking_lot::Mutex;

use crate::resampler::MonoResampler;

pub type SharedFrameCallback = Arc<Mutex<Box<dyn FnMut(ChannelRole, &[f32]) + Send>>>;

fn is_access_denied_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("access is denied")
        || lower.contains("permission denied")
        || lower.contains("e_accessdenied")
        || lower.contains("0x80070005")
        || lower.contains("eacces")
        || lower.contains("eperm")
}

/// Maps raw OS/driver audio errors into actionable permission guidance for Windows and Linux.
fn format_stream_error_for_os(msg: &str, is_output_loopback: bool, os: &str) -> Option<String> {
    if !is_access_denied_error(msg) {
        return None;
    }
    match (os, is_output_loopback) {
        ("windows", false) => Some(format!(
            "Microphone access was denied by Windows. Enable Settings → Privacy & security → Microphone → Let desktop apps access your microphone ({msg})."
        )),
        ("windows", true) => Some(format!(
            "System audio loopback access was denied by Windows. Check audio device privacy and exclusive-mode settings ({msg})."
        )),
        ("linux", _) => Some(format!(
            "Audio device permission was denied. Check PipeWire/PulseAudio permissions or add your user to the 'audio' group ({msg})."
        )),
        _ => None,
    }
}

fn map_stream_err(err: anyhow::Error, is_output_loopback: bool) -> anyhow::Error {
    let msg = format!("{err:#}");
    if let Some(friendly) =
        format_stream_error_for_os(&msg, is_output_loopback, std::env::consts::OS)
    {
        anyhow!(friendly)
    } else {
        err
    }
}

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

    #[cfg(target_os = "macos")]
    if !is_output_loopback {
        crate::macos_mic::ensure_microphone_permission_for_stream()?;
    }

    let (sample_format, stream_config): (SampleFormat, StreamConfig) = if is_output_loopback {
        let cfg = device
            .default_output_config()
            .context("Failed to read default output config for WASAPI loopback")
            .map_err(|e| map_stream_err(e, true))?;
        (cfg.sample_format(), cfg.into())
    } else {
        let cfg = device
            .default_input_config()
            .context("Failed to read default input config")
            .map_err(|e| map_stream_err(e, false))?;
        (cfg.sample_format(), cfg.into())
    };

    let channels = (stream_config.channels as usize).max(1);
    let rate = stream_config.sample_rate;

    let stream = match sample_format {
        SampleFormat::F32 => {
            build_typed_input_stream::<f32>(&device, stream_config, role, channels, rate, callback)
        }
        SampleFormat::F64 => {
            build_typed_input_stream::<f64>(&device, stream_config, role, channels, rate, callback)
        }
        SampleFormat::I8 => {
            build_typed_input_stream::<i8>(&device, stream_config, role, channels, rate, callback)
        }
        SampleFormat::I16 => {
            build_typed_input_stream::<i16>(&device, stream_config, role, channels, rate, callback)
        }
        SampleFormat::I24 => {
            build_typed_input_stream::<I24>(&device, stream_config, role, channels, rate, callback)
        }
        SampleFormat::I32 => {
            build_typed_input_stream::<i32>(&device, stream_config, role, channels, rate, callback)
        }
        SampleFormat::I64 => {
            build_typed_input_stream::<i64>(&device, stream_config, role, channels, rate, callback)
        }
        SampleFormat::U8 => {
            build_typed_input_stream::<u8>(&device, stream_config, role, channels, rate, callback)
        }
        SampleFormat::U16 => {
            build_typed_input_stream::<u16>(&device, stream_config, role, channels, rate, callback)
        }
        SampleFormat::U24 => {
            build_typed_input_stream::<U24>(&device, stream_config, role, channels, rate, callback)
        }
        SampleFormat::U32 => {
            build_typed_input_stream::<u32>(&device, stream_config, role, channels, rate, callback)
        }
        SampleFormat::U64 => {
            build_typed_input_stream::<u64>(&device, stream_config, role, channels, rate, callback)
        }
        other => return Err(anyhow!("Unsupported sample format: {other:?}")),
    }
    .map_err(|e| map_stream_err(e, is_output_loopback))?;

    stream
        .play()
        .map_err(|e| map_stream_err(anyhow::Error::from(e), is_output_loopback))?;
    Ok(stream)
}

fn build_typed_input_stream<T>(
    device: &Device,
    stream_config: StreamConfig,
    role: ChannelRole,
    channels: usize,
    rate: u32,
    callback: SharedFrameCallback,
) -> Result<Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let mut resampler = MonoResampler::new(rate, channels);
    let mut accumulator: Vec<f32> = Vec::with_capacity(BLOCK_SIZE * 2);
    let mut float_buf: Vec<f32> = Vec::with_capacity(BLOCK_SIZE * 2 * channels);

    let err_fn = move |err| {
        tracing::warn!("cpal stream error ({role:?}): {err}");
    };

    let stream = device.build_input_stream(
        stream_config,
        move |data: &[T], _| {
            float_buf.clear();
            float_buf.extend(data.iter().copied().map(f32::from_sample));
            let resampled = resampler.push_interleaved(&float_buf);
            emit_blocks(role, &resampled, &mut accumulator, &callback);
        },
        err_fn,
        None,
    )?;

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

#[cfg(test)]
mod tests {
    use super::format_stream_error_for_os;

    #[test]
    fn maps_windows_and_linux_access_denied_errors() {
        let win_mic = format_stream_error_for_os(
            "A backend-specific error has occurred: Access is denied. (0x80070005)",
            false,
            "windows",
        )
        .expect("windows mic error should be mapped");
        assert!(win_mic.contains("Privacy & security"));
        assert!(win_mic.contains("desktop apps"));

        let win_lb =
            format_stream_error_for_os("E_ACCESSDENIED", true, "windows").expect("windows loopback");
        assert!(win_lb.contains("loopback"));

        let linux = format_stream_error_for_os("ALSA error: Permission denied (EACCES)", false, "linux")
            .expect("linux permission error should be mapped");
        assert!(linux.contains("PipeWire/PulseAudio"));
        assert!(linux.contains("audio"));

        assert!(format_stream_error_for_os("Device disconnected", false, "windows").is_none());
        assert!(format_stream_error_for_os("Device disconnected", false, "linux").is_none());
    }
}
