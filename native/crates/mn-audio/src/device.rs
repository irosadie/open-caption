use anyhow::Result;
use cpal::traits::{DeviceTrait, HostTrait};
use mn_core::domain::AudioDeviceDescriptor;

pub const MACOS_SCK_DEVICE_ID: &str = "sck://system-audio";

pub fn is_loopback_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "blackhole",
        "soundflower",
        "loopback",
        "aggregate",
        "multi-output",
        "cable",
        "monitor",
        "stereo mix",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

pub fn list_all_devices() -> Result<Vec<AudioDeviceDescriptor>> {
    let mut devices = Vec::new();

    #[cfg(target_os = "macos")]
    {
        devices.push(AudioDeviceDescriptor {
            id: MACOS_SCK_DEVICE_ID.to_string(),
            name: "macOS System Audio (ScreenCaptureKit)".to_string(),
            is_default: false,
            is_loopback: true,
            is_system_capture: true,
        });
    }

    let host = cpal::default_host();
    let default_in_id = host
        .default_input_device()
        .and_then(|d| d.id().ok())
        .map(|id| id.to_string());

    if let Ok(inputs) = host.input_devices() {
        for dev in inputs {
            let Ok(desc) = dev.description() else {
                continue;
            };
            let Ok(id) = dev.id() else {
                continue;
            };
            let id_str = format!("cpal-in://{}", id);
            let name = desc.name().to_string();
            let loopback = is_loopback_name(&name)
                || matches!(desc.device_type(), cpal::DeviceType::Virtual);
            devices.push(AudioDeviceDescriptor {
                id: id_str,
                name,
                is_default: default_in_id.as_deref() == Some(id.to_string().as_str()),
                is_loopback: loopback,
                is_system_capture: false,
            });
        }
    }

    // On Windows (WASAPI), output devices can be opened directly as loopback input streams!
    #[cfg(target_os = "windows")]
    if let Ok(outputs) = host.output_devices() {
        for dev in outputs {
            let Ok(desc) = dev.description() else {
                continue;
            };
            let Ok(id) = dev.id() else {
                continue;
            };
            devices.push(AudioDeviceDescriptor {
                id: format!("cpal-wasapi-loopback://{}", id),
                name: format!("[WASAPI Loopback] {}", desc.name()),
                is_default: false,
                is_loopback: true,
                is_system_capture: true,
            });
        }
    }

    Ok(devices)
}
