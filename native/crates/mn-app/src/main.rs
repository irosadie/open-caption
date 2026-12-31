mod controller;
mod platform;
mod ui_language;
mod ui_theme;

use anyhow::Result;
use mn_audio::device::list_all_devices;
use mn_inference::ModelRegistry;
use slint::ComponentHandle;

use crate::controller::AppController;
use crate::platform::{apply_app_icon, default_notes_dir};

slint::include_modules!();

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    if std::env::args().any(|a| a == "--check") {
        let notes_dir = default_notes_dir()?;
        let devices = list_all_devices()?;
        let registry = ModelRegistry::new()?;
        let catalog = registry.list_catalog();
        mn_inference::check_onnx_runtime()?;
        println!(
            "meeting-note-native check ok: notes_dir={} devices={} catalog_models={}",
            notes_dir.display(),
            devices.len(),
            catalog.len()
        );
        return Ok(());
    }

    if std::env::args().any(|a| a == "--probe-audio") {
        use mn_core::audio::compute_rms;
        use mn_core::domain::ChannelRole;
        use mn_core::ports::AudioCapturePort;
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };
        use std::time::Duration;

        let devices = list_all_devices()?;
        for (i, d) in devices.iter().enumerate() {
            println!(
                "device[{i}]: id={} name='{}' default={} loopback={} sck={}",
                d.id, d.name, d.is_default, d.is_loopback, d.is_system_capture
            );
        }
        let mic_dev = devices.iter().find(|d| d.is_default).or_else(|| {
            devices
                .iter()
                .find(|d| !d.is_system_capture && !d.is_loopback)
        });
        if let Some(dev) = mic_dev {
            println!("Probing '{}' ({}) for 500ms...", dev.name, dev.id);
            let mut cap = mn_audio::NativeAudioCapture::new();
            let blocks = Arc::new(AtomicUsize::new(0));
            let blocks_c = Arc::clone(&blocks);
            let max_rms = Arc::new(parking_lot::Mutex::new(0.0f32));
            let max_rms_c = Arc::clone(&max_rms);
            cap.start(
                Some(&dev.id),
                None,
                Box::new(move |_role: ChannelRole, samples: &[f32]| {
                    blocks_c.fetch_add(1, Ordering::Relaxed);
                    let r = compute_rms(samples);
                    let mut g = max_rms_c.lock();
                    if r > *g {
                        *g = r;
                    }
                }),
            )?;
            std::thread::sleep(Duration::from_millis(500));
            cap.stop();
            println!(
                "Probe result: blocks={} max_rms={:.6}",
                blocks.load(Ordering::Relaxed),
                *max_rms.lock()
            );
        }
        return Ok(());
    }

    if let Some(pos) = std::env::args().position(|a| a == "--probe-wav") {
        let wav_path = std::env::args()
            .nth(pos + 1)
            .unwrap_or_else(|| "/tmp/test_speech.wav".to_string());
        let bytes = std::fs::read(&wav_path)?;
        // Parse 16-bit PCM WAV data chunk (find "data")
        let data_pos = bytes
            .windows(4)
            .position(|w| w == b"data")
            .ok_or_else(|| anyhow::anyhow!("No data chunk in WAV"))?;
        let pcm_bytes = &bytes[data_pos + 8..];
        let samples: Vec<f32> = pcm_bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect();
        let reg = ModelRegistry::new()?;
        let (model_id, path) = reg
            .resolve_speech_model(&reg.active().speech)
            .ok_or_else(|| anyhow::anyhow!("Active speech model not downloaded"))?;
        use mn_core::ports::SpeechEnginePort;
        let engine: Box<dyn SpeechEnginePort> = if model_id == mn_inference::PARAKEET_MODEL_ID {
            let dir = path
                .parent()
                .ok_or_else(|| anyhow::anyhow!("Parakeet model directory not found"))?;
            Box::new(mn_inference::ParakeetOnnxEngine::load(dir, &model_id)?)
        } else {
            Box::new(mn_inference::WhisperEngine::load(&path, &model_id)?)
        };
        let words = engine.transcribe_words(&samples, "en", 0.0)?;
        println!("transcribed {} words: {:?}", words.len(), words);
        return Ok(());
    }

    let (controller, event_rx) = AppController::bootstrap()?;
    let ui = AppWindow::new()?;
    apply_app_icon();
    let _ = slint::invoke_from_event_loop(apply_app_icon);
    controller.bind_ui(&ui, event_rx);
    {
        // Cmd+Q terminates the process without ever returning from `ui.run()`.
        let controller = std::sync::Arc::clone(&controller);
        platform::on_app_will_terminate(move || controller.shutdown());
    }
    let result = ui.run();
    controller.shutdown();
    result?;
    Ok(())
}
