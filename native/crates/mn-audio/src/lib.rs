pub mod cpal_input;
pub mod device;
pub mod resampler;

#[cfg(target_os = "macos")]
pub mod macos_mic;
#[cfg(target_os = "macos")]
pub mod macos_sck;

use std::sync::Arc;

use anyhow::Result;
use cpal::Stream;
use mn_core::domain::{AudioDeviceDescriptor, ChannelRole};
use mn_core::ports::{AudioCapturePort, AudioFrameCallback};
use parking_lot::Mutex;

use crate::cpal_input::{open_cpal_stream, SharedFrameCallback};
use crate::device::{list_all_devices, MACOS_SCK_DEVICE_ID};

#[cfg(not(target_os = "macos"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicrophonePermissionState {
    Granted,
    NotDetermined,
    Denied,
    Restricted,
    MissingUsageDescription,
}

#[cfg(target_os = "macos")]
pub use crate::macos_mic::{
    microphone_permission_state, request_microphone_permission, MicrophonePermissionState,
};

#[cfg(not(target_os = "macos"))]
pub fn microphone_permission_state() -> MicrophonePermissionState {
    MicrophonePermissionState::Granted
}

#[cfg(not(target_os = "macos"))]
pub fn request_microphone_permission(on_done: Box<dyn FnOnce(bool) + Send>) {
    on_done(true);
}

pub fn has_system_audio_permission() -> bool {
    #[cfg(target_os = "macos")]
    {
        macos_sck::has_screen_capture_permission()
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

pub fn request_system_audio_permission() -> bool {
    #[cfg(target_os = "macos")]
    {
        macos_sck::request_screen_capture_permission()
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

pub struct NativeAudioCapture {
    primary_cpal: Option<Stream>,
    secondary_cpal: Option<Stream>,
    mic_check_cpal: Option<Stream>,
    #[cfg(target_os = "macos")]
    sck_stream: Option<macos_sck::ScreenCaptureAudioStream>,
}

impl NativeAudioCapture {
    pub fn new() -> Self {
        Self {
            primary_cpal: None,
            secondary_cpal: None,
            mic_check_cpal: None,
            #[cfg(target_os = "macos")]
            sck_stream: None,
        }
    }

    pub fn start_mic_check(
        &mut self,
        device_id: Option<&str>,
        on_frame: AudioFrameCallback,
    ) -> Result<()> {
        self.stop_mic_check();

        #[cfg(target_os = "macos")]
        if device_id == Some(MACOS_SCK_DEVICE_ID) {
            return Err(anyhow::anyhow!(
                "ScreenCaptureKit adalah audio sistem, pilih perangkat mikrofon."
            ));
        }

        let shared_cb: SharedFrameCallback = Arc::new(Mutex::new(on_frame));
        let stream = open_cpal_stream(device_id, ChannelRole::Mic, shared_cb)?;
        self.mic_check_cpal = Some(stream);
        Ok(())
    }

    pub fn stop_mic_check(&mut self) {
        self.mic_check_cpal.take();
    }
}

impl Default for NativeAudioCapture {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioCapturePort for NativeAudioCapture {
    fn list_devices(&self) -> Result<Vec<AudioDeviceDescriptor>> {
        list_all_devices()
    }

    fn start(
        &mut self,
        primary_device_id: Option<&str>,
        secondary_device_id: Option<&str>,
        on_frame: AudioFrameCallback,
    ) -> Result<()> {
        self.stop();
        let result = self.open_streams(primary_device_id, secondary_device_id, on_frame);
        if result.is_err() {
            // Don't leave the first stream capturing when the second one failed to open.
            self.stop();
        }
        result
    }

    fn stop(&mut self) {
        self.primary_cpal.take();
        self.secondary_cpal.take();
        self.mic_check_cpal.take();
        #[cfg(target_os = "macos")]
        if let Some(sck) = self.sck_stream.take() {
            sck.stop();
        }
    }
}

impl NativeAudioCapture {
    fn open_streams(
        &mut self,
        primary_device_id: Option<&str>,
        secondary_device_id: Option<&str>,
        on_frame: AudioFrameCallback,
    ) -> Result<()> {
        let shared_cb: SharedFrameCallback = Arc::new(Mutex::new(on_frame));
        let dual = secondary_device_id
            .is_some_and(|sec| primary_device_id.is_none_or(|pri| pri != sec));
        let primary_role = if dual {
            ChannelRole::Loopback
        } else {
            ChannelRole::Mixed
        };

        #[cfg(target_os = "macos")]
        if primary_device_id == Some(MACOS_SCK_DEVICE_ID) {
            let sck = macos_sck::ScreenCaptureAudioStream::start(primary_role, shared_cb.clone())?;
            self.sck_stream = Some(sck);
        } else {
            self.primary_cpal = Some(open_cpal_stream(
                primary_device_id,
                primary_role,
                shared_cb.clone(),
            )?);
        }

        #[cfg(not(target_os = "macos"))]
        {
            let _ = MACOS_SCK_DEVICE_ID;
            self.primary_cpal = Some(open_cpal_stream(
                primary_device_id,
                primary_role,
                shared_cb.clone(),
            )?);
        }

        if dual && let Some(sec_id) = secondary_device_id {
            self.secondary_cpal = Some(open_cpal_stream(Some(sec_id), ChannelRole::Mic, shared_cb)?);
        }

        Ok(())
    }
}
