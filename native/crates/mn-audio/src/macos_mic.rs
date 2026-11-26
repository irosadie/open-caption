use std::sync::Arc;

use anyhow::{anyhow, Result};
use block2::RcBlock;
use objc2::msg_send;
use objc2::runtime::{AnyClass, Bool};
use objc2_foundation::{ns_string, NSBundle, NSString};
use parking_lot::Mutex;

#[link(name = "AVFoundation", kind = "framework")]
unsafe extern "C" {
    static AVMediaTypeAudio: *const NSString;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicrophonePermissionState {
    Granted,
    NotDetermined,
    Denied,
    Restricted,
    MissingUsageDescription,
}

fn audio_media_type() -> &'static NSString {
    let ptr = unsafe { AVMediaTypeAudio };
    if ptr.is_null() {
        ns_string!("soun")
    } else {
        unsafe { &*ptr }
    }
}

fn has_bundle_mic_usage_description() -> bool {
    let bundle = NSBundle::mainBundle();
    // Unbundled CLI executions inherit TCC attribution from the responsible host app.
    if bundle.bundleIdentifier().is_none() {
        return true;
    }
    bundle
        .objectForInfoDictionaryKey(ns_string!("NSMicrophoneUsageDescription"))
        .and_then(|value| value.downcast::<NSString>().ok())
        .is_some_and(|desc| !desc.to_string().trim().is_empty())
}

pub fn microphone_permission_state() -> MicrophonePermissionState {
    if !has_bundle_mic_usage_description() {
        return MicrophonePermissionState::MissingUsageDescription;
    }
    let Some(av_capture_device) = AnyClass::get(c"AVCaptureDevice") else {
        return MicrophonePermissionState::Granted;
    };
    let media_type = audio_media_type();
    let status: isize =
        unsafe { msg_send![av_capture_device, authorizationStatusForMediaType: media_type] };
    match status {
        0 => MicrophonePermissionState::NotDetermined,
        1 => MicrophonePermissionState::Restricted,
        2 => MicrophonePermissionState::Denied,
        3 => MicrophonePermissionState::Granted,
        _ => MicrophonePermissionState::Granted,
    }
}

pub fn ensure_microphone_permission_for_stream() -> Result<()> {
    match microphone_permission_state() {
        MicrophonePermissionState::Granted | MicrophonePermissionState::NotDetermined => Ok(()),
        MicrophonePermissionState::MissingUsageDescription => Err(anyhow!(
            "App bundle is missing NSMicrophoneUsageDescription in Info.plist; macOS blocked microphone access."
        )),
        MicrophonePermissionState::Denied | MicrophonePermissionState::Restricted => Err(anyhow!(
            "Microphone permission is denied. Enable Open Caption in System Settings → Privacy & Security → Microphone."
        )),
    }
}

pub fn request_microphone_permission(on_done: Box<dyn FnOnce(bool) + Send>) {
    match microphone_permission_state() {
        MicrophonePermissionState::Granted => {
            on_done(true);
            return;
        }
        MicrophonePermissionState::MissingUsageDescription
        | MicrophonePermissionState::Denied
        | MicrophonePermissionState::Restricted => {
            on_done(false);
            return;
        }
        MicrophonePermissionState::NotDetermined => {}
    }

    let Some(av_capture_device) = AnyClass::get(c"AVCaptureDevice") else {
        on_done(true);
        return;
    };
    let callback = Arc::new(Mutex::new(Some(on_done)));
    let block = RcBlock::new(move |granted: Bool| {
        if let Some(cb) = callback.lock().take() {
            cb(granted.as_bool());
        }
    });
    let media_type = audio_media_type();
    let _: () = unsafe {
        msg_send![
            av_capture_device,
            requestAccessForMediaType: media_type,
            completionHandler: &*block
        ]
    };
}

#[cfg(test)]
mod tests {
    use super::{microphone_permission_state, MicrophonePermissionState};

    #[test]
    fn unbundled_test_process_reports_concrete_permission_state() {
        let state = microphone_permission_state();
        assert_ne!(state, MicrophonePermissionState::MissingUsageDescription);
    }
}
