use std::path::PathBuf;

use anyhow::Result;
use directories::UserDirs;
use mn_core::domain::AudioDeviceDescriptor;
use slint::{
    LogicalSize, PhysicalPosition,
    winit_030::{WinitWindowAccessor, winit::window::Theme as WinitTheme},
};

use crate::ui_theme::UiThemeMode;

pub const LANGUAGE_CODES: &[&str] = &[
    "en", "id", "ja", "zh-CN", "es", "fr", "de", "ko", "ar", "auto",
];

pub fn default_notes_dir() -> Result<PathBuf> {
    if let Some(user_dirs) = UserDirs::new()
        && let Some(docs) = user_dirs.document_dir()
    {
        return Ok(docs.join("MeetingNote").join("notes"));
    }
    Ok(std::env::current_dir()?.join("notes"))
}

pub fn default_storage_dir() -> Result<PathBuf> {
    if let Some(proj_dirs) = directories::ProjectDirs::from("com", "binarydev", "meeting-note") {
        let dir = proj_dirs.data_dir().to_path_buf();
        let _ = std::fs::create_dir_all(&dir);
        return Ok(dir);
    }
    let dir = std::env::current_dir()?.join("data");
    let _ = std::fs::create_dir_all(&dir);
    Ok(dir)
}

pub fn default_config_dir() -> Result<PathBuf> {
    if let Some(proj_dirs) = directories::ProjectDirs::from("com", "binarydev", "meeting-note") {
        return Ok(proj_dirs.config_dir().to_path_buf());
    }
    Ok(std::env::current_dir()?.join("config"))
}

pub fn default_export_dir() -> Result<PathBuf> {
    if let Some(user_dirs) = UserDirs::new()
        && let Some(docs) = user_dirs.document_dir()
    {
        let dir = docs.join("MeetingNote").join("subtitles");
        let _ = std::fs::create_dir_all(&dir);
        return Ok(dir);
    }
    let dir = std::env::current_dir()?.join("subtitles");
    let _ = std::fs::create_dir_all(&dir);
    Ok(dir)
}

pub fn format_device_label(dev: &AudioDeviceDescriptor) -> String {
    if dev.is_system_capture {
        "macOS".to_string()
    } else if dev.is_loopback {
        dev.name.clone()
    } else {
        dev.name
            .strip_suffix(" Microphone")
            .unwrap_or(&dev.name)
            .to_string()
    }
}

pub fn pick_default_primary_index(
    devices: &[AudioDeviceDescriptor],
    system_capture_permitted: bool,
) -> usize {
    if system_capture_permitted {
        if let Some(idx) = devices.iter().position(|d| d.is_system_capture) {
            return idx;
        }
    }
    if let Some(idx) = devices.iter().position(|d| d.is_loopback && !d.is_system_capture) {
        return idx;
    }
    devices
        .iter()
        .position(|d| d.is_default)
        .or_else(|| {
            devices
                .iter()
                .position(|d| !d.is_system_capture && !d.is_loopback)
        })
        .unwrap_or(0)
}

pub fn pick_default_secondary_index(
    devices: &[AudioDeviceDescriptor],
    secondary_devices: &[AudioDeviceDescriptor],
    primary_idx: usize,
) -> usize {
    let Some(pri) = devices.get(primary_idx) else {
        return 0;
    };
    if pri.is_system_capture || pri.is_loopback {
        if let Some(mic_idx) = secondary_devices
            .iter()
            .position(|d| d.is_default && !d.is_loopback)
            .or_else(|| secondary_devices.iter().position(|d| !d.is_loopback))
        {
            return mic_idx + 1;
        }
    }
    0
}

pub fn parse_hex_color(hex: &str) -> slint::Color {
    let clean = hex.trim().trim_start_matches('#');
    if clean.len() == 6
        && let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&clean[0..2], 16),
            u8::from_str_radix(&clean[2..4], 16),
            u8::from_str_radix(&clean[4..6], 16),
        )
    {
        return slint::Color::from_rgb_u8(r, g, b);
    }
    slint::Color::from_rgb_u8(0x38, 0xbd, 0xf8)
}

pub fn language_code_at(index: i32) -> &'static str {
    let idx = usize::try_from(index).unwrap_or(0);
    LANGUAGE_CODES.get(idx).copied().unwrap_or("en")
}

pub fn place_caption_overlay(window: &slint::Window, main: &slint::Window, size: LogicalSize) {
    let monitor = main
        .with_winit_window(|native| native.current_monitor().or_else(|| native.primary_monitor()))
        .flatten();
    if let Some(monitor) = monitor {
        let origin = monitor.position();
        let screen = monitor.size();
        let size = size.to_physical(monitor.scale_factor() as f32);
        let bottom_inset = (88.0 * monitor.scale_factor()) as u32;
        window.set_position(PhysicalPosition::new(
            origin.x + (screen.width.saturating_sub(size.width) / 2) as i32,
            origin.y + screen.height.saturating_sub(size.height + bottom_inset) as i32,
        ));
    }
}

pub const OVERLAY_MIN_WIDTH: f64 = 360.0;
pub const OVERLAY_MAX_WIDTH: f64 = 1440.0;
pub const OVERLAY_MIN_HEIGHT: f64 = 132.0;
pub const OVERLAY_MAX_HEIGHT: f64 = 760.0;

#[derive(Debug, Clone, Copy)]
struct OverlayResizeDrag {
    start_mouse_x: f64,
    start_mouse_y: f64,
    start_x: f64,
    start_y: f64,
    start_w: f64,
    start_h: f64,
}

#[cfg(target_os = "macos")]
thread_local! {
    static OVERLAY_RESIZE_DRAG: std::cell::Cell<Option<OverlayResizeDrag>> = const { std::cell::Cell::new(None) };
}

/// Compute a resized Cocoa screen-coordinate rect (origin at bottom-left, +Y pointing up)
/// given initial frame, pointer delta `(dx, dy)`, and dragged edge/corner name.
pub fn compute_resized_cocoa_rect(
    start_x: f64,
    start_y: f64,
    start_w: f64,
    start_h: f64,
    dx: f64,
    dy: f64,
    edge: &str,
) -> (f64, f64, f64, f64) {
    let mut x = start_x;
    let mut y = start_y;
    let mut w = start_w;
    let mut h = start_h;

    let resizes_left = matches!(edge, "left" | "top-left" | "bottom-left");
    let resizes_right = matches!(edge, "right" | "top-right" | "bottom-right");
    let resizes_top = matches!(edge, "top" | "top-left" | "top-right");
    let resizes_bottom = matches!(edge, "bottom" | "bottom-left" | "bottom-right");

    if resizes_right {
        w = (start_w + dx).clamp(OVERLAY_MIN_WIDTH, OVERLAY_MAX_WIDTH);
    } else if resizes_left {
        w = (start_w - dx).clamp(OVERLAY_MIN_WIDTH, OVERLAY_MAX_WIDTH);
        x = start_x + (start_w - w);
    }

    // In Cocoa screen coordinates, +Y is UP:
    // - Dragging top edge up (+dy) grows height while bottom origin y stays anchored.
    // - Dragging bottom edge down (-dy) grows height and shifts bottom origin y downward,
    //   keeping top edge (start_y + start_h) anchored.
    if resizes_top {
        h = (start_h + dy).clamp(OVERLAY_MIN_HEIGHT, OVERLAY_MAX_HEIGHT);
    } else if resizes_bottom {
        h = (start_h - dy).clamp(OVERLAY_MIN_HEIGHT, OVERLAY_MAX_HEIGHT);
        y = start_y + (start_h - h);
    }

    (x, y, w, h)
}

#[cfg(target_os = "macos")]
fn with_ns_window<R>(
    window: &slint::Window,
    f: impl FnOnce(&objc2_app_kit::NSWindow) -> R,
) -> Option<R> {
    use objc2_app_kit::NSView;
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};

    let handle = window.window_handle();
    let Ok(handle) = handle.window_handle() else {
        return None;
    };
    let RawWindowHandle::AppKit(handle) = handle.as_raw() else {
        return None;
    };
    // The Slint window handle keeps this AppKit view alive on the UI thread.
    let view = unsafe { handle.ns_view.cast::<NSView>().as_ref() };
    let ns_win = view.window()?;
    Some(f(&ns_win))
}

#[cfg(target_os = "macos")]
pub fn set_caption_overlay_spaces(window: &slint::Window, pinned: bool) {
    use objc2_app_kit::{
        NSNormalWindowLevel, NSStatusWindowLevel, NSWindowCollectionBehavior as Behavior,
    };

    with_ns_window(window, |ns_win| {
        ns_win.setHidesOnDeactivate(false);
        ns_win.setCanHide(!pinned);

        let overlay_flags = Behavior::CanJoinAllSpaces
            | Behavior::FullScreenAuxiliary
            | Behavior::CanJoinAllApplications;
        let mut behavior = ns_win.collectionBehavior();
        behavior.set(overlay_flags, pinned);
        ns_win.setCollectionBehavior(behavior);

        let level = if pinned {
            NSStatusWindowLevel
        } else {
            NSNormalWindowLevel
        };
        ns_win.setLevel(level);
        if pinned {
            ns_win.orderFrontRegardless();
        }
    });
}

#[cfg(target_os = "macos")]
pub fn begin_caption_overlay_resize(window: &slint::Window) {
    use objc2_app_kit::NSEvent;

    with_ns_window(window, |ns_win| {
        let loc = NSEvent::mouseLocation();
        let frame = ns_win.frame();
        OVERLAY_RESIZE_DRAG.with(|cell| {
            cell.set(Some(OverlayResizeDrag {
                start_mouse_x: loc.x,
                start_mouse_y: loc.y,
                start_x: frame.origin.x,
                start_y: frame.origin.y,
                start_w: frame.size.width,
                start_h: frame.size.height,
            }));
        });
    });
}

#[cfg(target_os = "macos")]
pub fn update_caption_overlay_resize(window: &slint::Window, edge: &str) {
    use objc2_app_kit::NSEvent;
    use objc2_core_foundation::{CGPoint, CGRect, CGSize};

    let Some(drag) = OVERLAY_RESIZE_DRAG.with(|cell| cell.get()) else {
        return;
    };
    with_ns_window(window, |ns_win| {
        let loc = NSEvent::mouseLocation();
        let dx = loc.x - drag.start_mouse_x;
        let dy = loc.y - drag.start_mouse_y;
        let (x, y, w, h) = compute_resized_cocoa_rect(
            drag.start_x,
            drag.start_y,
            drag.start_w,
            drag.start_h,
            dx,
            dy,
            edge,
        );
        let rect = CGRect::new(CGPoint::new(x, y), CGSize::new(w, h));
        ns_win.setFrame_display(rect, true);
    });
}

#[cfg(target_os = "macos")]
pub fn end_caption_overlay_resize() {
    OVERLAY_RESIZE_DRAG.with(|cell| cell.set(None));
}

#[cfg(target_os = "macos")]
pub fn apply_app_icon() {
    use objc2::{AnyThread, MainThreadMarker};
    use objc2_app_kit::{NSApplication, NSImage};
    use objc2_foundation::NSData;

    const ICON_BYTES: &[u8] = include_bytes!("../assets/app-icon-macos.png");

    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let data = NSData::with_bytes(ICON_BYTES);
    let Some(image) = NSImage::initWithData(NSImage::alloc(), &data) else {
        return;
    };
    let app = NSApplication::sharedApplication(mtm);
    unsafe {
        app.setApplicationIconImage(Some(&image));
    }
}

#[cfg(not(target_os = "macos"))]
pub fn apply_app_icon() {}

#[cfg(not(target_os = "macos"))]
pub fn begin_caption_overlay_resize(_window: &slint::Window) {}

#[cfg(not(target_os = "macos"))]
pub fn update_caption_overlay_resize(_window: &slint::Window, _edge: &str) {}

#[cfg(not(target_os = "macos"))]
pub fn end_caption_overlay_resize() {}

pub fn winit_theme_for_mode(mode: UiThemeMode) -> Option<WinitTheme> {
    match mode {
        UiThemeMode::System => None,
        UiThemeMode::Light => Some(WinitTheme::Light),
        UiThemeMode::Dark => Some(WinitTheme::Dark),
    }
}

pub fn apply_winit_window_theme(
    native: &slint::winit_030::winit::window::Window,
    mode: UiThemeMode,
) {
    native.set_theme(winit_theme_for_mode(mode));
}

pub fn apply_native_window_theme(window: &slint::Window, mode: UiThemeMode) {
    window.with_winit_window(|native| {
        apply_winit_window_theme(native, mode);
    });
}

#[cfg(target_os = "macos")]
pub fn query_os_dark_mode() -> Option<bool> {
    use objc2_foundation::{NSUserDefaults, ns_string};

    let defaults = NSUserDefaults::standardUserDefaults();
    let style = defaults.stringForKey(ns_string!("AppleInterfaceStyle"));
    Some(
        style
            .map(|value| value.to_string().eq_ignore_ascii_case("dark"))
            .unwrap_or(false),
    )
}

#[cfg(not(target_os = "macos"))]
pub fn query_os_dark_mode() -> Option<bool> {
    None
}

pub fn query_window_system_is_dark(window: &slint::Window) -> Option<bool> {
    window
        .with_winit_window(|native| native.theme().map(|theme| theme == WinitTheme::Dark))
        .flatten()
        .or_else(query_os_dark_mode)
}

#[cfg(test)]
mod tests {
    use slint::winit_030::winit::window::Theme as WinitTheme;

    use crate::ui_theme::UiThemeMode;

    use super::{
        OVERLAY_MAX_HEIGHT, OVERLAY_MAX_WIDTH, OVERLAY_MIN_HEIGHT, OVERLAY_MIN_WIDTH,
        compute_resized_cocoa_rect, query_os_dark_mode, winit_theme_for_mode,
    };

    #[test]
    fn winit_theme_mapping_matches_ui_theme_mode() {
        assert_eq!(winit_theme_for_mode(UiThemeMode::System), None);
        assert_eq!(winit_theme_for_mode(UiThemeMode::Light), Some(WinitTheme::Light));
        assert_eq!(winit_theme_for_mode(UiThemeMode::Dark), Some(WinitTheme::Dark));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_os_dark_mode_query_returns_concrete_value() {
        assert!(query_os_dark_mode().is_some());
    }

    #[test]
    fn resize_bottom_right_keeps_top_left_anchored() {
        // Cocoa frame: origin (100, 200), size 680x192 -> top edge at y=392.
        // Dragging right +120 and down -60 (in Cocoa +Y is up).
        let (x, y, w, h) = compute_resized_cocoa_rect(100.0, 200.0, 680.0, 192.0, 120.0, -60.0, "bottom-right");
        assert_eq!(x, 100.0);
        assert_eq!(w, 800.0);
        assert_eq!(h, 252.0);
        assert_eq!(y + h, 392.0); // top edge stays fixed
    }

    #[test]
    fn resize_top_left_keeps_bottom_right_anchored_and_clamps() {
        // Dragging left edge far right should clamp to min width while keeping right edge fixed.
        let (x, y, w, h) = compute_resized_cocoa_rect(100.0, 200.0, 680.0, 192.0, 500.0, 80.0, "top-left");
        assert_eq!(w, OVERLAY_MIN_WIDTH);
        assert_eq!(x + w, 780.0); // right edge stays fixed
        assert_eq!(y, 200.0); // bottom edge stays fixed
        assert_eq!(h, 272.0);

        // Extreme growth clamps to max bounds.
        let (_, _, max_w, max_h) = compute_resized_cocoa_rect(100.0, 200.0, 680.0, 192.0, 2000.0, -2000.0, "bottom-right");
        assert_eq!(max_w, OVERLAY_MAX_WIDTH);
        assert_eq!(max_h, OVERLAY_MAX_HEIGHT);
        let (_, _, min_w, min_h) = compute_resized_cocoa_rect(100.0, 200.0, 680.0, 192.0, -2000.0, 2000.0, "bottom-right");
        assert_eq!(min_w, OVERLAY_MIN_WIDTH);
        assert_eq!(min_h, OVERLAY_MIN_HEIGHT);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn embedded_macos_icon_decodes_as_nsimage() {
        use objc2::AnyThread;
        use objc2_app_kit::NSImage;
        use objc2_foundation::NSData;

        const ICON_BYTES: &[u8] = include_bytes!("../assets/app-icon-macos.png");
        let data = NSData::with_bytes(ICON_BYTES);
        let image = NSImage::initWithData(NSImage::alloc(), &data);
        assert!(image.is_some(), "embedded app-icon-macos.png should decode as NSImage");
    }
}

/// Run `handler` on the main thread right before macOS terminates the app (Cmd+Q, Dock, logout).
#[cfg(target_os = "macos")]
pub fn on_app_will_terminate(handler: impl Fn() + 'static) {
    use objc2_foundation::{NSNotification, NSNotificationCenter, ns_string};

    let block = block2::RcBlock::new(move |_: std::ptr::NonNull<NSNotification>| handler());
    let observer = unsafe {
        NSNotificationCenter::defaultCenter().addObserverForName_object_queue_usingBlock(
            Some(ns_string!("NSApplicationWillTerminateNotification")),
            None,
            None,
            &block,
        )
    };
    // The observer lives as long as the process.
    std::mem::forget(observer);
}

#[cfg(not(target_os = "macos"))]
pub fn on_app_will_terminate(_handler: impl Fn() + 'static) {}
