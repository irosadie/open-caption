use std::path::PathBuf;
use std::sync::OnceLock;

use anyhow::Result;
use ort::environment::Environment;

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

#[cfg(target_os = "macos")]
const RUNTIME_LIBRARY: &str = "libonnxruntime.dylib";
#[cfg(target_os = "windows")]
const RUNTIME_LIBRARY: &str = "onnxruntime.dll";
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
const RUNTIME_LIBRARY: &str = "libonnxruntime.so";

/// `ORT_DYLIB_PATH` wins; otherwise only the copy shipped with the app is used. Searching the
/// system path would pick up the outdated `onnxruntime.dll` that Windows keeps in System32.
fn find_runtime_library() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from)
        && path.is_file()
    {
        return Some(path);
    }

    let executable = std::env::current_exe().ok()?;
    let directory = executable.parent()?;
    // `Contents/Frameworks` in a macOS app bundle, else next to the executable.
    [
        directory.parent()?.join("Frameworks").join(RUNTIME_LIBRARY),
        directory.join(RUNTIME_LIBRARY),
    ]
    .into_iter()
    .find(|path| path.is_file())
}

fn initialize_ort() -> std::result::Result<Environment, String> {
    let library = find_runtime_library().ok_or_else(|| {
        format!("{RUNTIME_LIBRARY} is missing next to the app (or set ORT_DYLIB_PATH)")
    })?;
    ort::init_from(library)
        .map_err(|e| format!("Failed to load ONNX Runtime library: {e}"))?
        .build()
        .map_err(|e| format!("Failed to initialize ONNX Runtime: {e}"))
}

/// Load the runtime now, to verify that a packaged app can find it.
pub fn check_onnx_runtime() -> Result<()> {
    shared_ort_env().map(|_| ())
}

pub(crate) fn shared_ort_env() -> Result<&'static Environment> {
    let res = ORT_ENV.get_or_init(initialize_ort);
    res.as_ref().map_err(|msg| anyhow::anyhow!("{msg}"))
}
