use std::sync::OnceLock;

use anyhow::Result;
use ort::environment::Environment;

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn initialize_ort() -> std::result::Result<Environment, String> {
    // Keep ORT in its own dylib: CTranslate2 statically links SentencePiece/protobuf,
    // and combining both protobuf builds in the app binary crashes during ONNX loading.
    let runtime_path = std::env::var_os("ORT_DYLIB_PATH")
        .map(std::path::PathBuf::from)
        .filter(|path| path.is_file())
        .or_else(|| {
            let executable = std::env::current_exe().ok()?;
            let executable_dir = executable.parent()?;
            let framework_path = executable_dir
                .parent()?
                .join("Frameworks")
                .join("libonnxruntime.dylib");
            if framework_path.is_file() {
                return Some(framework_path);
            }

            let adjacent_path = executable_dir.join("libonnxruntime.dylib");
            adjacent_path.is_file().then_some(adjacent_path)
        })
        .ok_or_else(|| {
            "libonnxruntime.dylib is missing from the app bundle (Contents/Frameworks)".to_string()
        })?;

    ort::init_from(runtime_path)
        .map_err(|e| format!("Failed to load ONNX Runtime library: {e}"))?
        .build()
        .map_err(|e| format!("Failed to initialize ONNX Runtime: {e}"))
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn initialize_ort() -> std::result::Result<Environment, String> {
    ort::init()
        .build()
        .map_err(|e| format!("Failed to initialize ONNX Runtime: {e}"))
}

pub(crate) fn shared_ort_env() -> Result<&'static Environment> {
    let res = ORT_ENV.get_or_init(initialize_ort);
    res.as_ref().map_err(|msg| anyhow::anyhow!("{msg}"))
}
