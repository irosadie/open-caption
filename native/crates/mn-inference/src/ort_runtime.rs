use std::sync::OnceLock;

use anyhow::Result;
use ort::environment::Environment;

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

pub(crate) fn shared_ort_env() -> Result<&'static Environment> {
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .build()
            .map_err(|e| format!("Failed to initialize ONNX Runtime: {e}"))
    });
    res.as_ref().map_err(|msg| anyhow::anyhow!("{msg}"))
}
