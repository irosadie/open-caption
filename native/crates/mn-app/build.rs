use std::path::Path;
use std::process::Command;

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");

        let output = Command::new("xcrun")
            .args(["--sdk", "macosx", "clang", "-print-resource-dir"])
            .output()
            .expect("Failed to find the Apple Clang runtime with xcrun");
        assert!(
            output.status.success(),
            "Failed to find the Apple Clang runtime with xcrun"
        );
        let resource_dir = String::from_utf8_lossy(&output.stdout);
        let runtime_dir = Path::new(resource_dir.trim()).join("lib/darwin");
        assert!(
            runtime_dir.join("libclang_rt.osx.a").is_file(),
            "Apple Clang runtime archive was not found at {}",
            runtime_dir.display()
        );
        println!("cargo:rustc-link-search=native={}", runtime_dir.display());
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    }

    let config = slint_build::CompilerConfiguration::new()
        .with_include_paths(vec!["ui".into()]);
    slint_build::compile_with_config("ui/app.slint", config)
        .expect("Failed to compile Slint UI files");
}
