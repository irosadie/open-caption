fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
    }

    let config = slint_build::CompilerConfiguration::new()
        .with_include_paths(vec!["ui".into()]);
    slint_build::compile_with_config("ui/app.slint", config)
        .expect("Failed to compile Slint UI files");
}
