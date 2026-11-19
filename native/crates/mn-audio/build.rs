use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let mut candidate_dirs: Vec<PathBuf> = vec![
        PathBuf::from("/Library/Developer/CommandLineTools/usr/lib/swift/macosx"),
        PathBuf::from("/usr/lib/swift"),
    ];

    if let Ok(output) = Command::new("xcode-select").arg("-p").output() {
        if output.status.success() {
            let dev_dir = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !dev_dir.is_empty() {
                let base = Path::new(&dev_dir);
                candidate_dirs.push(base.join("usr/lib/swift/macosx"));
                candidate_dirs.push(
                    base.join("Toolchains/XcodeDefault.xctoolchain/usr/lib/swift/macosx"),
                );
            }
        }
    }

    let mut emitted = std::collections::HashSet::new();
    for dir in candidate_dirs {
        if dir.is_dir() && emitted.insert(dir.clone()) {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
    }

    println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");
}
