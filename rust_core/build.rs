//! Stamps the crate with a digest of its own sources, so `photontest doctor` can tell exactly whether the installed
//! core was built from this checkout. `photontest.doctor.rust_source_digest` computes the same value in Python: keep
//! the two in step.
//!
//! Digest: FNV-1a 64-bit, lower-case hex. Input, for each of `src/**/*.rs`, `Cargo.toml`, `Cargo.lock` and `build.rs`
//! in sorted order of the POSIX path relative to this folder: the path, a NUL byte, the content with CRLF as LF, a
//! NUL byte. No timestamps or absolute paths.

use std::{env, fs, path::Path};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn feed(hash: &mut u64, bytes: impl IntoIterator<Item = u8>) {
    for byte in bytes {
        *hash = (*hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME);
    }
}

fn rust_files(dir: &Path, relative: &str, files: &mut Vec<String>) {
    for entry in fs::read_dir(dir).expect("read a source folder") {
        let path = entry.expect("read a source folder entry").path();
        let name = path.file_name().and_then(|name| name.to_str()).expect("a UTF-8 source file name");
        let child = format!("{relative}/{name}");
        if path.is_dir() {
            rust_files(&path, &child, files);
        } else if path.is_file() && name.ends_with(".rs") {
            files.push(child);
        }
    }
}

fn main() {
    for path in ["src", "Cargo.toml", "Cargo.lock", "build.rs"] {
        println!("cargo:rerun-if-changed={path}");
    }
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let root = Path::new(&manifest_dir);
    let mut files = Vec::new();
    rust_files(&root.join("src"), "src", &mut files);
    for name in ["Cargo.toml", "Cargo.lock", "build.rs"] {
        if root.join(name).is_file() {
            files.push(name.to_string());
        }
    }
    files.sort();

    let mut hash = FNV_OFFSET;
    for file in &files {
        let content = fs::read(root.join(file)).expect("read a source file");
        feed(&mut hash, file.bytes());
        feed(&mut hash, [0]);
        let is_crlf_cr = |at: usize| content[at] == b'\r' && content.get(at + 1) == Some(&b'\n');
        feed(&mut hash, (0..content.len()).filter(|&at| !is_crlf_cr(at)).map(|at| content[at]));
        feed(&mut hash, [0]);
    }
    println!("cargo:rustc-env=PHOTON_RUST_SOURCE_DIGEST={hash:016x}");
}
