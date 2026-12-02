//! Build script to package our vendored typeshed files
//! into a zip archive that can be included in the Ruff binary.
//!
//! This script should be automatically run at build time
//! whenever the script itself changes, or whenever any files
//! in `crates/ty_vendored/vendor/typeshed` change.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use ruff_python_ast::token::TokenKind;
use ruff_python_parser::{Mode, lexer, parse_module};

use path_slash::PathExt;
use zip::CompressionMethod;
use zip::result::ZipResult;
use zip::write::{SimpleFileOptions, ZipWriter};

const TYPESHED_SOURCE_DIR: &str = "vendor/typeshed";
const TY_EXTENSIONS_STUBS: &[(&str, &str)] = &[
    (
        "ty_extensions/__init__.pyi",
        "stdlib/ty_extensions/__init__.pyi",
    ),
    (
        "ty_extensions/_internal.pyi",
        "stdlib/ty_extensions/_internal.pyi",
    ),
    (
        "ty_extensions/pydantic.pyi",
        "stdlib/ty_extensions/pydantic.pyi",
    ),
];
const TYPESHED_ZIP_LOCATION: &str = "/zipped_typeshed.zip";

/// Recursively zip the contents of the entire typeshed directory and patch typeshed
/// on the fly to include the `ty_extensions` module.
///
/// This routine is adapted from a recipe at
/// <https://github.com/zip-rs/zip-old/blob/5d0f198124946b7be4e5969719a7f29f363118cd/examples/write_dir.rs>
fn write_zipped_typeshed_to(writer: File) -> ZipResult<File> {
    let mut zip = ZipWriter::new(writer);

    // Use deflated compression for WASM builds because compiling `zstd-sys` requires clang
    // [source](https://github.com/gyscos/zstd-rs/wiki/Compile-for-WASM) which complicates the build
    // by a lot. Deflated compression is slower but it shouldn't matter much for the WASM use case
    // (WASM itself is already slower than a native build for a specific platform).
    #[cfg(feature = "zstd")]
    let method = CompressionMethod::Zstd;
    #[cfg(all(not(feature = "zstd"), feature = "deflate"))]
    let method = CompressionMethod::Deflated;
    #[cfg(not(any(feature = "zstd", feature = "deflate")))]
    let method = CompressionMethod::Stored;

    let options = SimpleFileOptions::default()
        .compression_method(method)
        .unix_permissions(0o644);

    for entry in walkdir::WalkDir::new(TYPESHED_SOURCE_DIR) {
        let dir_entry = entry.unwrap();
        let absolute_path = dir_entry.path();
        let normalized_relative_path = absolute_path
            .strip_prefix(Path::new(TYPESHED_SOURCE_DIR))
            .unwrap()
            .to_slash()
            .expect("Unexpected non-utf8 typeshed path!");

        // Write file or directory explicitly
        // Some unzip tools unzip files with directory paths correctly, some do not!
        if absolute_path.is_file() {
            println!("adding file {absolute_path:?} as {normalized_relative_path:?} ...");
            let options = if normalized_relative_path.ends_with(".pyi") {
                options.compression_method(CompressionMethod::Stored)
            } else {
                options
            };
            zip.start_file(&*normalized_relative_path, options)?;
            let mut f = File::open(absolute_path)?;
            std::io::copy(&mut f, &mut zip).unwrap();

            // Patch the VERSIONS file to make `ty_extensions` available
            if normalized_relative_path == "stdlib/VERSIONS" {
                writeln!(&mut zip, "ty_extensions: 3.0-")?;
            }
        } else if !normalized_relative_path.is_empty() {
            // Only if not root! Avoids path spec / warning
            // and mapname conversion failed error on unzip
            println!("adding dir {absolute_path:?} as {normalized_relative_path:?} ...");
            zip.add_directory(normalized_relative_path, options)?;
        }
    }

    // Patch typeshed and add the stubs for the `ty_extensions` package.
    zip.add_directory("stdlib/ty_extensions/", options)?;
    for (source, destination) in TY_EXTENSIONS_STUBS {
        println!("adding file {source} as {destination} ...");
        zip.start_file(
            destination,
            options.compression_method(CompressionMethod::Stored),
        )?;
        let mut f = File::open(source)?;
        std::io::copy(&mut f, &mut zip).unwrap();
    }

    zip.finish()
}

/// Store a module-independent dictionary. For instance every comma immediately
/// following a name has the same kind, flags, gap and length.
fn index_stubs(out_dir: &Path, archive: &Path) -> ZipResult<()> {
    let mut zip = zip::ZipArchive::new(File::open(archive)?)?;
    let mut dictionary = BTreeMap::new();
    let mut shapes = String::new();
    let mut modules = BTreeMap::new();
    let mut tokens = Vec::new();
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        if !entry.name()?.ends_with(".pyi") || entry.compression() != CompressionMethod::Stored {
            continue;
        }
        let mut text = String::new();
        entry.read_to_string(&mut text)?;
        // Error recovery may reinterpret tokens. Keep malformed modules on
        // the regular lexer, which retains the state needed for recovery.
        if parse_module(&text).is_err() {
            continue;
        }
        let Some(offset) = entry.data_start() else {
            continue;
        };
        let start = tokens.len() / 2;
        let mut prev = 0;
        let mut lexer = lexer::lex(&text, Mode::Module);
        loop {
            let kind = lexer.next_token();
            let flags = lexer.current_flags().bits();
            let range = lexer.current_range();
            let gap = range.start().to_u32() - prev;
            let len = range.len().to_u32();
            prev = range.end().to_u32();
            let next = dictionary.len();
            let id = dictionary.entry((kind, flags, gap, len)).or_insert_with(|| {
                writeln!(shapes, "(TokenKind::{kind:?}, TokenFlags::from_bits_retain({flags}), {gap}, {len}),").unwrap();
                u16::try_from(next).expect("too many token shapes in bundled stubs")
            });
            tokens.extend(id.to_le_bytes());
            if kind == TokenKind::EndOfFile {
                break;
            }
        }
        modules.insert(
            entry.name()?.into_owned(),
            (offset..offset + entry.size(), start..tokens.len() / 2),
        );
    }
    std::fs::write(out_dir.join("tokens.bin"), tokens)?;
    let mut code = File::create(out_dir.join("lexicon.rs"))?;
    writeln!(
        code,
        "static SHAPES: &[(TokenKind, TokenFlags, u32, u32)] = &[{shapes}];"
    )?;
    writeln!(
        code,
        "#[allow(clippy::unreadable_literal, reason = \"generated byte and token offsets\")]"
    )?;
    writeln!(code, "static MODULES: &[(&str, LexedModule)] = &[")?;
    for (name, (source, tokens)) in modules {
        writeln!(
            code,
            "({name:?}, LexedModule {{ source: {source:?}, tokens: {tokens:?} }}),"
        )?;
    }
    writeln!(code, "];")?;
    Ok(())
}

fn main() {
    assert!(
        Path::new(TYPESHED_SOURCE_DIR).is_dir(),
        "Where is typeshed?"
    );
    let out_dir = std::env::var("OUT_DIR").unwrap();

    // N.B. Deliberately using `format!()` instead of `Path::join()` here,
    // so that we use `/` as a path separator on all platforms.
    // That enables us to load the typeshed zip at compile time in `module.rs`
    // (otherwise we'd have to dynamically determine the exact path to the typeshed zip
    // based on the default path separator for the specific platform we're on,
    // which can't be done at compile time.)
    let zipped_typeshed_location = format!("{out_dir}{TYPESHED_ZIP_LOCATION}");

    let zipped_typeshed_file = File::create(&zipped_typeshed_location).unwrap();
    write_zipped_typeshed_to(zipped_typeshed_file).unwrap();
    index_stubs(Path::new(&out_dir), Path::new(&zipped_typeshed_location)).unwrap();
}
