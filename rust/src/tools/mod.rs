//! Workspace patches and in-memory image previews.
mod image;
mod patch;

use std::io::{self, Read};
use std::path::{Component, Path};

use cap_tempfile::cap_std::{ambient_authority, fs::Dir};

pub use image::{ImageDetail, ImagePreview, view_image_bytes};
pub use patch::{FileEdit, apply_patch, parse_patch};

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn workspace(root: &Path) -> io::Result<Dir> {
    Dir::open_ambient_dir(root, ambient_authority())
}

fn relative(path: &Path) -> io::Result<&Path> {
    if path.file_name().is_none()
        || path.starts_with("~")
        || path
            .components()
            .any(|part| !matches!(part, Component::Normal(_) | Component::CurDir))
    {
        return Err(invalid(format!(
            "expected a workspace-relative file path: {}",
            path.display()
        )));
    }
    Ok(path)
}

fn read_file(dir: &Dir, path: &Path, limit: usize) -> io::Result<Vec<u8>> {
    let metadata = dir.metadata(path)?;
    if !metadata.is_file() || metadata.len() > limit as u64 {
        return Err(invalid(format!(
            "expected a regular file of at most {limit} bytes: {}",
            path.display()
        )));
    }
    let mut bytes = Vec::new();
    dir.open(path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(invalid(format!(
            "file exceeds {limit} bytes: {}",
            path.display()
        )));
    }
    Ok(bytes)
}
