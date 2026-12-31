mod parse;

use std::io::{self, Write};
use std::path::Path;
use std::sync::Mutex;

use cap_tempfile::{TempFile, cap_std::fs::Dir};
use parse::{Edit, Hunk};
use same_file::Handle;

use super::{invalid, read_file, workspace};

const MAX_TEXT: usize = 8 * 1024 * 1024;
static WRITER: Mutex<()> = Mutex::new(());

/// Apply ordered changes to UTF-8 files. On failure, earlier successful edits remain on disk.
pub fn apply_patch(root: &Path, patch: &str) -> io::Result<String> {
    if patch.len() > MAX_TEXT {
        return Err(invalid("patch exceeds 8 MiB"));
    }
    let edits = parse::parse(patch)?;
    let dir = workspace(root)?;
    let _writer = WRITER.lock().unwrap_or_else(|err| err.into_inner());
    let mut summary = String::new();
    for (path, edit) in edits {
        let change = execute(&dir, path, edit).map_err(|err| {
            io::Error::new(err.kind(), format!("{}: {err}\n{summary}", path.display()))
        })?;
        summary.push_str(&change);
        summary.push('\n');
    }
    Ok(summary)
}

fn file_metadata(
    dir: &Dir,
    path: &Path,
) -> io::Result<Option<cap_tempfile::cap_std::fs::Metadata>> {
    match dir.symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Ok(Some(meta)),
        Ok(_) => Err(invalid(format!(
            "expected a regular file: {}",
            path.display()
        ))),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err),
    }
}

fn execute(dir: &Dir, source: &Path, edit: Edit<'_>) -> io::Result<String> {
    let metadata = file_metadata(dir, source)?;
    let (status, target, text) = match edit {
        Edit::Delete => {
            dir.remove_file(source)?;
            return Ok(format!("D {}", source.display()));
        }
        Edit::Add(text) => ('A', source, text),
        Edit::Update { destination, hunks } => {
            let bytes = read_file(dir, source, MAX_TEXT)?;
            let original = std::str::from_utf8(&bytes).map_err(invalid_utf8)?;
            (
                'M',
                destination.unwrap_or(source),
                update(original, &hunks)?,
            )
        }
    };
    if text.len() > MAX_TEXT {
        return Err(invalid("updated file exceeds 8 MiB"));
    }
    if target != source {
        file_metadata(dir, target)?;
    }
    let parent = target
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    dir.create_dir_all(parent)?;
    let parent = dir.open_dir(parent)?;
    let name = target
        .file_name()
        .ok_or_else(|| invalid("missing file name"))?;
    let mut temp = TempFile::new(&parent)?;
    if let Some(meta) = metadata {
        temp.as_file().set_permissions(meta.permissions())?;
    }
    temp.write_all(text.as_bytes())?;
    // A case-only rename or a directory alias may refer to the same directory entry.
    let moving = if source == target {
        None
    } else {
        Some((
            Handle::from_file(dir.open(source)?.into_std())?,
            Handle::from_file(temp.as_file().try_clone()?.into_std())?,
        ))
    };
    temp.replace(name)?;
    if let Some((original, installed)) = moving {
        remove_move_source(dir, source, original, installed).map_err(|err| {
            io::Error::new(
                err.kind(),
                format!(
                    "wrote {}, could not clean up source: {err}",
                    target.display()
                ),
            )
        })?;
    }
    Ok(format!("{status} {}", target.display()))
}

fn remove_move_source(
    dir: &Dir,
    source: &Path,
    original: Handle,
    installed: Handle,
) -> io::Result<()> {
    let current = match dir.open(source) {
        Ok(file) => Handle::from_file(file.into_std())?,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };
    if current == installed {
        Ok(())
    } else if current == original {
        dir.remove_file(source)
    } else {
        Err(invalid("source was replaced during move"))
    }
}

fn invalid_utf8(err: std::str::Utf8Error) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, err)
}

fn line_text(line: &str) -> &str {
    line.trim_end_matches(['\r', '\n'])
}

fn source_lines(mut text: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        if text.is_empty() {
            return None;
        }
        let bytes = text.as_bytes();
        let end = memchr::memchr2(b'\r', b'\n', bytes).map_or(bytes.len(), |at| {
            at + 1 + usize::from(bytes[at..].starts_with(b"\r\n"))
        });
        let (line, rest) = text.split_at(end);
        text = rest;
        Some(line)
    })
}

fn locate(source: &[&str], needle: &[&str], start: usize, end: bool) -> io::Result<usize> {
    if needle.is_empty() {
        return Ok(source.len());
    }
    let start = if end {
        source.len().saturating_sub(needle.len()).max(start)
    } else {
        start
    };
    let comparisons: [fn(&str, &str) -> bool; 4] = [
        str::eq,
        |left, right| left.trim_end() == right.trim_end(),
        |left, right| left.trim() == right.trim(),
        |left, right| {
            left.trim()
                .chars()
                .map(plain)
                .eq(right.trim().chars().map(plain))
        },
    ];
    for matches in comparisons {
        if let Some(offset) = source[start..].windows(needle.len()).position(|window| {
            window
                .iter()
                .zip(needle)
                .all(|(line, wanted)| matches(line_text(line), wanted))
        }) {
            return Ok(start + offset);
        }
    }
    Err(invalid(format!(
        "could not find patch context starting with {:?}",
        needle[0]
    )))
}

fn plain(character: char) -> char {
    match character {
        '‐'..='―' | '−' => '-',
        '‘'..='‛' => '\'',
        '“'..='‟' => '"',
        c if c.is_whitespace() && c != '\t' => ' ',
        other => other,
    }
}

fn update(original: &str, hunks: &[Hunk]) -> io::Result<String> {
    let mut result = String::new();
    let body = original
        .strip_prefix('\u{feff}')
        .inspect(|_| result.push('\u{feff}'))
        .unwrap_or(original);
    let source: Vec<_> = source_lines(body).collect();
    let ending = source
        .first()
        .map(|line| &line[line_text(line).len()..])
        .filter(|s| !s.is_empty())
        .unwrap_or("\n");
    let mut cursor = 0;
    for hunk in hunks {
        let mut start = cursor;
        if let Some(anchor) = hunk.anchor.as_deref() {
            start = locate(&source, &[anchor], start, false)? + 1;
        }
        let old: Vec<_> = hunk
            .lines
            .iter()
            .filter(|(kind, _)| *kind != '+')
            .map(|(_, text)| text.as_str())
            .collect();
        let at = locate(&source, &old, start, hunk.end)?;
        result.extend(source[cursor..at].iter().copied());
        cursor = at;
        for (kind, text) in &hunk.lines {
            match kind {
                '+' => {
                    if !result.is_empty() && result != "\u{feff}" && !result.ends_with(['\r', '\n'])
                    {
                        result.push_str(ending);
                    }
                    result.push_str(text);
                    result.push_str(ending);
                }
                ' ' => {
                    result.push_str(source[cursor]);
                    cursor += 1;
                }
                _ => cursor += 1,
            }
        }
    }
    result.extend(source[cursor..].iter().copied());
    if !result.is_empty() && result != "\u{feff}" && !result.ends_with(['\r', '\n']) {
        result.push_str(ending);
    }
    Ok(result)
}

/// A validated edit whose contents can be applied to any storage backend.
pub struct FileEdit {
    pub path: String,
    pub destination: Option<String>,
    pub kind: &'static str,
    added: String,
    hunks: Vec<Hunk>,
}

impl FileEdit {
    pub fn render(&self, original: &str) -> io::Result<String> {
        let output = match self.kind {
            "add" => self.added.clone(),
            "update" => update(original, &self.hunks)?,
            _ => return Err(invalid("delete has no output")),
        };
        if output.len() > MAX_TEXT {
            return Err(invalid("updated file exceeds 8 MiB"));
        }
        Ok(output)
    }
}

pub fn parse_patch(text: &str) -> io::Result<Vec<FileEdit>> {
    if text.len() > MAX_TEXT {
        return Err(invalid("patch exceeds 8 MiB"));
    }
    parse::parse(text)?
        .into_iter()
        .map(|(path, edit)| {
            let (kind, destination, added, hunks) = match edit {
                Edit::Delete => ("delete", None, String::new(), Vec::new()),
                Edit::Add(text) => ("add", None, text, Vec::new()),
                Edit::Update { destination, hunks } => (
                    "update",
                    destination.map(|p| p.to_string_lossy().into_owned()),
                    String::new(),
                    hunks,
                ),
            };
            Ok(FileEdit {
                path: path.to_string_lossy().into_owned(),
                destination,
                kind,
                added,
                hunks,
            })
        })
        .collect()
}
