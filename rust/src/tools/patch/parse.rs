use std::{io, path::Path};

use super::super::{invalid, relative};

pub(super) enum Edit<'a> {
    Add(String),
    Delete,
    Update {
        destination: Option<&'a Path>,
        hunks: Vec<Hunk>,
    },
}

pub struct Hunk {
    pub anchor: Option<String>,
    pub lines: Vec<(char, String)>,
    pub end: bool,
}

fn path_after<'a>(line: &'a str, prefix: &str) -> io::Result<&'a Path> {
    let name = line
        .strip_prefix(prefix)
        .ok_or_else(|| invalid(format!("unexpected patch header: {line}")))?;
    relative(Path::new(name.trim()))
}

pub(super) fn parse(patch: &str) -> io::Result<Vec<(&Path, Edit<'_>)>> {
    let lines: Vec<_> = patch.trim().lines().collect();
    let [begin, body @ .., end] = lines.as_slice() else {
        return Err(invalid("missing patch markers"));
    };
    if begin.trim() != "*** Begin Patch" || end.trim() != "*** End Patch" || body.is_empty() {
        return Err(invalid(
            "expected a nonempty *** Begin Patch / *** End Patch block",
        ));
    }
    let mut edits = Vec::new();
    let mut body = body;
    while let Some((header, rest)) = body.split_first() {
        let header = header.trim();
        let boundary = rest
            .iter()
            .position(|s| {
                let header = *s;
                header.starts_with("*** ")
                    && !header.starts_with("*** Move to:")
                    && header.trim_end() != "*** End of File"
            })
            .unwrap_or(rest.len());
        let (mut content, next) = rest.split_at(boundary);
        let entry = if header.starts_with("*** Add File:") {
            let path = path_after(header, "*** Add File:")?;
            let mut text = String::new();
            for line in content {
                text.push_str(
                    line.strip_prefix('+')
                        .ok_or_else(|| invalid("added lines must begin with +"))?,
                );
                text.push('\n');
            }
            (path, Edit::Add(text))
        } else if header.starts_with("*** Delete File:") && content.is_empty() {
            (path_after(header, "*** Delete File:")?, Edit::Delete)
        } else {
            let path = path_after(header, "*** Update File:")?;
            let destination = if let Some((line, rest)) = content.split_first()
                && line.starts_with("*** Move to:")
            {
                content = rest;
                Some(path_after(line, "*** Move to:")?)
            } else {
                None
            };
            (
                path,
                Edit::Update {
                    destination,
                    hunks: hunks(content)?,
                },
            )
        };
        edits.push(entry);
        body = next;
    }
    Ok(edits)
}

fn hunks(mut content: &[&str]) -> io::Result<Vec<Hunk>> {
    let mut result = Vec::new();
    while let Some((&first, rest)) = content.split_first() {
        let anchor = if first.trim_end() == "@@" {
            content = rest;
            None
        } else if let Some(anchor) = first.strip_prefix("@@ ") {
            content = rest;
            Some(anchor.to_owned())
        } else if result.is_empty() {
            None
        } else {
            return Err(invalid(format!("expected @@ before {first:?}")));
        };
        let mut lines = Vec::new();
        let mut end = false;
        while let Some((&line, rest)) = content.split_first() {
            if line.starts_with("@@") {
                break;
            }
            content = rest;
            if line.trim_end() == "*** End of File" {
                end = true;
                break;
            }
            if line.is_empty() {
                lines.push((' ', String::new()));
            } else {
                let (kind, text) = line
                    .split_at_checked(1)
                    .ok_or_else(|| invalid("missing hunk line prefix"))?;
                if !matches!(kind, "+" | "-" | " ") {
                    return Err(invalid(format!("unexpected hunk line: {line}")));
                }
                lines.push((kind.as_bytes()[0] as char, text.to_owned()));
            }
        }
        if lines.is_empty() {
            return Err(invalid("empty update hunk"));
        }
        result.push(Hunk { anchor, lines, end });
    }
    if result.is_empty() {
        return Err(invalid("empty file update"));
    }
    Ok(result)
}
