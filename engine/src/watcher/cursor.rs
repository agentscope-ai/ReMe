use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{FileStamp, check_cancel, invalid};

const WINDOW: usize = 4096;
const BLOCK: usize = 64 * 1024;

fn signature(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(&bytes[bytes.len().saturating_sub(WINDOW)..]).into()
}

fn prefix(file: &mut File, offset: u64) -> io::Result<Vec<u8>> {
    let len = offset.min(WINDOW as u64);
    file.seek(SeekFrom::Start(offset - len))?;
    let mut buf = vec![0; len as usize];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

/// A caller-owned checkpoint. The signature covers up to 4 KiB before offset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileCursor {
    pub stamp: FileStamp,
    pub offset: u64,
    pub signature: [u8; 32],
}

impl FileCursor {
    pub(super) fn baseline(
        file: &mut File,
        stamp: FileStamp,
        max_line: usize,
        cancelled: &impl Fn() -> bool,
    ) -> io::Result<Self> {
        let opened = FileStamp::opened(file)?;
        if opened.identity != stamp.identity
            || opened.size < stamp.size
            || (opened.size == stamp.size && opened.mtime_ns != stamp.mtime_ns)
        {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "file replaced during baseline",
            ));
        }
        // An append after discovery belongs to the next poll, not to history.
        let mut tail = prefix(file, stamp.size)?;
        let mut offset = stamp.size;
        if !tail.is_empty() && !tail.ends_with(b"\n") {
            offset = last_boundary(file, stamp.size, max_line, cancelled)?;
            tail = prefix(file, offset)?;
        }
        Ok(Self {
            stamp,
            offset,
            signature: signature(&tail),
        })
    }

    fn matches(&self, stamp: FileStamp, bytes: &[u8]) -> bool {
        self.stamp.identity == stamp.identity
            && self.stamp.size <= stamp.size
            && (self.stamp.size < stamp.size || self.stamp.mtime_ns == stamp.mtime_ns)
            && (self.offset == 0 || bytes.last() == Some(&b'\n'))
            && self.signature == signature(bytes)
    }

    pub(super) fn previous(&self, mut file: File, max_line: usize) -> io::Result<Option<Vec<u8>>> {
        let stamp = FileStamp::opened(&file)?;
        if self.offset > stamp.size || !self.matches(stamp, &prefix(&mut file, self.offset)?) {
            return Err(invalid("file no longer matches the cursor"));
        }
        if self.offset == 0 {
            return Ok(None);
        }
        let start = last_boundary(&mut file, self.offset - 1, max_line, &|| false)?;
        file.seek(SeekFrom::Start(start))?;
        let mut line = vec![0; (self.offset - start) as usize];
        file.read_exact(&mut line)?;
        Ok(Some(line))
    }
}

// Find a complete line boundary without reading the transcript from the beginning.
fn last_boundary(
    file: &mut File,
    end: u64,
    max_line: usize,
    cancelled: &impl Fn() -> bool,
) -> io::Result<u64> {
    let floor = end.saturating_sub(max_line as u64);
    let mut pos = end;
    let mut buf = [0; BLOCK];
    while pos > floor {
        check_cancel(cancelled)?;
        let len = (pos - floor).min(BLOCK as u64) as usize;
        pos -= len as u64;
        file.seek(SeekFrom::Start(pos))?;
        file.read_exact(&mut buf[..len])?;
        if let Some(index) = memchr::memrchr(b'\n', &buf[..len]) {
            return Ok(pos + index as u64 + 1);
        }
    }
    if end >= max_line as u64 {
        return Err(invalid("JSONL record exceeds the byte limit"));
    }
    Ok(0)
}

/// Contiguous complete records from one version of a file. Bytes include
/// newlines. The source adapter owns UTF-8/JSON parsing and decides what to ack.
#[derive(Debug)]
pub struct JsonlChunk {
    path: PathBuf,
    stamp: FileStamp,
    start: u64,
    reset: bool,
    prefix_len: usize,
    buffer: Vec<u8>,
    pub(super) retry: bool,
}

impl JsonlChunk {
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn start(&self) -> u64 {
        self.start
    }
    pub fn end(&self) -> u64 {
        self.start + self.bytes().len() as u64
    }
    pub fn bytes(&self) -> &[u8] {
        &self.buffer[self.prefix_len..]
    }
    pub fn stamp(&self) -> FileStamp {
        self.stamp
    }

    /// Iterate over absolute byte ranges and complete lines, without copying.
    pub fn records(&self) -> impl Iterator<Item = (std::ops::Range<u64>, &[u8])> {
        let mut start = self.start;
        self.bytes()
            .split_inclusive(|byte| *byte == b'\n')
            .map(move |line| {
                let end = start + line.len() as u64;
                let range = start..end;
                start = end;
                (range, line)
            })
    }
    /// Discard parser state for the old contents before consuming this chunk.
    pub fn reset(&self) -> bool {
        self.reset
    }

    /// Build a durable candidate from the bytes read, never from a later file version.
    pub fn cursor_at(&self, offset: u64) -> io::Result<FileCursor> {
        if !(self.start..=self.end()).contains(&offset) {
            return Err(invalid("offset outside JSONL chunk"));
        }
        let end = self.prefix_len + (offset - self.start) as usize;
        if offset != 0 && self.buffer[end - 1] != b'\n' {
            return Err(invalid("offset must end at a complete JSONL record"));
        }
        Ok(FileCursor {
            stamp: self.stamp,
            offset,
            signature: signature(&self.buffer[..end]),
        })
    }

    pub(super) fn read(
        path: &Path,
        mut file: File,
        prior: Option<&FileCursor>,
        budget: &mut usize,
        max_line: usize,
        cancelled: &impl Fn() -> bool,
    ) -> io::Result<Self> {
        let stamp = FileStamp::opened(&file)?;
        let mut start = prior.map_or(0, |c| c.offset.min(stamp.size));
        let mut buffer = prefix(&mut file, start)?;
        let reset = prior.is_some_and(|c| !c.matches(stamp, &buffer));
        if reset {
            file.rewind()?;
            start = 0;
            buffer.clear();
        }
        let prefix_len = buffer.len();
        let limit = (stamp.size - start).min(*budget as u64) as usize;
        let mut complete = prefix_len;
        let mut block = [0; BLOCK];
        let mut retry = start + (limit as u64) < stamp.size;
        'read: while buffer.len() - prefix_len < limit {
            check_cancel(cancelled)?;
            let len = BLOCK.min(limit - (buffer.len() - prefix_len));
            *budget -= len;
            file.read_exact(&mut block[..len])?;
            let base = buffer.len();
            buffer.extend_from_slice(&block[..len]);
            for pos in memchr::memchr_iter(b'\n', &block[..len]) {
                let end = base + pos + 1;
                if end - complete > max_line {
                    retry = true;
                    break 'read;
                }
                complete = end;
            }
            if buffer.len() - complete >= max_line {
                retry = true;
                break;
            }
        }
        // Deliver a valid prefix before reporting an oversized record on the next poll.
        if complete == prefix_len && buffer.len() - complete >= max_line {
            return Err(invalid("JSONL record exceeds the byte limit"));
        }
        buffer.truncate(complete);
        Ok(Self {
            path: path.to_owned(),
            stamp,
            start,
            reset,
            prefix_len,
            buffer,
            retry,
        })
    }
}
