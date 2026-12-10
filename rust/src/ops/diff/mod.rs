//! Two bounded UTF-8 inputs, unified diff formatting and difference status.

use crate::{
    api::{config::*, *},
    runtime::{
        MemoryLease, OwnedBytes,
        operation::{OperationContext, Operator},
    },
};
use similar::{DiffTag, TextDiff};
use std::collections::VecDeque;
enum Piece {
    Text(Vec<u8>),
    Line {
        side: usize,
        index: usize,
        prefix: u8,
    },
}
struct Diff {
    configuration: RemeDiffConfig,
    inputs: [OwnedBytes; 2],
    ended: [bool; 2],
    lines: [Vec<(usize, usize)>; 2],
    line_count: usize,
    schedule: VecDeque<Piece>,
    status: i32,
    _workspace: Option<MemoryLease>,
}
pub(crate) fn create(
    configuration: RemeDiffConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.labels.len() != 2
        || configuration
            .labels
            .iter()
            .any(|l| l.len() > 4096 || l.contains(['\n', '\r']))
    {
        return Err(RemeError::config(
            "diff requires two bounded single-line labels",
        ));
    }
    if configuration.context > context.limits.max_diff_lines {
        return Err(RemeError::limit("diff context"));
    }
    Ok(Box::new(Diff {
        configuration,
        inputs: [
            OwnedBytes::empty(&context.memory)?,
            OwnedBytes::empty(&context.memory)?,
        ],
        ended: [false; 2],
        lines: [vec![], vec![]],
        line_count: 0,
        schedule: VecDeque::new(),
        status: 0,
        _workspace: None,
    }))
}
fn range(start: usize, length: usize) -> String {
    if length == 1 {
        (start + 1).to_string()
    } else {
        format!("{},{}", if length == 0 { start } else { start + 1 }, length)
    }
}
impl Operator for Diff {
    fn wants(&self) -> Option<usize> {
        self.ended.iter().position(|ended| !*ended)
    }
    fn feed_input(
        &mut self,
        index: usize,
        bytes: &[u8],
        context: &mut OperationContext,
    ) -> RemeResult<usize> {
        if self.wants() != Some(index) {
            return Err(RemeError::state("invalid diff input order"));
        }
        let total = self.inputs[0].bytes.len() + self.inputs[1].bytes.len();
        if total
            .checked_add(bytes.len())
            .is_none_or(|n| n > context.limits.max_diff_bytes)
        {
            return Err(RemeError::limit("diff bytes"));
        }
        self.line_count += bytes.iter().filter(|b| **b == b'\n').count();
        if self.line_count > context.limits.max_diff_lines {
            return Err(RemeError::limit("diff lines"));
        }
        self.inputs[index].append(bytes)?;
        Ok(bytes.len())
    }
    fn end_input(&mut self, index: usize, _: &mut OperationContext) -> RemeResult<()> {
        if self.wants() != Some(index) {
            return Err(RemeError::state("invalid diff input EOF"));
        }
        self.ended[index] = true;
        Ok(())
    }
    fn finish(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if !self.ended.iter().all(|e| *e) {
            return Err(RemeError::state("end both diff inputs before finish"));
        }
        if self.inputs[0].bytes == self.inputs[1].bytes {
            return Ok(());
        }
        self.status = 1;
        let total = self.inputs[0].bytes.len() + self.inputs[1].bytes.len();
        let final_lines = self.line_count
            + self
                .inputs
                .iter()
                .filter(|i| !i.bytes.is_empty() && !i.bytes.ends_with(b"\n"))
                .count();
        if final_lines > context.limits.max_diff_lines {
            return Err(RemeError::limit("diff lines"));
        }
        let workspace = total
            .checked_mul(4)
            .and_then(|v| v.checked_add(final_lines.saturating_mul(192)))
            .ok_or_else(|| RemeError::limit("diff workspace"))?;
        self._workspace = Some(context.memory.reserve(workspace)?);
        for side in 0..2 {
            let mut start = 0;
            for (end, &byte) in self.inputs[side].bytes.iter().enumerate() {
                if byte == b'\n' {
                    self.lines[side].push((start, end + 1));
                    start = end + 1;
                }
            }
            if start < self.inputs[side].bytes.len() {
                self.lines[side].push((start, self.inputs[side].bytes.len()))
            }
        }
        let left = std::str::from_utf8(&self.inputs[0].bytes)
            .map_err(|_| RemeError::config("diff input must be UTF-8"))?;
        let right = std::str::from_utf8(&self.inputs[1].bytes)
            .map_err(|_| RemeError::config("diff input must be UTF-8"))?;
        // Diffing and rendering must use the same LF boundaries. from_lines also
        // splits bare CR, which would produce indexes absent from our line table.
        let left_lines: Vec<_> = self.lines[0].iter().map(|&(a, b)| &left[a..b]).collect();
        let right_lines: Vec<_> = self.lines[1].iter().map(|&(a, b)| &right[a..b]).collect();
        let diff = TextDiff::from_slices(&left_lines, &right_lines);
        self.schedule.push_back(Piece::Text(
            format!(
                "--- {}\n+++ {}\n",
                self.configuration.labels[0], self.configuration.labels[1]
            )
            .into_bytes(),
        ));
        for group in diff.grouped_ops(self.configuration.context) {
            let first = group.first().expect("diff group");
            let last = group.last().expect("diff group");
            let old = first.old_range().start..last.old_range().end;
            let new = first.new_range().start..last.new_range().end;
            self.schedule.push_back(Piece::Text(
                format!(
                    "@@ -{} +{} @@\n",
                    range(old.start, old.len()),
                    range(new.start, new.len())
                )
                .into_bytes(),
            ));
            for op in group {
                match op.tag() {
                    DiffTag::Equal => {
                        for index in op.old_range() {
                            self.schedule.push_back(Piece::Line {
                                side: 0,
                                index,
                                prefix: b' ',
                            })
                        }
                    }
                    DiffTag::Delete => {
                        for index in op.old_range() {
                            self.schedule.push_back(Piece::Line {
                                side: 0,
                                index,
                                prefix: b'-',
                            })
                        }
                    }
                    DiffTag::Insert => {
                        for index in op.new_range() {
                            self.schedule.push_back(Piece::Line {
                                side: 1,
                                index,
                                prefix: b'+',
                            })
                        }
                    }
                    DiffTag::Replace => {
                        for index in op.old_range() {
                            self.schedule.push_back(Piece::Line {
                                side: 0,
                                index,
                                prefix: b'-',
                            })
                        }
                        for index in op.new_range() {
                            self.schedule.push_back(Piece::Line {
                                side: 1,
                                index,
                                prefix: b'+',
                            })
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn busy(&self) -> bool {
        !self.schedule.is_empty()
    }
    fn status(&self) -> i32 {
        self.status
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        match self.schedule.pop_front() {
            Some(Piece::Text(text)) => context.emit(&text)?,
            Some(Piece::Line {
                side,
                index,
                prefix,
            }) => {
                let (a, b) = self.lines[side][index];
                let line = &self.inputs[side].bytes[a..b];
                context.emit(&[prefix])?;
                context.emit(line)?;
                if !line.ends_with(b"\n") {
                    context.emit(b"\n\\ No newline at end of file\n")?
                }
            }
            None => {}
        }
        Ok(())
    }
}
