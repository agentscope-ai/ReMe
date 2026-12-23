//! Regex/fixed search, bounded context and explicit logical-file events.

mod matcher;
use super::record_stream::{RecordProcessor, RecordStream};
use crate::{
    api::{config::*, *},
    runtime::{
        MemoryLease, OwnedBytes,
        line_buffer::content,
        operation::{OperationContext, Operator},
    },
};
pub(crate) use matcher::Matcher;
use std::collections::VecDeque;

struct Line {
    number: u64,
    record: OwnedBytes,
    matched: bool,
}

#[derive(Default)]
struct MatchCursor {
    offset: usize,
    last_end: Option<usize>,
}

impl MatchCursor {
    fn next<'a>(&mut self, matcher: &Matcher, record: &'a [u8]) -> Option<&'a [u8]> {
        let bytes = content(record);
        while self.offset < record.len() {
            let part = matcher.regex().find_at(bytes, self.offset)?;
            // Like rg, advance one byte after an empty match, even inside UTF-8.
            self.offset = part.end() + usize::from(part.is_empty());
            // rg excludes the position past EOF. If that was the only match
            // on an unterminated line, it prints the whole selected line.
            if part.start() == record.len() {
                return self.last_end.is_none().then_some(bytes);
            }
            if self.last_end != Some(part.end()) {
                self.last_end = Some(part.end());
                return Some(part.as_bytes());
            }
        }
        None
    }
}

struct Search {
    matcher: Matcher,
    configuration: RemeSearchConfig,
    path: String,
    _path_lease: Option<MemoryLease>,
    line: u64,
    selected: u64,
    matched_parts: u64,
    ever_selected: bool,
    // Hold only unseen before-context. Once selected, drain it and the
    // selected line in order, resuming at the front line's next match.
    lines: VecDeque<Line>,
    emitting: bool,
    cursor: MatchCursor,
    after: usize,
    stopping: bool,
    started: bool,
}
pub(crate) fn create(
    configuration: RemeSearchConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.max_count == Some(0) {
        context.stop(RemeStopScope::Input)
    }
    let matcher = Matcher::new(
        &configuration.pattern,
        configuration.fixed,
        configuration.ignore_case,
        context,
    )?;
    RecordStream::boxed(
        Search {
            matcher,
            configuration,
            path: "-".into(),
            _path_lease: None,
            line: 0,
            selected: 0,
            matched_parts: 0,
            ever_selected: false,
            lines: VecDeque::new(),
            emitting: false,
            cursor: MatchCursor::default(),
            after: 0,
            stopping: false,
            started: false,
        },
        context,
    )
}
impl Search {
    fn finish_file(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        context.output.event(RemeEvent::SearchFile {
            path: self.path.clone(),
            selected_lines: self.selected,
            matched_parts: self.matched_parts,
        })?;
        self.lines.clear();
        self.started = false;
        Ok(())
    }
}
impl RecordProcessor for Search {
    fn record(&mut self, record: OwnedBytes, context: &mut OperationContext) -> RemeResult<()> {
        self.started = true;
        self.line += 1;
        let config = &self.configuration;
        let matched = self.matcher.matches(content(&record.bytes));
        let selected = matched != config.invert;
        if selected {
            self.selected += 1;
            self.ever_selected = true;
            if config.quiet {
                context.stop(RemeStopScope::Operation);
                return Ok(());
            }
            if config.files_with_matches {
                context.stop(RemeStopScope::Input);
                return Ok(());
            }
        }
        if config.quiet || config.files_with_matches {
            return Ok(());
        }
        let line = Line {
            number: self.line,
            record,
            matched,
        };
        // After reaching -m, further hits still match within -A but never extend it.
        if selected && !self.stopping {
            self.after = config.context_after;
            self.stopping = config.max_count.is_some_and(|n| self.selected >= n);
        } else if self.after > 0 {
            self.after -= 1;
        } else {
            if !config.count_only && config.context_before > 0 {
                self.lines.push_back(line);
                if self.lines.len() > config.context_before {
                    self.lines.pop_front();
                }
            }
            return Ok(());
        }
        if !config.count_only || (selected && config.only_matching) {
            self.lines.push_back(line);
        }
        self.drain(context)
    }
    fn busy(&self) -> bool {
        self.emitting
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        while context.work_left > 0 && !context.output.at_capacity() {
            let Some(line) = self.lines.front() else {
                break;
            };
            // -v changes which lines are selected. -o always splits actual
            // regex hits, even when they appear as context for an inverted hit.
            let selected = line.matched != self.configuration.invert;
            let split = self.configuration.only_matching && line.matched;
            let bytes = if split {
                let Some(part) = self.cursor.next(&self.matcher, &line.record.bytes) else {
                    self.cursor = MatchCursor::default();
                    self.lines.pop_front();
                    continue;
                };
                part
            } else {
                content(&line.record.bytes)
            };
            context.spend_work(1);
            if selected && self.configuration.only_matching {
                self.matched_parts += 1;
            }
            if !self.configuration.count_only {
                let text = std::str::from_utf8(bytes)
                    .map_err(|_| RemeError::config("search requires UTF-8 input"))?
                    .to_owned();
                let path = self.path.clone();
                let line_number = line.number;
                context.output.event(if selected {
                    RemeEvent::Match {
                        path,
                        line_number,
                        text,
                    }
                } else {
                    RemeEvent::Context {
                        path,
                        line_number,
                        text,
                    }
                })?;
            }
            if !split {
                self.lines.pop_front();
            }
        }
        self.emitting = !self.lines.is_empty();
        if !self.emitting && self.stopping && self.after == 0 {
            context.stop(RemeStopScope::Input);
        }
        Ok(())
    }
    fn begin_file(&mut self, path: &str, context: &mut OperationContext) -> RemeResult<()> {
        self._path_lease = Some(context.memory.reserve(path.len() + 32)?);
        self.path = path.to_owned();
        self.line = 0;
        self.selected = 0;
        self.matched_parts = 0;
        self.after = 0;
        self.stopping = false;
        self.started = true;
        if self.configuration.max_count == Some(0) {
            context.stop(RemeStopScope::Input)
        }
        Ok(())
    }
    fn end_file(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        self.finish_file(context)
    }
    fn finish(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if self.started {
            self.finish_file(context)?
        }
        Ok(())
    }
    fn status(&self) -> i32 {
        if self.ever_selected { 0 } else { 1 }
    }
}
