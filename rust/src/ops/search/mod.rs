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
struct Search {
    matcher: Matcher,
    configuration: RemeSearchConfig,
    path: String,
    _path_lease: Option<MemoryLease>,
    line: u64,
    selected: u64,
    ever_selected: bool,
    before: VecDeque<(u64, OwnedBytes)>,
    after: usize,
    last_emitted: u64,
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
            ever_selected: false,
            before: VecDeque::new(),
            after: 0,
            last_emitted: 0,
            stopping: false,
            started: false,
        },
        context,
    )
}
impl Search {
    fn event(
        &mut self,
        number: u64,
        bytes: &[u8],
        matched: bool,
        context: &mut OperationContext,
    ) -> RemeResult<()> {
        if number <= self.last_emitted {
            return Ok(());
        }
        let text = std::str::from_utf8(content(bytes))
            .map_err(|_| RemeError::config("search requires UTF-8 input"))?
            .to_owned();
        let event = if matched {
            RemeEvent::Match {
                path: self.path.clone(),
                line_number: number,
                text,
            }
        } else {
            RemeEvent::Context {
                path: self.path.clone(),
                line_number: number,
                text,
            }
        };
        context.output.event(event)?;
        self.last_emitted = number;
        Ok(())
    }
    fn finish_file(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        context.output.event(RemeEvent::SearchFile {
            path: self.path.clone(),
            selected_lines: self.selected,
        })?;
        self.before.clear();
        self.started = false;
        Ok(())
    }
}
impl RecordProcessor for Search {
    fn record(&mut self, record: OwnedBytes, context: &mut OperationContext) -> RemeResult<()> {
        self.started = true;
        self.line += 1;
        let matched = !self.stopping
            && (self.matcher.matches(content(&record.bytes)) != self.configuration.invert);
        if matched {
            self.selected += 1;
            self.ever_selected = true;
            if !self.configuration.count_only
                && !self.configuration.quiet
                && !self.configuration.files_with_matches
            {
                while let Some((number, previous)) = self.before.pop_front() {
                    self.event(number, &previous.bytes, false, context)?
                }
                self.event(self.line, &record.bytes, true, context)?;
                self.after = self.configuration.context_after;
            }
            if self.configuration.quiet {
                context.stop(RemeStopScope::Operation);
            } else if self.configuration.files_with_matches {
                context.stop(RemeStopScope::Input);
            } else if self
                .configuration
                .max_count
                .is_some_and(|n| self.selected >= n)
            {
                self.stopping = true;
                if self.after == 0 {
                    context.stop(RemeStopScope::Input)
                }
            }
        } else if self.after > 0 {
            self.event(self.line, &record.bytes, false, context)?;
            self.after -= 1;
            if self.stopping && self.after == 0 {
                context.stop(RemeStopScope::Input)
            }
        }
        if self.configuration.context_before > 0
            && !self.configuration.quiet
            && !self.configuration.count_only
            && !self.configuration.files_with_matches
        {
            self.before.push_back((self.line, record));
            while self.before.len() > self.configuration.context_before {
                self.before.pop_front();
            }
        }
        Ok(())
    }
    fn begin_file(&mut self, path: &str, context: &mut OperationContext) -> RemeResult<()> {
        self._path_lease = Some(context.memory.reserve(path.len() + 32)?);
        self.path = path.to_owned();
        self.line = 0;
        self.selected = 0;
        self.after = 0;
        self.last_emitted = 0;
        self.stopping = false;
        self.before.clear();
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
