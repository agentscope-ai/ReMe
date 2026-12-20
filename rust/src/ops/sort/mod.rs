//! Bounded record collection, resumable index sorting and ordered emission.

mod key;
pub(crate) mod merge;
mod number;
use super::record_stream::{RecordProcessor, RecordStream};
use crate::{
    api::{config::*, *},
    runtime::{
        MemoryLease, OwnedBytes,
        line_buffer::content,
        operation::{OperationContext, Operator},
    },
};
use std::cmp::Ordering;
struct Sort {
    configuration: RemeSortConfig,
    records: Vec<OwnedBytes>,
    bytes: usize,
    plan: Option<merge::Merge>,
    _plan_lease: Option<MemoryLease>,
    position: usize,
    previous: Option<usize>,
}
pub(crate) fn create(
    configuration: RemeSortConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    if configuration.human_numeric && configuration.numeric {
        return Err(RemeError::config("sort -h and -n are mutually exclusive"));
    }
    if configuration
        .delimiter
        .as_ref()
        .is_some_and(|d| d.0.len() != 1)
        || configuration.keys.iter().any(|k| {
            k.start_field == 0
                || k.start_char == 0
                || k.end_char == Some(0)
                || k.end_field.is_some_and(|e| {
                    e < k.start_field
                        || (e == k.start_field && k.end_char.is_some_and(|c| c < k.start_char))
                })
        })
    {
        return Err(RemeError::config("invalid sort field key or delimiter"));
    }
    RecordStream::boxed(
        Sort {
            configuration,
            records: vec![],
            bytes: 0,
            plan: None,
            _plan_lease: None,
            position: 0,
            previous: None,
        },
        context,
    )
}
fn keys_compare(configuration: &RemeSortConfig, left: &[u8], right: &[u8]) -> Ordering {
    let left = content(left);
    let right = content(right);
    if configuration.keys.is_empty() {
        let order = if configuration.human_numeric {
            number::human_compare(left, right)
        } else if configuration.numeric {
            number::compare(left, right)
        } else {
            left.cmp(right)
        };
        return if configuration.reverse {
            order.reverse()
        } else {
            order
        };
    }
    let delimiter = configuration.delimiter.as_ref().map(|d| d.0[0]);
    for spec in &configuration.keys {
        let (a, b) = (
            key::bytes(left, spec, delimiter),
            key::bytes(right, spec, delimiter),
        );
        let order = if configuration.human_numeric && spec.numeric.is_none() {
            number::human_compare(a, b)
        } else if spec.numeric.unwrap_or(configuration.numeric) {
            number::compare(a, b)
        } else {
            a.cmp(b)
        };
        let order = if spec.reverse.unwrap_or(configuration.reverse) {
            order.reverse()
        } else {
            order
        };
        if order != Ordering::Equal {
            return order;
        }
    }
    Ordering::Equal
}
impl RecordProcessor for Sort {
    fn record(&mut self, record: OwnedBytes, context: &mut OperationContext) -> RemeResult<()> {
        if self.records.len() >= context.limits.max_sort_records
            || self
                .bytes
                .checked_add(record.bytes.len())
                .is_none_or(|n| n > context.limits.max_sort_bytes)
        {
            return Err(RemeError::limit("sort input"));
        }
        self.bytes += record.bytes.len();
        self.records.push(record);
        Ok(())
    }
    fn finish(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        self._plan_lease = Some(
            context.memory.reserve(
                self.records
                    .len()
                    .checked_mul(96)
                    .ok_or_else(|| RemeError::limit("sort workspace"))?,
            )?,
        );
        self.plan = Some(merge::Merge::new(self.records.len()));
        Ok(())
    }
    fn busy(&self) -> bool {
        self.plan
            .as_ref()
            .is_some_and(|p| !p.done() || self.position < p.order.len())
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        let plan = self.plan.as_mut().expect("sort plan");
        if !plan.done() {
            let configuration = &self.configuration;
            let records = &self.records;
            let cost = plan.advance(context.work_left, |a, b| {
                let (left, right) = (&records[a].bytes, &records[b].bytes);
                let mut order = keys_compare(configuration, left, right);
                if order == Ordering::Equal && !configuration.unique {
                    order = content(left).cmp(content(right));
                    if configuration.reverse {
                        order = order.reverse()
                    }
                }
                (order, left.len().saturating_add(right.len()))
            });
            context.spend_work(cost);
            return Ok(());
        }
        if let Some(&index) = plan.order.get(self.position) {
            context.spend_work(self.records[index].bytes.len());
            self.position += 1;
            if !self.configuration.unique
                || self.previous.is_none_or(|previous| {
                    keys_compare(
                        &self.configuration,
                        &self.records[previous].bytes,
                        &self.records[index].bytes,
                    ) != Ordering::Equal
                })
            {
                context.emit(content(&self.records[index].bytes))?;
                context.emit(b"\n")?;
                self.previous = Some(index);
            }
        }
        Ok(())
    }
}
