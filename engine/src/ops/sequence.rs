//! Bounded arbitrary-precision integer sequence generation.

use crate::{
    api::{config::*, *},
    runtime::operation::{OperationContext, Operator},
};
use num_bigint::BigInt;
use num_traits::{Signed, Zero};
struct Sequence {
    current: BigInt,
    step: BigInt,
    end: BigInt,
    separator: Vec<u8>,
    first: bool,
    generated: usize,
    done: bool,
}
pub(crate) fn create(
    configuration: RemeSequenceConfig,
    context: &mut OperationContext,
) -> RemeResult<Box<dyn Operator>> {
    let parse = |value: RemeInteger| -> RemeResult<BigInt> {
        let text = value.text();
        if text.trim_start_matches(['+', '-']).len() > context.limits.max_numeric_digits {
            return Err(RemeError::limit("sequence digits"));
        }
        text.parse()
            .map_err(|_| RemeError::config("seq requires integers"))
    };
    let (current, step, end) = (
        parse(configuration.start)?,
        parse(configuration.step)?,
        parse(configuration.end)?,
    );
    if step.is_zero() {
        return Err(RemeError::config("seq step must not be zero"));
    }
    if configuration.separator.len() > context.limits.max_record_bytes {
        return Err(RemeError::limit("sequence separator"));
    }
    let done = if step.is_positive() {
        current > end
    } else {
        current < end
    };
    Ok(Box::new(Sequence {
        current,
        step,
        end,
        separator: configuration.separator.into_bytes(),
        first: true,
        generated: 0,
        done,
    }))
}
impl Operator for Sequence {
    fn busy(&self) -> bool {
        !self.done
    }
    fn drain(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        if self.generated >= context.limits.max_generated_records {
            return Err(RemeError::limit("generated records"));
        }
        if !self.first {
            context.emit(&self.separator)?
        }
        self.first = false;
        context.emit(self.current.to_string().as_bytes())?;
        self.generated += 1;
        self.current += &self.step;
        self.done = if self.step.is_positive() {
            self.current > self.end
        } else {
            self.current < self.end
        };
        if self.done {
            context.emit(b"\n")?
        }
        Ok(())
    }
}
