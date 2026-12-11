use super::{MemoryAccount, output::Output};
use crate::api::{RemeEngineLimits, RemeError, RemeOperationLimits, RemeResult, RemeStopScope};

pub(crate) struct OperationContext {
    pub memory: MemoryAccount,
    pub output: Output,
    pub limits: RemeOperationLimits,
    pub engine_limits: RemeEngineLimits,
    pub stop_scope: Option<RemeStopScope>,
    pub work_left: usize,
}
impl OperationContext {
    pub fn spend_work(&mut self, cost: usize) {
        self.work_left = self.work_left.saturating_sub(cost.max(1));
    }
    pub fn stop(&mut self, scope: RemeStopScope) {
        self.stop_scope = Some(scope)
    }
    pub fn emit(&mut self, bytes: &[u8]) -> RemeResult<()> {
        self.output.emit(bytes)
    }
}
pub(crate) trait Operator: Send {
    fn feed(&mut self, _input: &[u8], _context: &mut OperationContext) -> RemeResult<usize> {
        Err(RemeError::state(
            "this ReMe operation does not accept byte input",
        ))
    }
    fn drain(&mut self, _context: &mut OperationContext) -> RemeResult<()> {
        Ok(())
    }
    fn finish(&mut self, _context: &mut OperationContext) -> RemeResult<()> {
        Ok(())
    }
    fn busy(&self) -> bool {
        false
    }
    fn status(&self) -> i32 {
        0
    }
    fn begin_file(&mut self, _path: &str, _context: &mut OperationContext) -> RemeResult<()> {
        Err(RemeError::state(
            "this ReMe operation has no logical-file boundary",
        ))
    }
    fn end_file(&mut self, _context: &mut OperationContext) -> RemeResult<()> {
        Err(RemeError::state(
            "this ReMe operation has no logical-file boundary",
        ))
    }
    fn input_count(&self) -> usize {
        0
    }
    fn wants(&self) -> Option<usize> {
        None
    }
    fn feed_input(
        &mut self,
        _index: usize,
        _input: &[u8],
        _context: &mut OperationContext,
    ) -> RemeResult<usize> {
        Err(RemeError::state("this ReMe operation has one input"))
    }
    fn end_input(&mut self, _index: usize, _context: &mut OperationContext) -> RemeResult<()> {
        Err(RemeError::state("this ReMe operation has one input"))
    }
}
