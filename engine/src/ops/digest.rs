//! Incremental raw-byte MD5 and SHA-256 using RustCrypto.

use crate::{
    api::{config::*, *},
    runtime::operation::{OperationContext, Operator},
};
use md5::Digest;
enum DigestState {
    Md5(md5::Md5),
    Sha256(sha2::Sha256),
}
struct DigestOperation(DigestState);
pub(crate) fn create(configuration: RemeDigestConfig) -> Box<dyn Operator> {
    Box::new(DigestOperation(match configuration.algorithm {
        RemeDigestAlgorithm::Md5 => DigestState::Md5(md5::Md5::new()),
        RemeDigestAlgorithm::Sha256 => DigestState::Sha256(sha2::Sha256::new()),
    }))
}
impl Operator for DigestOperation {
    fn feed(&mut self, input: &[u8], _: &mut OperationContext) -> RemeResult<usize> {
        match &mut self.0 {
            DigestState::Md5(state) => state.update(input),
            DigestState::Sha256(state) => state.update(input),
        }
        Ok(input.len())
    }
    fn finish(&mut self, context: &mut OperationContext) -> RemeResult<()> {
        let result = match &self.0 {
            DigestState::Md5(state) => format!("{:x}", state.clone().finalize()),
            DigestState::Sha256(state) => format!("{:x}", state.clone().finalize()),
        };
        context.emit(result.as_bytes())
    }
}
