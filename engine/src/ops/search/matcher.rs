use crate::{
    api::*,
    runtime::{MemoryLease, operation::OperationContext},
};
pub(crate) struct Matcher {
    regex: regex::bytes::Regex,
    _lease: MemoryLease,
}
impl Matcher {
    pub fn new(
        pattern: &str,
        fixed: bool,
        ignore_case: bool,
        context: &OperationContext,
    ) -> RemeResult<Self> {
        if pattern.len() > context.limits.max_pattern_bytes {
            return Err(RemeError::limit("pattern bytes"));
        }
        if pattern.contains('\n') {
            return Err(RemeError::config(
                "line search does not accept newline patterns",
            ));
        }
        let maximum = context
            .limits
            .max_pattern_bytes
            .saturating_mul(64)
            .max(4096)
            .min(context.engine_limits.max_state_bytes / 4);
        let lease = context
            .memory
            .reserve(maximum.saturating_mul(3).saturating_add(pattern.len()))?;
        let pattern = if fixed {
            regex::escape(pattern)
        } else {
            pattern.to_owned()
        };
        let regex = regex::bytes::RegexBuilder::new(&pattern)
            .case_insensitive(ignore_case)
            .size_limit(maximum)
            .dfa_size_limit(maximum)
            .build()
            .map_err(|e| RemeError::config(e.to_string()))?;
        Ok(Self {
            regex,
            _lease: lease,
        })
    }
    pub fn regex(&self) -> &regex::bytes::Regex {
        &self.regex
    }
    pub fn matches(&self, input: &[u8]) -> bool {
        self.regex.is_match(input)
    }
}
