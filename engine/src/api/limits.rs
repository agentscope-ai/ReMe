use super::{RemeError, RemeResult};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RemeEngineLimits {
    pub max_streams: usize,
    pub input_chunk_bytes: usize,
    pub output_chunk_bytes: usize,
    pub max_state_bytes: usize,
    pub max_total_state_bytes: usize,
    pub work_per_step: usize,
}
impl Default for RemeEngineLimits {
    fn default() -> Self {
        Self {
            max_streams: 16,
            input_chunk_bytes: 65536,
            output_chunk_bytes: 65536,
            max_state_bytes: 16777216,
            max_total_state_bytes: 67108864,
            work_per_step: 20000,
        }
    }
}
impl RemeEngineLimits {
    pub fn validate(&self) -> RemeResult<()> {
        if [
            self.max_streams,
            self.input_chunk_bytes,
            self.output_chunk_bytes,
            self.max_state_bytes,
            self.max_total_state_bytes,
            self.work_per_step,
        ]
        .contains(&0)
        {
            return Err(RemeError::config("engine limits must be positive"));
        }
        if self.max_total_state_bytes < self.max_state_bytes
            || self.input_chunk_bytes > 65536
            || self.output_chunk_bytes > 65536
        {
            return Err(RemeError::config("invalid engine memory or chunk limits"));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RemeOperationLimits {
    pub max_state_bytes: Option<usize>,
    pub max_output_bytes: usize,
    pub max_record_bytes: usize,
    pub max_sort_bytes: usize,
    pub max_sort_records: usize,
    pub max_pattern_bytes: usize,
    pub max_diff_bytes: usize,
    pub max_diff_lines: usize,
    pub max_multi_inputs: usize,
    pub max_program_bytes: usize,
    pub max_program_instructions: usize,
    pub max_vm_steps: u64,
    pub max_vm_stack: usize,
    pub max_value_depth: usize,
    pub max_json_value_bytes: usize,
    pub max_generated_records: usize,
    pub max_numeric_digits: usize,
    pub max_format_width: usize,
}
impl Default for RemeOperationLimits {
    fn default() -> Self {
        Self {
            max_state_bytes: None,
            max_output_bytes: 8388608,
            max_record_bytes: 262144,
            max_sort_bytes: 4194304,
            max_sort_records: 50000,
            max_pattern_bytes: 4096,
            max_diff_bytes: 2097152,
            max_diff_lines: 20000,
            max_multi_inputs: 16,
            max_program_bytes: 32768,
            max_program_instructions: 10000,
            max_vm_steps: 1000000,
            max_vm_stack: 256,
            max_value_depth: 64,
            max_json_value_bytes: 2097152,
            max_generated_records: 10000,
            max_numeric_digits: 1024,
            max_format_width: 4096,
        }
    }
}
impl RemeOperationLimits {
    pub fn validate(&self) -> RemeResult<()> {
        if self.max_vm_stack > 512 || self.max_value_depth > 128 {
            return Err(RemeError::config(
                "max_vm_stack must be <=512 and max_value_depth <=128",
            ));
        }
        for (name, zero) in [
            ("max_state_bytes", self.max_state_bytes == Some(0)),
            ("max_output_bytes", self.max_output_bytes == 0),
            ("max_record_bytes", self.max_record_bytes == 0),
            ("max_sort_bytes", self.max_sort_bytes == 0),
            ("max_sort_records", self.max_sort_records == 0),
            ("max_pattern_bytes", self.max_pattern_bytes == 0),
            ("max_diff_bytes", self.max_diff_bytes == 0),
            ("max_diff_lines", self.max_diff_lines == 0),
            ("max_multi_inputs", self.max_multi_inputs == 0),
            ("max_program_bytes", self.max_program_bytes == 0),
            (
                "max_program_instructions",
                self.max_program_instructions == 0,
            ),
            ("max_vm_steps", self.max_vm_steps == 0),
            ("max_vm_stack", self.max_vm_stack == 0),
            ("max_value_depth", self.max_value_depth == 0),
            ("max_json_value_bytes", self.max_json_value_bytes == 0),
            ("max_generated_records", self.max_generated_records == 0),
            ("max_numeric_digits", self.max_numeric_digits == 0),
            ("max_format_width", self.max_format_width == 0),
        ] {
            if zero {
                return Err(RemeError::config(format!("{name} must be positive")));
            }
        }
        Ok(())
    }
}
