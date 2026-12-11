use super::RemeFormatPart;
use crate::api::*;
use serde_json::Value;
pub(crate) fn render_conversion(
    part: &RemeFormatPart,
    value: &Value,
    limits: &RemeOperationLimits,
) -> RemeResult<Vec<u8>> {
    let RemeFormatPart::Conversion {
        kind,
        width,
        precision,
        left,
        zero,
        plus,
    } = part
    else {
        return Err(RemeError::state("expected printf conversion"));
    };
    let text = match value {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        _ => {
            return Err(RemeError::config(
                "printf requires string or number arguments",
            ));
        }
    };
    if text.len() > limits.max_record_bytes {
        return Err(RemeError::limit("format argument"));
    }
    let mut bytes = match kind {
        b's' => text.as_bytes()[..precision.unwrap_or(text.len()).min(text.len())].to_vec(),
        b'd' | b'i' => {
            if text.trim_start_matches(['+', '-']).len() > limits.max_numeric_digits {
                return Err(RemeError::limit("integer digits"));
            }
            let number = if text.is_empty() {
                0
            } else {
                text.parse::<i64>()
                    .map_err(|_| RemeError::config("invalid printf integer"))?
            };
            let mut digits = number.unsigned_abs().to_string();
            if *precision == Some(0) && number == 0 {
                digits.clear();
            }
            let mut rendered = Vec::new();
            if number < 0 {
                rendered.push(b'-');
            } else if *plus {
                rendered.push(b'+');
            }
            let zeros = precision.unwrap_or(0).saturating_sub(digits.len());
            rendered.resize(rendered.len() + zeros, b'0');
            rendered.extend_from_slice(digits.as_bytes());
            rendered
        }
        b'f' => {
            let number = if text.is_empty() {
                0.0
            } else {
                text.parse::<f64>()
                    .map_err(|_| RemeError::config("invalid printf number"))?
            };
            if !number.is_finite() {
                return Err(RemeError::config("printf number must be finite"));
            }
            if *plus {
                format!("{number:+.precision$}", precision = precision.unwrap_or(6)).into_bytes()
            } else {
                format!("{number:.precision$}", precision = precision.unwrap_or(6)).into_bytes()
            }
        }
        _ => return Err(RemeError::config("unsupported printf conversion")),
    };
    if bytes.len() < *width {
        let padding = *width - bytes.len();
        if *left {
            bytes.resize(*width, b' ')
        } else if *zero && *kind != b's' && !(matches!(kind, b'd' | b'i') && precision.is_some()) {
            let sign = bytes.first().is_some_and(|b| *b == b'-' || *b == b'+');
            let mut padded = Vec::with_capacity(*width);
            if sign {
                padded.push(bytes[0])
            }
            padded.resize(padded.len() + padding, b'0');
            padded.extend_from_slice(&bytes[usize::from(sign)..]);
            bytes = padded;
        } else {
            let mut padded = vec![b' '; padding];
            padded.extend_from_slice(&bytes);
            bytes = padded;
        }
    }
    Ok(bytes)
}
