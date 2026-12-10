use crate::api::{RemeError, RemeErrorCode};
use pyo3::{create_exception, exceptions::PyException, prelude::*, types::PyDict};
create_exception!(reme_engine, RemeEngineError, PyException);
pub(crate) fn exception(py: Python<'_>, error: RemeError) -> PyErr {
    let code = match error.code {
        RemeErrorCode::InvalidConfig => "INVALID_CONFIG",
        RemeErrorCode::UnsupportedKind => "UNSUPPORTED_KIND",
        RemeErrorCode::InvalidState => "INVALID_STATE",
        RemeErrorCode::LimitExceeded => "LIMIT_EXCEEDED",
        RemeErrorCode::Cancelled => "CANCELLED",
        RemeErrorCode::EngineClosed => "ENGINE_CLOSED",
    };
    let exception = RemeEngineError::new_err(error.message.clone());
    let value = exception.value(py);
    let _ = value.setattr("code", code);
    let _ = value.setattr("message", error.message);
    let details = PyDict::new(py);
    for (key, value) in error.details {
        let _ = details.set_item(key, value);
    }
    let _ = value.setattr("details", details);
    exception
}
