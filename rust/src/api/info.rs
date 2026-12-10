use serde::Serialize;
#[derive(Debug, Clone, Serialize)]
pub struct RemeEngineInfo {
    pub protocol_version: u32,
    pub package_version: &'static str,
    pub supported_operations: Vec<&'static str>,
    pub supported_features: Vec<&'static str>,
}
pub fn engine_info() -> RemeEngineInfo {
    RemeEngineInfo {
        protocol_version: 1,
        package_version: env!("CARGO_PKG_VERSION"),
        supported_operations: super::RemeOperation::ALL
            .into_iter()
            .map(super::RemeOperation::name)
            .collect(),
        supported_features: vec!["file_computation", "full_text_index"],
    }
}
