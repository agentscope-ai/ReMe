use serde::Serialize;
#[derive(Debug, Clone, Serialize)]
pub struct RemeEngineInfo {
    pub package_version: &'static str,
    pub supported_operations: Vec<&'static str>,
    pub supported_features: Vec<&'static str>,
}
pub fn engine_info() -> RemeEngineInfo {
    RemeEngineInfo {
        package_version: env!("CARGO_PKG_VERSION"),
        supported_operations: super::RemeOperation::ALL
            .into_iter()
            .map(super::RemeOperation::name)
            .collect(),
        supported_features: vec![
            "file_computation",
            "resolved_limits",
            "full_text_index",
            "file_watching",
            "search_only_matching",
            "jq_slurp",
        ],
    }
}
