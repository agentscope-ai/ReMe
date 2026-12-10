//! Strict, typed operation configuration. No configuration contains host paths or callbacks.
use super::{RemeError, RemeErrorCode, RemeResult};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemeOperation {
    Search,
    LineSelect,
    Head,
    Tail,
    Wc,
    Cut,
    Uniq,
    Sort,
    Diff,
    Digest,
    Tr,
    Nl,
    Paste,
    Comm,
    Base64,
    Hex,
    Format,
    Sequence,
    Sed,
    Jq,
    Awk,
}
impl RemeOperation {
    pub const ALL: [Self; 21] = [
        Self::Search,
        Self::LineSelect,
        Self::Head,
        Self::Tail,
        Self::Wc,
        Self::Cut,
        Self::Uniq,
        Self::Sort,
        Self::Diff,
        Self::Digest,
        Self::Tr,
        Self::Nl,
        Self::Paste,
        Self::Comm,
        Self::Base64,
        Self::Hex,
        Self::Format,
        Self::Sequence,
        Self::Sed,
        Self::Jq,
        Self::Awk,
    ];

    pub fn parse(operation: &str) -> RemeResult<Self> {
        Self::ALL
            .into_iter()
            .find(|item| item.name() == operation)
            .ok_or_else(|| {
                RemeError::new(
                    RemeErrorCode::UnsupportedKind,
                    format!("unsupported ReMe operation: {operation}"),
                )
            })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Search => "search",
            Self::LineSelect => "line_select",
            Self::Head => "head",
            Self::Tail => "tail",
            Self::Wc => "wc",
            Self::Cut => "cut",
            Self::Uniq => "uniq",
            Self::Sort => "sort",
            Self::Diff => "diff",
            Self::Digest => "digest",
            Self::Tr => "tr",
            Self::Nl => "nl",
            Self::Paste => "paste",
            Self::Comm => "comm",
            Self::Base64 => "base64",
            Self::Hex => "hex",
            Self::Format => "format",
            Self::Sequence => "sequence",
            Self::Sed => "sed",
            Self::Jq => "jq",
            Self::Awk => "awk",
        }
    }
}
#[derive(Debug, Clone, Default, Serialize, PartialEq, Eq)]
pub struct RemeBytes(pub Vec<u8>);
impl<'de> Deserialize<'de> for RemeBytes {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Input {
            Text(String),
            Bytes(Vec<u8>),
        }
        Ok(Self(match Input::deserialize(deserializer)? {
            Input::Text(v) => v.into_bytes(),
            Input::Bytes(v) => v,
        }))
    }
}
macro_rules! configuration {
    ($name:ident { $($field:ident : $ty:ty = $default:expr),* $(,)? }) => {
        #[derive(Debug, Clone, Serialize, Deserialize)]
        #[serde(default, deny_unknown_fields)]
        pub struct $name { $(pub $field: $ty),* }
        impl Default for $name { fn default()->Self {Self { $($field:$default),* }} }
    };
}
configuration!(RemeSearchConfig {
    pattern:String=String::new(), fixed:bool=false, ignore_case:bool=false,
    context_before:usize=0, context_after:usize=0, invert:bool=false,
    count_only:bool=false, quiet:bool=false, max_count:Option<u64>=None,
    files_with_matches:bool=false
});
configuration!(RemeLineSelectConfig { start:u64=1, end:Option<u64>=None });
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RemeUnit {
    #[default]
    Lines,
    Bytes,
}
configuration!(RemeSelectConfig {
    count: u64 = 10,
    unit: RemeUnit = RemeUnit::Lines,
    from_start: bool = false
});
configuration!(RemeEmptyConfig {});
configuration!(RemeCutConfig {
    ranges:Vec<(usize,Option<usize>)>=vec![(1,Some(1))],
    delimiter:RemeBytes=RemeBytes(vec![b'\t']), suppress_undelimited:bool=false
});
configuration!(RemeUniqConfig {
    count: bool = false,
    only_duplicates: bool = false,
    only_unique: bool = false
});
configuration!(RemeSortKey {
    start_field:usize=1, start_char:usize=1, end_field:Option<usize>=None,
    end_char:Option<usize>=None, numeric:Option<bool>=None, reverse:Option<bool>=None
});
configuration!(RemeSortConfig {
    numeric:bool=false, reverse:bool=false, unique:bool=false,
    keys:Vec<RemeSortKey>=vec![], delimiter:Option<RemeBytes>=None
});
configuration!(RemeDiffConfig { labels:Vec<String>=vec!["left".into(),"right".into()], context:usize=3 });
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemeDigestAlgorithm {
    #[default]
    Md5,
    Sha256,
}
configuration!(RemeDigestConfig {
    algorithm: RemeDigestAlgorithm = RemeDigestAlgorithm::Md5
});
configuration!(RemeTrConfig {
    set1: RemeBytes = RemeBytes::default(),
    set2: RemeBytes = RemeBytes::default(),
    delete: bool = false,
    squeeze: bool = false,
    complement: bool = false
});
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemeNumberMode {
    All,
    #[default]
    Nonempty,
}
configuration!(RemeNlConfig {
    number_mode: RemeNumberMode = RemeNumberMode::Nonempty,
    start: i64 = 1,
    increment: i64 = 1,
    width: usize = 6,
    separator: RemeBytes = RemeBytes(vec![b'\t'])
});
configuration!(RemePasteConfig {
    input_count: usize = 2,
    delimiters: RemeBytes = RemeBytes(vec![b'\t']),
    serial: bool = false
});
configuration!(RemeCommConfig { suppress_columns:Vec<usize>=vec![] });
configuration!(RemeBase64Config {
    decode: bool = false,
    wrap_columns: usize = 76
});
configuration!(RemeHexConfig {
    reverse:bool=false,plain:bool=false,columns:usize=16,group:usize=2,
    length:Option<u64>=None,skip:u64=0
});
configuration!(RemeFormatConfig { format:String=String::new(),arguments:Vec<Value>=vec![] });
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RemeInteger {
    Text(String),
    Number(i64),
}
impl Default for RemeInteger {
    fn default() -> Self {
        Self::Number(1)
    }
}
impl RemeInteger {
    pub fn text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Number(n) => n.to_string(),
        }
    }
}
configuration!(RemeSequenceConfig {
    start: RemeInteger = RemeInteger::Number(1),
    step: RemeInteger = RemeInteger::Number(1),
    end: RemeInteger = RemeInteger::Number(1),
    separator: String = "\n".into()
});
configuration!(RemeSedConfig { scripts:Vec<String>=vec![],quiet:bool=false,extended:bool=false });
configuration!(RemeJqConfig {
    program:String=".".into(),raw_output:bool=false,compact:bool=false,null_input:bool=false,
    exit_status:bool=false,variables:std::collections::BTreeMap<String,Value>=Default::default()
});
configuration!(RemeAwkConfig {
    program:String=String::new(),field_separator:Option<String>=None,
    assignments:std::collections::BTreeMap<String,String>=Default::default()
});
#[derive(Debug, Clone)]
pub enum RemeOperationConfig {
    Search(RemeSearchConfig),
    LineSelect(RemeLineSelectConfig),
    Head(RemeSelectConfig),
    Tail(RemeSelectConfig),
    Wc(RemeEmptyConfig),
    Cut(RemeCutConfig),
    Uniq(RemeUniqConfig),
    Sort(RemeSortConfig),
    Diff(RemeDiffConfig),
    Digest(RemeDigestConfig),
    Tr(RemeTrConfig),
    Nl(RemeNlConfig),
    Paste(RemePasteConfig),
    Comm(RemeCommConfig),
    Base64(RemeBase64Config),
    Hex(RemeHexConfig),
    Format(RemeFormatConfig),
    Sequence(RemeSequenceConfig),
    Sed(RemeSedConfig),
    Jq(RemeJqConfig),
    Awk(RemeAwkConfig),
}
impl RemeOperationConfig {
    pub fn parse(operation: RemeOperation, configuration: Value) -> RemeResult<Self> {
        fn read<T: serde::de::DeserializeOwned>(v: Value) -> RemeResult<T> {
            serde_json::from_value(v).map_err(|e| RemeError::config(e.to_string()))
        }
        Ok(match operation {
            RemeOperation::Search => Self::Search(read(configuration)?),
            RemeOperation::LineSelect => Self::LineSelect(read(configuration)?),
            RemeOperation::Head => Self::Head(read(configuration)?),
            RemeOperation::Tail => Self::Tail(read(configuration)?),
            RemeOperation::Wc => Self::Wc(read(configuration)?),
            RemeOperation::Cut => Self::Cut(read(configuration)?),
            RemeOperation::Uniq => Self::Uniq(read(configuration)?),
            RemeOperation::Sort => Self::Sort(read(configuration)?),
            RemeOperation::Diff => Self::Diff(read(configuration)?),
            RemeOperation::Digest => Self::Digest(read(configuration)?),
            RemeOperation::Tr => Self::Tr(read(configuration)?),
            RemeOperation::Nl => Self::Nl(read(configuration)?),
            RemeOperation::Paste => Self::Paste(read(configuration)?),
            RemeOperation::Comm => Self::Comm(read(configuration)?),
            RemeOperation::Base64 => Self::Base64(read(configuration)?),
            RemeOperation::Hex => Self::Hex(read(configuration)?),
            RemeOperation::Format => Self::Format(read(configuration)?),
            RemeOperation::Sequence => Self::Sequence(read(configuration)?),
            RemeOperation::Sed => Self::Sed(read(configuration)?),
            RemeOperation::Jq => Self::Jq(read(configuration)?),
            RemeOperation::Awk => Self::Awk(read(configuration)?),
        })
    }
}
