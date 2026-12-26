//! Strict, typed operation configuration. No configuration contains host paths or callbacks.
use super::{RemeError, RemeErrorCode, RemeResult};
use serde::{Deserialize, Serialize};
use serde_json::Value;

// One operation list supplies public names, typed configuration and dispatch.
macro_rules! operations {
    ($define:ident) => {
        $define! {
            Search(RemeSearchConfig) = "search" => search::create,
            LineSelect(RemeLineSelectConfig) = "line_select" => lines::range,
            Head(RemeSelectConfig) = "head" => |c, context| lines::select(c, false, context),
            Tail(RemeSelectConfig) = "tail" => |c, context| lines::select(c, true, context),
            Wc(RemeEmptyConfig) = "wc" => |_, _| Ok(Box::new(filters::Wc::default()) as Box<dyn Operator>),
            Cut(RemeCutConfig) = "cut" => filters::cut,
            Uniq(RemeUniqConfig) = "uniq" => filters::uniq,
            Sort(RemeSortConfig) = "sort" => sort::create,
            Diff(RemeDiffConfig) = "diff" => diff::create,
            Digest(RemeDigestConfig) = "digest" => |c, _| Ok(digest::create(c)),
            Tr(RemeTrConfig) = "tr" => filters::tr,
            Nl(RemeNlConfig) = "nl" => filters::nl,
            Paste(RemePasteConfig) = "paste" => merge::paste,
            Comm(RemeCommConfig) = "comm" => merge::comm,
            Base64(RemeBase64Config) = "base64" => codec::base64,
            Hex(RemeHexConfig) = "hex" => codec::hex,
            Format(RemeFormatConfig) = "format" => format::create,
            Sequence(RemeSequenceConfig) = "sequence" => sequence::create,
            Sed(RemeSedConfig) = "sed" => sed::create,
            Jq(RemeJqConfig) = "jq" => jq::create,
            Awk(RemeAwkConfig) = "awk" => awk::create,
        }
    };
}
pub(crate) use operations;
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
    files_with_matches:bool=false, only_matching:bool=false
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
    delimiter:RemeBytes=RemeBytes(vec![b'\t']), suppress_undelimited:bool=false, characters:bool=false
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
    numeric:bool=false, human_numeric:bool=false, reverse:bool=false, unique:bool=false,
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
configuration!(RemeSedConfig { scripts:Vec<String>=vec![],quiet:bool=false });
configuration!(RemeJqConfig {
    program:String=".".into(),raw_output:bool=false,compact:bool=false,null_input:bool=false,
    exit_status:bool=false,slurp:bool=false,variables:std::collections::BTreeMap<String,Value>=Default::default()
});
configuration!(RemeAwkConfig {
    program:String=String::new(),field_separator:Option<String>=None,
    assignments:std::collections::BTreeMap<String,String>=Default::default()
});
macro_rules! define_operations {
    ($($variant:ident($config:ty) = $name:literal => $factory:expr),+ $(,)?) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        pub enum RemeOperation {
            $(#[serde(rename = $name)] $variant),+
        }
        impl RemeOperation {
            pub const ALL: [Self; [$(stringify!($variant)),+].len()] = [$(Self::$variant),+];

            pub fn parse(operation: &str) -> RemeResult<Self> {
                match operation {
                    $($name => Ok(Self::$variant)),+,
                    _ => Err(RemeError::new(
                        RemeErrorCode::UnsupportedKind,
                        format!("unsupported ReMe operation: {operation}"),
                    )),
                }
            }
            pub fn name(self) -> &'static str {
                match self { $(Self::$variant => $name),+ }
            }
        }
        #[derive(Debug, Clone)]
        pub enum RemeOperationConfig { $($variant($config)),+ }
        impl RemeOperationConfig {
            pub fn parse(operation: RemeOperation, configuration: Value) -> RemeResult<Self> {
                match operation {
                    $(RemeOperation::$variant => serde_json::from_value(configuration)
                        .map(Self::$variant).map_err(|e| RemeError::config(e.to_string()))),+
                }
            }
            pub fn operation(&self) -> RemeOperation {
                match self { $(Self::$variant(_) => RemeOperation::$variant),+ }
            }
        }
    };
}
operations!(define_operations);
