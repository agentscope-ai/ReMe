//! Demand-driven multi-input paste and sorted comm operations.

mod comm;
mod paste;
pub(crate) use comm::create as comm;
pub(crate) use paste::create as paste;
