//! Independent byte/record filters: wc, cut, uniq, tr and nl.

mod cut;
mod nl;
mod tr;
mod uniq;
mod wc;
pub(crate) use cut::create as cut;
pub(crate) use nl::create as nl;
pub(crate) use tr::create as tr;
pub(crate) use uniq::create as uniq;
pub(crate) use wc::Wc;
