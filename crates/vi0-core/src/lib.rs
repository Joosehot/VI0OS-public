//! vi0_core: the OS services both builds share (bare metal and hosted): own math,
//! JSON, HTTP, the OpenAI API, paged KV bookkeeping, the tier manager and statistics.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod mathf;
pub mod json;
pub mod http;
pub mod openai;
pub mod kvpages;
pub mod tiers;
pub mod stats;
