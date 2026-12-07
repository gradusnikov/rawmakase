//! Experimental dust and hair detection for monochrome film scans
//! ([docs/film-dust.md](../../../docs/film-dust.md)): scanner samples in, a
//! full-resolution confidence map out. Built on `rawmakase-inference`'s runtime
//! and session helpers, as the selection models are; it knows no edit, decoder,
//! renderer or catalog, and nothing here runs Python.
//!
//! - [`contract`]: the model pack's manifest, which pins the model file by size
//!   and SHA-256 and states the input contract (scanner intensity, polarity,
//!   tiling) the network was trained on.
//! - [`intensity`]: scanner intensity, the one-channel input, from 16-bit
//!   scanner samples.
//! - [`tiler`]: overlapping tiles with weighted blending into a full-frame map,
//!   with a bounded accumulator.
//! - [`DustModel`]: the loaded network, one tile at a time.
//!
//! The model only ever sees visible samples: an infrared plane is never an input.
pub mod contract;
pub mod intensity;
mod model;
pub mod tiler;

pub use contract::{Contract, Pack};
pub use model::{DustModel, TileModel};
pub use rawmakase_inference::InferenceError;
