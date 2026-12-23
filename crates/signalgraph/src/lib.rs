//! Signal processing pipelines written as data, run step by step on live or recorded streams.
//!
//! A [`Pipeline`] is a `config.json` that wires standard blocks (filters, band power, heartbeats,
//! networks) into a graph. It reads the streams of some device, which the program describes with a
//! [`Catalogue`]. A [`Stepper`] cuts samples into the steps the pipeline takes, whatever sizes they
//! arrive in, and restarts it wherever data was lost, so the same pipeline gives the same numbers
//! live and on a recording.
//!
//! Anything that implements [`Model`] can take a pipeline's place, using the blocks in [`dsp`].
//! With the `hub` feature, `hub::fetch` gets pipeline files from the Hugging Face Hub.
//!
//! ```
//! use serde_json::json;
//! use signalgraph::{Catalogue, Pipeline, Stepper, Stream};
//!
//! let device: Catalogue = [Stream::steady("accel", &["x", "y", "z"], 50.0)].into_iter().collect();
//! let config = json!({
//!     "name": "movement", "version": "1",
//!     "step": { "stream": "accel", "samples": 50 },
//!     "nodes": [{ "name": "move", "op": "summary", "in": "accel", "stats": ["sd"] }],
//!     "outputs": ["move"]
//! });
//! let mut stepper = Stepper::new(Pipeline::from_config(&config, &device)?)?;
//! let t: Vec<f64> = (0..100).map(|i| f64::from(i) / 50.0).collect();
//! stepper.push("accel", &t, &vec![vec![0.0; 100]; 3], None, false);
//! assert_eq!(stepper.pop(true)?.len(), 2);
//! # Ok::<(), signalgraph::Error>(())
//! ```

mod catalogue;
pub mod dsp;
mod files;
#[cfg(feature = "hub")]
pub mod hub;
mod model;
mod pipeline;
mod stepper;

pub use catalogue::{Catalogue, Stream};
pub use files::{fingerprint, fingerprint_dir};
pub use model::{Block, Input, Model, ModelError, Output, Spec, Step, Take};
pub use pipeline::Pipeline;
pub use stepper::Stepper;

/// What can go wrong building or running a pipeline.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The model's description of itself, or a block's settings, cannot be used.
    #[error("model spec: {0}")]
    Spec(String),
    /// The model failed on a step.
    #[error("model: {0}")]
    Model(#[source] ModelError),
    /// The model files are missing or malformed.
    #[error("model files: {0}")]
    Files(String),
    /// The model files could not be fetched.
    #[error("fetching model files: {0}")]
    Fetch(String),
    /// A Hugging Face repository could not be read: it is private and no token with access was
    /// given, or it does not exist.
    #[error("{0}")]
    Access(String),
    /// File access failed.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// JSON failed to parse.
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
}
