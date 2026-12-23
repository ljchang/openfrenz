//! Pipelines that read the band's streams.

use std::path::Path;
use std::sync::LazyLock;

use serde_json::Value as Json;
use signalgraph::{Catalogue, Model, ModelError, Spec, Step, Stream};

use crate::{Error, streams};

/// The band's streams, as pipelines are told of them.
static BAND: LazyLock<Catalogue> = LazyLock::new(|| {
    streams::names()
        .map(|name| Stream {
            rate_hz: streams::rate_hz(name),
            ..Stream::irregular(name, streams::channels(name).unwrap_or_default())
        })
        .collect()
});

/// A [`signalgraph::Pipeline`] that reads the band's streams, as its `config.json` describes.
pub struct Pipeline(signalgraph::Pipeline);

impl Pipeline {
    /// The name model files use to ask for a pipeline (`openfrenz_model` in `config.json`).
    pub const KIND: &'static str = "pipeline";

    /// Loads the pipeline in the folder `dir`: `config.json`, and `model.safetensors` if any
    /// block needs stored numbers.
    pub fn from_dir(dir: &Path) -> Result<Self, Error> {
        Ok(Self(signalgraph::Pipeline::from_dir(dir, &BAND)?))
    }

    /// Builds the pipeline that `config` describes, without stored numbers; see
    /// [`signalgraph::Pipeline::from_config`].
    pub fn from_config(config: &Json) -> Result<Self, Error> {
        Ok(Self(signalgraph::Pipeline::from_config(config, &BAND)?))
    }
}

impl Model for Pipeline {
    fn spec(&self) -> &Spec {
        self.0.spec()
    }
    fn reset(&mut self) {
        self.0.reset();
    }
    fn step(&mut self, step: &Step) -> Result<Option<Vec<f64>>, ModelError> {
        self.0.step(step)
    }
}
