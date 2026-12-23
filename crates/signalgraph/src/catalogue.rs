//! The streams a device sends.

/// One stream a pipeline can read.
#[derive(Debug, Clone, PartialEq)]
pub struct Stream {
    /// The name pipelines ask for it by.
    pub name: String,
    /// Channel names, in the order the values are delivered.
    pub channels: Vec<String>,
    /// Nominal sample rate; `None` for a stream without a steady one.
    pub rate_hz: Option<f64>,
}

impl Stream {
    /// A stream with a steady sample rate.
    pub fn steady(name: &str, channels: &[&str], rate_hz: f64) -> Self {
        Self {
            rate_hz: Some(rate_hz),
            ..Self::irregular(name, channels)
        }
    }

    /// A stream whose samples come when they come, such as heartbeats.
    pub fn irregular(name: &str, channels: &[&str]) -> Self {
        Self {
            name: name.to_owned(),
            channels: channels.iter().map(|c| (*c).to_owned()).collect(),
            rate_hz: None,
        }
    }
}

/// The streams a device sends: what a pipeline for it may read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Catalogue(Vec<Stream>);

impl Catalogue {
    /// The stream called `name`.
    pub fn get(&self, name: &str) -> Option<&Stream> {
        self.0.iter().find(|s| s.name == name)
    }

    /// The streams, in the order given.
    pub fn iter(&self) -> impl Iterator<Item = &Stream> {
        self.0.iter()
    }
}

impl FromIterator<Stream> for Catalogue {
    fn from_iter<I: IntoIterator<Item = Stream>>(streams: I) -> Self {
        Self(streams.into_iter().collect())
    }
}
