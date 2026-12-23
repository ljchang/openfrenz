//! Finding model files and the code that loads them.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use signalgraph::{Model, fingerprint};

use crate::Error;

/// Key in `config.json` that names the kind of model the folder holds.
pub const CONFIG_KEY: &str = "openfrenz_model";

/// The kind of model the folder `dir` holds, from its `config.json`.
pub fn kind(dir: &Path) -> Result<String, Error> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| Error::Files(format!("{}: {e}", path.display())))?;
    let config: serde_json::Value = serde_json::from_str(&text)?;
    config
        .get(CONFIG_KEY)
        .and_then(|v| v.as_str())
        .map(str::to_owned)
        .ok_or_else(|| Error::Files(format!("{}: no {CONFIG_KEY} entry", path.display())))
}

type Loader = Box<dyn Fn(&Path) -> Result<Box<dyn Model>, Error> + Send + Sync>;

/// The kinds of model a program can load.
///
/// A program lists the model code it was built with; [`Registry::load`] then picks the loader the
/// model files ask for.
#[derive(Default)]
pub struct Registry {
    loaders: BTreeMap<String, Loader>,
}

impl Registry {
    /// A registry without any model.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds the loader for models of `kind`: a function from the model folder to the model.
    #[must_use]
    pub fn with<F>(mut self, kind: &str, loader: F) -> Self
    where
        F: Fn(&Path) -> Result<Box<dyn Model>, Error> + Send + Sync + 'static,
    {
        self.loaders.insert(kind.to_owned(), Box::new(loader));
        self
    }

    /// Adds [`crate::Pipeline`]: models described entirely by their files.
    #[must_use]
    pub fn with_pipelines(self) -> Self {
        self.with(crate::Pipeline::KIND, |dir| {
            Ok(Box::new(crate::Pipeline::from_dir(dir)?) as Box<dyn Model>)
        })
    }

    /// The kinds that can be loaded.
    pub fn kinds(&self) -> impl Iterator<Item = &str> {
        self.loaders.keys().map(String::as_str)
    }

    /// Loads the model in the folder `dir`.
    pub fn load_dir(&self, dir: &Path) -> Result<Box<dyn Model>, Error> {
        let kind = kind(dir)?;
        match self.loaders.get(&kind) {
            Some(loader) => loader(dir),
            None => {
                let known: Vec<_> = self.kinds().collect();
                Err(Error::UnknownKind {
                    kind,
                    known: if known.is_empty() {
                        "none".into()
                    } else {
                        known.join(", ")
                    },
                })
            }
        }
    }

    /// Loads a model from a folder, by the name of one that comes with openfrenz, or (with the
    /// `hub` feature) from a Hugging Face repository; see [`resolve`].
    pub fn load(&self, source: &str) -> Result<Box<dyn Model>, Error> {
        self.load_dir(&resolve(source)?)
    }
}

/// Models that come with openfrenz: their names and `config.json` files. None needs stored numbers.
pub const BUILT_IN: [(&str, &str); 7] = [
    ("eog", include_str!("../models/eog/config.json")),
    ("brow-emg", include_str!("../models/brow-emg/config.json")),
    ("heart", include_str!("../models/heart/config.json")),
    ("breathing", include_str!("../models/breathing/config.json")),
    ("oxygen", include_str!("../models/oxygen/config.json")),
    ("head", include_str!("../models/head/config.json")),
    ("eeg-power", include_str!("../models/eeg-power/config.json")),
];

/// The folder for `source`: itself if it is a folder; a model that comes with openfrenz if it
/// is one of their names ([`BUILT_IN`]); otherwise, with the `hub` feature, the Hugging Face
/// repository of that name (`owner/name` or `owner/name@revision`), fetched with [`fetch`].
pub fn resolve(source: &str) -> Result<PathBuf, Error> {
    resolve_source(source, None)
}

/// [`resolve`], reading Hugging Face repositories with `token` instead of the one in the
/// environment or the command-line login. For programs that keep their own credentials.
#[cfg(feature = "hub")]
pub fn resolve_with(source: &str, token: Option<&str>) -> Result<PathBuf, Error> {
    resolve_source(source, token)
}

fn resolve_source(source: &str, token: Option<&str>) -> Result<PathBuf, Error> {
    let path = Path::new(source);
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    if let Some((name, config)) = BUILT_IN.iter().find(|(name, _)| *name == source) {
        // Written where models are kept, under what the file holds, so that a new version of
        // openfrenz never reads an older one's copy.
        let dir = cache()?
            .join("built-in")
            .join(name)
            .join(fingerprint(&[config.as_bytes(), &[]]));
        let file = dir.join("config.json");
        if std::fs::read_to_string(&file).ok().as_deref() != Some(*config) {
            std::fs::create_dir_all(&dir)?;
            std::fs::write(&file, config)?;
        }
        return Ok(dir);
    }
    remote(source, token)
}

#[cfg(feature = "hub")]
fn remote(source: &str, token: Option<&str>) -> Result<PathBuf, Error> {
    let (repo, revision) = source.split_once('@').unwrap_or((source, "main"));
    fetch_with(repo, revision, token)
}

#[cfg(not(feature = "hub"))]
fn remote(source: &str, _token: Option<&str>) -> Result<PathBuf, Error> {
    let known: Vec<&str> = BUILT_IN.iter().map(|(name, _)| *name).collect();
    Err(Error::Files(format!(
        "{source}: not a folder, and not a model that comes with openfrenz ({})",
        known.join(", ")
    )))
}

fn home() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

fn cache() -> Result<PathBuf, Error> {
    if let Some(dir) = std::env::var_os("OPENFRENZ_CACHE") {
        return Ok(PathBuf::from(dir));
    }
    home()
        .map(|h| h.join(".cache/openfrenz"))
        .ok_or_else(|| Error::Fetch("no home folder for the model cache; set OPENFRENZ_CACHE".into()))
}

/// Fetches the model files of the Hugging Face repository `repo` (`owner/name`) at `revision`
/// (a branch, tag or commit) and returns the folder holding them.
///
/// Files are kept per commit under `~/.cache/openfrenz` (or `OPENFRENZ_CACHE`); see
/// [`signalgraph::hub::fetch`]. Private repositories need a token in `HF_TOKEN` or a Hugging Face
/// command-line login; see [`fetch_with`] to give one.
#[cfg(feature = "hub")]
pub fn fetch(repo: &str, revision: &str) -> Result<PathBuf, Error> {
    fetch_with(repo, revision, signalgraph::hub::token().as_deref())
}

/// [`fetch`] with `token` instead of the one in the environment or the command-line login.
#[cfg(feature = "hub")]
pub fn fetch_with(repo: &str, revision: &str, token: Option<&str>) -> Result<PathBuf, Error> {
    Ok(signalgraph::hub::fetch(&cache()?, repo, revision, token)?)
}
