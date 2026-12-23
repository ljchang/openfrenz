//! Telling pipeline files apart.

use std::path::Path;

use crate::Error;

/// A short name for the contents of some files: the same bytes always give the same name, and
/// any change gives another. It tells whether two results came from the same model; it is not
/// protection against tampering.
pub fn fingerprint(parts: &[&[u8]]) -> String {
    // FNV-1a, 64 bits, with each part's length mixed in so that moving bytes between parts shows.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |byte: u8| {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for part in parts {
        (part.len() as u64).to_le_bytes().into_iter().for_each(&mut mix);
        part.iter().copied().for_each(&mut mix);
    }
    format!("{hash:016x}")
}

/// The fingerprint of the model files in `dir`: `config.json` and, if there, `model.safetensors`.
pub fn fingerprint_dir(dir: &Path) -> Result<String, Error> {
    let config = std::fs::read(dir.join("config.json"))
        .map_err(|e| Error::Files(format!("{}: {e}", dir.join("config.json").display())))?;
    let stored = std::fs::read(dir.join("model.safetensors")).unwrap_or_default();
    Ok(fingerprint(&[&config, &stored]))
}
