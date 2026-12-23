//! Signal-processing building blocks for models: filters, spectra, wavelets, envelopes,
//! summaries, coherence between channels, coupling between rhythms, heartbeats, breathing and the red to infrared ratio from a pulse
//! signal, and moments that stand out (peaks, abrupt changes of level).
//!
//! Each block comes in the form a step-by-step model needs. Filters carry their state from one
//! call to the next, so filtering a signal in pieces gives the same numbers as filtering it
//! whole. The numerics follow SciPy's (`butter`, `sosfilt`, `sosfiltfilt`, `iirnotch`,
//! `periodogram`, `welch`, `hilbert`, `coherence`) and are tested against values computed with it.

mod asr;
mod envelope;
mod events;
mod filter;
mod heart;
mod pulse;
mod relate;
mod spectrum;
mod stats;
mod wavelet;

pub use asr::{Asr, AsrCalibration, asr_calibrate};
pub use envelope::{Analytic, analytic};
pub use events::{JumpSettings, Jumps, Peak, PeakSettings, Peaks, RunningScale};
pub use filter::{Design, Filter, Section, Start, filtfilt};
pub use heart::{Heart, heart};
pub use pulse::{Breathing, Oxygen, breathing, oxygen};
pub use relate::{Coupling, CouplingSums, CrossSpectrum, Recent, correlation, coupling, cross_spectrum};
pub use spectrum::{Spectrum, magnitude, periodogram, welch};
pub use stats::{Quality, Summary, quality, summary};
pub use wavelet::{morlet, scalogram};
