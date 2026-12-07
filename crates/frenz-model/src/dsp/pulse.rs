//! What a pulse (PPG) signal carries besides the beats: breathing, and the red to infrared ratio
//! that oxygen saturation is read from.

use super::filter::{Design, filtfilt};
use super::relate::correlation;
use super::spectrum::periodogram;

/// Breathing found in a stretch of pulse signal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Breathing {
    /// Breaths per minute, between 6 and 30. `NaN` when no rate stands out or the signal has
    /// gaps (see [`breathing`]).
    pub rate_bpm: f64,
    /// The share of the slow part of the signal (6 to 30 cycles a minute) that lies within
    /// 2 cycles a minute of that rate. Near 1 for steady breathing that shows clearly; a drifting
    /// signal with no breathing in it gives 0.3 or less.
    pub quality: f64,
}

/// Whether `x` is a number above zero (`NaN` is not).
fn positive(x: f64) -> bool {
    x > 0.0
}

/// How far outside its usual range a sample may lie, in widths of that range, before the stretch is
/// taken to hold a restart of the sensor. On a band, clean stretches stay within 2 and a restart is
/// near 100 or more.
const RESTART_WIDTHS: f64 = 10.0;

/// Whether `light` is a stretch of light level that can be read: every value above zero and none
/// far outside the range the rest lie in.
///
/// The band's pulse sensor now and then stops for a second or two and starts again with one sample
/// far off the light level and a few more a little off it. Filtered, that jump is far larger than
/// the pulse and the same in both lights, so it would pass for a strong, clean signal. The range is
/// that of the middle nine tenths of the values, which a strong pulse or a deep breath fills and a
/// few samples of a restart do not move.
fn steady(light: &[f64]) -> bool {
    if light.iter().any(|v| !positive(*v)) {
        return false;
    }
    let mut sorted = light.to_vec();
    sorted.sort_by(f64::total_cmp);
    let last = sorted.len().saturating_sub(1);
    let at = |share: f64| sorted.get((share * last as f64).round() as usize).copied();
    let (Some(low), Some(high)) = (at(0.05), at(0.95)) else {
        return true;
    };
    let reach = RESTART_WIDTHS * (high - low);
    light.iter().all(|v| *v >= low - reach && *v <= high + reach)
}

/// Slowest and fastest breathing looked for, in Hz (6 and 30 breaths a minute).
const BREATH_HZ: (f64, f64) = (0.1, 0.5);
/// Half the width of the peak counted toward [`Breathing::quality`], in Hz.
const BREATH_PEAK_HZ: f64 = 1.0 / 30.0;

/// Finds the breathing rate in `ppg`, sampled at `rate_hz`, from the slow rise and fall of the
/// light level that each breath causes (the blood returning to the heart changes with the
/// pressure in the chest).
///
/// The signal is band-passed to 0.1–0.6 Hz and the largest peak of its spectrum between 6 and 30
/// cycles a minute is taken as the rate. Give it a minute or so: the rate is resolved to one
/// over the length of the stretch. Movement and slow changes in blood pressure (about 6 a
/// minute) fall in the same range and are not told apart from breathing, so read the rate
/// together with [`Breathing::quality`]. A stretch holding a value of zero or less (the sensor
/// off, or reading its other light) or a sample far off the light level (the sensor starting
/// again) gives no rate.
pub fn breathing(ppg: &[f64], rate_hz: f64) -> Breathing {
    let nothing = Breathing {
        rate_bpm: f64::NAN,
        quality: 0.0,
    };
    if !steady(ppg) {
        return nothing;
    }
    let Ok(design) = Design::bandpass(2, BREATH_HZ.0, 0.6, rate_hz) else {
        return nothing;
    };
    let spectrum = periodogram(&filtfilt(&design, ppg), rate_hz);
    let step = spectrum.resolution_hz;
    let power = &spectrum.density;
    if step <= 0.0 || power.len() < 3 {
        return nothing;
    }
    let inside = |k: usize| (BREATH_HZ.0..=BREATH_HZ.1).contains(&(k as f64 * step));
    // The largest bin in range that is a peak: larger than both neighbours.
    let peak = (1..power.len() - 1)
        .filter(|k| inside(*k))
        .filter(|k| power.get(k - 1) < power.get(*k) && power.get(k + 1) <= power.get(*k))
        .max_by(|a, b| {
            let (pa, pb) = (power.get(*a).copied(), power.get(*b).copied());
            pa.partial_cmp(&pb).unwrap_or(std::cmp::Ordering::Equal)
        });
    let Some(peak) = peak else { return nothing };
    let (Some(below), Some(top), Some(above)) = (power.get(peak - 1), power.get(peak), power.get(peak + 1)) else {
        return nothing;
    };
    // The top of a parabola through the peak and its neighbours, for a rate between bins.
    let bend = below - 2.0 * top + above;
    let shift = if bend < 0.0 { 0.5 * (below - above) / bend } else { 0.0 };
    let hz = (peak as f64 + shift) * step;
    let (mut near, mut all) = (0.0, 0.0);
    for (k, p) in power.iter().enumerate().filter(|(k, _)| inside(*k)) {
        all += p;
        if (k as f64 * step - hz).abs() <= BREATH_PEAK_HZ {
            near += p;
        }
    }
    if !positive(all) {
        return nothing;
    }
    Breathing {
        rate_bpm: 60.0 * hz,
        quality: near / all,
    }
}

/// How the pulse compares between red and infrared light, and the oxygen saturation that
/// usually goes with it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Oxygen {
    /// The size of the pulse as a share of the light level, in red over the same in infrared
    /// (the "ratio of ratios"). About 0.4 to 0.6 at ordinary saturation, larger as it falls.
    pub ratio: f64,
    /// Oxygen saturation in percent by the textbook line `110 − 25 × ratio`, at most 100. **Not
    /// calibrated for any sensor**: read changes within a session, not the level.
    pub spo2_percent: f64,
    /// Correlation between the two pulses, from −1 to 1. Near 1 when both show the same clean
    /// pulse; distrust the ratio below about 0.9.
    pub quality: f64,
}

/// Compares the pulse in `red` and `infrared` light, both sampled at `rate_hz`.
///
/// Each is band-passed to 0.7–3.5 Hz and divided by its light level, and the ratio is the slope
/// of the red pulse against the infrared one. A slope, unlike a ratio of their sizes, is not
/// raised by noise in the red signal, which is the weaker of the two. Everything is `NaN` when
/// either signal holds a value of zero or less or a sample far off its light level (the sensor
/// starting again), or the infrared pulse is flat.
pub fn oxygen(red: &[f64], infrared: &[f64], rate_hz: f64) -> Oxygen {
    let nothing = Oxygen {
        ratio: f64::NAN,
        spo2_percent: f64::NAN,
        quality: f64::NAN,
    };
    let n = red.len().min(infrared.len());
    let (Some(red), Some(infrared)) = (red.get(..n), infrared.get(..n)) else {
        return nothing;
    };
    if n == 0 || !steady(red) || !steady(infrared) {
        return nothing;
    }
    let Ok(design) = Design::bandpass(2, 0.7, 3.5, rate_hz) else {
        return nothing;
    };
    let level = |x: &[f64]| x.iter().sum::<f64>() / n as f64;
    let pulse = |x: &[f64]| {
        let level = level(x);
        filtfilt(&design, x).iter().map(|v| v / level).collect::<Vec<f64>>()
    };
    let (r, i) = (pulse(red), pulse(infrared));
    let (mut ri, mut ii) = (0.0, 0.0);
    for (a, b) in r.iter().zip(&i) {
        ri += a * b;
        ii += b * b;
    }
    if !positive(ii) {
        return nothing;
    }
    let ratio = ri / ii;
    Oxygen {
        ratio,
        spo2_percent: (110.0 - 25.0 * ratio).min(100.0),
        quality: correlation(&r, &i),
    }
}
