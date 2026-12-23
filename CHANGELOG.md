# Changelog

## Unreleased

- **`signalgraph`: the pipeline engine is a crate of its own.** The signal-processing blocks, `Pipeline`,
  `Stepper` and the `Model` trait moved out of `frenz-model` and no longer know the band: a program gives
  the streams its device sends as a `Catalogue`, so other devices can use the same pipelines.
  `frenz-model` keeps the band's streams, built-in models and recordings, and re-exports the rest under
  the same names. Model files are unchanged. In Rust, `Stepper`, `dsp` and `fingerprint_dir` now return
  `signalgraph::Error`, which converts into `frenz_model::Error`.
- **Fix: a restart of the pulse sensor no longer passes for a clean pulse.** After a pause of a second
  or two the band's sensor sends one sample far off the light level, the same in both lights; `oxygen`
  read that as a perfectly matching pulse (quality 1, a saturation near 74) and `breathing` as a slow
  swing. Both now give nothing for a stretch holding such a sample.
- **Breathing and oxygen from the pulse sensor.** Two blocks, `breathing` (breaths a minute from the slow
  swing of a pulse channel) and `oxygen` (the red to infrared ratio of the pulse and the saturation it
  suggests), in Rust, Python (`openfrenz.dsp`) and pipelines, and two built-in models of the same names.
  Experimental: uncalibrated and not checked against a reference instrument.
- **`Pipeline::from_config`** builds a pipeline from a config in memory, checked as a folder's is; unknown
  keys are ignored, so an editor can keep its own notes in the config.
- **Private models with a token in hand.** `resolve_with` and `fetch_with` (Rust) and
  `Pipeline(source, token=...)` (Python) read Hugging Face repositories with a given token. A
  repository that cannot be read gives a new `Error::Access` saying whether a token or an invitation
  is missing. A branch fetched before is used from the local copy when Hugging Face cannot be
  reached. `HF_ENDPOINT` points at a mirror.
- **`frenz-model`: run models on recordings and live bands.** A `Model` names the streams it
  reads (any the band sends; required, preferred, or taken as they arrive) and is run one step at
  a time by `run_recording` or `Live`, with a reset wherever data is missing. `Registry` loads
  model files (`config.json`, `model.safetensors`) from a folder or, with the `hub` feature, from
  the Hugging Face Hub. See the [Rust guide](docs/RUST.md#run-a-model).
- **Signal-processing blocks** (`frenz_model::dsp`): Butterworth, notch and DC-removal filters
  that carry their state across steps, zero-phase filtering, power spectra and band power,
  envelope and phase, coherence between channels, phase-amplitude coupling, summaries and
  quality checks. Tested against SciPy.
- **Pipelines: models as data.** `Pipeline` runs a model described by `config.json` alone, a list
  of blocks and how they connect, with stored numbers and small networks (dense, LSTM) read from
  `model.safetensors`. See the [Rust guide](docs/RUST.md#models-as-data-pipelines).
- Pipelines can use a stream when it is there (`"required": false`) and take slow streams as
  they arrive (`"arrived": true`); skipped steps are counted by the stream that was missing.
- More blocks: Morlet wavelets, heartbeats and heart-rate variability from the pulse sensor, and
  artifact subspace reconstruction (calibration and cleaning), each also usable in a pipeline.
- **Python: `openfrenz.dsp` and `openfrenz.Pipeline`.** The same blocks on NumPy arrays, and
  pipelines loaded from a folder or the Hugging Face Hub that score a recording (`run`) or a band
  as it streams (`stream`). See [Models and signal processing](docs/MODELS.md).
- **Eye and brow signals.** New pipeline blocks `mix` (weighted sums of channels), `peaks` (peaks
  that stand out, with their times) and `jumps` (a level followed through abrupt changes), and the
  `log_sd` statistic.
- **Shares, ratios and averages.** `band_power` can measure magnitude instead of power, integrate with
  Simpson's rule and leave out the window; new blocks `ratios` (any measure over any other, channel by
  channel), `average` (a measure over channels) and `phase_amplitude` (one band's phase against another's
  envelope).
- **Matching another cleaner.** `asr` takes a weighting filter, covariance averaged over windows, where its
  crossfade starts, a filter chain run inside it and repeated passes; `filter` can start as if a value had
  been held for ever. Enough to reproduce a trained model's cleaning sample for sample.
- **Models that come with openfrenz**, loaded by name: `eog` (blinks and horizontal gaze) and
  `brow-emg` (forehead muscle activity), both from the EEG stream, `heart` (heart rate and its variability from the
  pulse sensor) and `head` (how the head is held and how much it moves and turns, from the motion
  sensors, with a new `tilt` block) and `eeg-power` (power in the usual EEG bands). All are experimental; see
  [Models that come with openfrenz](docs/MODELS.md#models-that-come-with-openfrenz).
- **Model outputs in exported sessions.** `frenz export --model NAME` and
  `openfrenz.export(..., models=[...])` run models over a recording and write what each gives as
  a table. `session.json` records the model's name, version, a fingerprint of its files and the
  openfrenz version that ran it, so sessions made with an older model can be found and exported
  again.
- The minimum Rust version is 1.89, which a dependency already required.
- The live sample buffers moved from the Python bindings into `frenz_model::streams`, so Rust
  programs get the same timed, segmented samples Python does.

## 0.3.0

- **Python bindings.** `pip install openfrenz` now gives the whole client, not only the loader:
  `scan`, `connect`, `replay`; live streams as NumPy chunks with `to_pandas()` and `to_polars()`;
  events; commands by name; `export` and `summary`. Recording is on by default. The wheel also
  installs the `frenz` command. See the [Python guide](docs/PYTHON.md).
- **Fix: recordings stopped after 10 minutes.** The band powers itself off 10 minutes after the
  stream start unless it receives a session-running notice (`0e 02`). The start sequence now sends
  it (`Command::StartSession`).
- **Fix: heart rate and SpO2 values.** The reading is byte 4 of the packet and byte 5 flags a
  missing reading; the two were swapped, so `value` held the flag and `check` the reading. Exports
  of older recordings come out corrected when re-exported.
- Replay (`Band::replay`): play a recording back through the same path live data takes. It
  reproduces recorded stream starts.
- `ConnectOptions::notify` selects which characteristics to subscribe to.
- `frenz_export::recording::summarize`; segment rules shared between exports and live use
  (`Segmenter`).
- `frenz-cli` is now also a library (`frenz_cli::run`).

## 0.2.1

- Reconnection accepts only the same physical device as the original connection, not any device
  advertising the same name.

## 0.2.0

- **Automatic reconnection.** If the link is lost, `Band` reconnects, re-runs the start sequence and
  keeps subscribers and recorders attached. New events `Reconnecting`, `Reconnected`,
  `ReconnectFailed`; `ConnectOptions::reconnect`; `frenz record --no-reconnect` and
  `--reconnect-seconds`. `Band::info()` now returns an owned value.
- Export: a pause in a stream always starts a new segment (previously a stream restarted after a
  pause could be fitted as one segment with a wrong rate).
- `frenz::synth::write_recording_with_pause` for testing.
- Hardware notes: stream-control mask bits, battery-voltage status value, stream alignment measured
  with a tap test, tentative gyroscope scale.

## 0.1.0

Initial release: protocol decoders, Bluetooth LE client with crash-safe recording, Parquet export
with estimated sample times, the `frenz` command-line tool and the Python loader.
