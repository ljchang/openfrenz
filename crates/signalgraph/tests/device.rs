//! Pipelines for a device this crate has never heard of: the streams come from the program.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use serde_json::{Value, json};
use signalgraph::{Catalogue, Error, Pipeline, Stepper, Stream};

fn wristband() -> Catalogue {
    [
        Stream::steady("PPG", &["PPG_IR", "PPG_RED", "PPG_GREEN"], 25.0),
        Stream::steady("EDA", &["EDA", "EDL"], 15.0),
        Stream::steady("IMU", &["AX", "AY", "AZ", "GX", "GY", "GZ", "MX", "MY", "MZ"], 25.0),
        Stream::irregular("HR", &["HEART_RATE"]),
    ]
    .into_iter()
    .collect()
}

fn config(step: Value, inputs: Value, nodes: Value, outputs: Value) -> Value {
    json!({"name": "t", "version": "1", "step": step, "inputs": inputs, "nodes": nodes, "outputs": outputs})
}

fn refused(config: &Value) -> String {
    match Pipeline::from_config(config, &wristband()) {
        Err(Error::Files(why)) => why,
        Err(other) => other.to_string(),
        Ok(_) => String::new(),
    }
}

#[test]
fn streams_of_any_width_and_rate_line_up() {
    let config = config(
        json!({"stream": "EDA", "samples": 15}),
        json!({"IMU": {"samples": 25}}),
        json!([
            {"name": "level", "op": "summary", "in": "EDA", "stats": ["mean"]},
            {"name": "move", "op": "summary", "in": "IMU", "stats": ["mean"]}
        ]),
        json!(["level", "move"]),
    );
    let mut stepper = Stepper::new(Pipeline::from_config(&config, &wristband()).unwrap()).unwrap();
    // Fractions of a microsiemens must survive, and all nine movement channels.
    let times = |n: u32, rate: f64| (0..n).map(|i| f64::from(i) / rate).collect::<Vec<_>>();
    let imu: Vec<Vec<f64>> = (0..9).map(|c| vec![f64::from(c) + 0.25; 50]).collect();
    stepper.push("IMU", &times(50, 25.0), &imu, None, false);
    stepper.push(
        "EDA",
        &times(30, 15.0),
        &[vec![1.647; 30], vec![-18770.5; 30]],
        None,
        false,
    );
    let out = stepper.pop(true).unwrap();
    assert_eq!(out.len(), 2);
    let expected: Vec<f64> = [1.647, -18770.5]
        .into_iter()
        .chain((0..9).map(|c| f64::from(c) + 0.25))
        .collect();
    for step in &out {
        assert_eq!(step.values.len(), expected.len());
        for (got, want) in step.values.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-9, "{got} is not {want}");
        }
    }
}

#[test]
fn a_stream_the_device_lacks_is_refused_by_name() {
    let nodes = json!([{"name": "a", "op": "summary", "in": "eeg", "stats": ["mean"]}]);
    let why = refused(&config(
        json!({"stream": "eeg", "samples": 250}),
        json!({}),
        nodes,
        json!(["a"]),
    ));
    assert!(why.contains("eeg is not a stream the device sends"), "{why}");
}

#[test]
fn samples_of_an_irregular_stream_are_refused() {
    let nodes = json!([{"name": "a", "op": "summary", "in": "HR", "stats": ["mean"]}]);
    let why = refused(&config(
        json!({"stream": "HR", "samples": 5}),
        json!({}),
        nodes,
        json!(["a"]),
    ));
    assert!(why.contains("no steady rate"), "{why}");
}
