# signalgraph

Signal processing pipelines written as data. A pipeline is a `config.json` that wires standard blocks (filters, band
power, wavelets, heartbeats, small networks) into a graph, and runs step by step on live or recorded streams with the
same results.

It is not tied to any device: the program using it lists the streams its device sends (`Catalogue`) and pushes samples
in (`Stepper`). [`frenz-model`](../frenz-model) does this for the FRENZ brainband.

```toml
signalgraph = { git = "https://github.com/ljchang/openfrenz.git" }
```
