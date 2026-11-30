# Python interface

The Python module runs the same TOML workflow as the command. It is a thin
layer over the Rust library, defined in
`crates/spectral-instanton/src/python.rs`.

## Build and install

Needs Python 3.9 or newer, the [build prerequisites](install.md), and
[maturin](https://www.maturin.rs). In a virtual environment:

```sh
cd crates/spectral-instanton
python -m pip install maturin
maturin develop --release
```

`pyproject.toml` enables the `pyo3` and `gpridge` cargo features for this
build. The gpridge library is loaded only when a configuration of kind
`gpridge` is run.

## `spectral_instanton.run`

```python
spectral_instanton.run(config, command="rate", format="json") -> str
```

| Argument | Type | Meaning |
|---|---|---|
| `config` | `str` | Path of the TOML configuration. See the [configuration reference](config.md). |
| `command` | `str` | `"rate"`, `"orbit"` or `"scan"`. |
| `format` | `str` | `"json"` or `"csv"`. |

Returns the report as a string, byte for byte what the command prints for
the same arguments. See the [output reference](output.md).

Raises:

- `ValueError` for an unknown `command` or `format`;
- `RuntimeError` when the configuration cannot be read or the run cannot
  start, with the message the command would print.

A temperature that is refused does not raise. It appears as a row with
`status` `refused` in the returned report, so check the rows.

```python
import json
import spectral_instanton

report = json.loads(
    spectral_instanton.run("examples/config/eckart.toml", command="rate")
)
for row in report["results"]:
    if row["status"] == "ok":
        print(row["temperature_k"], row["ln_kappa"], row["stopping_bar"]["total"])
    else:
        print(row["temperature_k"], "refused:", row["refusal"]["reason"])
```

## `spectral_instanton.__version__`

The crate version as a string, for example `"0.2.0"`.

## What is not exposed

The module has no interface for passing a Python callable as the potential
energy surface. Surfaces are the kinds the configuration file names.
