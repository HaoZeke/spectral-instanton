# spectral-instanton

`spectral-instanton` computes instanton tunnelling factors for chemical
reaction rates.

Below the crossover temperature of a reaction, the dominant tunnelling
path is a periodic orbit in imaginary time on the upturned potential
energy surface, the instanton. This software represents that orbit as a
dealiased cosine series, finds it with Newton's method on a
Clenshaw–Curtis grid, and evaluates the fluctuation factor around it as a
Hill determinant. It reports `ln κ`: the logarithm of the ratio of the
instanton rate to quantum harmonic transition-state theory.

What you get:

- a command, `spectral-instanton rate|orbit|scan`, driven by one TOML file
  per system, that writes JSON or CSV;
- a Rust library with the same routes and a `Pes` trait for your own
  potential energy surface;
- an optional Python module that runs the same TOML workflow;
- a companion crate, `generic-pes-rate`, with a finite-bead ring-polymer
  rate for comparison.

Every reported number carries a stopping bar, and a calculation that
cannot meet its checks is reported as a typed refusal instead of a rate.
The [limitations](limitations.md) page says where those checks stop.

Start with [installation](install.md), then the
[quickstart](quickstart.md).
