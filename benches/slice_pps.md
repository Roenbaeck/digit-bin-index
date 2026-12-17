# One-shot PPS sampling

The [benchmark](slice_pps.rs) compares one draw from a slice with building,
using and dropping a fresh index from the same checkout. It reproduces the
three serial workloads in [issue #12](https://github.com/Roenbaeck/digit-bin-index/issues/12).

```sh
cargo bench --locked --bench slice_pps
```

Both timers start with the same probability slice. They include summing
probabilities, rounding the sum to obtain `k`, scaling weights to six digits,
sampling, converting the output to row positions and dropping temporary
storage. The benchmark alternates which method runs first and reports the
median of six runs after one warm-up. It checks every returned row in order
and the next four RNG outputs outside the timer.

The uniform inputs use `Xoshiro256PlusPlus` seeded with 42 and probabilities
in `[0, 0.02)`. The repeated input cycles through 256 values from 1/12800 to
256/12800. Each draw starts with seed 2027.

## Local results

On an Apple M1 Pro with 16 GiB RAM and Rust 1.98.0, a separate comparison
used the published `digit-bin-index 0.4.4`, `rand 0.9.5` and
`rand_xoshiro 0.7.0`. The in-tree index also benefits from the shared PPS
allocator changes. All three implementations returned identical ordered
positions and subsequent RNG values.

| Six-digit input | Draws | 0.4.4 index | In-tree index | Slice | Peak MiB, 0.4.4 → slice |
|---|---:|---:|---:|---:|---:|
| 1M uniform | 10,004 | 78.96 ms | 69.91 ms | 16.11 ms | 135.4 → 43.9 |
| 10M uniform | 100,030 | 366.06 ms | 354.60 ms | 88.02 ms | 502.0 → 229.6 |
| 10M repeated | 100,390 | 185.55 ms | 185.95 ms | 56.73 ms | 397.0 → 235.7 |

Peak resident memory includes the input and scaling buffers. Each peak is
the median of three fresh processes. To measure a single case, set `bin` to
the benchmark executable printed by `cargo bench --bench slice_pps --no-run`.
On macOS, `/usr/bin/time -l` reports maximum resident set size in bytes.

```sh
DBI_CASE=uniform10/slice /usr/bin/time -l "$bin"
DBI_CASE=uniform10/index /usr/bin/time -l "$bin"
```

The available inputs are `uniform1`, `uniform10` and `repeated10`. The
histogram uses at most one million 32-bit counters. Only bins with selected
rows need a list of positions. Sparse inputs and precisions above six use
a sort by quantized weight and original row, with scratch space linear in
the population size.

## Comparison with item-level systematic sampling

An independent run with [`envisim_samplr 0.9.0`](https://docs.rs/envisim_samplr/0.9.0/envisim_samplr/systematic/trait.SystematicSampling.html)
used the same input and quantized each weight before scaling the probabilities
to sum to `k`. None of these workloads contained certainty items. Timings
include that preparation and use `envisim_utils 0.8.0`'s `SmallRng` seeded
with 2027. These crates are external to this repository's benchmark.

| Input | Provided row order | Random row order | Random bin order, slice |
|---|---:|---:|---:|
| 1M uniform | 5.08 ms | 7.68 ms | 16.11 ms |
| 10M uniform | 51.47 ms | 177.89 ms | 88.02 ms |
| 10M repeated | 50.63 ms | 172.24 ms | 56.73 ms |

Item-level sampling in the supplied order was fastest here. Randomizing
individual rows cost less than binning at 1M rows and more at 10M. These
designs can agree on each row's inclusion probability while differing in
which rows occur together and how they consume random numbers.
