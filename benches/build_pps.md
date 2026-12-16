# Building a fresh index for PPS

The [benchmark](../src/build_bench.rs) reproduces [issue #11](https://github.com/Roenbaeck/digit-bin-index/issues/11)
and forces both builders on the same input. It uses `Xoshiro256PlusPlus` with
seed 42, consecutive IDs and uniform probabilities below 0.02. The repeated
case rounds scaled weights up to one of 64 levels before clamping. Both use
the rounded sum of the original probabilities as the sample size. At one
million items this gives 10,004 draws.

```sh
cargo test --locked --release --lib build_bench -- --ignored --nocapture
```

The sweep compares the ordered samples from identical RNG states at each
precision. Each row reports microseconds. The four-digit case is a sensitivity
check because changing precision changes the inclusion probabilities.

## One million items

These are medians of seven fresh processes per case on an Apple M1 Pro with
16 GiB RAM and Rust 1.98.0. Build time includes index initialization. Peak
resident memory includes the input, temporary storage, index and draw.

| Weights | Digits | Builder | Build (ms) | PPS (ms) | Drop (ms) | Peak (MiB) |
|---|---:|---|---:|---:|---:|---:|
| Uniform | 6 | Per item | 164.73 | 52.04 | 34.16 | 162.6 |
| Uniform | 6 | Grouped | 43.30 | 28.43 | 13.33 | 135.8 |
| Uniform | 4 | Per item | 34.39 | 0.84 | 0.40 | 66.7 |
| Uniform | 4 | Grouped | 13.15 | 0.68 | 0.21 | 42.6 |
| Repeated | 6 | Per item | 34.95 | 0.21 | 0.02 | 64.5 |
| Repeated | 6 | Grouped | 13.09 | 0.19 | 0.02 | 49.2 |
| Repeated | 4 | Per item | 27.41 | 0.21 | 0.01 | 64.5 |
| Repeated | 4 | Grouped | 12.18 | 0.18 | 0.01 | 41.6 |

For peak memory, run `cargo test --locked --release --lib --no-run` and use
the test executable it prints as `$bin`. Run each case separately. On macOS
the following command reports maximum resident set size in bytes.

```sh
DBI_CASE=uniform/6/grouped /usr/bin/time -l "$bin" build_bench --ignored --nocapture
```

Choose `uniform` or `repeated`, `6` or `4`, and `per_item` or `grouped`.
On Linux use `/usr/bin/time -v` and read the maximum resident set size in KiB.

## Where grouping helps

Across seven sweeps, the first tested sizes with a faster median grouped
build at four digits were 2,500 uniform items and 1,000 repeated items. At
six digits the uniform case crossed over at 25,000 items. For repeated
weights the builders were close at 50,000 and grouping won at 100,000.
These crossovers depend on hardware and allocator behavior.

The sweep also times separate diagnostic passes. For six-digit uniform
weights, median validation and staging took 9.7 ms, digit expansion 2.6 ms,
allocating an empty tree with the same shape and reserved bins 19.2 ms, and
per-item insertion into that tree 113.5 ms. The production paths combine
steps, so the diagnostic times should be interpreted separately.

The automatic cutoff is conservative. Requiring at least half as many items
as possible weight slots caps the histogram at two offsets per item. On
64-bit targets the offsets, scaled weights and grouped IDs together need at
most 28 bytes per item, compared with 32 bytes for staged digit paths.
At six digits this enables grouping from 500,000 items. At four digits it
starts at 5,000. The minimum batch size at any precision is 256.
