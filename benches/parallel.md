# Parallel selection

Run the benchmark from the repository root. Set the pool size before starting
each process.

```sh
for n in 1 2 4 8; do
    RAYON_NUM_THREADS=$n cargo test --release --locked --features parallel \
        --lib parallel::bench::selection -- --ignored --nocapture
done
```

The [benchmark](../src/parallel/bench.rs) compares `with_serial_selection`
with automatic scheduling in the same binary. It alternates which runs first
and reports median elapsed milliseconds across eight measured pairs after a
warm-up pair. Each pair starts from the same Xoshiro256++ seed. The test
checks every output in order and the next four RNG outputs outside the timer.
Input preparation, index construction and cloning before removals are excluded.

## Choosing a worker count

Run the worker sweep by itself. It creates local pools of 1, 2, 4, 6, 8 and
10 workers and measures one selection at a time. The `RAYON_NUM_THREADS`
setting for the global pool has no effect on this sweep.

```sh
cargo test --release --locked --features parallel --lib \
    parallel::bench::worker_counts -- --ignored --nocapture
```

Each case gets one warm-up per pool and twelve measured draws per pool.
All six pools start each round with the same input and seed. The test
rotates the starting pool and reverses the order on the second cycle so
each pool runs in each position twice. The timer starts inside the pool
and stops when the selection returns. The test compares ordered rows and
the next four RNG outputs after every draw.

The [timings](worker_counts.csv) cover two runs of the same 69 cases on a
10-core M1 Pro with eight performance cores, two efficiency cores and 16 GiB
of RAM. Each `ms_*` column gives median milliseconds at that pool size.
`pick` is the smallest tested pool whose median was at most 1.05 times the
best median **in that run**. The README uses the smallest pool that met
the cutoff in **both** runs. Timings near the cutoff can change the pick.
For paths that run serially, such as Fisher's small unique proposals,
differences of a few microseconds between pools are timing noise.

- `n` is the population, `digits` the decimal precision and `k` the sample
  size. Bernoulli chooses its own sample size (`auto`). Its uniform input
  gives about half the population on average.
- `slice` draws weights from a uniform distribution. `slice-256` cycles
  through 256 weights. Both use the same scaling as the
  [slice benchmark](slice_pps.md).
- `indexed` measures PPS on a prebuilt vector-backed index. Fisher and
  Bernoulli use the same backend. The `-remove` cases clone the index before
  timing the draw and removal.

For applications running independent simulations concurrently, measure
overall throughput too. These measurements cover the latency of one call
with a warm pool and exclude scheduling that call from outside the pool.

## Dense PPS row grouping

Run the [crossover benchmark](../src/pps/bench.rs) by itself.

```sh
cargo test --release --locked --features parallel --lib \
    pps::bench::grouping_crossover -- --ignored --nocapture
```

The [raw results](grouping.csv) record two runs of 191 cases each on the
same M1 Pro. Each row gives the pool size, input length, precision, input
distribution, number of distinct weights after rounding and draw count.
`cycle` repeats equally spaced weights in order. `uniform` uses random
weights from Xoshiro256++ with seed 42. Inputs are scaled to a maximum of
0.999999 before timing.

Each configuration has one warm-up and six timed calls per strategy. The
benchmark rotates and reverses the order so each strategy runs twice in
each position. It times a draw on prepared weights inside a warm Rayon pool.
The timer covers validation, quantization, histogram construction, grouping
and sampling. All three strategies use the same draw seed in each round.
The test compares every position in order and the next four RNG outputs
outside the timer.

- `single_ms` keeps parallel preparation and counting but groups rows on
  one thread, as in 0.5.1. This differs from `with_serial_selection`, which
  also disables parallel preparation and counting.
- `partitioned_ms` forces grouping across all eligible partitions.
- `auto_ms` times the public `sample_pps_indices_with_rng` call. The
  `grouping` column gives its choice. All three times are medians in ms.

### How the cutoff works

The sampler splits the input into contiguous pieces. The partition count
is the smallest of the pool size, eight, and
`floor(n / max(131_072, 10^digits))`. It takes at least two pieces to
group rows in parallel. This requires 2M rows at six digits
and 262,144 rows at lower precision. At higher precision the sparse sort
avoids a dense histogram. The sampler also requires a draw of at most
one quarter of the input and at least three input rows per occupied bin
on average. These limits are implementation choices.

The number of occupied bins comes directly from the histogram. A small
number of bins makes grouping cheap to set up. Each piece stores positions
only for bins that received draws. The last histogram doubles as the total
and is restored before grouping, so no additional full histogram is needed.
The caller draws ranks once per selected bin and uses cumulative counts to
locate each row in input order. For large samples those lookups can cost
more than parallel grouping saves.

### Measured crossover

The table compares the two forced strategies with **eight workers**.
Each speedup is the median time with one grouping thread divided by the
median with partitioned grouping. Values above 1 favor partitioning.
The last column shows what the public API chose in both runs.

| Rows | Digits | Distinct weights | Sample | Run 1 | Run 2 | Automatic grouping |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1M | 4 | 9,999 | 1% | 2.15× | 2.05× | Parallel |
| 1M | 4 | 9,999 | 50% | 0.97× | 0.94× | Single thread |
| 2M | 6 | 256 | 1% | 1.33× | 1.29× | Parallel |
| 2M | 6 | 262,144 | 1% | 1.11× | 1.09× | Parallel |
| 2M | 6 | 666,666 | 1% | 1.04× | 1.05× | Parallel |
| 2M | 6 | 864,625 | 1% | 1.04× | 1.04× | Single thread |
| 3M | 6 | 950,278 | 1% | 1.09× | 1.06× | Parallel |
| 10M | 6 | 256 | 1% | 1.97× | 1.95× | Parallel |
| 10M | 6 | 256 | 25% | 1.20× | 1.20× | Parallel |
| 10M | 6 | 256 | ⅓ | 1.14× | 1.10× | Single thread |
| 10M | 6 | 256 | 50% | 0.99× | 1.05× | Single thread |
| 10M | 6 | 999,957 | 1% | 1.31× | 1.29× | Parallel |
| 10M | 6 | 999,957 | 25% | 1.06× | 1.10× | Parallel |
| 10M | 6 | 999,957 | ⅓ | 1.04× | 1.02× | Single thread |
| 10M | 6 | 999,957 | 50% | 0.99× | 0.98× | Single thread |

At 2M rows, the advantage for a 1% draw shrank as the number of distinct
weights approached the population size. The sample fraction matters too.
At 10M rows, grouping helped at 25% but had little effect at 50%. The 25%
cutoff is conservative. For example, a one-third sample with 256 weights
still benefited on this machine.

Automatic grouping used multiple partitions in 156 of the 191 cases.
In 139 of those cases the public call beat single-threaded grouping in
both runs. In all 156 it finished within 5% of the single-threaded grouping
time or faster in both runs. These are measurements of one draw at a time
on a single machine. The two recorded runs exclude an earlier sweep
interrupted by unrelated CPU load.

### Peak memory

A separate comparison used the 10M-row inputs from
[issue #13](https://github.com/Roenbaeck/digit-bin-index/issues/13), six
digits, the original sample sizes and a single in-place input buffer.
The table reports median peak resident memory in MiB across three fresh
processes per configuration, measured with macOS `/usr/bin/time -l`.
Both builds enabled `parallel` and used Rust 1.97.0-nightly, rand 0.9.5
and Rayon 1.12.0, matching the issue’s prototype setup.

| Input | Rows drawn | Workers | 0.5.1 | With row grouping |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 100,030 | 4 | 161.2 | 163.9 |
| Uniform | 100,030 | 10 | 176.9 | 179.5 |
| 256 weights | 100,390 | 4 | 171.1 | 171.2 |
| 256 weights | 100,390 | 10 | 186.7 | 187.0 |

## Local measurements

Apple M1 Pro, 16 GiB RAM, Rust 1.98.0, four Rayon workers. Times vary with
hardware, bin occupancy and sample size.

| Selection | Rows | Digits | Serial (ms) | Automatic (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slice PPS, uniform | 1M | 4 | 5.79 | 2.18 | 2.66× |
| Slice PPS, uniform | 1M | 6 | 13.19 | 11.37 | 1.16× |
| Slice PPS, uniform | 10M | 6 | 72.25 | 39.47 | 1.83× |
| Slice PPS, 256 weights | 10M | 6 | 44.46 | 14.44 | 3.08× |
| Slice PPS, uniform | 1M | 8 | 42.55 | 26.80 | 1.59× |
| Indexed PPS | 1M | 6 | 21.58 | 17.76 | 1.21× |
| Indexed PPS with removal | 1M | 6 | 28.06 | 24.36 | 1.15× |
| Bernoulli | 1M | 5 | 14.29 | 10.93 | 1.31× |
| Bernoulli | 1M | 6 | 56.62 | 41.39 | 1.37× |
| Bernoulli with removal | 1M | 6 | 63.85 | 46.66 | 1.37× |
| Fisher | 1M | 5 | 75.60 | 45.67 | 1.66× |
| Fisher with removal | 1M | 5 | 77.19 | 46.95 | 1.64× |

The slice cases use the inputs and sample sizes from the [slice benchmark](slice_pps.md).
Here the timer starts with the scaled weights and a known sample size. The
indexed cases use vector-backed bins and uniform weights between 0.000001 and
0.999999. PPS draws 10,000 rows and Fisher draws 100,000. Bernoulli draws a
random number of rows.

## When parallel work pays off

The cutoffs are implementation choices and may change with further profiling.

- Slice preparation starts at 262,144 rows. Each dense partition owns its
  histogram. At most eight histograms are live, with at most one million
  32-bit counters each. Sparse sorting breaks ties by original position.
- An indexed traversal needs at least six digits and 200,000 rows. The
  sampler processes roughly the first sixteenth of the population in weight
  order. If that yields fewer than 10,000 bins, it finishes serially. In a
  separate sweep with 1M rows over 20,000 weights, scheduling subtrees took
  1.09 ms versus 0.93 ms serially for PPS. With the occupancy check both
  paths took about 0.82 ms in the repeat run.
- Bernoulli prepares distributions in batches of at most 65,536, starting
  at that many occupied bins. The caller's RNG samples them in bin order.
- Fisher builds independent convolution blocks in parallel starting at
  16,384 bins when the convolution path applies. Each block keeps the same
  floating-point operation order. The algorithm still conditions on one
  total across all blocks.
