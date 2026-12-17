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

## Local measurements

Apple M1 Pro, 16 GiB RAM, Rust 1.98.0, four Rayon workers. Times vary with
hardware, bin occupancy and sample size.

| Selection | Rows | Digits | Serial (ms) | Automatic (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slice PPS, uniform | 1M | 4 | 5.87 | 3.97 | 1.48× |
| Slice PPS, uniform | 1M | 6 | 13.09 | 11.43 | 1.14× |
| Slice PPS, uniform | 10M | 6 | 70.45 | 47.35 | 1.49× |
| Slice PPS, 256 weights | 10M | 6 | 42.66 | 21.40 | 1.99× |
| Slice PPS, uniform | 1M | 8 | 40.75 | 25.46 | 1.60× |
| Indexed PPS | 1M | 6 | 18.61 | 15.10 | 1.23× |
| Indexed PPS with removal | 1M | 6 | 28.34 | 24.24 | 1.17× |
| Bernoulli | 1M | 5 | 13.83 | 10.81 | 1.28× |
| Bernoulli | 1M | 6 | 51.93 | 36.79 | 1.41× |
| Bernoulli with removal | 1M | 6 | 60.69 | 44.52 | 1.36× |
| Fisher | 1M | 5 | 73.74 | 43.45 | 1.70× |
| Fisher with removal | 1M | 5 | 71.68 | 41.06 | 1.75× |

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
