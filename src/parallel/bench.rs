//! Run the ignored benchmarks separately. See benches/parallel.md.
//! Kept in the crate to use the same seeded Fisher engine for both runs.

use crate::{sample_pps_indices_with_rng, with_serial_selection, DigitBinIndexGeneric};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::time::Instant;

fn compare<S, T: PartialEq>(
    name: &str,
    setup: impl Fn() -> S,
    mut draw: impl FnMut(&mut S, &mut Xoshiro256PlusPlus) -> T,
) {
    let mut times = [Vec::new(), Vec::new()];
    for pass in 0..=8 {
        let mut reference = None;
        for i in [pass % 2, 1 - pass % 2] {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(2027 + pass as u64);
            let mut state = setup();
            let start = Instant::now();
            let rows = if i == 0 {
                with_serial_selection(|| draw(&mut state, &mut rng))
            } else {
                draw(&mut state, &mut rng)
            };
            let ms = start.elapsed().as_secs_f64() * 1_000.0;
            let result = (rows, rng.random::<[u64; 4]>());
            if let Some(expected) = &reference {
                assert!(expected == &result, "row order or RNG changed for {name}");
            } else {
                reference = Some(result);
            }
            if pass != 0 {
                times[i].push(ms);
            }
        }
    }
    let [serial, auto] = times.map(|mut t| {
        t.sort_by(f64::total_cmp);
        (t[3] + t[4]) / 2.0
    });
    println!(
        "{name:32} {serial:8.3} ms  {auto:8.3} ms  {:.2}x",
        serial / auto
    );
}

fn slice_input(n: usize, repeat: bool) -> (Vec<f64>, u64) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut weights = (0..n)
        .map(|i| {
            if repeat {
                ((i % 256) + 1) as f64 / 12800.0
            } else {
                rng.random::<f64>() * 0.02
            }
        })
        .collect::<Vec<_>>();
    let k = weights.iter().sum::<f64>().round() as u64;
    let scale = 0.999999 / weights.iter().copied().fold(0., f64::max);
    for weight in &mut weights {
        *weight = (*weight * scale).clamp(0.000001, 0.999999);
    }
    (weights, k)
}

#[test]
#[ignore = "release benchmark for parallel selection"]
fn selection() {
    println!(
        "{} workers, serial vs automatic",
        rayon::current_num_threads()
    );
    for (n, d, repeat) in [
        (1_000_000, 4, false),
        (1_000_000, 6, false),
        (10_000_000, 6, false),
        (10_000_000, 6, true),
        (1_000_000, 8, false),
    ] {
        let (weights, k) = slice_input(n, repeat);
        let kind = if repeat { "repeated" } else { "uniform" };
        compare(
            &format!("Slice PPS {n} d={d} {kind}"),
            || (),
            |_, rng| sample_pps_indices_with_rng(&weights, d, k, rng).unwrap(),
        );
    }

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let items = (0..1_000_000)
        .map(|i| (i, rng.random_range(0.000001..0.999999)))
        .collect::<Vec<_>>();
    for d in [3, 5, 6] {
        let mut index = DigitBinIndexGeneric::<Vec<u32>>::with_precision(d);
        index.add_many(&items).unwrap();
        compare(
            &format!("Indexed PPS d={d}"),
            || (),
            |_, rng| index.select_pps_many_with_rng(10_000, rng).unwrap(),
        );
        compare(
            &format!("Bernoulli d={d}"),
            || (),
            |_, rng| index.select_bernoulli_many_with_rng(rng).unwrap(),
        );
        if d == 5 {
            compare(
                "Fisher d=5",
                || (),
                |_, rng| index.select_many_with_rng(100_000, false, rng).unwrap(),
            );
            compare(
                "Fisher removal d=5",
                || index.clone(),
                |idx, rng| idx.select_many_with_rng(100_000, true, rng).unwrap(),
            );
        }
        if d == 6 {
            compare(
                "Indexed PPS removal d=6",
                || index.clone(),
                |idx, rng| {
                    idx.select_pps_many_and_remove_with_rng(10_000, rng)
                        .unwrap()
                },
            );
            compare(
                "Bernoulli removal d=6",
                || index.clone(),
                |idx, rng| idx.select_bernoulli_many_and_remove_with_rng(rng).unwrap(),
            );
        }
    }
}

// For one selection at a time, prefer the smallest pool within 5% of the
// fastest median. Rotate the first pool and reverse the second cycle so
// each width occupies every timing position twice.
fn sweep<S: Send, T: Send + PartialEq>(
    pools: &[rayon::ThreadPool],
    case: &str,
    setup: impl Fn() -> S,
    mut draw: impl FnMut(&mut S, &mut Xoshiro256PlusPlus) -> Vec<T> + Send,
) {
    let n = pools.len();
    let mut times = vec![Vec::new(); n];
    for pass in 0..=2 * n {
        let mut reference = None;
        for pos in 0..n {
            let i = if pass <= n {
                (pass + pos) % n
            } else {
                (pass - pos) % n
            };
            let mut state = setup();
            let (elapsed, result) = pools[i].install(|| {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(2027 + pass as u64);
                let start = Instant::now();
                let rows = draw(&mut state, &mut rng);
                (
                    start.elapsed().as_secs_f64() * 1_000.0,
                    (rows, rng.random::<[u64; 4]>()),
                )
            });
            if let Some(expected) = &reference {
                assert!(expected == &result, "row order or RNG changed for {case}");
            } else {
                reference = Some(result);
            }
            if pass != 0 {
                times[i].push(elapsed);
            }
        }
    }
    let medians: Vec<_> = times
        .iter_mut()
        .map(|t| {
            t.sort_by(f64::total_cmp);
            (t[n - 1] + t[n]) / 2.0
        })
        .collect();
    let fastest = medians.iter().copied().fold(f64::INFINITY, f64::min);
    let pick = medians.iter().position(|&x| x <= fastest * 1.05).unwrap();
    print!("{case}");
    for value in medians {
        print!(",{value:.5}");
    }
    println!(",{}", pools[pick].current_num_threads());
}

#[test]
#[ignore = "worker count sweep for single selection latency"]
fn worker_counts() {
    let widths = [1, 2, 4, 6, 8, 10];
    let pools = widths.map(|n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    });
    print!("method,n,digits,k");
    for width in widths {
        print!(",ms_{width}");
    }
    println!(",pick");
    let draws = |n: u64| [100, n / 100, n / 10, n / 2];
    for (n, d, repeat) in [
        (100_000, 6, false),
        (500_000, 6, false),
        (1_000_000, 6, false),
        (1_000_000, 4, false),
        (1_000_000, 8, false),
        (1_000_000, 6, true),
        (4_000_000, 6, false),
        (10_000_000, 6, false),
        (10_000_000, 6, true),
    ] {
        let (weights, _) = slice_input(n, repeat);
        let kind = if repeat { "slice-256" } else { "slice" };
        for k in draws(n as u64) {
            sweep(
                &pools,
                &format!("{kind},{n},{d},{k}"),
                || (),
                |_, rng| sample_pps_indices_with_rng(&weights, d, k, rng).unwrap(),
            );
        }
    }
    for (n, d) in [
        (100_000, 5),
        (1_000_000, 5),
        (100_000, 6),
        (500_000, 6),
        (1_000_000, 6),
        (4_000_000, 6),
    ] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let items: Vec<_> = (0..n)
            .map(|i| (i, rng.random_range(0.000001..0.999999)))
            .collect();
        let mut index = DigitBinIndexGeneric::<Vec<u32>>::with_precision(d);
        index.add_many(&items).unwrap();
        drop(items);
        for k in draws(n) {
            if d == 5 {
                sweep(
                    &pools,
                    &format!("fisher,{n},{d},{k}"),
                    || (),
                    |_, rng| index.select_many_with_rng(k, false, rng).unwrap(),
                );
            } else {
                sweep(
                    &pools,
                    &format!("indexed,{n},{d},{k}"),
                    || (),
                    |_, rng| index.select_pps_many_with_rng(k, rng).unwrap(),
                );
            }
        }
        sweep(
            &pools,
            &format!("bernoulli,{n},{d},auto"),
            || (),
            |_, rng| index.select_bernoulli_many_with_rng(rng).unwrap(),
        );
        if n == 1_000_000 && d == 5 {
            sweep(
                &pools,
                "fisher-remove,1000000,5,100000",
                || index.clone(),
                |idx, rng| idx.select_many_with_rng(100_000, true, rng).unwrap(),
            );
        }
        if n == 1_000_000 && d == 6 {
            sweep(
                &pools,
                "indexed-remove,1000000,6,10000",
                || index.clone(),
                |idx, rng| {
                    idx.select_pps_many_and_remove_with_rng(10_000, rng)
                        .unwrap()
                },
            );
            sweep(
                &pools,
                "bernoulli-remove,1000000,6,auto",
                || index.clone(),
                |idx, rng| idx.select_bernoulli_many_and_remove_with_rng(rng).unwrap(),
            );
        }
    }
}
