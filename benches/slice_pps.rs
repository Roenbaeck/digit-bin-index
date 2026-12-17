//! End-to-end benchmark for issue #12. See benches/slice_pps.md.

use digit_bin_index::{sample_pps_indices_with_rng, DigitBinIndex};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::hint::black_box;
use std::time::Instant;

fn draw(probabilities: &[f64], method: &str) -> (f64, Vec<usize>, [u64; 4]) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2027);
    let start = Instant::now();
    let mut sum = 0.0;
    let mut max = 0.0_f64;
    let rows = match method {
        "index" => {
            let mut items = Vec::with_capacity(probabilities.len());
            for (i, &p) in probabilities.iter().enumerate() {
                sum += p;
                max = max.max(p);
                items.push((i as u64, p));
            }
            let scale = 0.999999 / max;
            for (_, w) in &mut items {
                *w = (*w * scale).clamp(0.000001, 0.999999);
            }
            let mut index = DigitBinIndex::with_precision_and_capacity(6, items.len() as u64);
            index.add_many(&items).unwrap();
            index
                .select_pps_many_with_rng(sum.round() as u64, &mut rng)
                .unwrap()
                .into_iter()
                .map(|(i, _)| i as usize)
                .collect()
        }
        "slice" => {
            for &p in probabilities {
                sum += p;
                max = max.max(p);
            }
            let scale = 0.999999 / max;
            let weights: Vec<_> = probabilities
                .iter()
                .map(|&p| (p * scale).clamp(0.000001, 0.999999))
                .collect();
            sample_pps_indices_with_rng(&weights, 6, sum.round() as u64, &mut rng).unwrap()
        }
        _ => panic!("expected index or slice"),
    };
    // Each arm has dropped all temporary data before stopping the timer.
    let ms = start.elapsed().as_secs_f64() * 1_000.;
    assert_eq!(rows.len(), sum.round() as usize);
    (ms, rows, rng.random())
}

fn main() {
    // One case per process for measuring peak resident memory.
    let filter = std::env::var("DBI_CASE").ok();
    for (case, n) in [
        ("uniform1", 1_000_000),
        ("uniform10", 10_000_000),
        ("repeated10", 10_000_000),
    ] {
        if filter
            .as_ref()
            .is_some_and(|s| !s.starts_with(&format!("{case}/")))
        {
            continue;
        }
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let probabilities: Vec<_> = (0..n)
            .map(|i| {
                if case == "repeated10" {
                    ((i % 256) + 1) as f64 / 12800.
                } else {
                    rng.random::<f64>() * 0.02
                }
            })
            .collect();

        if let Some((_, method)) = filter.as_deref().and_then(|s| s.split_once('/')) {
            let (ms, rows, _) = draw(&probabilities, method);
            println!(
                "{case} {method}, {} draws, {ms:.2} ms",
                black_box(rows).len()
            );
            return;
        }

        let mut methods = ["index", "slice"];
        let mut times = [Vec::new(), Vec::new()];
        for pass in 0..=6 {
            let a = draw(&probabilities, methods[0]);
            let b = draw(&probabilities, methods[1]);
            assert_eq!(a.1, b.1, "row order differs for {case}");
            assert_eq!(a.2, b.2, "subsequent RNG values differ for {case}");
            if pass != 0 {
                times[pass % 2].push(a.0);
                times[1 - pass % 2].push(b.0);
            }
            methods.reverse();
        }
        let [index, slice] = times.map(|mut values| {
            values.sort_by(f64::total_cmp);
            (values[2] + values[3]) / 2.
        });
        println!(
            "{case}  index {index:.2} ms  slice {slice:.2} ms  {:.2}x",
            index / slice
        );
    }
    assert!(filter.is_none(), "unknown DBI_CASE {filter:?}");
}
