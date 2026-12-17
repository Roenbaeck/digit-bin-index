//! Compare grouping strategies in the same pool. See benches/parallel.md.

use super::{
    grouping::{partition_count, Grouping},
    prepare, quantize, sample_dense, sample_pps_indices_with_rng,
};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::ThreadPoolBuilder;
use std::time::Instant;

fn compare(weights: &[f64], scale: u64, k: u64) -> [f64; 3] {
    let mut times = [Vec::new(), Vec::new(), Vec::new()];
    let modes = [Grouping::Serial, Grouping::Partitioned, Grouping::Auto];
    for pass in 0..=6 {
        let mut reference = None;
        for pos in 0..3 {
            let i = if pass <= 3 {
                (pass + pos) % 3
            } else {
                (pass - pos) % 3
            };
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(2027 + pass as u64);
            let start = Instant::now();
            let rows = match modes[i] {
                Grouping::Auto => {
                    sample_pps_indices_with_rng(weights, scale.ilog10() as u8, k, &mut rng)
                }
                mode => {
                    let (scaled, mass) = prepare(weights, scale, true).unwrap();
                    sample_dense(&scaled, scale as usize, mass, k, &mut rng, mode)
                }
            }
            .unwrap();
            let ms = start.elapsed().as_secs_f64() * 1_000.0;
            assert_eq!(rows.len(), k as usize);
            let result = (rows, rng.random::<[u64; 4]>());
            if let Some(expected) = &reference {
                assert!(expected == &result, "row order or RNG state changed");
            } else {
                reference = Some(result);
            }
            if pass != 0 {
                times[i].push(ms);
            }
        }
    }
    times.map(|mut t| {
        t.sort_by(f64::total_cmp);
        (t[2] + t[3]) / 2.0
    })
}

#[test]
#[ignore = "release benchmark for the dense row grouping crossover"]
fn grouping_crossover() {
    println!("workers,n,digits,input,distinct,k,single_ms,partitioned_ms,auto_ms,grouping");
    for workers in [8, 2, 4, 10] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let case = |n: usize, digits: u8, cycle: usize, sizes: &[usize]| {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
            let scale = 10u64.pow(digits.into());
            let mut weights = (0..n)
                .map(|i| {
                    if cycle == 0 {
                        rng.random::<f64>()
                    } else {
                        (i % cycle + 1) as f64
                    }
                })
                .collect::<Vec<_>>();
            let factor = 0.999999 / weights.iter().copied().fold(0., f64::max);
            let mut used = vec![false; scale as usize];
            for v in &mut weights {
                *v = (*v * factor).clamp(0.000001, 0.999999);
                used[quantize(*v, scale as f64).unwrap() as usize] = true;
            }
            let distinct = used.iter().filter(|&&b| b).count();
            let input = if cycle == 0 { "uniform" } else { "cycle" };
            assert!(pool.install(|| partition_count(n, scale as usize)) >= 2);
            for &k in sizes {
                let [a, b, auto] = pool.install(|| compare(&weights, scale, k as u64));
                let grouping = if Grouping::Auto.candidate(n, k as u64)
                    && Grouping::Auto.use_parts(n, distinct)
                {
                    "partitioned"
                } else {
                    "single"
                };
                println!("{workers},{n},{digits},{input},{distinct},{k},{a:.5},{b:.5},{auto:.5},{grouping}");
            }
        };

        let sizes = |n: usize| [100, n / 1000, n / 100, n / 10, n / 5, n / 4, n / 3, n / 2];
        if workers == 8 {
            for n in [262_144, 500_000, 1_000_000] {
                for cycle in [256, 0] {
                    case(n, 4, cycle, &sizes(n));
                }
            }
            for n in [2_000_000, 4_000_000, 10_000_000] {
                for cycle in [256, 0] {
                    case(n, 6, cycle, &sizes(n));
                }
            }
            for distinct in [500_000, 666_666, 750_000] {
                case(
                    2_000_000,
                    6,
                    distinct,
                    &[100, 20_000, 200_000, 400_000, 500_000],
                );
            }
            case(3_000_000, 6, 0, &[100, 30_000, 300_000, 600_000, 750_000]);
            for n in [2_000_000, 5_000_000, 10_000_000] {
                for distinct in [4_096, 65_536, 262_144] {
                    case(n, 6, distinct, &[100, n / 100, n / 10, n / 5, n / 4]);
                }
            }
        } else {
            for cycle in [256, 0] {
                case(
                    10_000_000,
                    6,
                    cycle,
                    &[100, 100_000, 1_000_000, 2_000_000, 2_500_000],
                );
            }
        }
    }
}
