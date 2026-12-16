//! Run with cargo test --release --lib build_bench -- --ignored --nocapture
//! Kept in the crate so both insertion paths can be timed without a public switch.

use super::*;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::time::Instant;

type Index = DigitBinIndexGeneric<Vec<u32>>;

fn micros(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1e6
}

// Allocate a blank tree with the same occupied prefixes and leaf capacities.
// This lets us time the original traversal without any path creation or Vec growth.
fn reserve_like(node: &Node<Vec<u32>>) -> Node<Vec<u32>> {
    let content = match &node.content {
        NodeContent::Bin(ids) => NodeContent::Bin(Vec::with_capacity(ids.len())),
        NodeContent::DigitIndex(children) => {
            let mut reserved = DigitIndex::new();
            for (digit, child) in children.iter().enumerate() {
                if let Some(child) = child {
                    reserved.get_or_insert_with(digit, || reserve_like(child));
                }
            }
            NodeContent::DigitIndex(reserved)
        }
    };
    Node {
        content,
        content_count: 0,
        accumulated_value: 0,
    }
}

// Diagnostic passes. Production fuses validation with staging and creates
// nodes during insertion, so these independent timings are not additive.
fn profile_stages(items: &[(u64, f64)], d: u8, distribution: &str) {
    let mut index = Index::with_precision(d);
    let start = Instant::now();
    let mut prepared = Vec::with_capacity(items.len());
    let ids = index
        .validate_batch(items, |id, scaled| {
            prepared.push((id, scaled, [0; MAX_PRECISION]));
        })
        .unwrap();
    let validation = micros(start);
    let start = Instant::now();
    for (_, scaled, digits) in &mut prepared {
        Index::scaled_to_digits(*scaled, d, digits);
    }
    let digits = micros(start);
    index.build_grouped(items).unwrap();
    let start = Instant::now();
    let mut root = reserve_like(&index.root);
    let allocation = micros(start);
    let start = Instant::now();
    for (id, scaled, digits) in &prepared {
        assert!(Index::add_recurse(&mut root, *id, *scaled, digits, 1, d));
    }
    let insertion = micros(start);
    assert_eq!(root.content_count, ids.len());
    assert_eq!(root.accumulated_value, index.root.accumulated_value);
    println!("{distribution} d={d} validation={validation:.1}us digits={digits:.1}us allocation={allocation:.1}us insertion={insertion:.1}us");
}

fn run_case(
    items: &[(u64, f64)],
    d: u8,
    k: u64,
    rng: &mut Xoshiro256PlusPlus,
    path: &str,
) -> (Vec<(u64, f64)>, [f64; 3]) {
    let start = Instant::now();
    let DigitBinIndex::Small(mut index) =
        DigitBinIndex::with_precision_and_capacity(d, items.len() as u64)
    else {
        unreachable!("these workloads all use Vec bins")
    };
    match path {
        "per_item" => index.insert_batch(items).unwrap(),
        "grouped" => index.build_grouped(items).unwrap(),
        _ => unreachable!(),
    }
    let build = micros(start);
    let start = Instant::now();
    let sample = index.select_pps_many_with_rng(k, rng).unwrap();
    let pps = micros(start);
    let start = Instant::now();
    drop(index);
    (sample, [build, pps, micros(start)])
}

#[test]
#[ignore = "release benchmark for fresh indexes"]
fn compare_builders() {
    // Limit to one million-item case in a fresh process for measuring peak RSS.
    let filter = std::env::var("DBI_CASE").ok();
    let mut ran = false;
    println!("distribution,n,d,k,path,prepare_us,build_us,pps_us,drop_us");
    for n in [
        100, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000,
    ] {
        if filter.is_some() && n != 1_000_000 {
            continue;
        }
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let probabilities: Vec<_> = (0..n).map(|_| rng.random::<f64>() * 0.02).collect();
        let k = probabilities.iter().sum::<f64>().round() as u64;
        let max = probabilities.iter().copied().fold(0., f64::max);
        for distribution in ["uniform", "repeated"] {
            let mut draw_rng = rng.clone();
            for d in [6, 4] {
                let key = format!("{distribution}/{d}/");
                if filter.as_ref().is_some_and(|case| !case.starts_with(&key)) {
                    continue;
                }
                let start = Instant::now();
                let u = 10f64.powi(-(d as i32));
                let factor = (1. - u) / max;
                let items: Vec<_> = probabilities
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let mut weight = p * factor;
                        if distribution == "repeated" {
                            weight = (weight * 64.).ceil() / 64.;
                        }
                        (i as u64, weight.clamp(u, 1. - u))
                    })
                    .collect();
                let prep = micros(start);
                let mut reference = None;
                for path in ["per_item", "grouped"] {
                    if filter
                        .as_ref()
                        .is_some_and(|case| *case != format!("{key}{path}"))
                    {
                        continue;
                    }
                    ran = true;
                    let mut seeded = draw_rng.clone();
                    let (sample, [build, pps, teardown]) =
                        run_case(&items, d, k, &mut seeded, path);
                    println!("{distribution},{n},{d},{k},{path},{prep:.3},{build:.3},{pps:.3},{teardown:.3}");
                    if let Some(expected) = &reference {
                        assert_eq!(&sample, expected);
                        draw_rng = seeded;
                    } else {
                        reference = Some(sample);
                    }
                }
                if filter.is_none() && n == 1_000_000 {
                    profile_stages(&items, d, distribution);
                }
            }
        }
    }
    assert!(ran, "unknown DBI_CASE {filter:?}");
}
