use super::*;
use crate::{sample_pps_indices_with_rng, DigitBinError};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::ThreadPoolBuilder;

#[test]
fn respects_the_callers_pool_and_restores_nested_overrides() {
    let pool = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    pool.install(|| {
        assert_eq!(workers(), 3);
        with_serial_selection(|| {
            assert_eq!(workers(), 1);
            assert_eq!(with_serial_selection(workers), 1);
            assert_eq!(workers(), 1);
        });
        assert_eq!(workers(), 3);
        let unwind = std::panic::catch_unwind(|| with_serial_selection(|| panic!("test")));
        assert!(unwind.is_err());
        assert_eq!(workers(), 3);
    });
}

#[test]
fn slice_order_and_rng_match_across_uneven_chunks_and_worker_counts() {
    // Uneven chunks, ties across chunks, certainty items and rounding boundaries.
    let mut weights = (0..400_003)
        .map(|i| match i % 101 {
            0 => 0.9999999999,
            1 => 0.0000000001,
            2 => 0.12505,
            _ => (i % 20_011 + 1) as f64 / 1_000_000.0,
        })
        .collect::<Vec<_>>();
    let sample = |input: &[f64], precision, k| {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2027);
        let rows = sample_pps_indices_with_rng(input, precision, k, &mut rng).unwrap();
        (rows, rng.random::<[u64; 4]>())
    };
    let pools = [1, 2, 4].map(|n| ThreadPoolBuilder::new().num_threads(n).build().unwrap());
    for (precision, k) in [(4, 25_001), (6, 5_000), (9, 10_000)] {
        let expected = with_serial_selection(|| sample(&weights, precision, k));
        for pool in &pools {
            let actual = pool.install(|| sample(&weights, precision, k));
            assert!(actual == expected, "mismatch at precision {precision}");
        }
    }
    weights.fill(0.125);
    let expected = with_serial_selection(|| sample(&weights, 6, 1_001));
    for pool in &pools {
        assert_eq!(pool.install(|| sample(&weights, 6, 1_001)), expected);
    }
}

#[test]
fn validation_returns_first_error_and_preserves_rng() {
    let mut weights = vec![0.4; 400_003];
    weights[131_071] = -1.0;
    weights[131_072] = 2.0;
    weights[299_999] = f64::NAN;
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    pool.install(|| {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        let mut untouched = rng.clone();
        for k in [0, 1000] {
            assert_eq!(
                sample_pps_indices_with_rng(&weights, 4, k, &mut rng),
                Err(DigitBinError::InvalidWeight(-1.0))
            );
        }
        assert!(matches!(
            sample_pps_indices_with_rng(&weights, 6, u64::MAX, &mut rng),
            Err(DigitBinError::SampleSizeTooLarge { .. })
        ));
        assert_eq!(rng.random::<[u64; 4]>(), untouched.random::<[u64; 4]>());
    });
}

#[test]
fn indexed_draws_and_removals_preserve_order_rng_and_tree_state() {
    use crate::tests::{assert_index_invariants, assert_mass_ordered};
    use roaring::{RoaringBitmap, RoaringTreemap};

    fn check<B: DigitBin + Sync>(first_id: u64, distinct: u64, threads: usize) {
        // Partially filled last block, nonmonotone weights and repeated
        // weights. Only the largest case also splits the radix traversal.
        let mut original = DigitBinIndexGeneric::<B>::with_precision(6);
        let items: Vec<_> = (0..200_003u64)
            .map(|i| (first_id + i, (410_000 + (i * 13) % distinct) as f64 / 1e6))
            .collect();
        original.add_many(&items).unwrap();
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for method in ["pps", "bernoulli", "fisher"] {
            let run = || {
                let mut index = original.clone();
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
                let mut draw = |idx: &mut DigitBinIndexGeneric<B>, remove| match method {
                    "pps" if remove => idx.select_pps_many_and_remove_with_rng(3_001, &mut rng),
                    "pps" => idx.select_pps_many_with_rng(3_001, &mut rng),
                    "bernoulli" if remove => {
                        idx.select_bernoulli_many_and_remove_with_rng(&mut rng)
                    }
                    "bernoulli" => idx.select_bernoulli_many_with_rng(&mut rng),
                    // Exercise both ordinary and complement Fisher sampling.
                    _ => idx.select_many_with_rng(
                        if remove { 170_001 } else { 23_456 },
                        remove,
                        &mut rng,
                    ),
                };
                let rows = draw(&mut index, false).unwrap();
                assert_eq!(index.ids, original.ids);
                assert_eq!(index.total_weight(), original.total_weight());
                let removed = draw(&mut index, true).unwrap();
                assert_eq!(index.count() + removed.len() as u64, original.count());
                assert!(removed.iter().all(|&(id, _)| !index.ids.contains(id)));
                assert_index_invariants(&index);
                assert_mass_ordered(&mut index.root, index.order_generation);
                let follow_up = index.select_pps_many_with_rng(1_000, &mut rng).unwrap();
                (
                    rows,
                    removed,
                    follow_up,
                    index.ids,
                    index.root.accumulated_value,
                    rng.random::<[u64; 4]>(),
                )
            };
            let expected = with_serial_selection(run);
            let actual = pool.install(run);
            assert!(
                expected == actual,
                "mismatch for {method} with {threads} workers"
            );
        }
    }

    check::<Vec<u32>>(0, 190_003, 4);
    check::<RoaringBitmap>(1, 16_387, 2);
    check::<RoaringTreemap>(u32::MAX as u64 - 17, 16_387, 3);
}
