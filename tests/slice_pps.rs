use digit_bin_index::{sample_pps_indices_with_rng, DigitBinError, DigitBinIndex};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn check_against_index(weights: &[f64], precision: u8, draws: &[u64]) {
    let items: Vec<_> = weights
        .iter()
        .enumerate()
        .map(|(i, &w)| (i as u64, w))
        .collect();
    let mut index = DigitBinIndex::small(precision);
    index.add_many(&items).unwrap();
    for seed in [0, 42, 2027] {
        let mut reference = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut rng = reference.clone();
        for &k in draws {
            let expected: Vec<_> = index
                .select_pps_many_with_rng(k, &mut reference)
                .unwrap()
                .into_iter()
                .map(|(id, _)| id as usize)
                .collect();
            let rows = sample_pps_indices_with_rng(weights, precision, k, &mut rng).unwrap();
            assert_eq!(rows, expected, "precision={precision}, k={k}, seed={seed}");
            assert_eq!(rng.random::<[u64; 4]>(), reference.random::<[u64; 4]>());
        }
    }
}

#[test]
fn matches_order_and_rng_across_precisions_and_sample_sizes() {
    let weights = [
        f64::MIN_POSITIVE,
        0.994,
        0.12499999999999999,
        0.125,
        0.12500000000000003,
        0.0025,
        0.75,
        0.125,
        0.001,
        0.75,
        0.125,
        0.99999999999,
    ];
    let draws: Vec<_> = (0..=weights.len() as u64).collect();
    for precision in 1..=9 {
        check_against_index(&weights, precision, &draws);
    }
    check_against_index(&[], 3, &[0]);
    check_against_index(&[0.2], 9, &[0, 1]);
    for precision in [1, 9] {
        check_against_index(&[0.125; 317], precision, &[1, 32, 201, 316, 317]);
    }
}

#[test]
fn matches_large_dense_and_sparse_draws_with_repeated_weights() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let weights: Vec<_> = (0..10_003)
        .map(|i| match i % 4 {
            0 => 0.99999999,
            1 => 0.00000001,
            _ => rng.random_range(0.001..0.999),
        })
        .collect();
    for precision in [4, 9] {
        check_against_index(&weights, precision, &[1, 103, 5_000, 10_002, 10_003]);
    }
}

#[test]
fn includes_certainty_items_after_recalculating_the_remaining_mass() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(17);
    // The second row becomes certain only after the first row is removed.
    let weights = [0.9, 0.3, 0.1, 0.1];
    let rows = sample_pps_indices_with_rng(&weights, 2, 3, &mut rng).unwrap();
    assert_eq!(rows.len(), 3);
    assert!(rows.contains(&0) && rows.contains(&1));
    assert_ne!(rows.contains(&2), rows.contains(&3));
}

#[test]
fn validation_and_zero_draws_do_not_advance_the_rng() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut untouched = rng.clone();
    for precision in [0, 10, u8::MAX] {
        assert_eq!(
            sample_pps_indices_with_rng(&[], precision, 0, &mut rng),
            Err(DigitBinError::InvalidPrecision(precision.into()))
        );
    }
    for (weights, k) in [(&[][..], 1), (&[0.2, 0.3][..], u64::MAX)] {
        assert_eq!(
            sample_pps_indices_with_rng(weights, 6, k, &mut rng),
            Err(DigitBinError::SampleSizeTooLarge {
                requested: k,
                available: weights.len() as u64
            })
        );
    }
    for invalid in [
        0.,
        1.,
        -0.1,
        1.1,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        for k in [0, 1] {
            assert!(matches!(
                sample_pps_indices_with_rng(&[0.9, 0.2, invalid], 2, k, &mut rng),
                Err(DigitBinError::InvalidWeight(_))
            ));
        }
    }
    assert_eq!(
        sample_pps_indices_with_rng(&[0.3], 6, 0, &mut rng),
        Ok(vec![])
    );
    assert_eq!(rng.random::<[u64; 4]>(), untouched.random::<[u64; 4]>());
}
