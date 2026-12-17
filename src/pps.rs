use super::{precision_scale, quantize, DigitBinError, WeightBin};
use rand::{seq::SliceRandom, Rng};

// At most one million counters, even for nine-digit weights.
const MAX_HISTOGRAM_LEN: usize = 1_000_000;

/// Draws `k` distinct zero-based row positions from a slice of size measures.
///
/// Uses the same quantization and fixed-size PPS design as
/// [`DigitBinIndex::select_pps_many`](crate::DigitBinIndex::select_pps_many),
/// including certainty items. No mutable index or explicit IDs are needed.
///
/// With the same RNG state and `rand` version, the result and subsequent RNG
/// state match a fresh [`DigitBinIndex::small`](crate::DigitBinIndex::small)
/// populated in slice order with IDs `0..weights.len()` when those IDs fit in
/// `u32`. Other backends share the sampling design but may order IDs differently.
///
/// # Errors
///
/// Precision must be in `1..=9`. Drawing more than `weights.len()` rows returns
/// [`DigitBinError::SampleSizeTooLarge`]. All weights must be finite and in
/// `(0, 1)` and their quantized sum must fit in `u64`. A zero draw validates
/// the input and returns an empty vector, including for an empty slice.
/// Validation errors and zero draws leave the RNG untouched.
///
/// # Examples
///
/// ```
/// use digit_bin_index::sample_pps_indices_with_rng;
/// use rand::{rngs::StdRng, SeedableRng};
///
/// let mut rng = StdRng::seed_from_u64(42);
/// let rows = sample_pps_indices_with_rng(&[0.9, 0.1, 0.1], 3, 2, &mut rng)?;
/// assert_eq!(rows.len(), 2);
/// assert!(rows.contains(&0)); // The largest weight is a certainty item.
/// # Ok::<(), digit_bin_index::DigitBinError>(())
/// ```
pub fn sample_pps_indices_with_rng(
    weights: &[f64],
    precision: u8,
    k: u64,
    rng: &mut impl Rng,
) -> Result<Vec<usize>, DigitBinError> {
    let scale = precision_scale(precision)?;
    let available = u64::try_from(weights.len()).map_err(|_| DigitBinError::CapacityOverflow)?;
    if k > available {
        return Err(DigitBinError::SampleSizeTooLarge {
            requested: k,
            available,
        });
    }

    let mut mass = 0u64;
    let mut scaled = Vec::with_capacity(if k == 0 { 0 } else { weights.len() });
    for &weight in weights {
        let value = quantize(weight, scale as f64)?;
        mass = mass
            .checked_add(value)
            .ok_or(DigitBinError::CapacityOverflow)?;
        if k != 0 {
            // Even the largest nine-digit weight fits in u32.
            scaled.push(value as u32);
        }
    }
    if k == 0 {
        return Ok(Vec::new());
    }

    if scaled.iter().all(|&weight| weight == scaled[0]) {
        // The allocator still consumes the systematic offset for a partial
        // draw, even when there is just one possible allocation.
        let bin = WeightBin {
            count: available,
            scaled_weight: u64::from(scaled[0]),
        };
        sample_pps_counts(&[bin], mass, k, rng).ok_or(DigitBinError::InvariantViolation)?;
        return Ok(rand::seq::index::sample(rng, weights.len(), k as usize).into_vec());
    }

    // Limit the histogram to four counters per row. The dense path stores
    // both positions and exclusive end offsets in u32. The sparse path uses
    // usize positions and needs no storage proportional to the precision scale.
    let slots = scale as usize;
    if slots <= MAX_HISTOGRAM_LEN
        && slots <= scaled.len().saturating_mul(4)
        && u32::try_from(scaled.len()).is_ok()
    {
        sample_dense(&scaled, slots, mass, k, rng)
    } else {
        sample_sparse(&scaled, mass, k, rng)
    }
}

fn sample_dense(
    scaled: &[u32],
    slots: usize,
    mass: u64,
    k: u64,
    rng: &mut impl Rng,
) -> Result<Vec<usize>, DigitBinError> {
    let mut offsets = vec![0u32; slots];
    for &weight in scaled {
        offsets[weight as usize] += 1;
    }
    let bins: Vec<_> = offsets
        .iter()
        .enumerate()
        .filter(|&(_, &count)| count != 0)
        .map(|(weight, &count)| WeightBin {
            scaled_weight: weight as u64,
            count: count as u64,
        })
        .collect();
    let counts = sample_pps_counts(&bins, mass, k, rng).ok_or(DigitBinError::InvariantViolation)?;

    // Only group rows in bins that contributed to this draw. Stable scatter
    // preserves the insertion order of the vector-backed index.
    // Each cursor is bounded by the validated input length. u32::MAX is
    // never a writable position, even for exactly u32::MAX input rows.
    let mut len = 0;
    for (bin, &draws) in bins.iter().zip(&counts) {
        let cursor = &mut offsets[bin.scaled_weight as usize];
        if draws == 0 {
            *cursor = u32::MAX;
        } else {
            *cursor = len;
            len += bin.count as u32;
        }
    }
    let mut rows = vec![0; len as usize];
    for (row, &weight) in scaled.iter().enumerate() {
        let cursor = &mut offsets[weight as usize];
        if *cursor != u32::MAX {
            rows[*cursor as usize] = row as u32;
            *cursor += 1;
        }
    }

    let mut result = Vec::with_capacity(k as usize);
    for (bin, draws) in bins.iter().zip(counts) {
        if draws != 0 {
            let end = offsets[bin.scaled_weight as usize] as usize;
            let group = &rows[end - bin.count as usize..end];
            result.extend(sample_ranks(rng, group.len(), draws).map(|rank| group[rank] as usize));
        }
    }
    Ok(result)
}

fn sample_sparse(
    scaled: &[u32],
    mass: u64,
    k: u64,
    rng: &mut impl Rng,
) -> Result<Vec<usize>, DigitBinError> {
    let mut rows: Vec<_> = (0..scaled.len()).collect();
    rows.sort_unstable_by_key(|&row| (scaled[row], row));
    let groups = rows.chunk_by(|&a, &b| scaled[a] == scaled[b]);
    let bins: Vec<_> = groups
        .clone()
        .map(|group| WeightBin {
            count: group.len() as u64,
            scaled_weight: u64::from(scaled[group[0]]),
        })
        .collect();
    let counts = sample_pps_counts(&bins, mass, k, rng).ok_or(DigitBinError::InvariantViolation)?;
    let mut result = Vec::with_capacity(k as usize);
    for (group, draws) in groups.zip(counts) {
        if draws != 0 {
            result.extend(sample_ranks(rng, group.len(), draws).map(|rank| group[rank]));
        }
    }
    Ok(result)
}

fn sample_ranks(rng: &mut impl Rng, len: usize, count: u64) -> impl Iterator<Item = usize> {
    rand::seq::index::sample(rng, len, count as usize).into_iter()
}

/// Random-order systematic PPS over occupied bins in increasing weight order.
/// Both callers have already checked the total mass before drawing.
pub(super) fn sample_pps_counts(
    bins: &[WeightBin],
    mut remaining_mass: u64,
    mut remaining_draws: u64,
    rng: &mut impl Rng,
) -> Option<Vec<u64>> {
    let mut selected_counts = vec![0; bins.len()];
    // Water-fill certainty items from the heaviest end. The other bins
    // remain in their original order for the seeded shuffle.
    let mut end = bins.len();
    while end != 0 {
        let bin = bins[end - 1];
        if u128::from(remaining_draws) * u128::from(bin.scaled_weight) < u128::from(remaining_mass)
        {
            break;
        }
        end -= 1;
        selected_counts[end] = bin.count;
        remaining_draws = remaining_draws.checked_sub(bin.count)?;
        remaining_mass = remaining_mass.checked_sub(bin.count.checked_mul(bin.scaled_weight)?)?;
        if remaining_draws == 0 {
            return Some(selected_counts);
        }
    }
    if remaining_mass == 0 {
        return None;
    }
    // There are fewer than 10^9 distinct quantized weights.
    let mut randomized_bins: Vec<u32> = (0..u32::try_from(end).ok()?).collect();
    randomized_bins.shuffle(rng);

    // Keep only the remainder of the cumulative numerator. This is equivalent
    // to subtracting successive systematic boundaries, and avoids a division
    // for every bin crossed without selecting a row.
    let denominator = u128::from(remaining_mass);
    let mut remainder = u128::from(rng.random_range(0..remaining_mass));
    let mut allocated = 0u64;
    for index in randomized_bins {
        let bin = bins[index as usize];
        let mass = bin.count.checked_mul(bin.scaled_weight)?;
        // A u64 product plus a remainder below a u64 denominator fits u128.
        remainder += u128::from(remaining_draws) * u128::from(mass);
        if remainder >= denominator {
            let selected = u64::try_from(remainder / denominator).ok()?;
            if selected > bin.count {
                return None;
            }
            remainder %= denominator;
            selected_counts[index as usize] = selected;
            allocated = allocated.checked_add(selected)?;
        }
    }
    (allocated == remaining_draws).then_some(selected_counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn allocation_uses_wide_products_and_full_width_counts() {
        // Simulate a large population without allocating billions of rows.
        let bins = [300_000_000, 600_000_000].map(|scaled_weight| WeightBin {
            count: 9_000_000_000,
            scaled_weight,
        });
        let mass = 8_100_000_000_000_000_000;
        let mut rng = StdRng::seed_from_u64(42);
        assert_eq!(
            sample_pps_counts(&bins, mass, 9_000_000_000, &mut rng),
            Some(vec![3_000_000_000, 6_000_000_000])
        );
        assert_eq!(
            sample_pps_counts(&bins, mass, 15_000_000_000, &mut rng),
            Some(vec![6_000_000_000, 9_000_000_000])
        );
    }
}
