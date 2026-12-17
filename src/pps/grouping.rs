//! Keep the histograms for contiguous pieces of the slice until after PPS
//! allocation, so each piece can group its selected rows independently.

use super::{count_rows, sample_ranks, scatter, DigitBinError, WeightBin, MIN_CHUNK};
use rand::Rng;
use rayon::prelude::*;

const MAX_PARTS: usize = 8;

#[derive(Clone, Copy)]
pub(super) enum Grouping {
    Auto,
    #[cfg(test)]
    Serial,
    #[cfg(test)]
    Partitioned,
}

impl Grouping {
    // Rank lookups across pieces cost more as the sample grows. Bypass
    // retaining local counts altogether above the measured crossover.
    pub(super) fn candidate(self, n: usize, k: u64) -> bool {
        match self {
            Self::Auto => k <= n as u64 / 4,
            #[cfg(test)]
            Self::Serial => false,
            #[cfg(test)]
            Self::Partitioned => true,
        }
    }

    // With fewer than three rows per occupied bin on average, setting up
    // per-bin slices offsets most of the gain. See benches/parallel.md.
    pub(super) fn use_parts(self, n: usize, distinct: usize) -> bool {
        match self {
            Self::Auto => distinct <= n / 3,
            #[cfg(test)]
            Self::Serial => false,
            #[cfg(test)]
            Self::Partitioned => true,
        }
    }
}

// Split by counter range so each task writes to a disjoint block.
fn combine(total: &mut [u32], locals: &[Vec<u32>], op: impl Fn(u32, u32) -> u32 + Sync) {
    const BLOCK: usize = 16_384;
    total
        .par_chunks_mut(BLOCK)
        .enumerate()
        .for_each(|(i, block)| {
            for local in locals {
                for (dst, &src) in block.iter_mut().zip(&local[i * BLOCK..]) {
                    *dst = op(*dst, src);
                }
            }
        });
}

pub(super) fn partition_count(n: usize, slots: usize) -> usize {
    let parts = (n / slots.max(MIN_CHUNK)).min(MAX_PARTS);
    // Avoid starting the global pool for small inputs.
    if parts < 2 {
        1
    } else {
        parts.min(crate::parallel::workers())
    }
}

// Return totals and, for candidate draws, the counts in all but the last
// partition. Reuse the last histogram for totals to stay within the cap of
// eight million counters and one private counter per input row.
pub(super) fn histogram(
    scaled: &[u32],
    slots: usize,
    k: u64,
    grouping: Grouping,
) -> (Vec<u32>, Vec<Vec<u32>>) {
    let parts = partition_count(scaled.len(), slots);
    if parts == 1 {
        return (count_rows(scaled, slots), Vec::new());
    }

    let counts = scaled
        .par_chunks(scaled.len().div_ceil(parts))
        .map(|piece| count_rows(piece, slots));
    if !grouping.candidate(scaled.len(), k) {
        let total = counts
            .reduce_with(|mut a, b| {
                for (sum, &count) in a.iter_mut().zip(&b) {
                    *sum += count;
                }
                a
            })
            .expect("at least two chunks");
        return (total, Vec::new());
    }

    let mut locals: Vec<_> = counts.collect();
    let mut total = locals.pop().expect("at least two chunks");
    combine(&mut total, &locals, |a, b| a + b);
    (total, locals)
}

pub(super) fn draw(
    scaled: &[u32],
    mut total: Vec<u32>,
    mut locals: Vec<Vec<u32>>,
    bins: &[WeightBin],
    counts: &[u64],
    k: u64,
    rng: &mut impl Rng,
) -> Result<Vec<usize>, DigitBinError> {
    // All counts came from disjoint pieces of the same u32-sized slice.
    // Restore the last piece before reusing the histograms as cursors.
    // For few occupied bins it is cheaper to touch only those entries.
    if bins.len() < total.len() / 32 {
        for local in &locals {
            for bin in bins {
                let slot = bin.scaled_weight as usize;
                total[slot] -= local[slot];
            }
        }
    } else {
        combine(&mut total, &locals, |a, b| a - b);
    }
    locals.push(total);
    let width = scaled.len().div_ceil(locals.len());
    let pieces: Vec<_> = scaled
        .par_chunks(width)
        .zip(locals.into_par_iter())
        .enumerate()
        .map(|(i, (piece, mut offsets))| {
            let rows = scatter(piece, i * width, &mut offsets, bins, counts);
            (offsets, rows)
        })
        .collect();

    // Indexed collection keeps pieces in input order. For each selected bin
    // their slices concatenate to the serial group, including any empty ones.
    let mut starts = [0; MAX_PARTS];
    let mut ends = [u32::MAX; MAX_PARTS];
    let mut groups: [&[u32]; MAX_PARTS] = [&[]; MAX_PARTS];
    let mut result = Vec::with_capacity(k as usize);
    for (bin, &draws) in bins.iter().zip(counts) {
        if draws == 0 {
            continue;
        }
        let mut size = 0;
        for (i, (offsets, rows)) in pieces.iter().enumerate() {
            let end = offsets[bin.scaled_weight as usize] as usize;
            groups[i] = &rows[starts[i]..end];
            starts[i] = end;
            size += groups[i].len() as u32;
            ends[i] = size;
        }
        if u64::from(size) != bin.count {
            return Err(DigitBinError::InvariantViolation);
        }
        // Count preceding pieces by their exclusive end ranks. Comparing
        // eight u32s together avoids a data-dependent branch per piece.
        // Empty pieces can share an end and unused ends stay at u32::MAX.
        for rank in sample_ranks(rng, size as usize, draws) {
            let index = ends
                .iter()
                .map(|&end| u32::from(end <= rank as u32))
                .sum::<u32>() as usize;
            let group = groups[index];
            let from_end = ends[index] as usize - rank;
            result.push(group[group.len() - from_end] as usize);
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::with_serial_selection;
    use rayon::ThreadPoolBuilder;

    #[test]
    fn grouping_respects_pool_memory_and_workload_limits() {
        let pool = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        pool.install(|| {
            assert_eq!(partition_count(2 * MIN_CHUNK - 1, 10_000), 1);
            assert_eq!(partition_count(2 * MIN_CHUNK, 10_000), 2);
            assert_eq!(partition_count(1_999_999, 1_000_000), 1);
            assert_eq!(partition_count(2_000_000, 1_000_000), 2);
            assert_eq!(partition_count(10_000_000, 1_000_000), 3);
            with_serial_selection(|| assert_eq!(partition_count(10_000_000, 1_000_000), 1));
        });
        assert!(Grouping::Auto.candidate(2_000_000, 500_000));
        assert!(!Grouping::Auto.candidate(2_000_000, 500_001));
        assert!(Grouping::Auto.use_parts(2_000_000, 666_666));
        assert!(!Grouping::Auto.use_parts(2_000_000, 666_667));
    }
}
