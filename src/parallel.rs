//! Parallel work is limited to deterministic preparation. The sampler always
//! consumes the caller's RNG and mutates the index on the calling thread.

use super::{DigitBin, DigitBinIndexGeneric, Node, NodeContent, WeightBin};
use rayon::prelude::*;
use std::cell::Cell;

#[cfg(test)]
mod bench;
#[cfg(test)]
mod tests;

pub(super) const BERNOULLI_BATCH: usize = 65_536;

thread_local! {
    static SERIAL: Cell<bool> = const { Cell::new(false) };
}

/// Run selections on the current thread without scheduling any Rayon work.
///
/// With the `parallel` feature, large selections normally use the current
/// Rayon pool. In an application that already distributes simulations across
/// workers, call this **inside** each worker. The override is thread-local,
/// can be nested, and restores the previous setting even on unwinding.
///
/// ```
/// use digit_bin_index::{with_serial_selection, DigitBinIndex};
/// let mut index = DigitBinIndex::new();
/// index.add(1, 0.5).unwrap();
/// let rows = with_serial_selection(|| index.select_pps_many(1));
/// assert_eq!(rows.unwrap(), vec![(1, 0.5)]);
/// ```
pub fn with_serial_selection<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            SERIAL.set(self.0);
        }
    }
    let _restore = Restore(SERIAL.replace(true));
    f()
}

// Check workload thresholds before calling this. Querying the pool for the
// first time outside a Rayon worker can initialize the global pool.
pub(super) fn workers() -> usize {
    if SERIAL.get() {
        1
    } else {
        rayon::current_num_threads()
    }
}

// Below this size the traversal and concatenation cost more than they save.
// Check the number of occupied bins too, before waking up Rayon.
pub(super) fn should_split_index(precision: u8, count: u64) -> bool {
    precision >= 6 && count >= 200_000 && !SERIAL.get()
}

// This opaque result lets built-in backends opt in without requiring Sync of
// every external DigitBin implementation when Cargo unifies features.
pub struct Bins(pub(super) Vec<WeightBin>);

pub(super) fn collect_bins<B: DigitBin + Sync>(index: &DigitBinIndexGeneric<B>) -> Bins {
    // Break the tree into ordered subtrees. Split heavy prefixes further so
    // weights concentrated in one decimal range can use more than one worker.
    fn split<'a, B: DigitBin>(node: &'a Node<B>, limit: u64, roots: &mut Vec<&'a Node<B>>) {
        if node.content_count > limit {
            if let NodeContent::DigitIndex(children) = &node.content {
                for child in children.iter().flatten() {
                    split(child, limit, roots);
                }
                return;
            }
        }
        roots.push(node);
    }

    let mut roots = Vec::new();
    split(&index.root, index.count() / 32, &mut roots);
    let mut bins = Vec::new();
    let mut remaining = roots.into_iter();
    // Estimate distinct weights from the first sixteenth of the population.
    // Reuse that traversal, including when a large population has few bins.
    let mut visited = 0;
    for root in remaining.by_ref() {
        DigitBinIndexGeneric::collect_weight_bins(root, &mut bins);
        visited += root.content_count;
        if visited >= index.count().div_ceil(16) {
            break;
        }
    }
    if bins.len() < 10_000 || remaining.len() < 2 || workers() == 1 {
        for root in remaining {
            DigitBinIndexGeneric::collect_weight_bins(root, &mut bins);
        }
        return Bins(bins);
    }
    let groups: Vec<_> = remaining
        .as_slice()
        .par_iter()
        .map(|root| {
            let mut group = Vec::with_capacity(root.content_count.min(8_192) as usize);
            DigitBinIndexGeneric::collect_weight_bins(root, &mut group);
            group
        })
        .collect();
    // Indexed collection preserves decimal order, regardless of scheduling.
    bins.reserve_exact(groups.iter().map(Vec::len).sum());
    for group in groups {
        bins.extend(group);
    }
    Bins(bins)
}
