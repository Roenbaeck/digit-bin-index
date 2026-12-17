import math
import unittest

from digit_bin_index import DigitBinIndex, sample_pps_indices


class DigitBinIndexPythonTests(unittest.TestCase):
    def test_one_shot_pps_returns_seeded_row_positions(self):
        weights = [0.9] + [0.01] * 100
        rows = sample_pps_indices(weights, precision=2, k=10, seed=42)
        self.assertEqual(rows, sample_pps_indices(weights, 2, 10, seed=42))
        self.assertEqual(len(rows), 10)
        self.assertEqual(len(set(rows)), 10)
        self.assertIn(0, rows)
        self.assertTrue(all(0 <= row < len(weights) for row in rows))
        self.assertEqual(sample_pps_indices([], 6, 0), [])
        self.assertEqual(sample_pps_indices([0.5], 6, 1), [0])

    def test_one_shot_pps_errors(self):
        with self.assertRaises(ValueError):
            sample_pps_indices([0.3], 0, 1)
        with self.assertRaises(ValueError):
            sample_pps_indices([math.nan], 6, 0)
        with self.assertRaises(ValueError):
            sample_pps_indices([0.3], 6, 2, seed=1)
        with self.assertRaises(OverflowError):
            sample_pps_indices([0.3], 6, 1, seed=-1)

    def test_invalid_precision_raises_value_error(self):
        constructors = [
            lambda value: DigitBinIndex.with_precision(value),
            lambda value: DigitBinIndex.with_precision_and_capacity(value, 100),
            lambda value: DigitBinIndex.small(value),
            lambda value: DigitBinIndex.medium(value),
            lambda value: DigitBinIndex.large(value),
        ]
        for constructor in constructors:
            for precision in (-1, 0, 10, 256):
                with self.subTest(precision=precision):
                    with self.assertRaises(ValueError):
                        constructor(precision)

    def test_invalid_weights_and_duplicates_raise_value_error(self):
        index = DigitBinIndex.with_precision(2)
        for weight in (math.nan, math.inf, -math.inf, -0.1, 0.0, 1.0):
            with self.subTest(weight=weight):
                with self.assertRaises(ValueError):
                    index.add(1, weight)
                self.assertEqual(index.count(), 0)

        index.add(1, 0.29)
        self.assertAlmostEqual(index.total_weight(), 0.29)
        with self.assertRaises(ValueError):
            index.add(1, 0.71)

    def test_id_boundaries_are_checked(self):
        small = DigitBinIndex.small(2)
        small.add(2**32 - 1, 0.5)
        with self.assertRaises(OverflowError):
            small.add(2**32, 0.5)

        large = DigitBinIndex.large(2)
        large.add(2**32, 0.5)
        self.assertEqual(large.count(), 1)
        with self.assertRaises(OverflowError):
            large.add(2**64, 0.5)

    def test_mutation_and_selection_smoke(self):
        index = DigitBinIndex()
        index.add_many([(1, 0.1), (2, 0.2), (3, 0.3)])
        self.assertEqual(index.count(), 3)
        self.assertFalse(index.remove(1, 0.2))
        self.assertTrue(index.remove(1, 0.1))
        selected = index.select_many_and_remove(2)
        self.assertEqual({item_id for item_id, _ in selected}, {2, 3})
        self.assertEqual(index.count(), 0)

    def test_pps_sampling_is_unique_and_handles_certainty_items(self):
        index = DigitBinIndex.with_precision(2)
        index.add(0, 0.9)
        index.add_many([(item_id, 0.01) for item_id in range(1, 11)])

        selected = index.select_pps_many(2)
        self.assertEqual(len(selected), 2)
        self.assertEqual(len({item_id for item_id, _ in selected}), 2)
        self.assertIn(0, {item_id for item_id, _ in selected})
        self.assertEqual(index.count(), 11)

        removed = index.select_pps_many_and_remove(2)
        self.assertEqual(len(removed), 2)
        self.assertIn(0, {item_id for item_id, _ in removed})
        self.assertEqual(index.count(), 9)

    def test_bernoulli_sampling_has_random_size_and_optional_removal(self):
        index = DigitBinIndex.with_precision(2)
        index.add_many(
            [(item_id, (0.1, 0.5, 0.9)[item_id % 3]) for item_id in range(30)]
        )

        selected = index.select_bernoulli_many()
        self.assertIsInstance(selected, list)
        self.assertEqual(len({item_id for item_id, _ in selected}), len(selected))
        self.assertEqual(index.count(), 30)

        removed = index.select_bernoulli_many_and_remove()
        self.assertIsInstance(removed, list)
        self.assertEqual(len({item_id for item_id, _ in removed}), len(removed))
        self.assertEqual(index.count(), 30 - len(removed))

        empty = DigitBinIndex.with_precision(2)
        self.assertEqual(empty.select_bernoulli_many(), [])
        self.assertEqual(empty.select_bernoulli_many_and_remove(), [])


if __name__ == "__main__":
    unittest.main()
