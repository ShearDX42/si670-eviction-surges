import unittest
import numpy as np
import pandas as pd
from eviction.features import surge_labels, build_features, feature_columns
from eviction.data import neighbor_matrix, validate_panel
from shapely.geometry import box


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        from eviction.config import REGIONS
        self.panel = pd.concat([pd.DataFrame({'region': r, 'GEOID': f'{i}{j}',
                                              'date': pd.date_range('2021-01-01', '2025-12-01', freq='MS'),
                                              'filings': (np.arange(60) % 8) + j})
                                for i, r in enumerate(REGIONS) for j in range(2)], ignore_index=True)
        self.geometry = {f'{i}{j}': box(j, i * 3, j + 1, i * 3 + 1) for i in range(4) for j in range(2)}

    def test_label_small_counts_do_not_create_false_surges(self):
        x = pd.DataFrame({'a': [1] * 8 + [2, 5, 6]}, index=pd.date_range('2022-01-01', periods=11, freq='MS'))
        y, _ = surge_labels(x)
        self.assertEqual(y.a.iloc[8], 0)
        self.assertEqual(y.a.iloc[9], 1)

    def test_label_reference_ignores_previous_complete_month(self):
        x = pd.DataFrame({'a': [2] * 12}, index=pd.date_range('2022-01-01', periods=12, freq='MS'))
        x.iloc[-1] = 6
        y1, r1 = surge_labels(x)
        x.iloc[-2] = 900
        y2, r2 = surge_labels(x)
        self.assertEqual(r1.iloc[-1, 0], r2.iloc[-1, 0])
        self.assertEqual(y1.iloc[-1, 0], y2.iloc[-1, 0])

    def test_missing_month_is_rejected(self):
        validate_panel(self.panel)
        with self.assertRaises(ValueError):
            validate_panel(self.panel.drop(index=25))

    def test_neighbor_graph_excludes_self_and_normalizes(self):
        ids = ['a', 'b', 'c']; geometry = {'a': box(0, 0, 1, 1), 'b': box(1, 0, 2, 1), 'c': box(5, 5, 6, 6)}
        w, degree = neighbor_matrix(ids, geometry)
        np.testing.assert_array_equal(w.diagonal(), 0)
        np.testing.assert_array_equal(degree, [1, 1, 0])
        np.testing.assert_array_equal(np.asarray(w.sum(axis=1)).ravel(), [1, 1, 0])

    def test_future_and_hidden_records_cannot_change_features(self):
        for delay in [0, 1, 2]:
            original, _ = build_features(self.panel, self.geometry, delay)
            changed = self.panel.copy()
            cutoff = pd.Timestamp('2024-07-01') - pd.offsets.MonthBegin(delay + 1)
            changed.loc[changed.date.gt(cutoff), 'filings'] += 1000
            after, _ = build_features(changed, self.geometry, delay)
            cols = feature_columns(original, 'C_neighbors')
            mask = original.date.eq('2024-07-01')
            np.testing.assert_allclose(original.loc[mask, cols], after.loc[mask, cols])

    def test_labels_are_identical_across_delay_experiments(self):
        a, _ = build_features(self.panel, self.geometry, 0)
        b, _ = build_features(self.panel, self.geometry, 2)
        np.testing.assert_array_equal(a.target, b.target)

    def test_target_and_geographic_ids_are_not_predictors(self):
        a, _ = build_features(self.panel, self.geometry, 1)
        cols = feature_columns(a, 'C_neighbors')
        self.assertTrue(set(['target', 'filings', 'reference_mean6', 'GEOID', 'region', 'date']).isdisjoint(cols))

    def test_label_availability_embargo_and_unseen_region(self):
        from eviction.experiments import split
        a, _ = build_features(self.panel, self.geometry, 1)
        tr, va, te = split(a, 'milwaukee')
        self.assertNotIn('milwaukee', set(tr.region) | set(va.region))
        self.assertEqual(set(te.region), {'milwaukee'})
        self.assertLessEqual(tr.date.max(), va.date.min() - pd.offsets.MonthBegin(3))
        self.assertLessEqual(va.date.max(), te.date.min() - pd.offsets.MonthBegin(3))

    def test_top_fraction_is_computed_per_month_and_region(self):
        from eviction.experiments import top_fraction
        a, _ = build_features(self.panel, self.geometry, 1)
        top = top_fraction(a, np.zeros(len(a)))
        self.assertEqual(len(top), 4 * 36)
        self.assertTrue(top.k.eq(1).all())


    def test_followup_excludes_hidden_months(self):
        from improve_ranking import add_history
        frame, _ = build_features(self.panel, self.geometry, 1)
        september = frame[frame.date.eq('2025-09-01')]
        changed = self.panel.copy()
        changed.loc[changed.date.gt('2025-07-01'), 'filings'] += 1000
        pd.testing.assert_frame_equal(add_history(september, self.panel),
                                      add_history(september, changed))
        with self.assertRaises(ValueError):
            add_history(september.assign(delay=2), self.panel)

    def test_budget_ceiling_with_unequal_regions(self):
        from improve_ranking import budget_metrics
        frame = pd.DataFrame({'region': ['a'] * 10 + ['b'] * 20,
                              'date': pd.Timestamp('2025-01-01'),
                              'GEOID': range(30), 'target': [1] + [0] * 9 + [1] + [0] * 19})
        rows = list(budget_metrics(frame, np.zeros(30), 'tied'))
        self.assertEqual(rows[-1]['flagged'], 3)
        self.assertEqual(rows[-1]['hits'], 2)
        self.assertAlmostEqual(rows[-1]['precision'], 0.75)
        self.assertAlmostEqual(rows[-1]['max_precision'], 0.75)


if __name__ == '__main__':
    unittest.main()
