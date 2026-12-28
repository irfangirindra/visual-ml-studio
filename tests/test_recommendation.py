import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiment import benchmark, model_for
from mlcore import MODELS
from recommendation import recommend
from test_studio import nodes


def row(key, value, spread=0, seconds=.1):
    return dict(label=key, algorithm=key, params={}, mean=[value], std=[spread],
                fit_seconds=seconds, scores=[[value], [value]])


class Recommendation(TestCase):
    def setUp(self):
        i = np.arange(100)
        self.df = pd.DataFrame(dict(x=i % 11, z=i * .02, y=i % 2))
        self.df.loc[::8, 'z'] = np.nan
        self.cfg = dict(target='y', task='classification', folds=2, search=False,
                        nodes=nodes('logistic'), algorithms=['logistic', 'tree_classifier'])

    def test_all_metrics_shared_folds(self):
        for metric in ('Accuracy', 'Weighted F1', 'Macro recall', 'Macro precision', 'MAE', 'RMSE'):
            higher = metric not in ('MAE', 'RMSE')
            options = dict(self.cfg, metric=metric)
            if not higher:
                options.update(task='regression', algorithms=['ridge', 'tree_regressor'])
            report = benchmark(self.df, 'hidden.csv', options)
            rec = report['recommendation']
            means = [np.mean([fold[0] for fold in r['scores']]) for r in report['candidates']]
            self.assertEqual(rec['winner']['mean'], (max if higher else min)(means))
            self.assertEqual(rec['winner']['sd'], report['candidates'][0]['std'][0])
            self.assertEqual(rec['winner']['fit_seconds'], report['candidates'][0]['fit_seconds'])
            self.assertEqual((rec['metric'], rec['higher_is_better']), (metric, higher))
            self.assertNotIn('hidden.csv', json.dumps(rec, allow_nan=False))

    def test_supported_models(self):
        for task in ('classification', 'regression'):
            keys = [k for k, (t, _) in MODELS.items() if t == task]
            for start in range(0, len(keys), 5):
                group = keys[start:start+5]
                report = benchmark(self.df, 'synthetic', dict(self.cfg, task=task, algorithms=group))
                self.assertFalse(report['errors'])
                for candidate in report['candidates']:
                    rec = recommend([candidate], report['metrics'][0], 2, 0)
                    self.assertIn('Only one', rec['reason'])
                    self.assertIsNone(rec['runner_up'])
                    self.assertIsNone(rec['alternative'])

    def test_holdout_features_cannot_change_selection(self):
        from sklearn.model_selection import train_test_split
        _, holdout = train_test_split(self.df.index, test_size=.2, random_state=42,
                                      stratify=self.df.y.astype(str))
        altered = self.df.copy()
        altered.loc[holdout, 'x'] += 10000
        first, second = [benchmark(df, 'synthetic', self.cfg) for df in (self.df, altered)]
        self.assertNotEqual(first['data_hash'], second['data_hash'])
        self.assertEqual([row['scores'] for row in first['candidates']],
                         [row['scores'] for row in second['candidates']])
        for field in ('reason', 'alternative', 'tied_ranks'):
            self.assertEqual(first['recommendation'][field], second['recommendation'][field])

    def test_failed_candidates_do_not_win(self):
        def fail_one(key, *args):
            if key == 'logistic':
                raise ValueError('private input')
            return model_for(key, *args)
        with patch('experiment.model_for', fail_one):
            rec = benchmark(self.df, 'synthetic', self.cfg)['recommendation']
            self.assertEqual(rec['failures'], 1)
            self.assertNotIn('private input', json.dumps(rec))
            self.assertIn('Only one', rec['reason'])
            with self.assertRaisesRegex(ValueError, 'No successful'):
                benchmark(self.df, 'synthetic', dict(self.cfg, algorithms=['logistic']))

    def test_conservative_margin(self):
        for metric, key, alt, value, near, far in [
            ('Accuracy', 'rf_classifier', 'logistic', .8, .795, .79499),
            ('MAE', 'gb_regressor', 'linear', 2, 2.02, 2.02001),
            ('RMSE', 'svr', 'ridge', 0, 0, 1e-12),
        ]:
            rows = [row(key, value), row(key, value), row(alt, near)]
            self.assertEqual(recommend(rows, metric, 2, 0)['alternative']['rank'], 3)
            rows[2] = row(alt, far)
            self.assertIsNone(recommend(rows, metric, 2, 0)['alternative'])
        self.assertIsNone(recommend([row('linear', 2), row('ridge', 2)], 'MAE', 2, 0)['alternative'])

    def test_ties_dispersion_missing_metadata_and_paired_folds(self):
        first = row('logistic', .75, .25, 3)
        first['scores'] = [[1], [.5]]
        rows = [first, row('svc', .75, 0, .001), row('gb_classifier', .75)]
        rec = recommend(rows, 'Macro recall', 2, 1)
        self.assertEqual(rec['tied_ranks'], [1, 2, 3])
        self.assertIn('no unique winner', rec['reason'])
        self.assertIn('led on 1', rec['runner_up']['paired'])
        self.assertEqual(rec['winner']['rank'], 1)
        first.update(std=None, fit_seconds=None)
        missing = recommend(rows, 'Macro recall', 2, 1)
        self.assertEqual(missing['reason'], rec['reason'])
        self.assertEqual(missing['winner']['summary'].count('unavailable'), 2)
