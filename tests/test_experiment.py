from unittest import TestCase
from unittest.mock import patch
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from fastapi.testclient import TestClient
import numpy as np
from app import app, train_lock
from experiment import benchmark
from test_studio import nodes


class Lab(TestCase):
    def setUp(self):
        self.df = load_iris(as_frame=True).frame
        self.cfg = dict(target='target', task='classification', nodes=nodes('rf_classifier'),
                        folds=3, algorithms=['logistic','tree_classifier'], search=True)

    def test_identical_training_folds(self):
        seen = []
        orig = ColumnTransformer.fit_transform
        def track(obj, X, y=None, **kwargs):
            seen.append(list(X.index))
            return orig(obj, X, y, **kwargs)
        with patch.object(ColumnTransformer, 'fit_transform', track):
            result = benchmark(self.df,'iris',self.cfg)
        self.assertEqual(seen,seen[:3]*4)
        train, test = train_test_split(self.df.index, test_size=.2, random_state=42,
                                       stratify=self.df.target.astype(str))
        self.assertEqual(set(train),set().union(*seen))
        self.assertFalse(set(test).intersection(*seen))
        self.assertEqual(len(seen),12)
        self.assertGreater(result['candidates'][0]['mean'][0],.85)
        self.assertEqual(self.cfg['nodes'][-2]['params']['algorithm'],'rf_classifier')

    def test_regression_missing(self):
        df = load_diabetes(as_frame=True).frame
        df.loc[::7,'age'] = np.nan
        df['group'] = np.where(df.age.isna(),'a','b')
        df.loc[::5,'group'] = None
        cfg = dict(self.cfg,task='regression',algorithms=['ridge','linear'])
        r = benchmark(df,'diabetes',cfg)
        self.assertEqual(r['metrics'],['RMSE','MAE'])
        scores = [row['mean'][0] for row in r['candidates']]
        self.assertEqual(scores,sorted(scores))
        self.assertEqual(len(scores),3)
        self.assertTrue(np.isfinite(scores).all())

    def test_rejections(self):
        for opts in [dict(folds=6),dict(task='clustering'),dict(algorithms=['ridge']),
                     dict(algorithms=['svc']*2),dict(target='bad')]:
            with self.assertRaises(ValueError):
                benchmark(self.df,'iris',dict(self.cfg,**opts))
        with self.assertRaises(ValueError):
            benchmark(self.df.iloc[:5],'tiny',self.cfg)
        with self.assertRaisesRegex(ValueError,'Rarest'):
            benchmark(self.df.iloc[:54],'rare',dict(self.cfg,folds=5))

    def test_api_lock(self):
        client = TestClient(app)
        cfg = dict(self.cfg,dataset=client.post('/api/sample/iris').json()['id'])
        with train_lock:
            for route in ('compare','run'):
                self.assertEqual(client.post('/api/'+route,json=cfg).status_code,409)
        self.assertEqual(client.post('/api/compare',json=cfg).json()['holdout'],30)
