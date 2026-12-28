import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from app import app
from test_studio import nodes
from threshold import validate
from mlcore import decision_stats,run_pipeline


class ThresholdTests(unittest.TestCase):
    def setUp(self):
        self.c=TestClient(app)
        rng=np.random.default_rng(31)
        x=rng.normal(size=150)
        self.df=pd.DataFrame(dict(x=x,y=np.where(x+rng.normal(size=150)>.5,'Alert','Safe')))
        self.df.loc[::12,'x']=np.nan
        data=self.c.post('/api/upload',files={'file':('risk.csv',self.df.to_csv(index=False),'text/csv')}).json()
        self.p=dict(nodes=nodes('logistic'),dataset=data['id'],target='y')

    def test_oof_only(self):
        seen=[]
        orig=ColumnTransformer.fit_transform
        def trace(obj,X,y=None,**kw):
            seen.append(set(X.index))
            return orig(obj,X,y,**kw)
        tr,te=train_test_split(self.df.index,stratify=self.df.y,test_size=.2,random_state=42)
        with patch.object(ColumnTransformer,'fit_transform',trace):
            r=validate(self.df,self.p)
        self.assertEqual(len(seen),5)
        self.assertEqual(set.union(*seen),set(tr))
        self.assertTrue(all(sum(i in fold for fold in seen)==4 for i in tr))
        other=self.df.copy()
        other.loc[te,'x']=1e6
        self.assertEqual(r,validate(other,self.p))
        for policy in r['policies']:
            self.assertEqual(policy['rows'][0]['alerts'],len(tr))
            self.assertEqual(policy['rows'][-1]['alerts'],0)
            self.assertIsNone(policy['rows'][-1]['precision'])
            self.assertTrue(all(a['alerts']>=b['alerts'] for a,b in zip(policy['rows'],policy['rows'][1:])))
            for row in policy['rows']:
                if row['alerts']:
                    self.assertTrue(any(np.allclose(pt,[row['recall'],row['precision']]) for pt in policy['curve']))

    def test_boundary(self):
        r=decision_stats(['a','a','b','b'],[.3,.29,.5,.1],'a',.3,2,5)
        self.assertEqual((r['tp'],r['fp'],r['tn'],r['fn'],r['cost']),(1,1,1,1,7))
        self.assertIsNone(decision_stats(['b'],[0],'a',1)['recall'])

    def test_polarity_and_export(self):
        preview=self.c.post('/api/threshold',json=self.p).json()
        for label in ['Alert','Safe']:
            d=dict(positive=label,fp_cost=2,fn_cost=5,threshold=.29,signature=preview['signature'])
            self.p['nodes'][-1]['params']['decision']=d
            r=self.c.post('/api/run',json=self.p).json()
            self.assertEqual(r['positive_class'],label)
            a=r['decision']
            cm=r['plots']['confusion']
            i=cm['labels'].index(label)
            self.assertEqual(cm['values'][i][i],a['tp'])
            self.assertEqual(a['cost'],a['fp']*2+a['fn']*5)
            self.assertAlmostEqual(r['plots']['report'][label]['recall'],a['recall'])
            self.assertGreater(r['metrics']['ROC AUC'],.6)
            nb=self.c.post('/api/notebook',json=self.p).json()
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'dataset.csv'
                path.write_bytes(self.c.get('/api/dataset/'+self.p['dataset']+'/csv').content)
                ns={}
                for cell in nb['cells']:
                    if cell['cell_type']=='code':
                        exec(''.join(cell['source']).replace("'dataset.csv'",repr(str(path))),ns)
                self.assertEqual(ns['results'],r)
        self.p['nodes'][-2]['params']['C']=9
        for route in ('/api/notebook','/api/run'):
            self.assertEqual(self.c.post(route,json=self.p).status_code,400)

    def test_errors_and_imbalance(self):
        for model in ['linear','kmeans']:
            with self.assertRaises(ValueError):
                validate(self.df,dict(self.p,nodes=nodes(model)))
        for y in [['a']*150,['a','b','c']*50,['a']*148+['b']*2]:
            with self.assertRaises(ValueError):
                validate(self.df.assign(y=y),self.p)
        rare=validate(self.df.assign(y=['a']*146+['b']*4),self.p)
        self.assertEqual(rare['folds'],3)
        with patch('threshold.model_for',return_value=object()):
            with self.assertRaisesRegex(ValueError,'probabilities'):
                validate(self.df,self.p)
        for edit in [dict(positive='Missing'),dict(fp_cost=-1),dict(threshold=1.2)]:
            self.p['nodes'][-1]['params']['decision']={**dict(positive='Safe',threshold=.2,fp_cost=1,fn_cost=5),**edit}
            with self.assertRaises(ValueError):
                run_pipeline(self.df,self.p['nodes'],'y')
