import unittest, tempfile, os
from unittest.mock import patch
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from fastapi.testclient import TestClient
from app import app
from mlcore import clean_frame, run_pipeline
from test_studio import nodes


class CleaningTests(unittest.TestCase):
    def setUp(self):
        self.df=pd.DataFrame({'team':[' East ',' WEST','north ']*20,
            'amount':['bad','20','30','40','50','60']*10,
            'joined':['2025-06-01','2025-05-03','invalid']*20,
            'label':[0,1]*30})
        self.rules=[dict(column='team',op='trim'),dict(column='team',op='lower'),
                    dict(column='amount',op='missing_token',value='bad'),
                    dict(column='amount',op='number'),
                    dict(column='joined',op='date',format='%Y-%m-%d'),
                    dict(column='team',op='ne',kind='text',value='west')]
        ns=nodes('logistic')
        ns.insert(2,dict(type='cleaner',params=dict(rules=self.rules)))
        self.client=TestClient(app)
        res=self.client.post('/api/upload',files={'file':('teams.csv',self.df.to_csv(index=False),'text/csv')})
        self.payload=dict(dataset=res.json()['id'],nodes=ns,target='label')

    def test_preview(self):
        key=self.payload['dataset']
        url='/api/dataset/'+key+'/csv'
        original=self.client.get(url).content
        r=self.client.post('/api/clean-preview',json=dict(dataset=key,target='label',rules=self.rules)).json()
        self.assertEqual([r['before'],r['after'],r['missing_before'],r['missing_after']],[60,40,0,90])
        self.assertEqual([s['invalid'] for s in r['steps']],[0,0,0,0,20,0])
        self.assertEqual(r["steps"][2]["masked"],10)
        self.assertEqual(self.client.get(url).content,original)
        x=clean_frame(self.df,self.rules,'label')
        self.assertEqual(x.at[0,'joined_weekday'],6)
        self.assertEqual(x.at[0,'team'],'east')
        self.assertEqual(self.df.at[0,'team'],' East ')
        for op,n in [('missing',10),('present',30),('ge',20)]:
            rule=dict(column='amount',op=op,kind='number',value='40')
            self.assertEqual(len(clean_frame(x,[rule])),n)

    def test_guards(self):
        for rule in [dict(column='label',op='present'),dict(column='team',op='eval'),
                     dict(column='amount',op='lt',kind='number',value='5')]:
            r=self.client.post('/api/clean-preview',json=dict(dataset=self.payload['dataset'],target='label',rules=[rule]))
            self.assertEqual(r.status_code,400)
        with self.assertRaises(ValueError):
            clean_frame(self.df,self.rules+[self.rules[4]])
        ns=self.payload['nodes']
        ns[2]['params']['rules']=[dict(column='label',op='missing')]
        for route in ('run','review'):
            self.assertEqual(self.client.post('/api/'+route,json=self.payload).status_code,400)
        ns.insert(4,ns.pop(2))
        with self.assertRaisesRegex(ValueError,'directly after'):
            run_pipeline(self.df,ns,'label')

    def test_train_only(self):
        seen=[]
        orig=ColumnTransformer.fit_transform
        def track(obj,X,y=None,**kw):
            seen.append(list(X.index))
            return orig(obj,X,y,**kw)
        with patch.object(ColumnTransformer,'fit_transform',track):
            r=self.client.post('/api/compare',json=dict(self.payload,task='classification',
                algorithms=['logistic','tree_classifier'],search=False,folds=4))
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(r.json()['train'],32)
            self.assertEqual(seen[:4],seen[4:])
            self.assertEqual(len(seen),8)
            data=clean_frame(self.df,self.rules,'label')
            train,_=train_test_split(data.index,test_size=.2,random_state=42,stratify=data.label.astype(str))
            self.assertEqual(set(train),set().union(*seen))
            self.assertTrue(all(len(x)==24 for x in seen))
        review=self.client.post('/api/review',json=self.payload).json()
        self.assertEqual(review['rows'],32)
        self.assertIn('joined_year',[i['name'] for i in review['items']])

    def test_notebook(self):
        self.payload['nodes'].insert(3,dict(type='select_features',params=dict(columns=['team','joined_month','amount'])))
        expected=self.client.post('/api/run',json=self.payload).json()
        self.assertEqual(expected['rows'],40)
        nb=self.client.post('/api/notebook',json=self.payload).json()
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'dataset.csv'
            path.write_bytes(self.client.get('/api/dataset/'+self.payload['dataset']+'/csv').content)
            scope={}
            for cell in nb['cells']:
                if cell['cell_type']=='code':
                    exec(''.join(cell['source']).replace("'dataset.csv'",repr(str(path))),scope)
            self.assertEqual(expected,scope['results'])
