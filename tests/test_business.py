"""End-to-end checks with synthetic small-business subscription data."""
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app import app
from business_data import subscriptions, workflow
from experiment import benchmark
from mlcore import read_source, run_pipeline
from review import inspect_features
from prediction import BATCH_BYTES, BLOCK


class BusinessTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=TestClient(app)
        cls.raw=subscriptions()
        cls.df=read_source(cls.raw.encode())

    def fit(self,filtered=False,extra=0):
        data=subscriptions(extra=extra)
        res=self.c.post('/api/upload',files={'file':('plans.csv',data,'text/csv')})
        self.cfg=workflow(res.json()['id'],extra,filtered)
        response=self.c.post('/api/run',json=self.cfg)
        self.assertEqual(response.status_code,200,response.text[:200])
        self.handle=response.headers['x-prediction-handle']

    def request(self,code=200,**payload):
        response=self.c.post('/api/predict',json=dict(handle=self.handle,workflow=self.cfg,**payload))
        self.assertEqual(response.status_code,code,response.text[:150])
        return response.json()

    def test_order_filters_missing_unseen_and_drift(self):
        self.fit(filtered=True)
        text=subscriptions(701,scoring=True,shift=True)
        with patch.object(Pipeline,'fit',side_effect=AssertionError('refit')):
            strict=self.request(400,csv=text)
            self.assertIn('Record 1',strict['detail'])
            result=self.request(csv=text,keep_exclusions=True)
            self.assertEqual(len(result['rows']),701)
            self.assertEqual(result['excluded'],31)
            self.assertEqual([i for i,r in enumerate(result['rows']) if r.get('excluded')],list(range(0,701,23)))
            self.assertIn('imputation',str(result['notes'][17]))
            self.assertIn('unseen',str(result['notes'][4]))
            for i in [1,17,255,256,257,700]:
                line=text.splitlines()[i+1]
                row=dict(zip(text.splitlines()[0].split(','),line.split(',')))
                one=self.request(values=row)['current']
                np.testing.assert_allclose(result['rows'][i]['probabilities'],one['probabilities'])
            self.assertEqual(self.request(csv=text.splitlines()[0]+'\n'+text.splitlines()[1]+'\n',keep_exclusions=True)['excluded'],1)
            report=self.request(recent=text)
            fields={x['name']:x for x in report['features']}
            self.assertGreater(fields['plan']['unseen'],.2)
            self.assertGreater(fields['monthly_fee']['distance'],.9)
            self.assertFalse(report['metrics'])

    def test_input_output_limits_and_schema(self):
        self.fit(extra=20)
        text=subscriptions(9616,scoring=True,extra=20)
        self.assertIn('250,000',self.request(400,csv=text)['detail'])
        self.fit()
        text=subscriptions(2,scoring=True)
        header,line,_=text.splitlines()
        for invalid in [text+'bad',text+'\x00',text.replace('plan','market'),text.replace('plan','churn'),
                        header+'\n"unterminated',header+'\n',text.replace('area-', 'a'*4097)]:
            self.request(400,csv=invalid)
        reversed_csv='\ufeff'+','.join(reversed(header.split(',')))+'\n'+','.join(reversed(line.split(',')))
        self.assertEqual(self.request(csv=reversed_csv)['rows'][0],self.request(csv=text)['rows'][0])
        self.assertIn('4 MiB',self.request(400,csv='é'*(BATCH_BYTES//2+1))['detail'])
        self.request(400,csv=text,keep_exclusions='yes')
        with patch('prediction.OUTPUT_BYTES',1):
            self.assertIn('notices',self.request(400,csv=text)['detail'])
        bad=header+'\n'+(line+'\n')*BLOCK+'invalid,'+line.partition(',')[2]
        self.assertIn(f'Record {BLOCK+1}',self.request(400,csv=bad)['detail'])
        self.assertIn('10,000',self.request(400,csv=header+'\n'+(line+'\n')*10001)['detail'])
        self.assertEqual(self.c.post('/api/predict',content=b'x'*(10*1024**2+1)).status_code,413)

    def test_exact_combined_boundary(self):
        self.fit(extra=19)
        lines=subscriptions(10000,scoring=True,extra=19,pad=300).splitlines(True)
        # Pad the trimmed plan field, keeping each value below 4,096 characters.
        remaining=BATCH_BYTES-len(''.join(lines).encode())
        for i in range(1,len(lines)):
            if not remaining:
                break
            extra=min(remaining,100)
            lines[i]=lines[i].replace('  ',' '*(extra+2),1)
            remaining-=extra
        text=''.join(lines)
        self.assertEqual(len(text.encode()),BATCH_BYTES)
        result=self.request(csv=text)
        self.assertEqual(len(result['rows']),10000)
        self.assertEqual(result['excluded'],0)
        self.request(400,csv=text+' ')

    def test_identifier_and_holdout_independence(self):
        df=self.df.copy()
        cfg=workflow(None)
        self.assertLess((df.churn=='yes').mean(),.12)
        full=[n for n in cfg['nodes'] if n['type']!='select_features']
        with self.assertRaisesRegex(ValueError,'500 categories'):
            run_pipeline(df,full,'churn')
        df['post_outcome']=df.churn
        review=inspect_features(df,full,'churn')
        advice={i['name']:i['advice'] for i in review['items']}
        self.assertIn('record IDs',advice['account_id'])
        self.assertIn('before the outcome',advice['post_outcome'])
        settings=dict(cfg,task='classification',folds=3,search=False,metric='Macro recall',
                      algorithms=['logistic','tree_classifier'])
        train,held=train_test_split(df.index,test_size=.2,random_state=42,stratify=df.churn)
        df.loc[train,'market']=[f'zone-{i%380}' for i in range(len(train))]
        before=benchmark(df,'synthetic',settings)
        df.loc[held,'market']=[f'unseen-{i}' for i in held]
        df.loc[held,'monthly_fee']=np.nan
        after=benchmark(df,'synthetic',settings)
        for a,b in zip(before['candidates'],after['candidates']):
            self.assertEqual(a['scores'],b['scores'])
            self.assertEqual(a['macro'],b['macro'])
            self.assertAlmostEqual(a['mean'][0],a['macro']['recall'])
        self.assertEqual(len(after['recommendation']['macro_comparison']),2)
        self.assertEqual(after['recommendation']['macro_comparison'],before['recommendation']['macro_comparison'])
        self.assertEqual(run_pipeline(df,cfg['nodes'],'churn')['test_rows'],len(held))
