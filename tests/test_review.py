import unittest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from test_studio import nodes
from experiment import benchmark
from review import inspect_features
from mlcore import run_pipeline


class ReviewTests(unittest.TestCase):
    def test_training_only_and_flags(self):
        df = load_iris(as_frame=True).frame
        df['id'] = range(150)
        df['copy'] = df.iloc[:,0]
        df['mirror'] = df.target
        df['sparse'] = 1.
        df.loc[:100,'sparse'] = None
        ns = nodes('logistic')
        result = inspect_features(df,ns,'target')
        train, held = train_test_split(df.index,test_size=.2,random_state=42,stratify=df.target.astype(str))
        df.loc[held,['id','copy','mirror','sparse']] = 99
        self.assertEqual(result,inspect_features(df,ns,'target'))
        items = {i['name']:str(i['reasons']) for i in result['items']}
        self.assertNotIn('target',items)
        for col,why in [('copy','Exact duplicate'),('id','identifier'),('mirror','leakage'),('sparse','missing'),('sparse','distinct'),('petal width (cm)','r =')]:
            self.assertIn(why,items[col])
        ns.insert(2,dict(type='select_features',params=dict(columns=['id','target'])))
        self.assertEqual(run_pipeline(df,ns,'target')['features'],['id'])

    def test_binary_and_cv(self):
        df=load_iris(as_frame=True).frame
        df.target=df.target.map(lambda v:'yes' if v else 'no')
        ns=nodes('logistic')
        r=run_pipeline(df,ns,'target')
        self.assertEqual(r['positive_class'],'yes')
        self.assertEqual(r['plots']['report']['yes']['support'],20)
        for metric in ('Macro precision','Macro recall','Weighted F1'):
            d=benchmark(df,'iris',dict(nodes=ns,target='target',task='classification',folds=3,
                        algorithms=['logistic','tree_classifier'],search=False,metric=metric))
            self.assertEqual(d['metrics'][0],metric)
            self.assertGreaterEqual(d['candidates'][0]['mean'][0],d['candidates'][1]['mean'][0])
