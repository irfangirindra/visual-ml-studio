"""Deterministic fictional subscriptions. No file or external data source."""
from random import Random
from io import StringIO
import csv

FIELDS = ['tenure', 'monthly_fee', 'tickets', 'plan', 'market', 'active']


def subscriptions(n=1200, *, scoring=False, shift=False, extra=0, pad=0):
    rng = Random(491 if scoring else 804)
    out = StringIO()
    writer = csv.writer(out, lineterminator='\n')
    header = FIELDS + [f'usage_{k}' for k in range(extra)]
    writer.writerow(header if scoring else ['account_id', *header, 'churn'])
    for i in range(n):
        months = rng.randrange(1, 61)
        tickets = rng.randrange(5)
        fee = rng.choice([29, 49, 69, 99]) + rng.randrange(10)
        plan = rng.choice(['basic', 'plus', 'pro'])
        market = f'area-{rng.randrange(180)}'
        churn = rng.random() < .025 + .18*(tickets == 4) + .09*(months < 9)
        if shift:
            fee += 130
            if i % 4 == 0:
                plan = 'new plan'
        values = [months, '' if i % 17 == 0 else fee, tickets,
                  plan + ' '*pad, market, int(i % 23 != 0)]
        values.extend(rng.randrange(200) for _ in range(extra))
        writer.writerow(values if scoring else [f'sub-{i}', *values, 'yes' if churn else 'no'])
    return out.getvalue()


def workflow(dataset, extra=0, filtered=False):
    def node(name, **params):
        return dict(type=name, params=params)
    rules = [dict(column='plan', op='trim')]
    if filtered:
        rules.append(dict(column='active', op='gt', kind='number', value='0'))
    return dict(dataset=dataset, target='churn', nodes=[
        node('dataset'), node('cleaner', rules=rules),
        node('select_features', columns=FIELDS+[f'usage_{k}' for k in range(extra)]),
        node('impute', numeric='median'), node('encode'), node('scale', method='standard'),
        node('split', test_size=.2, seed=42), node('model', algorithm='logistic'),
        node('evaluate', cv_folds=0)])


def deliveries(n=640):
    """Shipping costs depend on route, freight weight and service level."""
    rng = Random(801)
    out = StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['distance_km','kg','service','depot','shipping_cost'])
    for i in range(n):
        km = rng.randint(15,1400)
        weight = round(rng.uniform(.5,60),2)
        service = rng.choice(['standard','economy','express'])
        depot = 'depot-'+str(i%9)
        fee = 6 + .035*km + .4*weight + (12 if service=='express' else 0) + rng.uniform(-3,3)
        writer.writerow([km,weight if i%25 else '',service,depot,round(fee,2)])
    return out.getvalue()
