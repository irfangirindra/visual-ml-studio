"""Explain one completed Lab comparison using aggregate training CV results only."""
from math import isfinite

LINEAR = {'linear', 'ridge', 'logistic'}
COMPLEX = {'rf_classifier', 'rf_regressor', 'gb_classifier', 'gb_regressor',
           'svc', 'svr', 'knn_classifier', 'knn_regressor'}
ERRORS = {'MAE', 'RMSE'}


def number(value):
    return isinstance(value, (float, int)) and isfinite(value) and value >= 0


def describe(row, rank, higher):
    params = ', '.join({
        'n_estimators': f'{v} trees', 'max_depth': f'depth {v or "unlimited"}',
        'n_neighbors': f'{v} neighbors'
    }.get(k, f'{k}={v}') for k, v in row['params'].items())
    name = f"#{rank} {row['label']}" + (f' ({params})' if params else '')
    mean = row['mean'][0]
    sd = (row.get('std') or [None])[0]
    seconds = row.get('fit_seconds')
    score = f'{mean:.2%}' if higher else f'{mean:.5g}'
    spread = 'unavailable'
    if number(sd):
        spread = f'{100 * sd:.3g} pp' if higher else f'{sd:.4g}'
    elapsed = 'unavailable'
    if number(seconds):
        elapsed = f'{seconds * 1000:.0f} ms' if seconds >= .001 else f'{seconds * 1000:.3g} ms'
    return dict(rank=rank, name=name, mean=mean, sd=sd if number(sd) else None,
                fit_seconds=seconds if number(seconds) else None,
                summary=f'{name} · mean {score} · fold SD {spread} · total fit {elapsed}')


def recommend(rows, metric, folds, failures):
    """Rows are already ranked, with request order preserved for exact ties."""
    higher = metric not in ERRORS
    best = rows[0]
    value = best['mean'][0]
    winner = describe(best, 1, higher)
    ties = [i for i, row in enumerate(rows, 1) if row['mean'][0] == value]
    margin = 0.005 if higher else value * 0.01
    rule = ('within 0.5 percentage points of the highest score' if higher else
            'within 1% of the lowest error' if value else 'at zero error')
    if len(rows) == 1:
        reason = f'Only one candidate completed all {folds} folds. There is no comparison.'
    elif len(ties) > 1:
        reason = (f'{len(ties)} candidates tied for the best mean {metric}. '
                  'The first in request order is shown. There is no unique winner.')
    else:
        reason = f'{"Highest" if higher else "Lowest"} mean {metric} across {folds} shared training folds.'
    if failures:
        reason += f' Failed candidates excluded: {failures}.'

    def gap(row):
        delta = abs(row['mean'][0] - value)
        if not delta:
            return 'same mean'
        return f'{delta * 100:.3g} percentage points lower' if higher else f'{delta:.4g} more error'

    comparison = None
    if len(rows) > 1:
        comparison = describe(rows[1], 2, higher)
        comparison['gap'] = gap(rows[1])
        pairs = list(zip(best['scores'], rows[1]['scores'], strict=True))
        ahead = sum(a[0] > b[0] if higher else a[0] < b[0] for a, b in pairs)
        even = sum(a[0] == b[0] for a, b in pairs)
        comparison['paired'] = f'#1 led on {ahead} of {folds} folds, tied on {even} and trailed on {folds-ahead-even}.'
    alternative = None
    if best['algorithm'] in COMPLEX:
        for rank, row in enumerate(rows[1:], 2):
            if row['algorithm'] not in LINEAR:
                continue
            score = row['mean'][0]
            if (score >= value - margin if higher else score <= value + margin):
                alternative = dict(rank=rank, gap=gap(row), name=describe(row, rank, higher)['name'],
                                   rationale='Linear coefficients may be easier to inspect, but encoding and correlated inputs can complicate interpretation.')
            break  # Later linear candidates cannot be closer in the same ranking.
    guidance = {
        'Accuracy':'Common outcomes count more often. Check recall if rare misses are costly.',
        'Macro recall':'This ranking favors finding actual cases across classes. Check precision for the cost of false alerts.',
        'Macro precision':'This ranking favors correct alerts across classes. Check recall for cases missed.',
        'Weighted F1':'Common classes carry more weight. Check rare-class performance separately.',
        'MAE':'Each absolute miss counts in target units. Compare RMSE if large misses matter more.',
        'RMSE':'Large errors count more heavily. Compare MAE for the average size of a miss.'
    }[metric]
    if not higher:
        guidance += f' The winning validation error was {value:.5g} target units.'
    diagnostics=[]
    for rank,row in enumerate(rows[:2],1):
        pair=row.get('macro',{})
        if higher and all(number(pair.get(k)) and pair[k]<=1 for k in ('precision','recall')):
            diagnostics.append(dict(rank=rank,precision=pair['precision'],recall=pair['recall']))
    return dict(metric=metric, higher_is_better=higher, folds=folds, winner=winner,
                guidance=guidance, macro_comparison=diagnostics,
                tied_ranks=ties, reason=reason, runner_up=comparison, alternative=alternative,
                margin=margin, margin_rule=rule, failures=failures,
                limitations=('SD describes variation across folds, not statistical significance. '
                             'Lower SD does not guarantee future performance. Selection can inflate CV scores. '
                             'Fit time depends on the machine and never breaks ties. The holdout was reserved.'))
