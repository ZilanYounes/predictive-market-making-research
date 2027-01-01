"""Common-reference prediction and passive replay with two observed feeds."""
import csv
from collections import defaultdict

import numpy as np

from .acquire import ROOT, config, dump
from .data import SECOND, arrays, normalize, prior
from .economics import weights
from .extension import FEE, design, exact_blocks, replay_cash, weighted_metrics
from .feed_data import STORE, location, schedule, verify
from .stats import fit, scores

OUT = ROOT / 'results/feed-study'
PRE = 'BTC/ETH Jan-Jun 2026'
POST = 'BTC/ETH Jul-Dec 2026'
SOL_POST = 'SOL Jul-Dec 2026'


def load_day(asset, date):
    cfg = dict(config(), symbol=asset, max_partition_mib=512)
    data = {}
    diagnostics = {}
    for feed in ('native', 'l2', 'trades'):
        format_name = 'trades' if feed == 'trades' else 'quotes'
        source = location(asset, date, feed).parent
        target = STORE / 'derived' / asset / feed
        normalize(date, format_name, cfg, source, target)
        data[feed], diagnostics[feed] = arrays(date, format_name, target)
    native = design(data['native'], date, cfg)
    l2 = design(data['l2'], date, cfg)
    latest, valid = prior(data['l2'], native['t'], cfg['quote_max_age_seconds'] * SECOND)
    keep = native['keep'] & valid
    if not keep.any():
        raise ValueError(f'No joint opportunities on {asset} {date}')
    return native, l2, keep, data, diagnostics, latest


def binned(x, cut):
    """Fixed decision-time binning, with explicit high-side treatment of ties."""
    return ((x[:, 1] >= cut[0]).astype(int) * 2
            + (x[:, 2] >= cut[1]).astype(int))


def side_weights(direction):
    bid = weights(direction)
    return np.column_stack([bid, 1 - bid])


def direction(model, x):
    p = model.predict_proba(x[:, :1])
    return p[:, 2] - p[:, 0]


def fit_training():
    samples = dict(native=[], l2=[])
    target = []
    for asset, date in schedule()[:6]:
        n, l, keep, *_ = load_day(asset, date)
        samples['native'].append(n['x'][keep])
        samples['l2'].append(l['x'][keep])
        target.append(n['targets'][5][keep])
        print(f'Development {asset} {date}', flush=True)
    y = np.concatenate(target)
    x = {name: np.concatenate(rows) for name, rows in samples.items()}
    models = {name: fit(values[:, :1], y) for name, values in x.items()}
    intercept = (np.bincount(y + 1, minlength=3) + .5) / (len(y) + 1.5)
    cut = np.median(x['native'][:, 1:3], axis=0)
    return models, intercept, cut, len(y)


def validated_retention(model, cut):
    symmetric_sum = np.zeros(4)
    signal_sum = np.zeros(4)
    counts = np.zeros(4, dtype=int)
    for asset, date in schedule()[6:12]:
        n, _, keep, data, *_ = load_day(asset, date)
        replay = replay_cash(data['native'], data['trades'], n)
        fitted = side_weights(direction(model, n['x']))
        groups = binned(n['x'][keep], cut)
        baseline = replay['exposure'][keep].mean(axis=1)
        signal = (replay['exposure'][keep] * fitted[keep]).sum(axis=1)
        symmetric_sum += np.bincount(groups, weights=baseline, minlength=4)
        signal_sum += np.bincount(groups, weights=signal, minlength=4)
        counts += np.bincount(groups, minlength=4)
        print(f'Validation {asset} {date}', flush=True)
    if np.any(symmetric_sum <= 0):
        raise ValueError('Insufficient validation baseline execution in one or more bins')
    by_bin = np.clip(signal_sum / symmetric_sum, 0, 1)
    overall = np.clip(signal_sum.sum() / symmetric_sum.sum(), 0, 1)
    return float(overall), by_bin, counts


def exposure_split(signal, baseline):
    if baseline['exposure'] <= 0:
        raise ValueError('No simulated symmetric execution for exposure attribution')
    ratio = signal['exposure'] / baseline['exposure']
    unmatched = signal['net'] - baseline['net']
    matched = signal['net'] - ratio * baseline['net']
    activity = (ratio - 1) * baseline['net']
    gross_diff = signal['gross'] - ratio * baseline['gross']
    if not np.allclose([matched, unmatched], [gross_diff, matched + activity],
                       rtol=0, atol=1e-12):
        raise ArithmeticError('Fee cancellation or attribution reconciliation failed')
    return dict(raw=unmatched, residual=matched, activity=activity, ratio=ratio)


def cell(asset, date, models, intercept, cut, overall, by_bin):
    n, l, keep, data, diag, latest = load_day(asset, date)
    label = n['targets'][5][keep]
    x = n['x']
    bins = binned(x, cut)
    replay = replay_cash(data['native'], data['trades'], n)
    w = {'symmetric': np.full((len(x), 2), .5),
         'no_quote': np.zeros((len(x), 2)),
         'native_sign': side_weights(x[:, 0]),
         'native_fitted': side_weights(direction(models['native'], x)),
         'l2_fitted': side_weights(direction(models['l2'], l['x'])),
         'fixed_thinning': np.full((len(x), 2), overall / 2),
         'stratified_thinning': np.repeat(by_bin[bins, None] / 2, 2, axis=1)}
    metrics = {name: weighted_metrics(replay, ww, keep) for name, ww in w.items()}
    base, sig = metrics['symmetric'], metrics['native_fitted']
    l2s = exposure_split(metrics['l2_fitted'], base)
    coverage = n['keep']
    paired = exposure_split(sig, base)
    paired.update(l2_raw=l2s['raw'], l2_residual=l2s['residual'],
                  native_minus_l2=sig['net'] - metrics['l2_fitted']['net'],
                  versus_sign=sig['net'] - metrics['native_sign']['net'],
                  versus_fixed=sig['net'] - metrics['fixed_thinning']['net'],
                  versus_stratified=sig['net'] - metrics['stratified_thinning']['net'],
                  fixed_residual_exposure=sig['exposure'] - metrics['fixed_thinning']['exposure'],
                  stratified_residual_exposure=sig['exposure'] - metrics['stratified_thinning']['exposure'],
                  native_only_raw=exposure_split(weighted_metrics(replay, w['native_fitted'], coverage),
                                                  weighted_metrics(replay, w['symmetric'], coverage))['raw'])
    forecast = {'intercept': np.broadcast_to(intercept, (len(label), 3))}
    for name, predictor in [('native', n), ('l2', l)]:
        forecast[name] = models[name].predict_proba(predictor['x'][keep, :1])
    market = dict(native_rows=diag['native']['rows'], l2_rows=diag['l2']['rows'],
                  trade_rows=diag['trades']['rows'], native_opportunities=int(coverage.sum()),
                  common_opportunities=int(keep.sum()),
                  native_quote_age_s=float(np.median(x[keep, 3])),
                  l2_quote_age_s=float(np.median(l['x'][keep, 3])),
                  identical_midpoint=float(np.mean(n['mid_twice'][keep] ==
                      data['l2']['mid_twice'][latest[keep]])),
                  same_side=float(np.mean(np.all(w['native_fitted'][keep] == w['l2_fitted'][keep], axis=1))),
                  native_arrival_minus_exchange_ms=diag['native']['capture_minus_exchange_ms_q05_q50_q95'][1],
                  l2_arrival_minus_exchange_ms=diag['l2']['capture_minus_exchange_ms_q05_q50_q95'][1],
                  native_invalid_states=diag['native']['invalid_quotes'],
                  l2_invalid_states=diag['l2']['invalid_quotes'])
    return metrics, {name: scores(label, p) for name, p in forecast.items()}, paired, market


def write_csv(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cluster(rows, key):
    values = defaultdict(list)
    for row in rows:
        values[row['date']].append(row[key])
    daily = np.array([np.mean(values[date]) for date in sorted(values)])
    result = exact_blocks(daily)
    result['leave_one_date_out'] = [float((daily.sum() - x) / (len(daily) - 1)) for x in daily]
    return result


def group_id(asset, date):
    if asset == 'SOL':
        return SOL_POST
    return PRE if date < '2026-07-01' else POST


def run():
    verified = verify()
    OUT.mkdir(parents=True, exist_ok=True)
    models, intercept, cut, train_n = fit_training()
    overall, by_bin, counts = validated_retention(models['native'], cut)
    economics, forecasts, contrasts, diagnostics = [], [], [], []
    for asset, date in schedule()[12:]:
        key = dict(asset=asset, date=date, group=group_id(asset, date))
        m, p, c, d = cell(asset, date, models, intercept, cut, overall, by_bin)
        economics += [dict(key, policy=name, **row) for name, row in m.items()]
        forecasts += [dict(key, model=name, **row) for name, row in p.items()]
        contrasts.append(dict(key, **c))
        diagnostics.append(dict(key, **d))
        print(f'Evaluation {asset} {date}: {d["common_opportunities"]:,} shared decisions', flush=True)
    write_csv('policies.csv', economics)
    write_csv('predictions.csv', forecasts)
    write_csv('contrasts.csv', contrasts)
    write_csv('feed-diagnostics.csv', diagnostics)
    summary = dict(verified_sources=verified, train_opportunities=train_n,
                   thresholds=cut.tolist(), validation_fixed=overall,
                   validation_bins=by_bin.tolist(), validation_bin_n=counts.tolist(), groups={})
    for group in (PRE, POST, SOL_POST):
        cc = [r for r in contrasts if r['group'] == group]
        dd = [r for r in diagnostics if r['group'] == group]
        s = dict(asset_days=len(cc), calendar_dates=len({r['date'] for r in cc}),
                 common_opportunities=sum(r['common_opportunities'] for r in dd),
                 native_opportunities=sum(r['native_opportunities'] for r in dd))
        s['contrasts'] = {key: cluster(cc, key) for key in cc[0] if key not in ('asset', 'date', 'group')}
        s['policies'] = {name: cluster([r for r in economics if r['group'] == group and r['policy'] == name], 'net')['mean']
                         for name in {r['policy'] for r in economics}}
        s['score'] = {name: cluster([r for r in forecasts if r['group'] == group and r['model'] == name], 'log_loss')['mean']
                      for name in ('intercept', 'native', 'l2')}
        s['feeds'] = {key: cluster(dd, key)['mean'] for key in ('native_quote_age_s', 'l2_quote_age_s',
                      'identical_midpoint', 'same_side', 'native_arrival_minus_exchange_ms',
                      'l2_arrival_minus_exchange_ms')}
        s['policies'] = dict(sorted(s['policies'].items()))
        summary['groups'][group] = s
    dump(OUT / 'summary.json', summary)


if __name__ == '__main__':
    run()
