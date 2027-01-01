"""Reconcile selected native-feed results directly from raw CSV."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
from decimal import Decimal
import gzip

import numpy as np
from scipy.special import logsumexp

from .acquire import dump
from .feed_data import location, schedule
from .feed_study import OUT
from .verify import DAY, SECOND, fit_independently, timestamp

D = Decimal
FIVE = 5 * SECOND
MAX_AGE = 5 * SECOND
AUDIT_DAYS = (('BTC', '2026-01-01'), ('ETH', '2026-03-01'), ('BTC', '2026-07-01'),
              ('ETH', '2026-10-01'), ('SOL', '2026-09-01'))


def raw_rows(asset, date, feed):
    with gzip.open(location(asset, date, feed), 'rt', newline='') as f:
        yield from csv.DictReader(f)


def quotes(asset, date, feed):
    start = timestamp(date)
    selected = []
    for row in raw_rows(asset, date, feed):
        at = int(row['local_timestamp'])
        if start <= at < start + DAY:
            bid, ask = D(row['bid_price']), D(row['ask_price'])
            bid_size, ask_size = D(row['bid_amount']), D(row['ask_amount'])
            selected.append((at, bid, ask, bid_size, ask_size))
    selected.sort(key=lambda q: q[0])
    clock = [r[0] for r in selected]

    def strictly_prior(at):
        idx = bisect_left(clock, at) - 1
        if idx < 0:
            return None
        t, bid, ask, bs, ass = selected[idx]
        if at - t > MAX_AGE or not (0 < bid < ask and bs > 0 and ass > 0):
            return None
        return bid, ask, (bid + ask) / 2, (bs - ass) / (bs + ass)

    return strictly_prior


def prints(asset, date):
    start = timestamp(date)
    result = []
    seen = set()
    for r in raw_rows(asset, date, 'trades'):
        at = int(r['local_timestamp'])
        if not start <= at < start + DAY:
            continue
        aggressor = {'buy': 1, 'sell': -1}[r['side']]
        price, amount = D(r['price']), D(r['amount'])
        key = (r['id'], int(r['timestamp']), aggressor, price, amount)
        result.append((at, key))
    result.sort(key=lambda r: r[0])
    filtered = []
    for at, key in result:
        if key[0] and key in seen:
            continue
        seen.add(key)
        filtered.append((at, *key[2:]))
    return [r[0] for r in filtered], filtered


def matched_windows(asset, date, retain_lookup=False):
    start = timestamp(date)
    native = quotes(asset, date, 'native')
    l2 = quotes(asset, date, 'l2')
    rows = []
    for at in range(start, start + DAY - 9 * SECOND, 10 * SECOND):
        a, b, end = native(at), l2(at), native(at + FIVE)
        if a is None or b is None or end is None:
            continue
        label = (end[2] > a[2]) - (end[2] < a[2])
        rows.append((at, a, b, end[2], label))
    return (rows, native) if retain_lookup else rows


def independent_fit():
    inputs = [[], []]
    labels = []
    for asset, date in schedule()[:6]:
        for _, n, l, _, y in matched_windows(asset, date):
            inputs[0].append(float(n[3]))
            inputs[1].append(float(l[3]))
            labels.append(y)
    return [fit_independently(np.asarray(x), labels) for x in inputs], len(labels)


def probabilities(imbalance, model):
    center, sd, coeff, _ = model
    logits = coeff[0] + coeff[1] * (float(imbalance) - center) / sd
    return np.exp(logits - logsumexp(logits))


def day_outcomes(asset, date, models):
    rows, native = matched_windows(asset, date, retain_lookup=True)
    time, trades = prints(asset, date)
    total = defaultdict(Decimal)
    logloss = np.zeros(2)
    for at, n, l, mark, label in rows:
        self_activation = at + 100_000
        entry = native(self_activation)
        probs = [probabilities(item[3], model) for item, model in zip([n, l], models)]
        logloss -= np.log([p[label + 1] for p in probs])
        if entry is None:
            continue
        visible = trades[bisect_right(time, self_activation):bisect_left(time, at + FIVE)]
        scheduled_qty = D(100) / n[2]
        for col, sign in ((0, 1), (1, -1)):
            limit = n[col]
            if sign * (limit - entry[1 - col]) >= 0 or limit * scheduled_qty < 10:
                continue
            volume = sum((amount for _, side, px, amount in visible
                          if side == -sign and sign * (px - limit) < 0), D(0))
            executed = min(scheduled_qty, volume)
            e = executed * limit / D(100)
            g = D(100) * sign * executed * (mark - limit)
            for name, p in zip(('native_fitted', 'l2_fitted'), probs):
                edge = (p[2] > p[0]) - np.int64(p[2] < p[0])
                weight = D(1 + sign * int(edge)) / 2
                total[name, 'gross'] += weight * g
                total[name, 'exposure'] += weight * e
            total['symmetric', 'gross'] += g / 2
            total['symmetric', 'exposure'] += e / 2
    policies = {}
    for name in ('native_fitted', 'l2_fitted', 'symmetric'):
        g = total[name, 'gross'] / len(rows)
        e = total[name, 'exposure'] / len(rows)
        policies[name] = dict(gross=float(g), exposure=float(e), net=float(g - D('1.5') * e))
    return len(rows), (logloss / len(rows)).tolist(), policies


def rows_for(name):
    with (OUT / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def run():
    models, development_n = independent_fit()
    policies = {(r['asset'], r['date'], r['policy']): r for r in rows_for('policies.csv')}
    forecasts = {(r['asset'], r['date'], r['model']): r for r in rows_for('predictions.csv')}
    contrasts = {(r['asset'], r['date']): r for r in rows_for('contrasts.csv')}
    ledger = []
    maximum = defaultdict(float)
    checks = 0

    def check(field, a, b, tolerance):
        nonlocal checks
        difference = abs(a - float(b))
        if difference > tolerance:
            raise AssertionError(f'Raw check {field} differs by {difference}')
        maximum[field] = max(maximum[field], difference)
        checks += 1

    for asset, date in AUDIT_DAYS:
        n, loss, outcomes = day_outcomes(asset, date, models)
        for feed, value in zip(['native', 'l2'], loss):
            published = forecasts[asset, date, feed]
            check('opportunities', n, published['n'], 0)
            check('log_loss', value, published['log_loss'], 5e-7)
        for name, outcome in outcomes.items():
            published = policies[asset, date, name]
            for field, value in outcome.items():
                check(field, value, published[field], 2e-10)
        s, b = outcomes['native_fitted'], outcomes['symmetric']
        residual = s['net'] - s['exposure'] * b['net'] / b['exposure']
        check('residual', residual, contrasts[asset, date]['residual'], 2e-10)
        ledger.append(dict(asset=asset, date=date, matched_decisions=n))
        print(f'Independent raw reconciliation {asset} {date}: {n:,} decisions', flush=True)
    dump(OUT / 'independent-verification.json', dict(development_n=development_n,
         checks=checks, maximum_absolute_error=dict(maximum), audit_days=ledger,
         independent_model_gradient=[model[-1] for model in models]))


if __name__ == '__main__':
    run()
