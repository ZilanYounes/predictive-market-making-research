"""Recalculate the pilot endpoint directly from provider CSV and Decimal arithmetic."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import csv
from datetime import datetime, timezone
from decimal import Decimal
import gzip
import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .acquire import ROOT, dump, fingerprints

D = Decimal
SECOND = 1_000_000
DAY = SECOND * 86_400


def raw(date, feed):
    path = ROOT / 'data/raw' / f'{date}_{feed}.csv.gz'
    with gzip.open(path, 'rt', newline='') as f:
        return list(csv.DictReader(f))


def timestamp(date):
    dt = datetime.strptime(date, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    return int(dt.timestamp()) * SECOND


def quote_lookup(rows, start):
    rows = [r for r in rows if start <= int(r['local_timestamp']) < start + DAY]
    times = [int(r['local_timestamp']) for r in rows]
    if times != sorted(times):
        raise AssertionError('The scalar audit expects the verified chronological capture input')
    levels = [(D(r['bid_price']), D(r['ask_price']), D(r['bid_amount']), D(r['ask_amount'])) for r in rows]
    def lookup(at):
        index = bisect_left(times, at) - 1
        if index < 0 or at - times[index] > 5 * SECOND:
            return None
        bid, ask, db, da = levels[index]
        if not (0 < bid < ask and db > 0 and da > 0):
            return None
        return bid, ask, (bid + ask) / 2, (db - da) / (db + da), times[index]
    return lookup


def fit_independently(x, y):
    center = np.mean(x)
    scale = np.std(x)
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))
    target = np.eye(3)[np.asarray(y, dtype=int) + 1]
    def objective(flat):
        coeff = flat.reshape(2, 3)
        score = design @ coeff
        norm = logsumexp(score, axis=1)
        p = np.exp(score - norm[:, None])
        penalty = .5 * (coeff[1] ** 2).sum()
        loss = norm.sum() - (score * target).sum() + penalty
        gradient = design.T @ (p - target)
        gradient[1] += coeff[1]
        return loss / len(x), gradient.ravel() / len(x)
    solution = minimize(objective, np.zeros(6), jac=True, method='BFGS',
                        options={'gtol': 1e-11, 'maxiter': 250})
    gradient_error = float(np.max(np.abs(objective(solution.x)[1])))
    if gradient_error > 5e-9:
        raise ArithmeticError(f'Independent logistic fit failed: {gradient_error}')
    return center, scale, solution.x.reshape(2, 3), gradient_error


def outcomes(date, lookup, fit):
    start = timestamp(date)
    raw_trades = raw(date, 'trades')
    trades = []
    seen = set()
    for r in raw_trades:
        t, ex = int(r['local_timestamp']), int(r['timestamp'])
        if not start <= t < start + DAY:
            continue
        p, q = D(r['price']), D(r['amount'])
        key = (r['id'], ex, r['side'], p, q)
        if r['id'] and key in seen:
            continue
        seen.add(key)
        trades.append((t, ex, 1 if r['side'] == 'buy' else -1, p, q))
    times = [r[0] for r in trades]
    if times != sorted(times):
        raise AssertionError('Trade capture order changed')
    totals = defaultdict(Decimal)
    opportunities = 0
    x, y = [], []
    center, scale, coeff, _ = fit
    for at in range(start, start + DAY - 9 * SECOND, 10 * SECOND):
        quote, ref, activation = lookup(at), lookup(at + 5 * SECOND), lookup(at + 100_000)
        if quote is None or ref is None:
            continue
        opportunities += 1
        spread = quote[:2]
        x.append(float(quote[3]))
        y.append((ref[2] > quote[2]) - (ref[2] < quote[2]))
        logits = coeff[0] + coeff[1] * ((float(quote[3]) - center) / scale)
        compare = (logits[2] > logits[0]) - np.int64(logits[2] < logits[0])
        if activation is None:
            continue
        block = trades[bisect_right(times, at + 100_000):bisect_left(times, at + 5 * SECOND)]
        for idx, price in enumerate(spread):
            sign = 1 if idx == 0 else -1
            if price < 10 or sign * (price - activation[1 - idx]) >= 0:
                continue
            eligible = [(event, quantity) for _, event, taker, level, quantity in block
                        if taker == -sign and sign * (level - price) < 0]
            accepted = min(D(1), sum((quantity for _, quantity in eligible), D(0)))
            filtered = min(D(1), sum((quantity for event, quantity in eligible if event > at + 100_000), D(0)))
            value = (D(10_000) * sign * (ref[2] - price) - D('1.5') * price) / quote[2]
            w = D(int(compare) * sign) / 2
            totals['delta'] += w * accepted * value
            totals['baseline'] += accepted * value / 2
            totals['clock_stress_delta'] += w * filtered * value
            totals['clock_stress_baseline'] += filtered * value / 2
            totals['fill_volume_removed_by_clock'] += (accepted - filtered) / 2
    mark_sums = [D(0)] * 4
    mark_counts = [0, 0]
    for at, _, taker, price, amount in trades:
        if at + 5 * SECOND >= start + DAY:
            continue
        current, ref = lookup(at), lookup(at + 5 * SECOND)
        if current is None or ref is None:
            continue
        mark = amount * (-taker) * (ref[2] - price)
        notional = price * amount
        mark_sums[0] += mark
        mark_sums[1] += notional
        mark_counts[0] += 1
        if ref[4] > at:
            mark_sums[2] += mark
            mark_sums[3] += notional
            mark_counts[1] += 1
    x = np.asarray(x)
    logits = coeff[0] + ((x - center) / scale)[:, None] * coeff[1]
    p = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    log_loss = float(-np.log(p[np.arange(len(y)), np.asarray(y) + 1]).mean())
    return dict(date=date, opportunities=opportunities, log_loss=log_loss,
                markout=float(mark_sums[0] * 10_000 / mark_sums[1]), markout_count=mark_counts[0],
                updated_quote_markout=float(mark_sums[2] * 10_000 / mark_sums[3]),
                updated_quote_count=mark_counts[1],
                **{name: float(value / opportunities) for name, value in totals.items()})



def exposure_diagnostics(saved):
    """Compare with independent thinning of the symmetric benchmark."""
    with (saved / 'replay-by-day.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['scenario'] == 'strict_full'
                and r['policy'] == 'signal' and r['latency_ms'] == '100']
    gross = {r['date']: r for r in rows if float(r['fee_bps']) == 0}
    charged = {r['date']: r for r in rows if float(r['fee_bps']) == 1.5}
    records = []
    for date, r in gross.items():
        e0 = (float(r['symmetric_net_bps']) - float(charged[date]['symmetric_net_bps'])) / 1.5
        e1 = e0 + float(r['delta_fee_exposure'])
        if not 0 < e1 < e0:
            raise ValueError(f'Cannot thin the symmetric benchmark to equal exposure on {date}')
        value0 = float(charged[date]['symmetric_net_bps'])
        value1 = float(charged[date]['policy_net_bps'])
        records.append(dict(date=date, split=r['split'], e0=e0, e1=e1, value0=value0,
                            value1=value1, ex_post_equal_exposure_delta=value1 - value0 * e1 / e0))
    val = [r for r in records if r['split'] == 'validation']
    factor = sum(r['e1'] for r in val) / sum(r['e0'] for r in val)
    test = [dict(r, validation_thinned_delta=r['value1'] - factor * r['value0'])
            for r in records if r['split'] == 'test']
    return dict(validation_retention=factor,
                ex_post_equal_exposure_mean=float(np.mean([r['ex_post_equal_exposure_delta'] for r in test])),
                validation_thinned_mean=float(np.mean([r['validation_thinned_delta'] for r in test])),
                held_out=test)


def run():
    manifest = json.loads((ROOT / 'results/pilot-manifest.json').read_text())
    hashes_verified = 0
    for row in manifest['files']:
        sha, md5 = fingerprints(ROOT / 'data/raw' / row['file'])
        if sha != row['sha256'] or md5 != row['provider_md5']:
            raise AssertionError('Input digest mismatch')
        hashes_verified += 1
    x, y = [], []
    for date in manifest['selection'][:12]:
        start = timestamp(date)
        lookup = quote_lookup(raw(date, 'quotes'), start)
        for at in range(start, start + DAY - 9 * SECOND, 10 * SECOND):
            now, after = lookup(at), lookup(at + 5 * SECOND)
            if now is not None and after is not None:
                x.append(float(now[3]))
                y.append((after[2] > now[2]) - (after[2] < now[2]))
    training = fit_independently(np.asarray(x), y)
    saved = ROOT / 'results'
    with (saved / 'replay-by-day.csv').open() as f:
        economic = {r['date']: r for r in csv.DictReader(f) if r['split'] == 'test'
                    and r['scenario'] == 'strict_full' and r['policy'] == 'signal'
                    and float(r['fee_bps']) == 1.5 and r['latency_ms'] == '100'}
    with (saved / 'prediction-by-day.csv').open() as f:
        predict = {r['date']: r for r in csv.DictReader(f) if r['split'] == 'test'
                   and r['horizon'] == '5' and r['model'] == 'imbalance'}
    with (saved / 'observed-markouts-by-day.csv').open() as f:
        markouts = {r['date']: r for r in csv.DictReader(f) if r['split'] == 'test'
                    and r['horizon'] == '5' and r['maker_side'] == '0'}
    days = []
    errors = defaultdict(float)
    expected_columns = {'delta': 'delta_bps', 'baseline': 'symmetric_net_bps',
                        'opportunities': 'opportunities'}
    for date in manifest['selection'][-6:]:
        lookup = quote_lookup(raw(date, 'quotes'), timestamp(date))
        audit = outcomes(date, lookup, training)
        for actual, expected in expected_columns.items():
            errors[actual] = max(errors[actual], abs(audit[actual] - float(economic[date][expected])))
        errors['markout'] = max(errors['markout'], abs(audit['markout'] - float(markouts[date]['gross_bps'])))
        errors['markout_count'] = max(errors['markout_count'], abs(audit['markout_count'] - int(markouts[date]['count'])))
        errors['log_loss'] = max(errors['log_loss'], abs(audit['log_loss'] - float(predict[date]['log_loss'])))
        days.append(audit)
        print(f'{date}: raw input replay, forecast loss and observed markout reconciled', flush=True)
    for name, maximum in errors.items():
        tolerance = 2e-6 if name == 'log_loss' else 1e-10
        if maximum > tolerance:
            raise AssertionError(f'Independent discrepancy for {name}: {maximum}')
    result = dict(verified_files=hashes_verified, development_opportunities=len(y),
                  max_cross_implementation_error=dict(errors),
                  gradient_error=training[-1], independently_reproduced_dates=days,
                  exposure_diagnostics=exposure_diagnostics(saved))
    dump(saved / 'independent-verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    run()
