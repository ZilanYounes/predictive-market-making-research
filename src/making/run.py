"""Execute the scheduled pilot and export aggregate results."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import numpy as np

from . import stats
from .acquire import ROOT, config, dates, dump, fingerprints
from .data import SECOND, arrays, normalize, start_of_day
from .economics import SCENARIOS, actual_markouts, grid, paired, replay, weights


def csv_rows(name, rows):
    path = ROOT / 'results' / name
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split(date, cfg):
    if date <= cfg['development_end']:
        return 'development'
    if date <= cfg['validation_end']:
        return 'validation'
    return 'test'


def prepare(date, cfg):
    q_summary = normalize(date, 'quotes', cfg)
    t_summary = normalize(date, 'trades', cfg)
    quotes, q_diagnostics = arrays(date, 'quotes')
    trades, t_diagnostics = arrays(date, 'trades')
    decision = grid(quotes, start_of_day(date), cfg)
    metadata = dict(date=date, split=split(date, cfg), quotes=q_summary, trades=t_summary,
                    quote_quality=q_diagnostics, trade_quality=t_diagnostics,
                    grid_n=len(decision['t']), start_valid=int(decision['usable'].sum()),
                    outcome_valid={str(h): int((y != 9).sum()) for h, y in decision['targets'].items()})
    return quotes, trades, decision, metadata


def train(samples, cfg):
    fit_models = {}
    prediction_rows, calibration_rows = [], []
    for h in cfg['comparison_horizons_seconds']:
        x = np.concatenate([d['features'][d['targets'][h] != 9]
                            for _, d in samples['development']])
        y = np.concatenate([d['targets'][h][d['targets'][h] != 9]
                            for _, d in samples['development']])
        prior = (np.bincount(y + 1, minlength=3) + .5) / (len(y) + 1.5)
        fit_models[h] = {
            'intercept': prior, 'imbalance': stats.fit(x[:, :1], y),
            'augmented': stats.fit(x, y),
        }
        for partition in ('validation', 'test'):
            # Validation and test predictions never enter any fit.
            for name, model in fit_models[h].items():
                all_y, all_p = [], []
                for date, data in samples[partition]:
                    keep = data['targets'][h] != 9
                    y_day = data['targets'][h][keep]
                    x_day = data['features'][keep]
                    prob = (np.broadcast_to(model, (len(y_day), 3)) if name == 'intercept'
                            else model.predict_proba(x_day[:, :1] if name == 'imbalance' else x_day))
                    prediction_rows.append(dict(date=date, split=partition, horizon=h, model=name,
                                                **stats.scores(y_day, prob)))
                    all_y.append(y_day)
                    all_p.append(prob[:, 2])
                calibration_rows.extend(dict(split=partition, horizon=h, model=name, **row)
                                        for row in stats.calibration(np.concatenate(all_y), np.concatenate(all_p)))
    return fit_models, prediction_rows, calibration_rows


def economics_rows(date, partition, q, trades, decision, model, cfg):
    keep = decision['targets'][cfg['horizon_seconds']] != 9
    # Compute decisions from information available even when a future label is unavailable.
    score = np.zeros(len(keep))
    p = model.predict_proba(decision['features'][decision['usable'], :1])
    score[decision['usable']] = p[:, 2] - p[:, 0]
    day_weights = weights(score)
    # Rotate the complete usable signal sequence by one hour before selecting evaluation windows.
    # This is a falsification diagnostic and is never treated as an implementable policy.
    diagnostics = {'signal': day_weights, 'reverse': 1 - day_weights,
                   'shift_one_hour': np.roll(day_weights, 3600 // cfg['grid_seconds'])}
    for latency in cfg['latencies_ms']:
        for scenario in SCENARIOS:
            result = replay(q, trades, decision, cfg, latency, scenario)
            if not np.array_equal(keep, result['eligible']):
                raise ArithmeticError('Different evaluation cohorts across scenarios')
            for name, weight in diagnostics.items():
                primary_execution = (latency == cfg['primary_latency_ms'] and scenario == 'strict_full')
                if name != 'signal' and not primary_execution:
                    continue
                fills = result['fill'][keep]
                gross = result['gross'][keep]
                exposure = result['exposure'][keep]
                choices = weight[keep]
                gross_delta = paired(gross, choices)
                fill_delta = paired(exposure, choices)
                for fee in cfg['fees_bps']:
                    net = gross - fee * exposure
                    baseline = net.mean(axis=1)
                    delta = paired(net, choices)
                    yield dict(
                        date=date, split=partition, scenario=scenario, latency_ms=latency,
                        fee_bps=fee, policy=name, opportunities=len(choices),
                        symmetric_net_bps=float(baseline.mean()),
                        policy_net_bps=float((baseline + delta).mean()),
                        delta_bps=float(delta.mean()), delta_gross_bps=float(gross_delta.mean()),
                        delta_fee_exposure=float(fill_delta.mean()),
                        symmetric_fill_share=float(fills.mean()),
                        policy_fill_share=float((fills.mean(axis=1) + paired(fills, choices)).mean()),
                        symmetric_accept_share=float(result['accepted'][keep].mean()),
                    )


def run():
    cfg = config()
    first = time.perf_counter()
    scheduled = list(dates(cfg['first_month'], cfg['last_month']))
    manifest_path = ROOT / 'results/pilot-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['selection'] != scheduled or len(manifest['files']) != 2 * len(scheduled):
        raise ValueError('Acquisition manifest does not match the fixed calendar')
    observations = []
    microstructure = []
    samples = {name: [] for name in ('development', 'validation', 'test')}
    quality = []
    outputs = ROOT / 'results'
    outputs.mkdir(exist_ok=True)
    for date in scheduled:
        q, trades, day, info = prepare(date, cfg)
        quality.append(info)
        part = split(date, cfg)
        samples[part].append((date, day))
        start = start_of_day(date)
        print(f'{date}  {len(q["local"]):,} quotes  {len(trades["local"]):,} trades  {part}', flush=True)
        for row in actual_markouts(q, trades, start, cfg):
            observations.append(dict(date=date, split=part, **row))
        usable = day['usable']
        intraday_rows = []
        for hour in range(24):
            left = start + hour * 3600 * SECOND
            right = left + 3600 * SECOND
            chosen = usable & (day['t'] >= left) & (day['t'] < right)
            trade_count = int(np.count_nonzero((trades['local'] >= left) & (trades['local'] < right)))
            f = day['features'][chosen]
            if len(f):
                realised = np.log(day['mid_twice'][chosen])
                intraday_rows.append(dict(
                    date=date, split=part, hour=hour, grid_n=len(f), trades=trade_count,
                    spread_median_bps=float(np.median(f[:, 1])),
                    top_depth_median_sol=float(np.median(np.exp(f[:, 2]))),
                    mean_abs_imbalance=float(np.abs(f[:, 0]).mean()),
                    realised_mid_variation_bps=float(10_000 * np.linalg.norm(np.diff(realised))),
                ))
        microstructure.extend(intraday_rows)
    models, predictions, calibration = train(samples, cfg)
    economic = []
    for partition in ('validation', 'test'):
        for date, decision in samples[partition]:
            q, _ = arrays(date, 'quotes')
            trades, _ = arrays(date, 'trades')
            economic.extend(economics_rows(date, partition, q, trades, decision,
                                           models[cfg['horizon_seconds']]['imbalance'], cfg))
    csv_rows('prediction-by-day.csv', predictions)
    csv_rows('calibration.csv', calibration)
    csv_rows('observed-markouts-by-day.csv', observations)
    csv_rows('microstructure-by-hour.csv', microstructure)
    csv_rows('replay-by-day.csv', economic)
    dump(outputs / 'data-quality.json', quality)
    primary = [r for r in economic if r['split'] == 'test' and r['scenario'] == 'strict_full'
               and r['latency_ms'] == cfg['primary_latency_ms'] and r['fee_bps'] == cfg['primary_fee_bps']
               and r['policy'] == 'signal']
    daily = [r['delta_bps'] for r in primary]
    if len(primary) != len(samples['test']):
        raise ArithmeticError('Primary results are missing scheduled test dates')
    endpoint = stats.paired_interval(daily, cfg['bootstrap_reps'], cfg['bootstrap_seed'])
    endpoint['fee_root_bps'] = stats.fee_root(np.mean([r['delta_gross_bps'] for r in primary]),
                                              np.mean([r['delta_fee_exposure'] for r in primary]))
    endpoint['days'] = [r['date'] for r in primary]
    endpoint['daily'] = daily
    dump(outputs / 'summary.json', endpoint)
    artifact_files = list((ROOT / 'src').rglob('*.py')) + list((ROOT / 'configs').glob('*.json'))
    code = {str(p.relative_to(ROOT)).replace('\\', '/'): fingerprints(p)[0] for p in sorted(artifact_files)}
    dump(outputs / 'run-manifest.json', dict(
        python=platform.python_version(), platform=platform.platform(),
        packages={name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'pyarrow', 'scikit-learn', 'matplotlib']},
        wall_seconds=time.perf_counter() - first, analysis_source=code,
        digest=hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
        pilot_manifest_sha256=fingerprints(manifest_path)[0],
        config_sha256=fingerprints(ROOT / 'configs/pilot.json')[0],
        output_sha256={p.name: fingerprints(p)[0] for p in sorted(outputs.glob('*.csv'))},
    ))
    print(json.dumps(endpoint, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', metavar='DATE')
    args = parser.parse_args()
    if args.benchmark:
        tick = time.perf_counter()
        q, t, d, info = prepare(args.benchmark, config())
        info['benchmark_wall_seconds'] = time.perf_counter() - tick
        info['throughput_source_rows_per_second'] = (
            info['quotes']['raw_rows'] + info['trades']['raw_rows']) / info['benchmark_wall_seconds']
        dump(ROOT / 'results/benchmark.json', info)
        print(json.dumps(info, indent=2))
    else:
        run()


if __name__ == '__main__':
    main()
