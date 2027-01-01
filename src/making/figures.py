"""Generate manuscript graphics and tables from aggregate results."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .acquire import ROOT, config

RESULTS = ROOT / 'results'
OUT = ROOT / 'figures'
TEAL = '#156a72'
BLUE = '#29466b'
CLAY = '#a64c38'
GREY = '#64717b'
NAMES = {'strict_full': 'Strict through, full volume',
         'strict_quarter': 'Strict through, quarter volume',
         'touch_quarter': 'Touch-inclusive, quarter volume'}


def rows(file):
    with (RESULTS / file).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def mean(data, field):
    return float(np.mean([float(r[field]) for r in data]))


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    metadata = {'Author': 'Zilan Younes', 'Creator': None, 'Producer': None, 'CreationDate': None}
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', metadata=metadata)
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', dpi=360,
                metadata={'Author': 'Zilan Younes', 'Software': None})
    plt.close(fig)


def tidy(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#dce2e5', linewidth=.65)
    ax.set_axisbelow(True)


def prediction_figure(predictions, calibration):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.25), layout='constrained')
    ax = axes[0]
    for model, label, colour in [('intercept', 'Intercept', GREY), ('imbalance', 'Imbalance', TEAL),
                                 ('augmented', 'Imbalance, spread and depth', BLUE)]:
        daymeans = [mean([r for r in predictions if r['model'] == model and r['horizon'] == str(h)], 'log_loss')
                    for h in (1, 5, 9)]
        ax.plot([1, 5, 9], daymeans, marker='o', label=label, color=colour)
    ax.set(xlabel='Forecast horizon (s)', ylabel='Multiclass log loss (nats)', xticks=[1, 5, 9])
    ax.legend(frameon=False, loc='lower right', fontsize=7.6)
    tidy(ax)
    ax = axes[1]
    ax.plot([0, .75], [0, .75], color=GREY, linestyle=':', label='Perfect calibration')
    for model, colour in [('imbalance', TEAL), ('augmented', BLUE)]:
        data = [r for r in calibration if r['horizon'] == '5' and r['model'] == model]
        pred = [float(r['forecast']) for r in data]
        actual = [float(r['frequency']) for r in data]
        ax.plot(pred, actual, color=colour, linewidth=1)
        ax.scatter(pred, actual, s=[8 + (int(r['n']) / 250) for r in data], color=colour, alpha=.68)
    ax.set(xlabel='Predicted probability of an uptick', ylabel='Observed frequency',
           xlim=(-.015, .75), ylim=(-.015, .75))
    tidy(ax)
    save(fig, 'prediction')


def markout_figure(markouts):
    fig, ax = plt.subplots(figsize=(6, 3.4), layout='constrained')
    for field, label, colour in [('capture_bps', 'Spread capture', BLUE),
                                 ('move_bps', 'Signed midpoint movement', CLAY),
                                 ('gross_bps', 'Gross maker markout', TEAL)]:
        data = [mean([r for r in markouts if r['horizon'] == str(h)], field) for h in (1, 5, 30)]
        ax.plot(range(3), data, color=colour, marker='o', label=label)
        for k, h in enumerate((1, 5, 30)):
            day = [float(r[field]) for r in markouts if r['horizon'] == str(h)]
            ax.scatter(np.linspace(k - .05, k + .05, len(day)), day, s=12,
                       alpha=.23, color=colour, zorder=3)
    ax.set(xticks=range(3), xticklabels=['1', '5', '30'], xlabel='Post-trade horizon (s)',
           ylabel='Maker markout component (bps)')
    ax.axhline(0, color=GREY, linewidth=.8)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.015), ncol=3, frameon=False, fontsize=7.6)
    tidy(ax)
    save(fig, 'observed-markouts')


def economics_figure(primary, signal):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.3), layout='constrained')
    ax = axes[0]
    dates = [r['date'][5:7] for r in primary]
    x = np.arange(len(primary))
    ax.bar(x - .17, [float(r['symmetric_net_bps']) for r in primary], width=.33,
           color=GREY, label='Symmetric')
    ax.bar(x + .17, [float(r['policy_net_bps']) for r in primary], width=.33,
           color=TEAL, label='Signal-directed')
    ax.set(xticks=x, xticklabels=dates, xlabel='Held-out month of 2026',
           ylabel='Net marked value (bps per opportunity)')
    ax.legend(frameon=False, fontsize=8)
    tidy(ax)
    ax = axes[1]
    for (name, label), colour, marker, style in zip(
            NAMES.items(), (TEAL, BLUE, CLAY), ('o', 's', 'D'), ('-', '--', ':')):
        chosen = [r for r in signal if r['scenario'] == name and float(r['fee_bps']) == 1.5]
        values = [mean([r for r in chosen if int(r['latency_ms']) == latency], 'delta_bps')
                  for latency in [0, 100, 500]]
        ax.plot([0, 100, 500], values, label=label, color=colour, marker=marker,
                linestyle=style, markersize=4, markerfacecolor='white')
    ax.set(xlabel='Additional capture-clock delay (ms)', ylabel='Signal minus symmetric (bps)',
           xticks=[0, 100, 500], ylim=(0, .27))
    ax.legend(loc='lower left', frameon=False, fontsize=7.5)
    tidy(ax)
    save(fig, 'scenario-value')


def script_main():
    cfg = config()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'pdf.fonttype': 42,
                         'axes.labelsize': 8.5, 'legend.fontsize': 8})
    projections = [r for r in rows('prediction-by-day.csv') if r['split'] == 'test']
    calibration = [r for r in rows('calibration.csv') if r['split'] == 'test']
    markouts = [r for r in rows('observed-markouts-by-day.csv')
                if r['split'] == 'test' and r['maker_side'] == '0']
    scenarios = [r for r in rows('replay-by-day.csv') if r['split'] == 'test']
    signal = [r for r in scenarios if r['policy'] == 'signal']
    core = [r for r in signal if r['scenario'] == 'strict_full'
            and int(r['latency_ms']) == cfg['primary_latency_ms']]
    primary = [r for r in core if float(r['fee_bps']) == cfg['primary_fee_bps']]
    summary = json.loads((RESULTS / 'summary.json').read_text())
    audit = json.loads((RESULTS / 'independent-verification.json').read_text())
    data_quality = json.loads((RESULTS / 'data-quality.json').read_text())
    prediction_figure(projections, calibration)
    markout_figure(markouts)
    economics_figure(primary, signal)
    setup = {}
    def macro(name, value, fmt='.3f'):
        setup[name] = format(value, fmt)
    macro('MainDelta', summary['mean'])
    macro('MainLow', summary['interval'][0])
    macro('MainHigh', summary['interval'][1])
    macro('FeeRoot', summary['fee_root_bps'], '.2f')
    macro('SignTest', summary['sign_flip_p'], '.5f')
    macro('BaselineResult', mean(primary, 'symmetric_net_bps'))
    macro('PolicyResult', mean(primary, 'policy_net_bps'))
    macro('BaselineFill', 100 * mean(primary, 'symmetric_fill_share'), '.2f')
    macro('PolicyFill', 100 * mean(primary, 'policy_fill_share'), '.2f')
    macro('GrossDelta', mean(primary, 'delta_gross_bps'))
    macro('ExposureDelta', mean(primary, 'delta_fee_exposure'), '.5f')
    macro('QuoteCount', sum(x['quotes']['raw_rows'] for x in data_quality), ',d')
    macro('TradeCount', sum(x['trades']['raw_rows'] for x in data_quality), ',d')
    macro('OpportunityCount', sum(int(r['opportunities']) for r in primary), ',d')
    five = [r for r in markouts if r['horizon'] == '5']
    macro('MarkCount', sum(int(r['count']) for r in five), ',d')
    macro('GrossMark', mean(five, 'gross_bps'))
    macro('CaptureMark', mean(five, 'capture_bps'))
    macro('MoveMark', mean(five, 'move_bps'))
    inc = [r for r in projections if r['horizon'] == '5']
    for name, macro_name in [('intercept', 'BaseLoss'), ('imbalance', 'ImbalanceLoss'), ('augmented', 'AugLoss')]:
        macro(macro_name, mean([r for r in inc if r['model'] == name], 'log_loss'), '.4f')
    for name, macro_name in [('reverse', 'ReverseDelta'), ('shift_one_hour', 'ShiftDelta')]:
        macro(macro_name, mean([r for r in scenarios if r['policy'] == name
                               and float(r['fee_bps']) == cfg['primary_fee_bps']], 'delta_bps'))
    exposure = audit['exposure_diagnostics']
    macro('MatchedDelta', exposure['ex_post_equal_exposure_mean'], '.4f')
    macro('ThinnedDelta', exposure['validation_thinned_mean'], '.4f')
    macro('ThinningRate', 100 * exposure['validation_retention'], '.2f')
    macro('ClockDelta', mean(audit['independently_reproduced_dates'], 'clock_stress_delta'))
    macro('FreshMark', mean(audit['independently_reproduced_dates'], 'updated_quote_markout'))
    macro('FreshCount', sum(r['updated_quote_count'] for r in audit['independently_reproduced_dates']), ',d')
    macro('ReplayMaximumError', max(audit['max_cross_implementation_error']['delta'],
                                    audit['max_cross_implementation_error']['baseline']), '.2g')
    for key in ('leave_one_out',):
        macro('LeaveLow', min(summary[key]))
        macro('LeaveHigh', max(summary[key]))
    path = ROOT / 'paper/generated'
    path.mkdir(exist_ok=True)
    (path / 'results.tex').write_text(''.join(f'\\newcommand{{\\{key}}}{{{value}}}\n'
                                             for key, value in setup.items()))
    make_table(path / 'replay-dates.tex', (
        [r['date'], r['opportunities'], r['symmetric_net_bps'], r['policy_net_bps'], r['delta_bps']]
        for r in primary
    ), desc_columns=2)
    make_table(path / 'fee-table.tex', (
        [str(fee)] + [mean([r for r in core if float(r['fee_bps']) == fee], key)
                      for key in ('symmetric_net_bps', 'policy_net_bps', 'delta_bps')]
        for fee in cfg['fees_bps']
    ), desc_columns=1)
    make_table(path / 'prediction-table.tex', (
        [f'{h} s', name.capitalize()] + [mean([r for r in projections if r['horizon'] == str(h)
                                                 and r['model'] == name], key)
                                          for key in ('log_loss', 'brier', 'macro_auc')]
        for h in cfg['comparison_horizons_seconds'] for name in ['intercept', 'imbalance', 'augmented']
    ), desc_columns=2)


def make_table(path, data, desc_columns):
    with path.open('w', encoding='utf-8') as f:
        for record in data:
            fields = record[:desc_columns] + [f'{float(v):.4f}' for v in record[desc_columns:]]
            f.write(' & '.join(fields) + r' \\' + '\n')


if __name__ == '__main__':
    script_main()
