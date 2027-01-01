"""Observed markouts and limited capture-clock replay."""
import numpy as np

from .data import DAY, SECOND, USD_SCALE, prior

SCENARIOS = {'strict_full': (False, 1.0), 'strict_quarter': (False, .25),
             'touch_quarter': (True, .25)}


def grid(quotes, date_start, cfg):
    step = cfg['grid_seconds'] * SECOND
    t = np.arange(date_start, date_start + DAY, step, dtype=np.int64)
    age = cfg['quote_max_age_seconds'] * SECOND
    first, ok = prior(quotes, t, age)
    source = quotes['local'][first]
    bid_depth, ask_depth = quotes['bid_amount'][first], quotes['ask_amount'][first]
    bid, ask = quotes['bid_price'][first], quotes['ask_price'][first]
    mid_twice = bid + ask
    usable = ok & (t + max(cfg['comparison_horizons_seconds']) * SECOND < date_start + DAY)
    mid_safe = np.where(usable, mid_twice, 2 * USD_SCALE)
    depth_safe = np.where(usable, bid_depth + ask_depth, USD_SCALE)
    imbalance = (bid_depth - ask_depth) / depth_safe
    spread = 20_000 * (ask - bid) / mid_safe
    log_depth = np.log(depth_safe / USD_SCALE)
    features = np.column_stack((imbalance, spread, log_depth))
    targets = {}
    references = {}
    for h in cfg['comparison_horizons_seconds']:
        end = t + h * SECOND
        idx, ok_end = prior(quotes, end, age)
        ref = quotes['mid_twice'][idx]
        valid = usable & ok_end
        label = np.sign(ref - mid_twice).astype(np.int8)
        label[~valid] = 9
        targets[h] = label
        references[h] = ref
    return dict(t=t, source=source, bid=bid, ask=ask, mid_twice=mid_twice,
                features=features, targets=targets, references=references,
                usable=usable)


def actual_markouts(quotes, trades, start, cfg):
    t = trades['local']
    age = cfg['quote_max_age_seconds'] * SECOND
    i, good = prior(quotes, t, age)
    reference = quotes['mid_twice'][i] / 2
    sign = -trades['taker_side']
    price, amount = trades['price'], trades['amount']
    out = []
    for h in cfg['markout_seconds']:
        end = t + h * SECOND
        j, good_end = prior(quotes, end, age)
        current_ok = good & good_end & (end < start + DAY)
        for side in (-1, 0, 1):
            keep = current_ok & ((sign == side) if side else np.ones(len(sign), dtype=bool))
            n = int(keep.sum())
            if not n:
                raise ValueError('Empty observed-trade markout stratum')
            p, q, s, m = price[keep], amount[keep], sign[keep], reference[keep]
            m_end = quotes['mid_twice'][j[keep]] / 2
            denom = float(np.dot(q.astype(float), p))
            capture = float(10_000 * np.dot(q, s * (m - p)) / denom)
            movement = float(10_000 * np.dot(q, s * (m_end - m)) / denom)
            net = float(10_000 * np.dot(q, s * (m_end - p)) / denom)
            if abs(net - capture - movement) > 1e-10:
                raise ArithmeticError('Observed maker markout failed accounting identity')
            out.append(dict(horizon=h, maker_side=side, count=n, gross_bps=net,
                            capture_bps=capture, move_bps=movement,
                            notional=denom / USD_SCALE**2))
    return out


def replay(quotes, trades, decision, cfg, latency_ms, name):
    """Return side-level filled share, gross and cost exposure per scheduled notional."""
    touch, participation = SCENARIOS[name]
    h = cfg['horizon_seconds']
    active = decision['t'] + latency_ms * 1000
    expiry = decision['t'] + h * SECOND
    i, fresh = prior(quotes, active, cfg['quote_max_age_seconds'] * SECOND)
    eligible = (decision['targets'][h] != 9) & fresh
    starts = np.searchsorted(trades['local'], active, side='right')
    stops = np.searchsorted(trades['local'], expiry, side='left')
    fill = np.zeros((len(active), 2))
    gross = np.zeros_like(fill)
    exposure = np.zeros_like(fill)
    quantity = cfg['order_size_sol']
    ready = np.zeros_like(fill, dtype=bool)
    for col, sign, key, opposite in ((0, 1, 'bid', 'ask'), (1, -1, 'ask', 'bid')):
        limit = decision[key]
        accepted = eligible & ((limit - quotes[opposite + '_price'][i]) * sign < 0)
        accepted &= limit * quantity >= cfg['minimum_notional'] * USD_SCALE
        ready[:, col] = accepted
        for row in np.flatnonzero(accepted & (stops > starts)):
            interval = slice(starts[row], stops[row])
            prices = trades['price'][interval]
            distance = sign * (prices - limit[row])
            qualify = (trades['taker_side'][interval] == -sign) & (
                (distance <= 0) if touch else (distance < 0))
            matched = trades['amount'][interval][qualify].sum() / USD_SCALE
            fill[row, col] = min(quantity, participation * matched) / quantity
        ref = decision['references'][h] / 2
        safe_mid = np.where(eligible, decision['mid_twice'] / 2, USD_SCALE)
        gross[:, col] = 10_000 * fill[:, col] * sign * (ref - limit) / safe_mid
        exposure[:, col] = fill[:, col] * limit / safe_mid
    return dict(fill=fill, gross=gross, exposure=exposure, eligible=decision['targets'][h] != 9,
                accepted=ready)


def weights(score):
    return np.where(score > 0, 1.0, np.where(score < 0, 0.0, .5))


def paired(outcome, bid_weight):
    """Return information minus symmetric at the opportunity level."""
    return (outcome[:, 0] - outcome[:, 1]) * (bid_weight - .5)
