"""Normalise verified CSV into bounded, exact-price daily partitions."""
from datetime import datetime, timezone
import gzip
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv
import pyarrow.parquet as pq

from .acquire import MIB, ROOT, dump, fingerprints

USD_SCALE = 10**8
SECOND = 10**6
DAY = 86400 * SECOND
BASE = ['timestamp', 'local_timestamp', 'exchange', 'symbol']
PRICE_COLUMNS = {
    'quotes': ['bid_price', 'ask_price', 'bid_amount', 'ask_amount'],
    'trades': ['price', 'amount'],
}
FORMAT_REVISION = 1


def start_of_day(date):
    return int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp()) * SECOND


def normalize(date, feed, cfg, raw_directory=None, derived_directory=None):
    source = (raw_directory or ROOT / 'data/raw') / f'{date}_{feed}.csv.gz'
    receipt = json.loads(source.with_name(source.name + '.json').read_text())
    if fingerprints(source) != (receipt['sha256'], receipt['md5']):
        raise ValueError(f'Raw data checksum changed: {source.name}')
    target = (derived_directory or ROOT / 'data/derived') / f'{date}_{feed}.parquet'
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata = target.with_suffix('.json')
    if target.exists() and metadata.exists():
        summary = json.loads(metadata.read_text())
        if summary['source_sha256'] == receipt['sha256'] and summary['format_revision'] == FORMAT_REVISION:
            if fingerprints(target)[0] == summary['parquet_sha256']:
                return summary
    temporary = target.with_suffix('.tmp')
    fields = PRICE_COLUMNS[feed]
    trade_fields = ['id', 'side'] if feed == 'trades' else []
    types = {'timestamp': pa.int64(), 'local_timestamp': pa.int64(), **{
        field: pa.string() for field in ['exchange', 'symbol', *trade_fields]
    }, **{field: pa.decimal128(19, 8) for field in fields}}
    options = csv.ConvertOptions(column_types=types, include_columns=BASE + fields + trade_fields)
    start = start_of_day(date)
    end = start + DAY
    start_clock = time.perf_counter()
    writer = None
    summary = dict(date=date, feed=feed, rows=0, out_of_day=0, raw_rows=0,
                   format_revision=FORMAT_REVISION, source_sha256=receipt['sha256'])
    try:
        with gzip.open(source, 'rb') as f:
            reader = csv.open_csv(f, read_options=csv.ReadOptions(block_size=MIB, use_threads=False),
                                  convert_options=options)
            for batch in reader:
                summary['raw_rows'] += len(batch)
                frame = pa.Table.from_batches([batch])
                local = frame['local_timestamp']
                in_day = pc.and_(pc.greater_equal(local, start), pc.less(local, end))
                if not pc.all(pc.equal(frame['exchange'], 'hyperliquid')).as_py():
                    raise ValueError(f'Unexpected exchange in {source.name}')
                if not pc.all(pc.equal(frame['symbol'], cfg['symbol'])).as_py():
                    raise ValueError(f'Unexpected symbol in {source.name}')
                frame = frame.filter(in_day)
                summary['out_of_day'] += len(batch) - len(frame)
                columns = {
                    'local': frame['local_timestamp'],
                    'exchange': frame['timestamp'],
                }
                for field in fields:
                    scale = pa.scalar(USD_SCALE, type=pa.decimal128(9, 0))
                    columns[field] = pc.cast(pc.multiply(frame[field], scale), pa.int64())
                for field in trade_fields:
                    columns[field] = frame[field]
                clean = pa.table(columns)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, clean.schema, compression='zstd')
                writer.write_table(clean)
                summary['rows'] += len(clean)
                if (temporary.stat().st_size > cfg['max_partition_mib'] * MIB
                        or summary['rows'] > 2_000_000):
                    raise ValueError('Daily partition exceeds configured resource envelope')
    finally:
        if writer is not None:
            writer.close()
    if not summary['rows']:
        raise ValueError(f'No capture-time observations on {date}: {feed}')
    os.replace(temporary, target)
    summary.update(parquet_bytes=target.stat().st_size, parquet_sha256=fingerprints(target)[0],
                   seconds=time.perf_counter() - start_clock)
    dump(metadata, summary)
    return summary


def arrays(date, feed, derived_directory=None):
    path = (derived_directory or ROOT / 'data/derived') / f'{date}_{feed}.parquet'
    table = pq.read_table(path)
    c = {name: table[name].to_numpy() for name in table.column_names}
    if any(table[column].null_count for column in table.column_names):
        raise ValueError(f'Null values in {path.name}')
    lag_ms = (c['local'] - c['exchange']) / 1000
    diagnostics = {
        'rows': len(table), 'capture_clock_reversals': int(np.sum(np.diff(c['local']) < 0)),
        'exchange_clock_reversals': int(np.sum(np.diff(c['exchange']) < 0)),
        'capture_minus_exchange_ms_q05_q50_q95': np.quantile(lag_ms, [.05, .5, .95]).tolist(),
        'negative_capture_minus_exchange': int((lag_ms < 0).sum()),
    }
    sorter = np.argsort(c['local'], kind='stable')
    c = {name: values[sorter] for name, values in c.items()}
    if feed == 'trades':
        if not np.isin(c['side'], ['buy', 'sell']).all() or np.any(c['price'] <= 0) or np.any(c['amount'] <= 0):
            raise ValueError(f'Invalid trade in {path.name}')
        # A fingerprint requires agreement of ID, exchange clock, side, price and size.
        # Missing IDs are retained because identical prints can be distinct executions.
        keys = zip(c['id'], c['exchange'], c['side'], c['price'], c['amount'])
        seen = set()
        duplicates = np.zeros(len(table), dtype=bool)
        for index, key in enumerate(keys):
            if key[0]:
                duplicates[index] = key in seen
                seen.add(key)
        diagnostics['exact_trade_repeats'] = int(duplicates.sum())
        diagnostics['nonempty_trade_id_conflicts'] = len(seen) - len({key[0] for key in seen})
        c = {name: values[~duplicates] for name, values in c.items()}
        c['taker_side'] = np.where(c['side'] == 'buy', 1, -1)
    else:
        c['valid'] = ((c['bid_price'] > 0) & (c['ask_price'] > c['bid_price'])
                      & (c['bid_amount'] > 0) & (c['ask_amount'] > 0))
        c['mid_twice'] = c['bid_price'] + c['ask_price']
        diagnostics['invalid_quotes'] = int(np.sum(~c['valid']))
        diagnostics['max_quote_gap_seconds'] = float(np.max(np.diff(c['local']), initial=0) / SECOND)
    return c, diagnostics


def prior(quotes, query, max_age):
    loc = np.searchsorted(quotes['local'], query, side='left') - 1
    safe = np.maximum(loc, 0)
    valid = (loc >= 0) & (query - quotes['local'][safe] <= max_age) & quotes['valid'][safe]
    return safe, valid
