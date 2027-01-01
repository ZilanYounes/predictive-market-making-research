"""Acquire and verify the paired native BBO study inputs."""
from concurrent.futures import ThreadPoolExecutor
import json
from urllib.error import URLError
import time

from .acquire import GIB, MIB, ROOT, dates, dump, fetch, fingerprints

STORE = ROOT / 'data/feed-study'
FROZEN = ROOT / 'data/frozen-feed-study-manifest.json'
RECEIPTS = STORE / 'acquisition.json'
CHANNELS = {'native': 'book_ticker', 'l2': 'quotes', 'trades': 'trades'}
ORIGINAL = ('frozen-sol-manifest.json', 'frozen-external-manifest.json')


def schedule():
    sol = [('SOL', date) for date in dates('2025-07', '2026-12')]
    transfer = [(asset, date) for asset in ('BTC', 'ETH')
                for date in dates('2026-01', '2026-12')]
    return sol + transfer


def jobs():
    return [(asset, date, feed) for asset, date in schedule() for feed in CHANNELS]


def location(asset, date, feed):
    local = 'trades' if feed == 'trades' else 'quotes'
    return STORE / 'raw' / asset / feed / f'{date}_{local}.csv.gz'


def endpoint(asset, date, feed):
    return f'https://datasets.tardis.dev/v1/hyperliquid/{CHANNELS[feed]}/{date.replace("-", "/")}/{asset}.csv.gz'


def read_manifest(path):
    entries = json.loads(path.read_text(encoding='utf-8'))['files']
    keyed = {x['url']: x for x in entries}
    if len(keyed) != len(entries):
        raise ValueError(f'Duplicate URL in {path.name}')
    return keyed


def verify_file(path, row):
    got = fingerprints(path)
    if path.stat().st_size != row['bytes'] or got != (row['sha256'], row['md5']):
        raise ValueError(f'Source bytes do not match frozen digest: {path}')


def frozen_inputs():
    frozen = read_manifest(FROZEN)
    expected = {endpoint(*job) for job in jobs()}
    if set(frozen) != expected:
        raise ValueError('Frozen manifest and fixed schedule differ')
    for name in ORIGINAL:
        original = read_manifest(ROOT / 'data' / name)
        for url in set(original) & expected:
            if original[url]['sha256'] != frozen[url]['sha256']:
                raise ValueError(f'Original frozen digest differs for {url}')
    return frozen


def acquire():
    known = frozen_inputs()

    def download(job):
        asset, date, feed = job
        url = endpoint(*job)
        path = location(*job)
        row = known[url]
        for attempt in range(3):
            try:
                entry = fetch(url, path, 4 * GIB, 128 * MIB,
                              md5=row['md5'], size=row['bytes'])
                break
            except URLError as error:
                if getattr(error, 'code', None) in (401, 403, 404) or attempt == 2:
                    raise
                time.sleep(2**attempt)
        verify_file(path, row)
        print(f'{asset} {date} {feed}: {entry["bytes"]:,} bytes', flush=True)
        return dict(asset=asset, date=date, feed=feed, **entry)

    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(download, jobs()))
    dump(RECEIPTS, {'files': rows})


def verify():
    manifest = frozen_inputs()
    for job in jobs():
        verify_file(location(*job), manifest[endpoint(*job)])
    return len(manifest)


if __name__ == '__main__':
    acquire()
