"""Fetch provider files with bounded storage and integrity checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
TARDIS = 'https://datasets.tardis.dev/v1/hyperliquid'
ZENODO = 'https://zenodo.org/records/18184441'
MIB = 1024**2
GIB = 1024**3


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def config():
    return json.loads((ROOT / 'configs/pilot.json').read_text(encoding='utf-8'))


def dates(first, last):
    year, month = map(int, first.split('-'))
    while (key := f'{year:04d}-{month:02d}') <= last:
        yield key + '-01'
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def fingerprints(path):
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * MIB), b''):
            sha.update(chunk)
            md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def fetch(url, target, floor, cap, md5=None, size=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt = target.with_name(target.name + '.json')
    partial = target.with_name(target.name + '.part')
    if target.exists() and receipt.exists():
        entry = json.loads(receipt.read_text(encoding='utf-8'))
        sha, actual = fingerprints(target)
        if (entry['url'] == url and sha == entry['sha256']
                and actual == entry['md5'] and (md5 is None or actual == md5)
                and target.stat().st_size == entry['bytes']):
            return entry
        raise ValueError(f'Existing verified download has changed: {target}')
    with urlopen(Request(url, method='HEAD'), timeout=45) as response:
        provider_md5 = (response.headers.get('x-md5') or '').strip('"')
        if not re.fullmatch('[a-fA-F0-9]{32}', provider_md5):
            provider_md5 = None
        server_size = response.headers.get('x-dataset-size') or response.headers.get('Content-Length')
        if size is None and server_size:
            size = int(server_size)
    md5 = md5 or provider_md5
    if not md5 or not size or size > cap:
        raise ValueError(f'Unverified or oversize download: {url}')
    if target.exists():
        source = target
    else:
        source = partial
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > size:
            raise ValueError(f'Oversize partial download: {partial}')
        if shutil.disk_usage(target.parent).free < size - offset + floor:
            raise OSError(f'Insufficient disk space for {target.name} and the configured reserve')
        if offset < size:
            headers = {'Range': f'bytes={offset}-'} if offset else {}
            with urlopen(Request(url, headers=headers), timeout=75) as response:
                if offset and response.status == 206:
                    expected_range = f'bytes {offset}-{size - 1}/{size}'
                    if response.headers.get('Content-Range') != expected_range:
                        raise ValueError(f'Unexpected byte range for {url}')
                elif response.status == 200:
                    if offset and shutil.disk_usage(target.parent).free + offset < size + floor:
                        raise OSError(f'Insufficient space to restart {target.name}')
                    offset = 0
                else:
                    raise ValueError(f'Unexpected download status for {url}: {response.status}')
                with partial.open('ab' if offset else 'wb') as f:
                    for chunk in iter(lambda: response.read(MIB), b''):
                        offset += len(chunk)
                        if offset > size:
                            raise ValueError(f'Download exceeded provider size: {url}')
                        if shutil.disk_usage(target.parent).free < floor + len(chunk):
                            raise OSError(f'Disk reserve reached during {target.name}')
                        f.write(chunk)
    sha, actual = fingerprints(source)
    if source.stat().st_size != size or actual.lower() != md5.lower():
        raise ValueError(f'Size or MD5 mismatch: {source}')
    if source == partial:
        partial.replace(target)
    entry = {
        'file': target.name, 'url': url, 'bytes': size, 'provider_md5': md5,
        'md5': actual, 'sha256': sha, 'verified_utc': datetime.now(timezone.utc).isoformat(),
    }
    dump(receipt, entry)
    return entry


def acquire_pilot(cfg, selection):
    tasks = [(date, feed) for date in selection for feed in ('quotes', 'trades')]
    def download(task):
        date, feed = task
        url = f'{TARDIS}/{feed}/{date.replace("-", "/")}/{cfg["symbol"]}.csv.gz'
        path = ROOT / 'data/raw' / f'{date}_{feed}.csv.gz'
        for attempt in range(3):
            try:
                entry = fetch(url, path, cfg['free_disk_floor_gib'] * GIB, 128 * MIB)
                print(f'{path.name}  {entry["bytes"]:,} bytes', flush=True)
                return entry
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
        return list(pool.map(download, tasks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=['pilot', 'zenodo'])
    parser.add_argument('--date')
    parser.add_argument('--archive', action='append', default=[])
    parser.add_argument('--destination', type=Path, default=ROOT / 'data/zenodo')
    parser.add_argument('--reserve-gib', type=int, default=25)
    args = parser.parse_args()
    cfg = config()
    if args.source == 'pilot':
        selection = [args.date] if args.date else list(dates(cfg['first_month'], cfg['last_month']))
        files = acquire_pilot(cfg, selection)
        name = f'acquisition-{args.date}.json' if args.date else 'pilot-manifest.json'
        dump(ROOT / 'results' / name, {
            'provider': 'Tardis.dev', 'instrument': cfg['symbol'], 'venue': 'Hyperliquid',
            'clock': 'UTC', 'selection': selection,
            'access_terms': 'https://docs.tardis.dev/legal/terms-of-service', 'files': files,
        })
    else:
        manifest = json.loads((ROOT / 'data/zenodo-manifest.json').read_text())
        names = {x['name']: x for x in manifest['files']}
        for name in args.archive or ['README.md', 'SCHEMA.md', 'read_data.py', 'mapdir.tar.xz']:
            if name not in names:
                parser.error(f'Unknown manifest file {name}')
            item = names[name]
            entry = fetch(item['url'], args.destination / name, args.reserve_gib * GIB,
                          64 * GIB, md5=item['provider_md5'])
            print(f'{name}  {entry["bytes"]:,} bytes')


if __name__ == '__main__':
    main()
