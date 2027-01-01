"""Verify locally supplied primary archives against the Zenodo release metadata."""
import argparse
import json
from pathlib import Path

from .acquire import ROOT, dump, fingerprints

SUPPORT = ('README.md', 'SCHEMA.md', 'read_data.py', 'mapdir.tar.xz')
ARCHIVES = ('sol_orders_202512.tar.xz', 'book_diffs_202512.tar', 'trades_2025_12.tar')


def check_sources(directory, scope, manifest_path):
    release = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest = {r['name']: r for r in release['files']}
    wanted = SUPPORT if scope == 'support' else SUPPORT + ARCHIVES
    rows = []
    for name in wanted:
        src = directory / name
        expected = manifest[name]
        if not src.is_file():
            raise FileNotFoundError(f'Required release file missing: {src}')
        sha, md5 = fingerprints(src)
        if md5 != expected['provider_md5']:
            raise ValueError(f'Provider MD5 mismatch: {src}')
        if expected['sha256'] is not None and sha != expected['sha256']:
            raise ValueError(f'Frozen SHA-256 mismatch: {src}')
        rows.append(dict(file=name, bytes=src.stat().st_size, sha256=sha, md5=md5,
                         source=expected['url']))
    return dict(doi=release['doi'], version=release['version'], scope=scope, files=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--scope', choices=['support', 'full'], default='support')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/zenodo/verified-sources.json')
    args = parser.parse_args()
    receipt = check_sources(args.directory, args.scope, ROOT / 'data/zenodo-manifest.json')
    dump(args.output, receipt)
    print(f'{len(receipt["files"])} provider checksums verified. {args.output}')


if __name__ == '__main__':
    main()
