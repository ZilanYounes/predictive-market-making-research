"""Decode the documented Level 4 binary format and guard book-state validity."""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import gzip
from pathlib import Path, PurePosixPath
import struct
import tarfile

import numpy as np

from .acquire import ROOT, dump, fingerprints

FIELDS = [
    ('ts', '<u8'), ('userId', '<u4'), ('isBuilder', 'u1'), ('statusId', 'u1'),
    ('isAsk', 'u1'), ('limitPx', '<u4'), ('sz', '<u4'), ('oid', '<u8'),
    ('timestampDiff', '<u4'), ('triggerCondition', '<i4'), ('triggered', 'u1'),
    ('isTrigger', 'u1'), ('hasChildren', 'u1'), ('isPositionTpsl', 'u1'),
    ('reduceOnly', 'u1'), ('orderTypeId', 'u1'), ('tifId', 'u1'),
    ('triggerPx', '<u4'), ('origSz', '<u4'),
]
RECORD = np.dtype(FIELDS)
REFERENCE = struct.Struct('<QIBBBIIQIiBBBBBBBII')


def decode_batches(binary, batch_records=65_536):
    if batch_records < 1:
        raise ValueError('Batch size must be positive')
    while block := binary.read(RECORD.itemsize * batch_records):
        if len(block) % RECORD.itemsize:
            raise ValueError('Truncated Level 4 record')
        yield np.frombuffer(block, dtype=RECORD)


def fixed_point(value, signed=False):
    bits = int(value) & 0xFFFFFFFF
    decimals = bits >> 29
    digits = bits & (0x0FFFFFFF if signed else 0x1FFFFFFF)
    if signed and bits & 0x10000000:
        digits = -digits
    return Decimal(digits).scaleb(-decimals)


def utc_ns(stamp):
    text = stamp.removesuffix('Z')
    clock, dot, fractional = text.partition('.')
    if dot and (not fractional.isdigit() or len(fractional) > 9):
        raise ValueError('Expected a UTC timestamp with at most nine fractional digits')
    whole = datetime.fromisoformat(clock)
    if whole.tzinfo is not None:
        raise ValueError('Expected naive UTC or Z, with no numerical offset')
    seconds = (whole.replace(tzinfo=timezone.utc) - datetime(1970, 1, 1, tzinfo=timezone.utc))
    return (seconds.days * 86400 + seconds.seconds) * 10**9 + int(fractional.ljust(9, '0') or '0')


@dataclass(frozen=True)
class Order:
    oid: int
    side: int
    price: Decimal
    size: Decimal


class DocumentedBook:
    """Apply validated, normalised deltas after an externally verified checkpoint."""
    def __init__(self):
        self.by_id = {}
        self.sequence = None

    def seed(self, sequence, orders, *, provider_checkpoint_verified):
        # Any invalid checkpoint removes the authority to consume further transitions.
        self.sequence = None
        self.by_id = {}
        if not provider_checkpoint_verified:
            raise ValueError('An authoritative checkpoint is required')
        initial = {}
        for order in orders:
            self._check(order)
            if order.oid in initial:
                raise ValueError('Duplicate order identifier in checkpoint')
            initial[order.oid] = order
        self._best(initial)
        self.by_id = initial
        self.sequence = sequence

    @staticmethod
    def _check(order):
        if order.side not in (-1, 1) or order.size <= 0 or order.price <= 0:
            raise ValueError('Invalid order side, size or price')

    def apply(self, sequence, action, order):
        if self.sequence is None:
            raise RuntimeError('No verified and continuous book')
        if sequence != self.sequence + 1:
            self.sequence = None
            self.by_id = {}
            raise ValueError('Sequence gap invalidated the checkpoint')
        try:
            old = self.by_id.get(order.oid)
            if action == 'add':
                self._check(order)
                if old is not None:
                    raise ValueError('Order ID already active')
                self.by_id[order.oid] = order
            elif action == 'reduce':
                self._check(order)
                if (old is None or old.side != order.side or old.price != order.price
                        or not 0 < order.size < old.size):
                    raise ValueError('Size reduction does not match an active order')
                self.by_id[order.oid] = order
            elif action == 'remove':
                if old is None or old.side != order.side or old.price != order.price:
                    raise ValueError('Removal without matching active order')
                del self.by_id[order.oid]
            else:
                raise ValueError('Unknown normalised transition')
            self._best(self.by_id)
        except ValueError:
            self.sequence = None
            self.by_id = {}
            raise
        self.sequence = sequence

    @staticmethod
    def _best(orders):
        bids = [o.price for o in orders.values() if o.side == 1]
        asks = [o.price for o in orders.values() if o.side == -1]
        bid = max(bids, default=None)
        ask = min(asks, default=None)
        if bid is not None and ask is not None and bid >= ask:
            raise ValueError('Crossed checkpoint or published replay state')
        return bid, ask

    def best(self):
        if self.sequence is None:
            raise RuntimeError('No verified and continuous book')
        return self._best(self.by_id)


def inventory_archive(path, date, symbol):
    """Stream the provider order-status archive without extracting members."""
    counts = Counter()
    seen = set()
    day = date.replace('-', '')
    with tarfile.open(path, 'r|*') as tar:
        for member in tar:
            name = PurePosixPath(member.name)
            if not (member.isfile() and name.parent.name == day
                    and name.name.startswith(symbol.lower() + '_') and name.name.endswith('.data.gz')):
                continue
            if name.name in seen:
                raise ValueError(f'Duplicate archive member: {name}')
            seen.add(name.name)
            with tar.extractfile(member) as compressed, gzip.GzipFile(fileobj=compressed) as records:
                previous = None
                for batch in decode_batches(records):
                    for key, n in zip(*np.unique(batch['statusId'], return_counts=True)):
                        counts[int(key)] += int(n)
                    stamps = batch['ts']
                    if previous is not None and int(stamps[0]) < previous:
                        raise ValueError(f'Nonmonotonic cross-batch timestamps: {name}')
                    if np.any(stamps[1:] < stamps[:-1]):
                        raise ValueError(f'Nonmonotonic timestamps within batch: {name}')
                    previous = int(stamps[-1])
    if not seen:
        raise ValueError(f'No order status partitions for {symbol} on {date}')
    return dict(date=date, instrument=symbol, files=sorted(seen), counts=dict(sorted(counts.items())),
                archive_sha256=fingerprints(path)[0], total=sum(counts.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--date', required=True)
    parser.add_argument('--symbol', default='SOL')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/l4-inventory.json')
    args = parser.parse_args()
    dump(args.output, inventory_archive(args.archive, args.date, args.symbol))


if __name__ == '__main__':
    main()
