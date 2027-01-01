import gzip
from decimal import Decimal
from io import BytesIO
import json
from pathlib import Path
import tempfile
import tarfile
import unittest
from unittest.mock import patch

import numpy as np

from making.acquire import dates, fetch, fingerprints
from making.data import SECOND, USD_SCALE, prior
from making.economics import actual_markouts, paired, replay, weights
from making.level4 import (DocumentedBook, Order, RECORD, REFERENCE, decode_batches,
                           fixed_point, inventory_archive, utc_ns)
from making.stats import fee_root, fit, paired_interval, scores

D = Decimal
P = USD_SCALE
S = SECOND


def quote_fixture():
    return dict(local=np.array([0, S, 3 * S, 6 * S]),
                bid_price=np.array([99, 99, 100, 103]) * P,
                ask_price=np.array([101, 101, 102, 105]) * P,
                mid_twice=np.array([200, 200, 202, 208]) * P,
                valid=np.array([True, True, True, True]))


class AcquisitionTests(unittest.TestCase):
    def test_calendar_crosses_year_without_day_shift(self):
        self.assertEqual(list(dates('2025-11', '2026-02')),
                         ['2025-11-01', '2025-12-01', '2026-01-01', '2026-02-01'])

    def test_resume_and_verify_download(self):
        data = b'abcdef'
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            reference = directory / 'ref'
            reference.write_bytes(data)
            sha, md5 = fingerprints(reference)
            path = directory / 'quotes.gz'
            path.with_name(path.name + '.part').write_bytes(data[:3])
            class Response(BytesIO):
                def __init__(self, value, status, headers):
                    super().__init__(value)
                    self.status = status
                    self.headers = headers
            head = Response(b'', 200, {'Content-Length': '6', 'x-md5': md5})
            body = Response(data[3:], 206, {'Content-Range': 'bytes 3-5/6'})
            with patch('making.acquire.urlopen', side_effect=[head, body]) as request:
                receipt = fetch('https://example.org/a', path, 0, 100)
                self.assertEqual(request.call_args[0][0].get_header('Range'), 'bytes=3-')
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(receipt['sha256'], sha)
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'has changed'):
                fetch('https://example.org/a', path, 0, 100)

    def test_unverified_source_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            response = BytesIO()
            response.headers = {'Content-Length': '6'}
            with patch('making.acquire.urlopen', return_value=response):
                with self.assertRaisesRegex(ValueError, 'Unverified'):
                    fetch('https://example.org/a', Path(directory) / 'x', 0, 100)


class Level4Tests(unittest.TestCase):
    def record(self):
        return REFERENCE.pack(17, 12, 0, 5, 1, (2 << 29) | 101, 3,
                              2**63 + 13, 51, -1, 0, 0, 0, 0, 0, 0, 0, 0, 5)

    def test_binary_decoder_preserves_unsigned_oid_and_packing(self):
        data = self.record()
        self.assertEqual(RECORD.itemsize, len(data))
        [rows] = list(decode_batches(BytesIO(data * 2)))
        self.assertEqual(int(rows[0]['oid']), 2**63 + 13)
        self.assertEqual(int(rows[0]['statusId']), 5)
        self.assertEqual(int(rows[1]['triggerCondition']), -1)

    def test_truncation_detected(self):
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            list(decode_batches(BytesIO(self.record()[:-1])))

    def test_fixed_point_and_sign(self):
        self.assertEqual(fixed_point((2 << 29) | 9_654_321), D('96543.21'))
        self.assertEqual(fixed_point((3 << 29) | (1 << 28) | 234, signed=True), D('-0.234'))

    def test_epoch_nanoseconds(self):
        self.assertEqual(utc_ns('1970-01-01T00:00:01.000000009Z'), 1_000_000_009)
        with self.assertRaises(ValueError):
            utc_ns('1970-01-01T00:00:01.0000000091Z')

    def test_archive_inventory_streams_nested_gzip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.tar.xz'
            payload = gzip.compress(self.record() * 2)
            with tarfile.open(path, 'w:xz') as tar:
                info = tarfile.TarInfo('20251201/sol_00.data.gz')
                info.size = len(payload)
                tar.addfile(info, BytesIO(payload))
            audit = inventory_archive(path, '2025-12-01', 'SOL')
            self.assertEqual(audit['counts'], {5: 2})

    def test_checkpoint_and_contiguous_sequence_required(self):
        book = DocumentedBook()
        with self.assertRaises(RuntimeError):
            book.best()
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            book.seed(7, [], provider_checkpoint_verified=False)
        book.seed(7, [Order(5, 1, D(100), D(5))], provider_checkpoint_verified=True)
        with self.assertRaisesRegex(ValueError, 'gap'):
            book.apply(9, 'add', Order(6, -1, D(101), D(2)))
        with self.assertRaises(RuntimeError):
            book.best()

    def test_reconstruct_quantity_and_best_after_execution(self):
        b = [Order(5, 1, D(100), D(5)), Order(4, 1, D(99), D(8))]
        a = Order(6, -1, D(101), D(2))
        book = DocumentedBook()
        book.seed(0, [a, *b], provider_checkpoint_verified=True)
        book.apply(1, 'reduce', Order(5, 1, D(100), D('3.25')))
        self.assertEqual(sum(o.size for o in book.by_id.values()), D('13.25'))
        book.apply(2, 'remove', b[0])
        self.assertEqual(book.best(), (D(99), D(101)))

    def test_crossed_and_negative_states_rejected(self):
        book = DocumentedBook()
        with self.assertRaisesRegex(ValueError, 'Crossed'):
            book.seed(0, [Order(5, 1, D(102), D(5)), Order(6, -1, D(101), D(2))],
                      provider_checkpoint_verified=True)
        with self.assertRaises(RuntimeError):
            book.best()
        book.seed(0, [Order(5, 1, D(100), D(5)), Order(6, -1, D(101), D(2))],
                  provider_checkpoint_verified=True)
        with self.assertRaises(ValueError):
            book.apply(1, 'add', Order(7, 1, D(101), D(-2)))
        with self.assertRaises(RuntimeError):
            book.best()



class MarketTests(unittest.TestCase):
    def test_asof_never_matches_exact_or_future_clock(self):
        quotes = quote_fixture()
        indices, keep = prior(quotes, np.array([0, S, 3 * S, 20 * S]), 5 * S)
        np.testing.assert_array_equal(indices, [0, 0, 1, 3])
        np.testing.assert_array_equal(keep, [False, True, True, False])

    def test_invalid_fresh_quote_is_not_skipped(self):
        quotes = quote_fixture()
        quotes['valid'][2] = False
        _, keep = prior(quotes, np.array([4 * S]), 5 * S)
        self.assertFalse(keep[0])

    def test_replay_strict_touch_partial_and_order_cap(self):
        quotes = quote_fixture()
        trade = dict(local=np.array([S, 2 * S, 2 * S + 1, 2 * S + 2, 6 * S]),
                     price=np.array([98, 99, 98, 98, 98]) * P,
                     amount=np.array([2 * P, 2 * P, P // 2, 2 * P, P]),
                     taker_side=np.array([-1, -1, -1, 1, -1]))
        decision = dict(t=np.array([S]), bid=np.array([99 * P]), ask=np.array([101 * P]),
                        mid_twice=np.array([200 * P]), targets={5: np.array([1])},
                        references={5: np.array([202 * P])})
        cfg = dict(horizon_seconds=5, quote_max_age_seconds=5, order_size_sol=1, minimum_notional=10)
        strict = replay(quotes, trade, decision, cfg, 0, 'strict_full')
        touched = replay(quotes, trade, decision, cfg, 0, 'touch_quarter')
        self.assertAlmostEqual(strict['fill'][0, 0], .5)
        self.assertAlmostEqual(strict['gross'][0, 0], 100)
        self.assertAlmostEqual(strict['exposure'][0, 0], .495)
        self.assertAlmostEqual(touched['fill'][0, 0], .625)
        trade['amount'][2] *= 3
        self.assertEqual(replay(quotes, trade, decision, cfg, 0, 'strict_full')['fill'][0, 0], 1)

    def test_marketability_at_activation_or_notional_blocks_order(self):
        q = quote_fixture()
        t = dict(local=np.array([4 * S]), price=np.array([98 * P]),
                 amount=np.array([2 * P]), taker_side=np.array([-1]))
        g = dict(t=np.array([S]), bid=np.array([102 * P]), ask=np.array([101 * P]),
                 mid_twice=np.array([200 * P]), targets={5: np.array([1])},
                 references={5: np.array([202 * P])})
        cfg = dict(horizon_seconds=5, quote_max_age_seconds=5, order_size_sol=1, minimum_notional=105)
        result = replay(q, t, g, cfg, 2500, 'strict_full')
        self.assertEqual(result['fill'][0, 0], 0)
        self.assertFalse(result['accepted'].any())

    def test_real_trade_sign_and_spread_decomposition(self):
        q = quote_fixture()
        t = dict(local=np.array([2 * S, 2 * S]), price=np.array([99, 101]) * P,
                 amount=np.array([P, 2 * P]), taker_side=np.array([-1, 1]))
        result = actual_markouts(q, t, 0, {'quote_max_age_seconds': 5, 'markout_seconds': [2]})
        both = result[1]
        self.assertAlmostEqual(both['gross_bps'], 2 * 10_000 / 301)
        self.assertAlmostEqual(both['capture_bps'] + both['move_bps'], both['gross_bps'])


class StatisticalTests(unittest.TestCase):
    def test_baseline_and_signal_paired_difference(self):
        values = np.array([[10, 4], [3, 5], [2, 6]])
        np.testing.assert_array_equal(paired(values, weights(np.array([1, -1, 0]))), [3, 1, 0])

    def test_multiclass_loss_matches_manual_calculation(self):
        p = np.array([[.7, .2, .1], [.2, .4, .4], [.2, .2, .6]])
        result = scores(np.array([-1, 0, 1]), p)
        self.assertAlmostEqual(result['log_loss'], -np.log(.7 * .4 * .6) / 3)
        self.assertAlmostEqual(result['brier'], (.14 + .56 + .24) / 3)

    def test_logistic_probabilities_sum_to_one_and_follow_order(self):
        train_x = np.arange(9).reshape(-1, 1)
        y = np.repeat([-1, 0, 1], 3)
        p = fit(train_x, y).predict_proba(np.array([[0], [8]]))
        np.testing.assert_allclose(p.sum(axis=1), 1)
        self.assertEqual(p[0].argmax(), 0)
        self.assertEqual(p[1].argmax(), 2)

    def test_paired_bootstrap_seed_and_sign_flip(self):
        a = paired_interval([1, 2, 3, 4, 5, 6], 2000, 10)
        self.assertEqual(a, paired_interval([1, 2, 3, 4, 5, 6], 2000, 10))
        self.assertEqual(a['sign_flip_p'], 2 / 64)

    def test_signed_break_even(self):
        self.assertAlmostEqual(fee_root(.1, -.05), -2)
        self.assertIsNone(fee_root(.1, 0))
