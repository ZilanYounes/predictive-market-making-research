from pathlib import Path
import tempfile
import unittest

import numpy as np

from making.acquire import dump, fingerprints
from making.feed_data import jobs, location, verify_file
from making.feed_study import binned, cluster, exposure_split, side_weights
from making.level4_gate import SUPPORT, check_sources


class FeedStudyTests(unittest.TestCase):
    def test_schedule_has_three_distinct_feeds_per_asset_day(self):
        plan = jobs()
        self.assertEqual(len(plan), 126)
        self.assertEqual(len({location(*p) for p in plan}), len(plan))
        self.assertEqual(len({(a, d) for a, d, _ in plan}), 42)

    def test_frozen_hash_rejects_replaced_bytes_with_equal_size(self):
        with tempfile.TemporaryDirectory() as path:
            f = Path(path) / 'data.gz'
            f.write_bytes(b'old')
            sha, md5 = fingerprints(f)
            manifest = dict(sha256=sha, md5=md5, bytes=3)
            verify_file(f, manifest)
            f.write_bytes(b'new')
            with self.assertRaisesRegex(ValueError, 'frozen digest'):
                verify_file(f, manifest)

    def test_reweighting_factor_and_fee_cancellation(self):
        b = dict(gross=-.5, exposure=.2, net=-.8)
        s = dict(gross=-.2, exposure=.08, net=-.32)
        result = exposure_split(s, b)
        self.assertAlmostEqual(result['raw'], .48)
        self.assertAlmostEqual(result['residual'], 0)
        self.assertAlmostEqual(result['activity'], .48)
        with self.assertRaisesRegex(ValueError, 'No simulated'):
            exposure_split(s, dict(b, exposure=0))

    def test_fixed_strata_order_and_tie(self):
        x = np.array([[0, .9, .9], [0, .9, 1], [0, 1, .9], [0, 1, 1]])
        np.testing.assert_array_equal(binned(x, [1, 1]), [0, 1, 2, 3])
        np.testing.assert_array_equal(side_weights(np.array([1., -1., 0.])),
                                      [[1, 0], [0, 1], [.5, .5]])

    def test_cluster_averages_instruments_before_dates(self):
        rows = [dict(date=str(i), gain=float(i)) for i in range(6)]
        rows.append(dict(date='0', gain=2.))
        picked = cluster(rows, 'gain')
        self.assertAlmostEqual(picked['mean'], 16 / 6)
        self.assertAlmostEqual(picked['leave_one_date_out'][0], 3.)


class Level4InputGateTests(unittest.TestCase):
    def test_local_support_gate_detects_malformed_input(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            entries = []
            for name in SUPPORT:
                f = p / name
                f.write_bytes(name.encode())
                sha, md5 = fingerprints(f)
                entries.append(dict(name=name, sha256=sha, provider_md5=md5,
                                    url='https://example.org/' + name))
            meta = p / 'release.json'
            dump(meta, dict(doi='source', version='1', files=entries))
            self.assertEqual(len(check_sources(p, 'support', meta)['files']), 4)
            (p / 'SCHEMA.md').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Provider MD5'):
                check_sources(p, 'support', meta)
