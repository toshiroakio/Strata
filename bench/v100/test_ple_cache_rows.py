import unittest

from ple_cache_rows import rows_for_budget


class PleCacheRowsTest(unittest.TestCase):
    def test_one_million_iq4_nl_rows_uses_94_125_mib(self):
        rows = 1 << 20
        estimate = rows * 90 + rows * 4 + rows // 8
        self.assertEqual(estimate / (1 << 20), 94.125)

    def test_budget_is_never_exceeded(self):
        for row_bytes in (90, 160):
            for budget in (64, 128, 256, 512):
                rows, estimated = rows_for_budget(budget, row_bytes)
                self.assertGreater(rows, 0)
                self.assertEqual(rows % 8, 0)
                self.assertLessEqual(estimated, budget * (1 << 20))
                next_set_bytes = (row_bytes + 4) * 8 + 1
                next_set_estimated = estimated + next_set_bytes
                self.assertGreater(next_set_estimated, budget * (1 << 20))

    def test_fp8_cache_is_larger_than_iq4_nl(self):
        iq_rows, iq_bytes = rows_for_budget(128, 90)
        fp_rows, fp_bytes = rows_for_budget(128, 160)
        self.assertLess(fp_rows, iq_rows)
        self.assertLessEqual(iq_bytes, 128 * (1 << 20))
        self.assertLessEqual(fp_bytes, 128 * (1 << 20))

    def test_invalid_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            rows_for_budget(0, 90)

    def test_unsupported_row_size_is_rejected(self):
        with self.assertRaises(ValueError):
            rows_for_budget(128, 96)


if __name__ == "__main__":
    unittest.main()
