import unittest
from fractions import Fraction

import cropyield_lab as cy


class TestCensus(unittest.TestCase):
    def test_max_cells(self):
        self.assertEqual(cy.max_cells(), 10 * 367 * 26)
        self.assertEqual(cy.max_cells(), 95_420)

    def test_coverage(self):
        self.assertEqual(cy.coverage(), Fraction(69_418, 95_420))
        self.assertAlmostEqual(float(cy.coverage()), 0.7275, places=3)
        self.assertEqual(cy.missing_cells(), 26_002)

    def test_averages(self):
        self.assertEqual(cy.per_crop(), Fraction(34_709, 5))
        self.assertAlmostEqual(float(cy.per_district()), 189.15, places=2)
        self.assertAlmostEqual(float(cy.per_year()), 2_669.92, places=2)
        self.assertAlmostEqual(float(cy.years_per_district_crop()), 18.91, places=2)

    def test_panel_days(self):
        self.assertEqual(cy.panel_days(), 9_497)


class TestMape(unittest.TestCase):
    def test_gap_and_ratio(self):
        self.assertEqual(cy.mape_gap(), Fraction(26, 10))
        self.assertEqual(cy.mape_ratio(), Fraction(56, 69))
        self.assertAlmostEqual(float(cy.relative_reduction()), 0.1884, places=4)

    def test_rounding_bounds(self):
        lo, hi, lo_rel, hi_rel = cy.rounding_bounds()
        self.assertEqual((lo, hi), (Fraction(25, 10), Fraction(27, 10)))
        self.assertAlmostEqual(float(lo_rel), 0.1805, places=4)
        self.assertAlmostEqual(float(hi_rel), 0.1964, places=4)

    def test_lstm(self):
        self.assertEqual(cy.mape_lstm(), Fraction(118, 10))
        self.assertEqual(cy.lstm_gain_retained(), Fraction(20, 26))
        self.assertAlmostEqual(float(cy.lstm_gain_retained()), 0.7692, places=4)


class TestSwing(unittest.TestCase):
    def test_split_3_to_1(self):
        swing, own = cy.swing_split(Fraction(4))
        self.assertEqual((swing, own), (Fraction(3), Fraction(1)))

    def test_total_for_part(self):
        # Phần riêng 2,6 điểm cần gain tổng 10,4 điểm so với district normal.
        self.assertEqual(cy.total_gain_for_district_part(Fraction(26, 10)),
                         Fraction(104, 10))


class TestLeads(unittest.TestCase):
    def test_sign_test(self):
        self.assertEqual(cy.sign_test_p(), Fraction(93, 256))
        self.assertAlmostEqual(float(cy.sign_test_p()), 0.3633, places=4)

    def test_min_leads(self):
        self.assertEqual(cy.min_leads_for_p05(), 7)
        self.assertEqual(cy.sign_test_p(7, 8), Fraction(9, 256))

    def test_wilson_wide(self):
        lo, hi = cy.wilson(5, 8)
        self.assertAlmostEqual(lo, 0.306, places=3)
        self.assertAlmostEqual(hi, 0.863, places=3)


class TestToys(unittest.TestCase):
    def test_pooled_r2(self):
        self.assertEqual(cy.pooled_r2_district_mean(9, 1), Fraction(9, 10))
        self.assertEqual(cy.pooled_r2_district_mean(1, 1), Fraction(1, 2))
        self.assertEqual(cy.pooled_r2_district_mean(3, 1), Fraction(3, 4))

    def test_ape_asymmetry(self):
        self.assertEqual(cy.ape(Fraction(2)), Fraction(1))
        self.assertEqual(cy.ape(Fraction(1, 2)), Fraction(1, 2))

    def test_test_year_share(self):
        share_panel, share_rolling = cy.test_year_share()
        self.assertEqual(share_panel, Fraction(10, 26))
        self.assertEqual(share_rolling, Fraction(10, 16))

    def test_prorata(self):
        self.assertAlmostEqual(float(cy.prorata_yields(10)), 26_699.23, places=2)


if __name__ == "__main__":
    unittest.main()
