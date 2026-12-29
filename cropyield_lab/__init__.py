"""Census số học chính xác cho abstract CropYield-Bench (arXiv:2612.44768).

Chỉ dùng những gì abstract công bố; không tái lập dữ liệu/mô hình gốc.
Mọi tỉ lệ là fractions.Fraction để tránh sai số làm tròn.
"""
from fractions import Fraction
from math import comb, sqrt

# --- Số liệu abstract ---
CROPS = 10
DISTRICTS = 367
YEAR_START, YEAR_END = 2000, 2025
YIELDS = 69_418
ROLLING_START, ROLLING_END = 2010, 2025
TRAIN_LAG_SEASONS = 2
TEST_START, TEST_END = 2016, 2025
MAPE_ENSEMBLE = Fraction(112, 10)      # 11,2%
MAPE_5YR = Fraction(138, 10)           # 13,8%
LSTM_BEHIND = Fraction(6, 10)          # 0,6 điểm
SWING_SHARE = Fraction(3, 4)           # "about three quarters"
LEADS, CASES = 5, 8
ENSEMBLE_MEMBERS = 3


def years(a, b):
    return b - a + 1


def max_cells():
    """Ô huyện-cây-năm tối đa nếu panel đầy đủ."""
    return CROPS * DISTRICTS * years(YEAR_START, YEAR_END)


def coverage():
    return Fraction(YIELDS, max_cells())


def missing_cells():
    return max_cells() - YIELDS


def per_crop():
    return Fraction(YIELDS, CROPS)


def per_district():
    return Fraction(YIELDS, DISTRICTS)


def per_year():
    return Fraction(YIELDS, years(YEAR_START, YEAR_END))


def years_per_district_crop():
    """Trung bình số năm quan sát cho mỗi cặp huyện-cây (trần 26)."""
    return Fraction(YIELDS, CROPS * DISTRICTS)


def panel_days():
    """Số ngày 2000-2025 gồm năm nhuận 2000,04,...,24 (7 năm nhuận)."""
    n = years(YEAR_START, YEAR_END)
    leaps = sum(1 for y in range(YEAR_START, YEAR_END + 1)
                if y % 4 == 0 and (y % 100 != 0 or y % 400 == 0))
    return n * 365 + leaps


def mape_gap():
    return MAPE_5YR - MAPE_ENSEMBLE


def mape_ratio():
    return MAPE_ENSEMBLE / MAPE_5YR


def relative_reduction():
    return mape_gap() / MAPE_5YR


def rounding_bounds():
    """Khoảng thật của chênh lệch/giảm tương đối nếu 11,2 và 13,8 đã làm tròn 0,1."""
    lo_gap = (MAPE_5YR - Fraction(5, 100)) - (MAPE_ENSEMBLE + Fraction(5, 100))
    hi_gap = (MAPE_5YR + Fraction(5, 100)) - (MAPE_ENSEMBLE - Fraction(5, 100))
    lo_rel = lo_gap / (MAPE_5YR + Fraction(5, 100))
    hi_rel = hi_gap / (MAPE_5YR - Fraction(5, 100))
    return lo_gap, hi_gap, lo_rel, hi_rel


def mape_lstm():
    return MAPE_ENSEMBLE + LSTM_BEHIND


def lstm_gain_retained():
    """Phần gain so với trung bình 5 năm mà LSTM giữ được."""
    return (MAPE_5YR - mape_lstm()) / mape_gap()


def swing_split(total_gain):
    """Chia gain so với district normal: dao động quốc gia/bang vs phần riêng."""
    swing = SWING_SHARE * total_gain
    return swing, total_gain - swing


def total_gain_for_district_part(part):
    """Gain tổng cần có để phần riêng huyện (1/4) bằng `part`."""
    return part / (1 - SWING_SHARE)


def sign_test_p(k=LEADS, n=CASES):
    """P(X >= k) với X ~ Bin(n, 1/2): đồ chơi kiểm định dấu cho 5/8."""
    return Fraction(sum(comb(n, i) for i in range(k, n + 1)), 2 ** n)


def min_leads_for_p05(n=CASES):
    for k in range(n + 1):
        if sign_test_p(k, n) < Fraction(5, 100):
            return k
    return None


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pooled_r2_district_mean(between, within):
    """Đồ chơi: dự đoán bằng trung bình huyện cho R² gộp = B/(B+W),
    dù kỹ năng dự báo theo năm bằng 0."""
    return Fraction(between, between + within)


def ape(forecast_ratio):
    """APE khi dự báo = r × thực tế: bất đối xứng của MAPE."""
    return abs(forecast_ratio - 1)


def test_year_share():
    """Tỉ lệ năm test hồi cứu trong toàn panel và trong cửa sổ rolling."""
    t = years(TEST_START, TEST_END)
    return (Fraction(t, years(YEAR_START, YEAR_END)),
            Fraction(t, years(ROLLING_START, ROLLING_END)))


def prorata_yields(n_years):
    """Đồ chơi: số yield kỳ vọng nếu mật độ đều theo năm (abstract không nêu)."""
    return Fraction(YIELDS * n_years, years(YEAR_START, YEAR_END))
