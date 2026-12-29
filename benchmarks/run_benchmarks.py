"""7 bảng census từ abstract CropYield-Bench (arXiv:2612.44768)."""
import os
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cropyield_lab as cy  # noqa: E402


def pct(fr, digits=2):
    return f"{float(fr) * 100:.{digits}f}%"


print("== 1. Census panel ==")
print(f"ô tối đa 10 cây x 367 huyện x 26 năm = {cy.max_cells():,}")
print(f"yield chính thức {cy.YIELDS:,} -> độ phủ {pct(cy.coverage())}, "
      f"thiếu {cy.missing_cells():,} ô")
print(f"trung bình/cây {float(cy.per_crop()):,.1f}, /huyện "
      f"{float(cy.per_district()):.2f}, /năm {float(cy.per_year()):,.2f}")
print(f"năm quan sát trung bình mỗi cặp huyện-cây: "
      f"{float(cy.years_per_district_crop()):.2f}/26")
print(f"panel ngày: {cy.panel_days():,} ngày; ô huyện-cây-ngày tối đa "
      f"{10 * 367 * cy.panel_days():,}")

print("\n== 2. MAPE 2016-2025 (hồi cứu) ==")
print(f"ensemble {float(cy.MAPE_ENSEMBLE)}% vs trung bình 5 năm "
      f"{float(cy.MAPE_5YR)}%: chênh {float(cy.mape_gap())} điểm, "
      f"tỉ lệ {cy.mape_ratio()} ~ {float(cy.mape_ratio()):.4f}, "
      f"giảm tương đối {pct(cy.relative_reduction())}")
lo, hi, lo_rel, hi_rel = cy.rounding_bounds()
print(f"sau làm tròn 0,1: chênh thật trong [{float(lo)}; {float(hi)}] điểm, "
      f"giảm tương đối [{pct(lo_rel)}; {pct(hi_rel)}]")
print(f"LSTM chưa tune: {float(cy.mape_lstm())}% — vẫn hơn trung bình 5 năm, "
      f"giữ {pct(cy.lstm_gain_retained(), 1)} gain của ensemble")
print("gradient boosting 'level' với ensemble: abstract không cho số, "
      "không biết dung sai của 'ngang'")

print("\n== 3. Ba phần tư gain là dao động chung ==")
for total in (Fraction(2), Fraction(4), Fraction(104, 10)):
    swing, own = cy.swing_split(total)
    print(f"gain tổng {float(total):.1f} điểm -> dao động quốc gia/bang "
          f"{float(swing):.2f}, phần riêng huyện {float(own):.2f} (tỉ lệ 3:1)")
print("phần riêng bằng toàn bộ chênh 2,6 điểm so với trung bình 5 năm "
      "cần gain tổng 10,4 điểm so với district normal (MAPE district "
      "normal không được nêu)")

print("\n== 4. Dẫn 5/8 trường hợp ==")
print(f"5/8 = {pct(Fraction(5, 8), 1)}; kiểm định dấu đồ chơi p một phía "
      f"= {cy.sign_test_p()} ~ {float(cy.sign_test_p()):.4f}")
print(f"cần >= {cy.min_leads_for_p05()}/8 mới dưới 5% "
      f"(p = {cy.sign_test_p(7, 8)} ~ {float(cy.sign_test_p(7, 8)):.4f})")
wlo, whi = cy.wilson(5, 8)
print(f"Wilson 95% cho 5/8: [{wlo * 100:.1f}%; {whi * 100:.1f}%]")

print("\n== 5. Đồ chơi R2 gộp ==")
for b, w in ((1, 1), (3, 1), (9, 1), (19, 1)):
    print(f"phương sai giữa huyện : trong huyện = {b}:{w} -> dự đoán bằng "
          f"trung bình huyện cho R2 gộp {pct(cy.pooled_r2_district_mean(b, w), 0)} "
          f"dù kỹ năng theo năm = 0")

print("\n== 6. Bất đối xứng MAPE ==")
for r in (Fraction(1, 2), Fraction(3, 4), Fraction(5, 4), Fraction(2)):
    print(f"dự báo = {float(r):.2f} x thực tế -> APE {pct(cy.ape(r), 0)}")

print("\n== 7. Cửa sổ đánh giá ==")
sp, sr = cy.test_year_share()
print(f"rolling 2010-2025: {cy.years(cy.ROLLING_START, cy.ROLLING_END)} năm, "
      f"train trễ tới {cy.TRAIN_LAG_SEASONS} mùa")
print(f"test hồi cứu 2016-2025: 10 năm = {pct(sp, 1)} panel, "
      f"{pct(sr, 1)} cửa sổ rolling; các năm này cũng đã định hình "
      f"phiên bản mô hình đầu tiên (abstract tự ghi)")
print(f"đồ chơi pro-rata: ~{float(cy.prorata_yields(10)):,.0f} yield trong "
      f"10 năm test nếu mật độ đều — nhưng cụm theo năm chỉ có 10 cụm")
