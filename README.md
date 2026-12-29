# cropyield-lab

Census và kiểm chứng nội bộ số liệu abstract **CropYield-Bench** — benchmark
dự báo năng suất cây trồng cấp huyện ở Đức (arXiv:2612.44768, nộp
28/12/2026; Roshan Kumar Gupta, Manisha Samal, Sreedeepthi Ramanath,
Radu Timofte, Fayaz Ali Dharejo). Lab này **không tái lập dữ liệu/mô hình
gốc**; nó hình thức hoá những gì abstract công bố bằng số học chính xác
(`fractions.Fraction`, thư viện chuẩn thuần), tách rõ chặn suy ra được,
mô hình đồ chơi, và điều abstract không nêu.

## Số liệu abstract dùng ở đây

- Panel ngày công khai: **10 cây** × **367 huyện** (2000–2025),
  **69.418** yield chính thức.
- Giao thức rolling nghiêm ngặt: dự báo từng năm **2010–2025**, mô hình
  train tới **2 mùa** trước đó; nhiệm vụ cuối vụ và trong vụ; evaluator
  fold cố định.
- Baseline chính YieldFormer-DE (ensemble 3 transformer chuỗi thời gian:
  iTransformer, Temporal Fusion Transformer, PatchTST + bộ nhớ lỗi huyện):
  MAPE **11,2%** ở test hồi cứu **2016–2025** — những năm cũng đã định
  hình phiên bản mô hình đầu tiên — so với **13,8%** của trung bình 5 năm.
- Gradient boosting cùng đầu vào **ngang** ensemble; LSTM chưa tune kém
  **0,6 điểm**. Tác giả tự kết luận transformer "cạnh tranh, không rõ
  tốt hơn".
- Khoảng **3/4** gain so với district normal là dao động quốc gia/bang
  giữa năm tốt–xấu. Train lại trên split của 2 nghiên cứu Đức đã công bố
  + 1 hệ vận hành dựng trên nghiên cứu thứ hai: ensemble dẫn **5/8**
  trường hợp.
- Abstract không nêu: MAPE của district normal, số của gradient boosting,
  trọng số ensemble, số yield trong cửa sổ test, phân phối thiếu dữ liệu
  theo cây/huyện/năm, hay biên thắng trong 5/8 trường hợp.

## Phát hiện chính

1. **Census độ phủ**: ô huyện–cây–năm tối đa 10×367×26 = 95.420; 69.418
   yield là **72,75%**, thiếu 26.002 ô. Trung bình mỗi cặp huyện–cây chỉ
   có **18,91/26 năm** quan sát — panel thưa hơn con số headline gợi ý,
   và abstract không nói thiếu tập trung ở cây/huyện/năm nào.
2. **MAPE**: chênh 2,6 điểm, tỉ lệ 56/69 ≈ 0,8116, giảm tương đối
   **18,84%** so với trung bình 5 năm. Sau làm tròn 0,1, chênh thật nằm
   trong [2,5; 2,7] điểm, giảm tương đối [18,05%; 19,64%].
3. **LSTM chưa tune vẫn giữ 76,9% gain**: 11,8% so với 13,8% của trung
   bình 5 năm — phần gain riêng của ensemble transformer trên LSTM chỉ
   là 0,6/2,6 = 23,1% tổng chênh. Cộng gradient boosting "ngang" (không
   số), bằng chứng abstract tự nó không tách được kiến trúc nào thắng.
4. **Ba phần tư là dao động chung**: gain so với district normal chia
   3:1 giữa dao động quốc gia/bang và phần riêng huyện. Muốn phần riêng
   huyện bằng toàn bộ chênh 2,6 điểm so với trung bình 5 năm thì gain
   tổng so với district normal phải là **10,4 điểm** — MAPE district
   normal không được nêu nên không kiểm chứng được từ abstract.
5. **Dẫn 5/8 chưa phải bằng chứng mạnh**: kiểm định dấu đồ chơi cho
   p một phía 93/256 ≈ 0,363; cần ≥7/8 mới dưới 5%. Wilson 95% cho 5/8
   là [30,6%; 86,3%] — và 8 trường hợp không độc lập (cùng ensemble,
   split chồng nhau) nên ngay cả con số này còn lạc quan.
6. **Đồ chơi R² gộp** (động cơ của benchmark): nếu phương sai giữa huyện
   gấp 9 lần phương sai trong huyện theo năm, dự đoán bằng trung bình
   huyện cho R² gộp 90% dù kỹ năng dự báo năm bằng 0. Đây là lý do
   protocol rolling theo năm quan trọng hơn điểm gộp.
7. **Cửa sổ test không sạch hoàn toàn**: 10 năm hồi cứu 2016–2025 là
   62,5% cửa sổ rolling 16 năm, và abstract tự ghi các năm này đã định
   hình phiên bản mô hình đầu tiên. Cụm theo năm chỉ có 10 cụm — số
   yield pro-rata ~26.699 không phải 26.699 quan sát độc lập. MAPE còn
   bất đối xứng: dự báo gấp đôi thực tế bị phạt 100%, dự báo một nửa
   chỉ 50%.

## Chạy

```bash
python3 -m unittest discover -s tests -v
python3 benchmarks/run_benchmarks.py
```

## English summary

Exact-arithmetic census of the CropYield-Bench abstract
(arXiv:2612.44768): 69,418 yields cover only 72.75% of the
10-crop × 367-district × 26-year grid (18.91 of 26 years per
district–crop pair); the 11.2% vs 13.8% MAPE gap is an 18.84% relative
reduction, of which an untuned LSTM already keeps 76.9%; about
three quarters of the gain over the district normal is national/state
swing (3:1 split); leading 5 of 8 retrained cases gives a toy sign-test
p = 93/256 ≈ 0.36. Standard library only; does not reproduce the
original data or models.
