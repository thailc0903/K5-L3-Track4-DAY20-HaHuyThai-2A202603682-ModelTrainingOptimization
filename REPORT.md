# Hà Huy Thái · 2A202603682 · Lab N20

## 1. Bài toán và dữ liệu

Phát hiện người, xe nâng và trang bị bảo hộ bằng YOLO26n pretrained trên construction-ppe (12 lớp), nguồn và license CC BY 4.0 theo [README của lab](README.md). Dùng `prepare_data.py` mặc định, chia lại 1.000 ảnh theo tỷ lệ train/val/test 60/20/20; đã đếm trực tiếp trên Colab: train 600, val 200, test 200 ảnh. Công cụ chia theo tên ảnh với seed 0 và chặn trùng tên giữa các tập; chưa kiểm độc lập ảnh gần trùng hoặc cùng cảnh. Metric chính là mAP50–95, metric phụ là recall trên val. Người dùng giả định là nhân viên kiểm tra bảo hộ, quan tâm bỏ sót vi phạm hơn báo nhầm; ngưỡng F1 của lab chỉ là điểm cân bằng thử nghiệm, chưa phải yêu cầu an toàn triển khai.

## 2. Baseline

`base_s0`: YOLO26n, 30 epoch, imgsz 640, batch 16, AdamW, `lr0=0.002`, seed 0 trên Colab Tesla T4, train 7,99 phút. LR thực trong `results.csv`: `lr/pg0` và `lr/pg1` đạt đỉnh 0,00185161, cuối run 0,000086; nhóm bias `lr/pg2` bắt đầu ở 0,068193 do `warmup_bias_lr=0.1`. Vì vậy 0,002 không phải LR của mọi nhóm ở mọi bước. Đánh giá `best.pt` trên val: mAP50–95 0,516657, mAP50 0,739479, precision 0,853966, recall 0,676496. Lệnh chạy lại ở mục 9; số báo cáo lấy từ `eval_val.json`, không lấy hàng epoch cuối của CSV.

## 3. Chẩn đoán

Box loss train giảm 1,70183 → 1,16881, box loss val giảm 1,84721 → 1,10733 sau 30 epoch; chưa thấy overfit rõ từ hai đường này. Đối chiếu batch 0 (hàng/cột tính từ 1): ô hàng 2, cột 3 có nhãn `no_vest` ở người đứng cạnh xe bánh xích, nhưng model dự đoán `vest` khoảng 0,6. Ô hàng 4, cột 4 có nhãn người và tay không đeo găng, nhưng model còn báo `no_boots` khoảng 0,7 trên phần đế máy cưa không có nhãn tương ứng. Đây là hai lỗi quan sát theo nhãn hiện có, chưa phải thống kê lỗi trên toàn val. mAP50–95 tăng chậm cuối quá trình dẫn tới H1: lịch linear giảm LR sớm, thử WSD giữ LR cao lâu hơn. H2: tăng biến thiên độ sáng có thể giúp cảnh sáng/tối khác nhau, kiểm bằng `hsv_v=0.6`; H3: giữ đặc trưng pretrained lúc đầu có thể giảm nhầm lớp, kiểm bằng LP-FT. Hai giả thuyết sau mang tính thăm dò; các ảnh lỗi chưa chứng minh nguyên nhân là độ sáng hay mất đặc trưng.

![Đường cong baseline](runs/base_s0/n20_curves.png)

| Nhãn val, batch 0 | Dự đoán baseline, cùng batch |
|---|---|
| ![Nhãn: hàng 2 cột 3 no_vest; hàng 4 cột 4 không có no_boots ở máy cưa](figures/base_s0_val_batch0_labels.jpg) | ![Dự đoán: nhầm vest và báo no_boots trên máy cưa](figures/base_s0_val_batch0_pred.jpg) |

## 4. Thí nghiệm

Các run giữ cùng dữ liệu, model và cấu hình baseline, chỉ thay kỹ thuật ghi trong bảng; lần xác nhận chỉ đổi seed. LP-FT là một quy trình hai giai đoạn: đóng băng 10 lớp trong 10 epoch ở LR 0,002, sau đó mở toàn bộ trong 20 epoch ở LR 0,0002, không warmup lại; giữ log đầu trong `lpft_s0_stage1`. Recall trong bảng là số tổng hợp thư viện trả về, không phải recall tại ngưỡng triển khai cố định 0,4104. Tổng train của 8 run là 62,94 phút, trong đó bonus seed 2 thêm 15,68 phút; chưa gồm smoke, đánh giá và tải dữ liệu.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | mAP50–95 val | Recall val | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | Không đổi, seed 0 | Mốc so sánh | 0.516657 | 0.676496 | 7.99 | Baseline |
| wsd_s0 | WSD, decay 0.2 | H1 | 0.519955 | 0.679847 | 7.95 | Tăng nhẹ hai metric |
| hsv_s0 | hsv_v: 0.4 → 0.6 | H2 | 0.512842 | 0.668583 | 7.85 | Hai metric giảm |
| lpft_s0 | LP-FT 10 + 20 epoch | H3 | 0.488169 | 0.621217 | 7.75 | Giảm rõ ở seed 0 |
| base_s1 | Seed 1 | Dao động baseline | 0.514625 | 0.674564 | 7.83 | Cặp xác nhận |
| wsd_s1 | WSD, decay 0.2; seed 1 | H1 | 0.517599 | 0.687148 | 7.89 | Tăng so baseline cùng seed |
| base_s2 | Seed 2, bonus | Dao động baseline | 0.516023 | 0.663628 | 7.91 | Cặp xác nhận bổ sung |
| wsd_s2 | WSD, decay 0.2; seed 2, bonus | H1 | 0.516441 | 0.679427 | 7.77 | Tăng nhẹ mAP, tăng recall |

WSD phù hợp với H1 ở mức tăng nhỏ, còn HSV mạnh hơn không giúp trên val hiện tại. LP-FT giảm mAP và recall, chưa ủng hộ H3; khả năng LR giai đoạn hai quá nhỏ hoặc chưa đủ thời gian thích nghi cần thí nghiệm mới để kiểm, chưa coi là nguyên nhân đã xác nhận.

![Bốn cấu hình trên val seed 0](runs/val_bars.png)

## 5. So sánh công bằng

Baseline: base
Cấu hình chốt: wsd

Chọn WSD từ val seed 0, xác nhận bằng seed 1 rồi chốt `wsd_s0` và ngưỡng trước khi đo test. Bonus bổ sung seed 2 sau khi test đã được xem, chỉ để xác nhận trên val; không chọn lại kỹ thuật, seed triển khai, ngưỡng hoặc đo lại test. Dấu vân tay train và val của cả 8 run trong `run.json` khớp nhau; kết quả hai seed ban đầu được giữ riêng trong các tệp hậu tố `_2seeds.json`. Kết quả ba cặp từ `runs/compare_base_vs_wsd_val_*.json` (không có hậu tố `_2seeds`), hiệu là WSD trừ baseline:

```text
metric       seed 0     seed 1     seed 2     mean       [min, max]          p_signflip
map50_95     +0.00330   +0.00297   +0.00042   +0.00223   [+0.00042,+0.00330] 0.250
recall       +0.00335   +0.01258   +0.01580   +0.01058   [+0.00335,+0.01580] 0.250
```

Hai metric tăng ở cả ba cặp seed, khoảng min–max không cắt 0, nhưng đây không phải CI 95%. Với ba seed và p = 0,25, kết quả cho thấy cải thiện nhỏ cùng chiều trong các lần chạy này, chưa khẳng định ý nghĩa thống kê hoặc độ ổn định trên dữ liệu khác. Mức tăng mAP của seed 2 chỉ 0,00042, nên hiệu quả thực tế còn nhỏ; phần bổ sung đáp ứng tiêu chí bonus ≥ 3 seed, không coi là đánh giá test độc lập lần hai.

## 6. Ngưỡng

Dùng `calibrate.py` chọn ngưỡng tối đa F1 trên val của `wsd_s0`, cân bằng precision và recall trong phạm vi lab. `threshold.json` ghi ngưỡng 0,4104: precision 0,8955, recall 0,6672; điểm gần mặc định 0,25 trên lưới là 0,2503: precision 0,7904, recall 0,7095. Lựa chọn này tăng precision 0,1051 nhưng giảm recall 0,0423, nên không gọi là tối ưu cho mọi tình huống kiểm tra bảo hộ. Demo dùng ngưỡng đã chốt 0,4104; nếu triển khai ưu tiên tránh bỏ sót, cần xác định recall mục tiêu và kiểm riêng lớp vi phạm trên val của một quy trình mới.

![Precision, recall và F1 theo ngưỡng trên val](runs/wsd_s0/threshold.png)

## 7. Test (một lần)

Đo test **1 lần** với `wsd_s0`, imgsz 640, ngưỡng 0,4104; `runs/TEST_LOG.txt` có một dòng `2026-12-04 05:49:02` theo đồng hồ môi trường chạy. Kết quả: mAP50–95 0,524695, mAP50 0,737286, precision 0,862246, recall 0,673476. mAP50–95 cao hơn val cùng run 0,004740; recall cao hơn val tại ngưỡng khóa khoảng 0,006276, với điểm val trong `threshold.json` đã làm tròn. Chênh lệch có thể do thành phần hai tập khác nhau, chưa có phân tích lớp để xác nhận; không đo baseline trên test để tuyên bố WSD thắng trên test. SHA-256 checkpoint trong đánh giá val/test của `wsd_s0` trùng nhau; không đổi cấu hình hoặc ngưỡng sau khi xem test.

## 8. Hạn chế và bước tiếp

Chỉ ba seed ghép cặp, 30 epoch và một bộ dữ liệu; seed 2 bổ sung sau test, còn val đã dùng chọn kỹ thuật và ngưỡng nên vẫn có nguy cơ chọn theo may rủi. Chưa kiểm độc lập ảnh gần trùng/cùng cảnh; hai ví dụ lỗi đối chiếu nhãn chưa đại diện toàn val. Có thêm 20 giờ GPU: mở nghiên cứu mới với ít nhất 5 seed, kiểm dữ liệu và phân tích recall theo lớp/kích thước trên val. Có thêm 500 ảnh có nhãn: ưu tiên cảnh xa, thiếu sáng, che khuất, lớp vi phạm hiếm; chia theo nguồn và dành test mới độc lập trước khi thử tiếp. AI hỗ trợ hướng dẫn chạy, đọc log và soạn báo cáo; số liệu lấy từ hồ sơ đã chạy, không dùng kết quả minh họa của lab.

## 9. Cách chạy lại

Môi trường đã chạy: Python 3.13.16, PyTorch 2.14.1+cu130, Ultralytics 8.4.226, Tesla T4; metadata ghi `e077e8a-dirty`, chưa xác định nội dung thay đổi lúc chạy. Từ clone sạch, chạy khối Python sau trong Colab T4 sau `pip install -r requirements.txt`; chuẩn bị dữ liệu lại để YAML có đường dẫn đúng trên máy mới. Khối này tái hiện 8 run, so sánh hai seed trước test và ba seed sau phần bonus, giữ lựa chọn `wsd_s0` theo quy trình đã chốt; không chạy lại trên hồ sơ test hiện tại. Không nộp dataset hoặc trọng số, giữ hồ sơ trong `runs/` và kiểm bằng `python verify.py` sau khi báo cáo đã điền.

```python
import subprocess
import sys
from pathlib import Path

def tool(name, *args):
    subprocess.run([sys.executable, f"tools/{name}.py", *map(str, args)], check=True)

tool("prepare_data", "--source", "construction-ppe", "--seed", 0)
data = "data/construction-ppe/data.yaml"
common = [f"data={data}", "model=yolo26n.pt", "epochs=30", "imgsz=640",
          "batch=16", "optimizer=AdamW", "lr0=0.002", "device=0"]
plan = [("base", 0), ("wsd", 0), ("hsv", 0), ("lpft", 0), ("base", 1), ("wsd", 1)]
for config, seed in plan:
    options = {"base": [], "wsd": ["--schedule", "wsd", "--decay", "0.2"],
               "hsv": [], "lpft": ["--lpft", "10", "--freeze-layers", "10"]}[config]
    overrides = ["hsv_v=0.6"] if config == "hsv" else []
    name = f"{config}_s{seed}"
    tool("train", "--name", name, *options, *common, *overrides, f"seed={seed}")
    preview = ["--preview"] if name == "base_s0" else []
    tool("evaluate", f"runs/{name}", "--data", data, *preview)
tool("plots", "runs/base_s0")
tool("plots", "runs/base_s0", "runs/wsd_s0", "runs/hsv_s0", "runs/lpft_s0",
     "--bars", "--out", "runs/val_bars.png")
for metric in ("map50_95", "recall"):
    tool("compare", "--a", "runs/base_s*", "--b", "runs/wsd_s*", "--metric", metric)
tool("calibrate", "runs/wsd_s0")
tool("evaluate", "runs/wsd_s0", "--data", data, "--split", "test", "--final", "--reuse")

# Bonus: bổ sung seed 2 trên val, giữ nguyên kết quả test và ngưỡng.
for metric in ("map50_95", "recall"):
    p = Path(f"runs/compare_base_vs_wsd_val_{metric}.json")
    p.with_name(p.stem + "_2seeds.json").write_bytes(p.read_bytes())
for config in ("base", "wsd"):
    options = ["--schedule", "wsd", "--decay", "0.2"] if config == "wsd" else []
    tool("train", "--name", f"{config}_s2", *options, *common, "seed=2")
    tool("evaluate", f"runs/{config}_s2", "--data", data)
for metric in ("map50_95", "recall"):
    tool("compare", "--a", "runs/base_s*", "--b", "runs/wsd_s*", "--metric", metric)
```
