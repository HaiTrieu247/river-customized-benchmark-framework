# Chạy full run v2

Spec: `docs/superpowers/specs/2026-11-12-full-run-v2-design.md`. Mọi thứ chạy trên một máy, bằng một lệnh.

## 1. Chuẩn bị

- Cài môi trường của repo (`.venv`) và River fork đúng commit.
- Dữ liệu: các luồng thật của `_common.REAL_FOLDS_V2`, gồm Rialto và Sensor (`benchmark/datasets/real/drift_streams.py`).
  Bước đầu của kế hoạch (`label reach of rialto and sensor`) đọc hai luồng này; nếu thiếu dữ liệu nó sẽ báo.
- Các file campaign được sinh từ `conf_pipeline/campaigns/build_v2.py`. Sửa giao thức thì sửa ở đó rồi chạy
  `python -m conf_pipeline.campaigns.build_v2`; test `tests/test_v2_campaign_files.py` kiểm file khớp bộ sinh.

## 2. Xem trước

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json

In 40 bước (11 bước preflight, 22 bước chạy, 7 phép đọc), bước nào đã xong và số job của từng giai đoạn. Không chạy gì.
(Lệnh này ghi các config dẫn xuất vào `conf_pipeline/out/_runall/v2_all/configs/`.)

Số job (12/11/2026): `full_v2` 5 860, cộng sweep 9 207 điểm thiết kế và tối đa khoảng 7 560 incumbent, cộng
1 170 lần chạy lại reference; `e3_mechanism_v2` 7 290; `full_v2_prefix` 1 378; `fidelity_v2_birch_global5/20`
13 mỗi cái (chỉ arm default); `fidelity_v2_hpstream_init2000` 78; `signals_v2` 2 925; sáu ngân sách
`budgets_v2_*` 3 645 mỗi cái; `e8_factorial` 15 120.

Giờ chạy được ước bằng `python -m conf_pipeline.cost --campaign CONFIG --from THƯ_MỤC_ĐÃ_ĐO` sau khi mẫu lặp
lại có số đo trên giao thức v2.

## 3. Chạy

Chạy theo hai lượt, vì timeout phải được đặt từ số đo trước khi các campaign dài bắt đầu.

**Lượt 1: preflight và mẫu lặp lại** (vài chục phút):

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute \
        --only "$(python -c "import json;print(','.join(s['name'] for s in json.load(open('conf_pipeline/campaigns/v2_all.json'))['steps'] if s['name'].startswith(('preflight ','label reach','repeat '))))")"

- Preflight chạy mọi campaign ở dạng thu nhỏ (3 000 điểm, cửa sổ 300, một seed) và đòi mọi job thành công.
  Đã chạy trên máy phát triển ngày 12/11/2026: 11 bước đều qua.
- `repeat check` dừng nếu hai lần chạy của mẫu 12 job không khớp tuyệt đối.
- Sau lượt này: ước giờ bằng `cost`, đặt `timeout_s` trong `build_v2.OPERATIONAL` (đang là 48 giờ, giá trị tạm),
  chạy `python -m conf_pipeline.campaigns.build_v2`, rồi commit. **Từ đây không sửa code nữa** (xem mục 4).

**Lượt 2: toàn bộ**, một lệnh:

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute

Các bước đã xong ở lượt 1 được bỏ qua. Thứ tự còn lại: `full_v2` giai đoạn chạy arm; hai phép đọc trên chính lần
chạy (thứ tự challenger, danh tính cụm); sweep; chạy lại reference; rồi các campaign kèm theo.

- Dừng giữa chừng: chạy lại đúng lệnh trên. Bước và job đã xong được bỏ qua.
- Mỗi giai đoạn in số job theo trạng thái (`ok 5800, timeout 60`). Giai đoạn không có job nào thành công thì
  dừng cả đợt.
- Tiến độ: `--status` (JSON), hoặc `python -m conf_pipeline.campaign --config X.json --stage S --status`.
- Nhật ký các bước: `conf_pipeline/out/_runall/v2_all/runall.jsonl`.

## 4. Hai quy tắc của campaign cần biết trước

- **Job lỗi hoặc quá thời gian không được chạy lại.** Chúng có dòng kết quả, được đếm vào trạng thái, và giai
  đoạn sau vẫn chạy. Campaign không có `--retry-failed`: một timeout là một kết quả của giao thức.
- **Resume đòi cây code không đổi.** `campaign` từ chối chạy tiếp một thư mục khi bất kỳ file `.py` nào dưới
  `benchmark/` hay `conf_pipeline/` đã đổi. Sửa code giữa đợt chạy nghĩa là phải chạy lại thư mục đó từ đầu,
  vì vậy mới có preflight.
- Bước `label reach of rialto and sensor` không chặn: nếu thiếu dữ liệu, nó ghi lỗi và kế hoạch đi tiếp, nhưng
  preflight của `full_v2` không đọc hai luồng này. Kiểm tra log của bước đó trước lượt 2.

## 5. Những gì chưa nằm trong kế hoạch chạy

- Lịch lấy mẫu không phụ thuộc horizon (`lam` cố định): chưa có giá trị `lam` được chốt.
- BIRCH có pha toàn cục chỉ chạy arm default: pha này phân cụm lại ở mỗi lần dự đoán (khoảng 0,25 giây mỗi
  điểm), nên một arm online 20 thành viên không chạy xong trong timeout.
- Audit thứ tự challenger chưa chặn được giai đoạn sweep (lệnh audit chưa có mã thoát nghiêm ngặt).
- Gói phát hành và việc viết lại mục Evidence Locations của supplementary: chưa làm.
- Ngưỡng tương đương 0,05 được truyền cho bước `full_v2 equivalence` như một đối số; nó chưa được ghi vào
  manifest của campaign.

## 6. Các phép đọc ở cuối kế hoạch

Bảy bước cuối của `v2_all.json` chỉ đọc kết quả, không chặn, và chạy lại được:

- `followup survivors`, `lagged-validity`, `equivalence --margin 0.05` trên `full_v2`;
- `readings_v2 replay`: online, phát lại bằng nhãn và static reference trên cùng tập cửa sổ; `shadow_gain` là
  phần phát lại được thêm khi tập ứng viên gồm cả các thành viên đã bị loại;
- `readings_v2 scaling`: mỗi nguồn thật đọc theo ba cách (không scale, thống kê của cửa sổ đầu, scaler theo
  cửa sổ);
- `readings_v2 criterion`: tiêu chí được chọn trên các khối nguồn khác rồi đọc trên khối giữ riêng;
- `readings_v2 factors`: mức tăng online so với frozen ở từng mức của từng yếu tố thiết kế, và trên đối chứng tĩnh.

Bảng kết quả nằm ở `<thư mục kết quả>/report/followup/…` và `…/report/readings_v2/…`.
- Các campaign kèm theo không có static reference riêng: `sweep` chưa nhận prefix scaling và pin, và các so sánh
  của chúng không dùng reference.
