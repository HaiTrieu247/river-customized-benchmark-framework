# Full run v2: giao thức mới cho full run

Ngày 12/11/2026. Nguồn: các quyết định của user trong phiên 12/11 (mục A–E được duyệt lần lượt). Những
chỗ spec tự chốt mà user chưa nói rõ được đánh dấu **[chốt]**; những chỗ cần user xác nhận lúc đọc spec
được đánh dấu **[xác nhận]**.

## 0. Bối cảnh và phạm vi

Bài báo nêu nhiều giới hạn. Phần lớn là do giao thức chọn chứ không phải bản chất của dữ liệu hay phương
pháp, và framework đã có sẵn phần lớn code để gỡ chúng. Chưa có thư mục kết quả nào chạy theo giao thức
hiện tại: `out/full` (20/10) chấm theo dự đoán tuần tự trên toạ độ chưa chuẩn hoá, nên mọi con số của bài
đằng nào cũng phải chờ một full run mới. Việc được chia làm năm phần:

1. **Giao thức full run v2 (spec này).**
2. Code còn thiếu cho E1, E3–E10 (bộ đọc shadow, phân tích E8, chia luồng phát triển, biến thể dải tìm
   kiếm, snapshot giới hạn theo bán kính, đo tài nguyên, gói phát hành).
3. So chéo với MOA hoặc R (E9), cần công cụ ngoài.
4. Các campaign khác trên cùng giao thức (E3, E8, biến thể h/E/C/t0, tiêu chí khác silhouette), dry-run
   và ước chi phí.
5. User chạy trên server; cập nhật kết quả trong bài.

Spec này thuộc phần 1. Sau khi đối chiếu với bản review của giảng viên (mục 11), một số việc của phần 2 và
phần 4 được kéo vào đây vì chúng phải có mặt trong log của chính full run hoặc phải chạy cùng giao thức
(mục 12). Ngoài phạm vi: so chéo với MOA hoặc R (phần 3), snapshot giới hạn theo bán kính, biến thể dải tìm
kiếm, và mọi con số kết quả trong bài.

Code của phần 1 dựng trên trạng thái chưa commit của framework hôm 12/11 (bản sao không scale `*_raw`,
`report --scaling-sensitivity` đọc cả hai chiều).

## 1. Mục tiêu và tiêu chí xong

Mục tiêu: một campaign `full_v2`, cùng các campaign kèm theo, chạy bằng một lệnh trên một máy, giải quyết ba giới hạn "một bản cho mỗi luồng
tổng hợp", "ba seed", "năm nguồn thật", và gỡ các lựa chọn giao thức làm kết quả phụ thuộc điều kiện chạy.

Xong khi:

- `python -m conf_pipeline.campaign --config conf_pipeline/campaigns/full_v2.json` (dry-run) in số job
  theo giai đoạn, nhóm và arm, và `cost --campaign` cho được ước lượng giờ tiến trình.
- Một campaign thu nhỏ cùng cấu trúc (`full_v2_smoke.json`) chạy đủ ba giai đoạn bằng `runall`,
  resume được sau khi bị ngắt, và `report`, `analyze`, `robustness`, `selection --lobo` chạy trên kết quả.
- Toàn bộ test cũ và mới qua.
- `docs/SEED_RULES.md`, `conf_pipeline/README.md` và runbook `docs/FULL_RUN_V2.md` mô tả giao thức mới.
- Phần phương pháp của bài (main và supplementary) khớp với code; kết quả vẫn ẩn; bản có kết quả vẫn
  16 trang; cả hai file build sạch.

## 2. Bảng luồng

**Luồng thật: 13 luồng, 7 khối nguồn.** 11 luồng của `REAL_FOLDS` cộng `rialto` và `sensor` (loader và
cache đã có trong `drift_streams.py`). Mỗi luồng là một khối riêng, trừ bảy biến thể INSECTS chung một
khối. Hai biến thể INSECTS imbalanced của `NATURAL_DRIFT_FOLDS` không được thêm: chưa tải về, và dù có
cũng không tạo khối nguồn mới.

**[chốt]** `FOLDS` giữ nguyên nghĩa "những gì `out/full` đã chạy", vì các bộ đọc và test của bản ghi cũ
dựa vào nó. Thêm hằng mới trong `_common.py`:

- `REAL_FOLDS_V2 = REAL_FOLDS + ("rialto", "sensor")`
- `FOLDS_V2 = REAL_FOLDS_V2 + SYNTH_FOLDS`

`stream_group` đã trả `"real"` cho `rialto` và `sensor` (luồng natural-drift được xếp vào nhóm thật), và
`source_block` cho mỗi luồng một khối riêng; test xác nhận cả hai.

**Bản sao không scale.** `UNSCALED_TWIN_FOLDS` đã gồm một bản `*_raw` cho mỗi khối của
`REAL_FOLDS + NATURAL_DRIFT_FOLDS`. `full_v2` dùng 7 bản thuộc `REAL_FOLDS_V2`: `covtype_raw`,
`kdd99_raw`, `insects_abrupt_balanced_raw`, `electricity_raw`, `shuttle_raw`, `rialto_raw`, `sensor_raw`.

**Luồng tổng hợp: 11 luồng.** 7 luồng của `SYNTH_FOLDS` cộng 4 bản chuẩn hoá `*_std` của nhóm
parameter-drift.

**Thuật toán.** `C.ALGOS + C.IMPL_VARIANTS` như preset `full` hiện nay, với một thay đổi **[user chốt 12/11]**:
`HPStreamStableLabels` thay chỗ của `HPStream` trong danh sách, đúng như supplementary đã viết cho các lần chạy tiếp theo ("The
follow-up reads HPStream through a separately named variant that never reuses a cluster label") và như
`e3_mechanism.json` đang làm. Dưới quy tắc snapshot, hai bản chỉ khác nhau ở điểm tuần tự.

## 3. Seed và bản sinh

### 3.1. Luồng thật

Chính sách `split`: tuner seed 101, 102, 103, 104, 105; model seed 201 cho cả thư mục; calibration seed 0.
Arm cấu hình cố định chạy theo `job_seeds` hiện tại: một lần với thuật toán tất định, một lần cho mỗi model
seed cố định (`[201]`) với CluStream, HPStream, STREAMKMeans. Mọi thuật toán chạy đủ 5 tuner seed, kể cả
CluStream và RepStream.

### 3.2. Luồng tổng hợp: chế độ `per_run`

Trên luồng do generator sinh ra (`C.is_synthetic(fold)`), mỗi lần chạy sinh bản dữ liệu của riêng nó.

- Bản sinh r ∈ {1, …, 10} có tuner seed `100 + r` và data seed `1000 + r`, tức data seed = tuner seed + 900.
- **[chốt]** Mọi arm, kể cả arm cấu hình cố định và thuật toán tất định, chạy một lần cho mỗi bản sinh
  (nhân với số model seed cố định ở thuật toán nhận seed). `job_seeds` nhận thêm một đối số cho biết luồng
  có ở chế độ `per_run` hay không.
- Cột `seed` của mỗi dòng (thứ tự lần chạy trong arm) bằng r, nên mọi arm của cùng bản sinh có cùng khoá
  (thuật toán, luồng, seed, arm) và được ghép cặp như hiện nay.
- Mỗi dòng ghi thêm `data_seed`. Luồng thật ghi `null`.
- Bản `*_std` của bản sinh r là bản sinh r đã chuẩn hoá, khớp từng điểm.
- Model seed vẫn là 201 cho cả thư mục.

**Cấu hình.** Campaign nhận `protocol.data_seed: "per_run"`. Một số nguyên vẫn hợp lệ và giữ nghĩa cũ (một
data seed cho cả thư mục), để đọc và resume các thư mục trước đây. CLI `run` và `sweep` nhận
`--data-seed per_run`. Ở chế độ `per_run`, nhóm luồng tổng hợp phải có tuner seed liên tiếp từ 101; code từ
chối cấu hình khác, kèm thông báo.

**Manifest.** Mã băm nội dung luồng được ghi theo từng cặp (luồng, data seed). Ở chế độ một data seed, cặp
đó chỉ có một data seed như hiện nay.

### 3.3. Ý nghĩa trên luồng tổng hợp

- q̄ là trung bình qua 10 bản sinh.
- Dải nhiễu seed là độ lệch chuẩn qua 10 bản sinh, gồm biến động của dữ liệu và của bộ tune.
- Bootstrap của `robustness` đã rút đơn vị trong nhóm luồng rồi rút seed trong từng cặp. Với seed mang bản
  sinh, phép rút này thành rút luồng rồi rút bản sinh, không cần sửa code. Test xác nhận điều đó (mục 8).

### 3.4. Static reference

**Luồng thật:** giữ quy tắc của `split` hiện nay (`docs/SEED_RULES.md`): sweep chạy trên model seed của lượt
quét, reference được chọn theo trung bình qua các seed đó, lần chạy lại bị từ chối nếu trùng seed đã chọn.

**Luồng tổng hợp:**

- **[chốt]** Sweep chạy trên một bản sinh thứ 11 (bản chọn, data seed 1000), không nằm trong 10 bản đánh giá.
- Các incumbent lấy từ giai đoạn 1 trên 10 bản đánh giá vẫn vào danh sách ứng viên. Chúng được chọn bằng
  silhouette, không dùng nhãn, nên không làm rò nhãn của bản đánh giá.
- Cấu hình có ARI vùng chấm cao nhất trên bản chọn được chạy lại trên cả 10 bản đánh giá, với cùng quy tắc
  seed như mục 3.2.
- `oracle_static.json` ghi data seed của bản chọn.
- Code từ chối mọi lần chạy lại reference trên bản chọn.

## 4. Sửa đổi giao thức

**4.1. Bỏ giới hạn thời gian chạy khỏi mặc định.**

- `run` và `sweep` mặc định `runtime_factor = None`.
- Cờ mới `--runtime-gate` bật lại giới hạn với `--runtime-factor` (mặc định 30), dùng cho biến thể E10.
- `--no-runtime-gate` vẫn được chấp nhận và không làm gì thêm, để các lệnh cũ không gãy.
- Manifest ghi `runtime_gate`.
- Giới hạn bộ nhớ (2 048 MB) và số micro-cluster (10 000) giữ nguyên. Phá hoà vẫn theo `micro_clusters`.

**4.2. Pin được áp đúng giá trị.**

- Lỗi hiện tại: `_make_adapter_factory` (`run.py`) gọi lại `clamp_init_buffers`, nên
  `--pin HPStream.n_samples_init=2000` được ghi là 2000 nhưng mô hình dựng với 1000.
- Sửa: tham số có trong `--pin` được truyền nguyên giá trị vào constructor, không qua `clamp_init_buffers`.
- Cấu hình xuất phát và cấu hình con do bộ tune sinh ra vẫn bị kẹp như hiện nay.
- Dòng kết quả ghi `pinned` (tên và giá trị pin) và `constructor_params` (đối số mô hình thật sự nhận).

**4.3. Chỉ số mới.**

- `lag_ari_all_win`: ARI của snapshot đầu cửa sổ trên mọi cửa sổ có nhãn, kể cả cửa sổ chỉ một lớp.
  - Trên cửa sổ nhiều lớp, giá trị trùng `lag_ari_win`.
  - Trên cửa sổ một lớp, giá trị theo quy ước của `sklearn.metrics.adjusted_rand_score`: 1 khi đầu ra cũng
    chỉ một cụm, 0 khi đầu ra có nhiều cụm.
  - Giá trị được tính bằng hàm ARI framework đang dùng, với các trường hợp đặc biệt đưa về đúng quy ước trên;
    test so với sklearn trên cả hai loại cửa sổ.
- Trung bình trên vùng chấm: `lag_ari_all_win_tail_mean`, `lag_nmi_win_tail_mean`,
  `lag_purity_win_tail_mean`.
- `report` có thêm một mục phân tích độ nhạy, đặt cạnh nhau ba bộ số theo từng nhóm luồng:
  - cách đọc chính;
  - cách đọc tính cả cửa sổ một lớp;
  - cách đọc bằng NMI.
  Mỗi bộ gồm τ trung bình, regret và mức tăng online so với default.

## 5. Cách chạy

### 5.1. Ba giai đoạn

`full_v2.json` khai báo ba giai đoạn; mỗi giai đoạn chỉ bắt đầu khi giai đoạn trước đã đủ job.

1. **`runs`:** các arm `default`, `scaled_default`, `confstream`, `frozen_prefix` trên mọi luồng và seed của
   mục 2–3.
2. **`sweep`:** thiết kế Sobol 32 điểm cùng default của River và các incumbent đọc từ giai đoạn 1.
   - Luồng thật chạy trên model seed của lượt quét.
   - Luồng tổng hợp chạy trên bản chọn.
   - Số điểm giữ như preset `full` (`SWEEP_N_POINTS`).
3. **`oracle`:** chọn static reference theo mục 3.4 và chạy lại.

`campaign.py` hiện chỉ chạy `run`. Nó được mở rộng để biết các giai đoạn: mỗi giai đoạn có inventory riêng,
và `--status` báo tiến độ theo giai đoạn.

### 5.2. Một máy, một lệnh

**[user chốt 12/11]** Toàn bộ phần chạy nằm trên một máy nhiều core và được khởi động bằng đúng một lệnh:

```
PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N
```

- `v2_all.json` liệt kê theo thứ tự mọi bước của mục 12.10: các kiểm tra trước khi khoá, ba giai đoạn của
  `full_v2`, hai phép đọc của mục 12.1, các campaign kèm theo, rồi report và gói phát hành.
- Mỗi bước là một campaign (hoặc một giai đoạn của nó) hay một lệnh phân tích. Bước sau chỉ chạy khi bước
  trước xong và đủ job; bước chặn (mục 12.1) dừng cả đợt khi không đạt.
- Lệnh resume được: chạy lại đúng lệnh đó thì các bước và job đã xong được bỏ qua.
- `--dry-run` in toàn bộ kế hoạch, số job từng bước và ước lượng giờ tiến trình từ `cost`.
- `--status` báo tiến độ từng bước.
- Một job lỗi hoặc quá timeout không dừng đợt chạy: nó được ghi lại, và bước kế tiếp chỉ bị chặn khi bước
  đó khai báo cần đủ job (`require_complete`).

Không còn chia job cho nhiều máy, gộp thư mục hay kiểm tra lặp lại giữa hai máy.

### 5.3. Kiểm tra lặp lại trên cùng máy

Bước đầu của `v2_all.json` chạy mẫu 12 job (CluStream, DBSTREAM, STREAMKMeans × `covtype`, `scale_drift` bản
sinh 1 × default, confstream; tuner seed 101) hai lần vào hai thư mục, rồi `repeat` so mã băm dự đoán và từng
chỉ số theo cửa sổ. Không khớp tuyệt đối thì cả đợt dừng.

### 5.4. Runbook

`docs/FULL_RUN_V2.md` ghi từng bước theo thứ tự:

1. Cài đặt và tải dữ liệu, gồm Rialto và Sensor, kèm lệnh kiểm tra mã băm dữ liệu.
2. Các kiểm tra trước khi khoá (mục 6).
3. Chạy `runall --dry-run` và đọc ước lượng chi phí.
4. Chạy lệnh duy nhất của mục 5.2.
5. Theo dõi bằng `runall --status`; cách resume khi máy dừng.

## 6. Kiểm tra trước khi khoá giao thức

Chạy trước khi ghi `full_v2.json` lần cuối; kết quả ghi vào `docs/FULL_RUN_V2.md`.

1. `label_reach` trên `rialto` và `sensor` ở đúng h, độ dài luồng và chuẩn hoá của giao thức. Nếu luồng nào
   không đạt các ngưỡng mà `label_reach` báo, không tự bỏ luồng đó: báo user.
2. Smoke trên một luồng thật (`covtype`) với đúng h = 1 000, E = 20, C = 10, 30 000 điểm, một tuner seed,
   CluStream và DBSTREAM. Việc này gỡ điều kiện mở "no smoke on a real stream at the campaign's h, E, C"
   trong `campaign.OPEN_CONDITIONS`.
3. Ước lại `operational.timeout_s` khi không dùng gate, từ số đo của bước 2 và `cost --proxy`, ghi kèm nguồn
   (`operational.timeout_source`).

## 7. Đồng bộ bài

Làm sau khi code của mục 2–6 xong. Đối chiếu từng câu với code, sao lưu trước khi sửa. Kết quả vẫn ẩn.

**Bài chính:**

- Tóm tắt: 20 luồng (13 thật, 7 tổng hợp).
- Mục 3.1: q̄ qua run seed trên luồng thật, qua bản sinh trên luồng tổng hợp.
- Mục 3.2: viết lại đoạn static reference cho hai nhóm luồng, nói rõ luồng tổng hợp là kiểm tra ngoài mẫu.
- Mục 3.3: bỏ giới hạn 30 lần runtime khỏi mô tả giao thức.
- Mục 4:
  - Dải nhiễu theo 5 seed hoặc 10 bản sinh.
  - Bootstrap luồng hoặc khối rồi đến seed hoặc bản sinh.
  - Wilcoxon: với 7 khối, p hai phía nhỏ nhất là 2/2⁷ ≈ 0,016.
  - Chọn thuật toán trên sáu khối còn lại, thêm cách chọn scaled-default.
- Mục 5:
  - Thêm Rialto và Sensor kèm trích dẫn, 7 khối, 10 bản sinh.
  - "Runs and provenance" tách bản ghi cũ với giao thức v2: tuner seed 101–105, `split`, không gate,
    manifest, một máy, có kiểm tra lặp lại trước khi chạy.
- Mục 7:
  - Bỏ ba giới hạn đã gỡ: một bản cho mỗi luồng tổng hợp, ba seed, gate phụ thuộc điều kiện chạy.
  - Giữ các giới hạn còn lại.
  - Follow-up: E5, E6 và một phần E10 đã nằm trong giao thức chính.

**Supplementary:**

- Bảng thiết lập giao thức.
- Bảng luồng thật: thêm hai dòng, số liệu lấy từ loader và `label_reach`.
- Mục dải nhiễu và bootstrap; mục Scaling Sensitivity (7 bản không scale); bảng E1–E10.

**Tài liệu tham khảo:** `references.bib` chưa có Rialto và Sensor. Thêm theo nguồn mà loader trong
`drift_streams.py` ghi; nếu loader không ghi nguồn, tra nguồn gốc của bộ dữ liệu trước khi trích dẫn.

**Kiểm tra:** bản có kết quả (đang chứa kết quả cũ) vẫn 16 trang; hai file build sạch, không tham chiếu hỏng,
không thêm dòng tràn lề.

## 8. Test

Mỗi điểm dưới đây có test trong `tests/`.

**Bảng luồng:**

- `FOLDS_V2` gồm 13 luồng thật và 7 luồng tổng hợp.
- `FOLDS` không đổi.
- `stream_group`/`stream_block` của `rialto` và `sensor`.

**Bản sinh:**

- `data_seed = tuner seed + 900` trên luồng sinh; `null` trên luồng thật.
- Hai bản sinh khác nội dung.
- Mọi arm của cùng bản đọc cùng nội dung (mã băm).
- `*_std` của bản r khớp từng điểm với bản r đã chuẩn hoá.
- Ở `per_run`, default của thuật toán tất định chạy đủ 10 lần.
- Cấu hình nhóm tổng hợp không liên tiếp từ 101 bị từ chối.
- Manifest ghi mã băm theo (luồng, data seed).
- Data seed số nguyên vẫn cho kết quả như trước.

**Static reference:**

- Sweep tổng hợp chạy trên data seed 1000.
- Lần chạy lại phủ đủ 10 bản.
- Chạy lại trên bản chọn bị từ chối.

**Bootstrap:** trên một thư mục tổng hợp nhỏ, khoảng tin cậy thay đổi khi đổi nội dung một bản sinh, tức bản
sinh là đơn vị được rút.

**Gate:**

- Mặc định CLI không gate.
- `--runtime-gate` bật lại.
- `--no-runtime-gate` vẫn chạy.

**Pin:** mô hình dựng từ `--pin HPStream.n_samples_init=2000` có thuộc tính 2000; `constructor_params` ghi 2000.

**Chỉ số:**

- `lag_ari_all_win` trùng `lag_ari_win` trên cửa sổ nhiều lớp.
- Trên cửa sổ một lớp, khớp sklearn ở cả trường hợp một cụm và nhiều cụm.
- Các trung bình trên vùng chấm đúng.

**Một lệnh (`runall`):**

- `--dry-run` liệt kê đúng các bước theo thứ tự của kế hoạch và số job mỗi bước.
- Bước sau không chạy khi bước trước thiếu job; bước chặn không đạt thì dừng cả đợt.
- Chạy lại lệnh sau khi bị ngắt không chạy lại job đã xong.
- Job lỗi được ghi lại và không dừng các job khác.
- `repeat` phát hiện một khác biệt cài sẵn giữa hai thư mục.

**Đầu-cuối:** `full_v2_smoke.json` (2 thuật toán, 2 luồng thật, 2 luồng tổng hợp, 2 bản sinh, cửa sổ nhỏ) chạy
đủ ba giai đoạn bằng `runall`, bị ngắt giữa chừng rồi resume, sau đó `report`, `analyze`, `robustness`,
`selection --lobo` chạy trên kết quả.

## 9. Tương thích với bản ghi cũ

- Thư mục cũ (`out/full`, `out/ec_variants`, …) vẫn đọc được. Dòng không có `data_seed` được đọc là một data
  seed cho cả thư mục.
- Notebook không đổi ở phần 1: preset `full` vẫn tái lập `out/full`. `full_v2` chỉ chạy bằng campaign.
- Các campaign `e3_mechanism.json` và `mechanism_pilot.json` không đổi ở phần 1. Phần 4 sẽ chuyển chúng
  sang giao thức v2.

## 10. Rủi ro

- **Chi phí:** ước thô 1 600–1 900 giờ tiến trình cho giai đoạn 1, cộng sweep và khoảng 990 lần chạy lại
  reference trên luồng tổng hợp. Số đúng lấy từ dry-run và `cost --campaign` trước khi chạy.
- **Sensor có 52 lớp và chỉ 4 feature:** ARI theo cửa sổ có thể rất thấp, và runtime của vài thuật toán
  chưa được đo. Mục 6 đo trước. Nếu không đạt thì báo user, không tự bỏ.
- **Không có gate:** một job có thể chạy lâu hơn nhiều so với bản ghi cũ. Timeout được ước lại ở mục 6.3, và
  job quá timeout được ghi là timeout, không tính vào kết quả.
- **Lệch giữa các máy:** nếu kiểm tra ở mục 5.4 không khớp tuyệt đối, phải chạy mọi job trên cùng loại máy,
  hoặc user chấp nhận một mức lệch có ghi lại. Spec không tự chọn.

## 11. Đối chiếu với bản review (10 điểm và phần related work)

Nguồn: `Review - Kiên + Triều - ECML 2027.docx`. "Bài" là bản main và supplementary ngày 12/11.

| # | Điểm review | Đã xử lý bằng gì | Còn thiếu | Xử lý trong spec |
|---|---|---|---|---|
| 1 | ID cụm tuần tự có tạo thành phân hoạch có nghĩa không | Giao thức chấm và chọn trên snapshot của một trạng thái mô hình (main 3.1, Algorithm 1). Điểm tuần tự `q_seq` được định nghĩa và báo riêng. Audit trên 6 luồng có sự kiện biết trước (E1). | Chưa đo trên luồng thật với cấu hình đã tune. | Mục 12.1 |
| 2 | Khởi tạo challenger, thời điểm vào cuộc, ranh giới sau freeze | Algorithm 1 chạy được, đoạn "Warm start of a challenger", vùng chấm t ≥ 22, unit test `test_challenger_timing.py`, audit log `followup post-freeze`. | Audit log mới chỉ chạy trên bản ghi cũ. | Mục 12.1 |
| 3 | Tách đổi tham số, làm mới mô hình và chọn tiếp | Đủ arm và campaign `e3_mechanism.json` (frozen single, frozen ensemble, portfolio renewal, random, evolutionary, budget-matched), rẽ nhánh từ cùng prefix. | Chưa chạy; campaign còn ở giao thức cũ. | Mục 12.2 |
| 4 | Feature scaling và tiêu chí chọn | Mọi luồng chuẩn hoá bằng `StandardScaler(window)`; bản không scale của 7 nguồn thật; bản scale của 4 luồng drift; arm `scaled_default` vào full run; mục S7 lập luận lựa chọn scaler; supplementary nêu cách xử lý feature hằng và việc không có feature phân loại. | Chưa có so sánh với scaling khớp trên prefix rồi giữ cố định; tiêu chí khác silhouette chưa chạy và chưa có cách chia luồng phát triển. | Mục 12.3 |
| 5 | Kết quả chọn thuật toán: comparator và estimand | Regret đặt cạnh chọn ngẫu nhiên (tóm tắt, Bảng 2, mục 6.1); tỉ trọng 46% của Shuttle; Δ_b trên khối nguồn giữ riêng với các cách chọn default, frozen, online, ngẫu nhiên, toàn cục. | Cách chọn scaled-default chưa chạy; chỉ 5 khối. | Mục 2 (7 khối), mục 5.1 (arm `scaled_default`) |
| 6 | Bất định thống kê và phụ thuộc | Khoảng bootstrap ghép cặp theo luồng và theo khối; INSECTS là một họ; leave-one-source-out; công thức dải nhiễu; không coi cửa sổ là quan sát độc lập. | Ba seed, một bản sinh, 5 khối; chưa có kiểm định tương đương với ngưỡng khai báo trước. | Mục 3 (5 seed, 10 bản sinh), mục 2 (7 khối), mục 12.4 |
| 7 | Phép phát lại: cùng tập cửa sổ, survivor, shadow, silhouette có dự đoán ARI kế tiếp không | `followup survivors` và `followup lagged-validity` có code và đã chạy trên bản ghi cũ; `--shadow-size` ghi log shadow. | Static reference chưa được tính lại trên đúng tập cửa sổ chẩn đoán; chưa có bộ đọc shadow; chưa phân tích theo giai đoạn drift, tuổi mô hình, số cụm. | Mục 12.5 |
| 8 | Giao thức tổng hợp rộng hơn | `param_drift.py` có thiết kế factorial (96 luồng, nửa phân số 48), đối chứng tĩnh, biến thể giữ ID của `k_drift`/`mixed_drift`; `followup recovery` có delay, loss, censoring; `--lam` cho lịch không phụ thuộc horizon. | Chưa có campaign và phân tích theo yếu tố; chưa chạy. | Mục 12.6 |
| 9 | Độ trung thực của cài đặt | Bảng audit từng cài đặt (S8), `fidelity.py`, so với Birch của sklearn kể cả pha toàn cục, `DenStreamPatchedFast` thay chỗ DenStream, trích dẫn Going Offline. | Lỗi pin HPStream; pha toàn cục BIRCH và khởi tạo HPStream chưa chạy trên giao thức; chưa so với MOA hay R. | Mục 4.2, mục 12.7; MOA/R ở phần 3 |
| 10 | Tài nguyên và tái lập | Giao thức không gate, phá hoà tất định, manifest, `repeat.py`, `peak_rss_mb`, tách thời gian theo thành phần, Figure 1 dựng lại từ log. | Thiếu thời gian học và đoán tách riêng, bộ nhớ cộng của ensemble, đường chất lượng theo chi phí, gói phát hành bất biến. | Mục 4.1, 5.4, mục 12.8 |
| 11 | Định vị so với công trình gần đây | Related Work đã trích confStream, nghiên cứu thực nghiệm 2023, MOStream, Going Offline và survey đánh giá 2025. | Không. | Không cần |

## 12. Bổ sung từ review

Mỗi mục dưới đây thêm vào phần 1. Chúng dùng chung giao thức của mục 2–5 (chuẩn hoá, seed `split`, không gate,
snapshot), nên kết quả đặt cạnh full run được.

### 12.1. Điểm 1 và 2: đọc lại trên chính full run

- `full_v2` chạy với `--snapshot-eval` (mặc định), nên mỗi lần chạy có cả điểm snapshot và điểm tuần tự.
- Sau giai đoạn 1, hai lệnh chạy trên thư mục kết quả và là một bước của `v2_all.json`:
  - `identity_audit --read-run`: theo từng thuật toán và luồng, chênh lệch giữa điểm tuần tự và điểm snapshot
    của incumbent đã tune. Đây là phần "luồng thật, cấu hình đã tune" mà E1 còn thiếu.
  - `followup post-freeze`: 17 phép kiểm thứ tự challenger trên log của mọi lần chạy.
- Số vi phạm khác 0 ở phép kiểm thứ hai chặn giai đoạn 2.

### 12.2. Điểm 3: campaign cơ chế trên giao thức v2

- Tạo `e3_mechanism_v2.json` từ `e3_mechanism.json`, giữ sáu arm và hai nhóm thuật toán.
- Thay đổi: luồng thật thêm `rialto` và `sensor`; mọi thuật toán, kể cả CluStream và RepStream, chạy đủ seed
  như `full_v2`: tuner seed 101–105 trên luồng thật, 10 bản sinh trên luồng tổng hợp **[user chốt: không cắt giảm]**.
- Bốn contrast mà review nêu đã có trong `report --contrasts`, kèm chi phí sau freeze (`costs.csv`).
- Mọi thứ chạy trên một máy, nên điều kiện mở về lặp lại giữa hai máy không còn áp dụng.

### 12.3. Điểm 4: scaling khớp trên prefix và tiêu chí chọn

**Scaling khớp trên prefix.** `--prefix-scaling standard` đã có (chuẩn hoá bằng trung bình và độ lệch chuẩn của
cửa sổ đầu rồi giữ cố định), và là một giao thức riêng cho cả thư mục. Tạo `full_v2_prefix.json`:

- cả 13 luồng thật;
- cùng arm và seed với `full_v2`, `stream_scaling: none`, `prefix_scaling: standard`.

`report --scaling-sensitivity` nhận thêm thư mục này và đặt ba cách đọc cạnh nhau: không scale, khớp trên
prefix, chuẩn hoá theo cửa sổ. Đây là đủ ba dòng của bảng mà review yêu cầu (dòng "scale-calibrated heuristic"
là arm `scaled_default`).

**Tiêu chí chọn.** Tạo `signals_v2.json` chạy các arm `confstream_<signal>` có sẵn trên 13 luồng thật. Cách chọn
tiêu chí **[chốt]**: giữ riêng từng khối nguồn, chọn tiêu chí có ARI vùng chấm trung bình cao nhất trên sáu
khối còn lại, rồi đọc tiêu chí đó trên khối bị giữ riêng. Cách này dùng lại cơ chế của `selection --lobo`, với
"tiêu chí" ở chỗ của "thuật toán", nên không tiêu chí nào được chọn bằng chính ARI của luồng nó được đánh giá.

### 12.4. Điểm 6: kiểm định tương đương

- `robustness` có thêm kiểm định tương đương (hai kiểm định một phía) cho mỗi contrast ghép cặp, theo đơn vị
  khối nguồn và theo luồng.
- Ngưỡng 0,05 ARI được ghi trong `protocol.equivalence_margin` của campaign trước khi chạy và vào manifest;
  `robustness` từ chối ngưỡng khác với manifest.
- Bảng thắng/hoà/thua theo dải nhiễu vẫn được báo, và được ghi rõ là mô tả dao động giữa các seed.

### 12.5. Điểm 7: phép phát lại

- Giai đoạn 3 ghi điểm theo từng cửa sổ của static reference (đã có trong `windows.jsonl`). `followup replay`
  tính lại online, phát lại và reference trên cùng cặp (thuật toán, luồng), cùng cửa sổ, cùng trọng số; nó từ
  chối khi ba đại lượng không cùng tập cửa sổ. Bảng kết quả ghi số cửa sổ và số cặp bị loại cùng lý do.
- `followup survivors` chạy trên thư mục kết quả: tỉ lệ thành viên và cửa sổ bị loại khỏi phát lại, và việc một
  thành viên có sẵn hay không được quyết định trước hay trong cửa sổ kế tiếp.
- Shadow: arm `confstream` của `full_v2` chạy với `--shadow-size 10` ở mọi tuner seed và mọi bản sinh.
  Shadow không tác động ngược vào bộ tune (test hiện có). Viết bộ đọc shadow: phát lại trên tập ứng viên gồm
  cả thành viên đã bị loại.
- `followup lagged-validity` thêm các lát cắt: trước và sau điểm drift biết trước, tuổi mô hình, số cụm, tỉ lệ
  điểm nhiễu.

### 12.6. Điểm 8: campaign tổng hợp

- Tạo `e8_factorial.json`: nửa phân số 48 luồng, 4 luồng `fd_stationary_*`, `stationary_k4`, `stationary_k10` và
  hai biến thể giữ ID của `k_drift`/`mixed_drift`.
- Đủ danh sách thuật toán của `full_v2`, arm default, confstream, frozen_prefix; chế độ `per_run` với 10 bản sinh.
- Một nhóm thứ hai chạy confstream với `lam` cố định (lịch không phụ thuộc horizon) trên các luồng có thay
  đổi muộn.
- Viết phân tích theo yếu tố: hiệu ứng trung bình của loại drift, cơ chế, độ khó và thời điểm lên mức tăng
  online so với frozen, kèm khoảng tin cậy theo bản sinh. Trên đối chứng tĩnh: số lần đổi incumbent và mức
  giảm chất lượng so với frozen.
- `followup recovery` báo delay và loss với các quy ước đã định nghĩa (phục hồi tức thì, cửa sổ chứa ranh giới,
  sự kiện bị cắt).

### 12.7. Điểm 9: các lần chạy độ trung thực trên giao thức

Tạo `fidelity_v2.json` trên 13 luồng thật, arm default và confstream, tuner seed 101–105:

- BIRCH với pha toàn cục bật, so với BIRCH lá: pin `n_macro_clusters` ở hai giá trị cố định 5 và 20
  **[chốt]**. Số lớp thật của luồng không được dùng để đặt giá trị này.
- HPStream với `n_samples_init=2000` (cần sửa lỗi ở mục 4.2) so với 1 000.
- `DenStreamPatchedFast` so với DenStream đã nằm trong `full_v2`.

So chéo với MOA hoặc R vẫn thuộc phần 3.

### 12.8. Điểm 10: tài nguyên và gói phát hành

**Ghi thêm trong mỗi lần chạy** (phải có trước full run, vì không dựng lại được từ log):

- thời gian học và thời gian đoán tách riêng, theo cửa sổ;
- tổng bộ nhớ ước lượng của mọi thành viên ensemble theo cửa sổ, và giá trị đỉnh của tổng đó.

**Đường chất lượng theo chi phí.** Tạo `budgets_v2.json` từ `variants.EC_GRID` (các cặp E, C) trên cả 20 luồng của
`FOLDS_V2`, với seed như `full_v2`. `report` vẽ ARI vùng chấm theo giờ tiến trình cho từng ngân sách, đặt cạnh
frozen_prefix và frozen_prefix_matched.

**Gói phát hành.** `campaign --release OUT --into BUNDLE` ghi: manifest, package lock, mã băm dữ liệu, mọi file
campaign và file phân công, kết quả kiểm tra lặp lại, các bảng `runs.jsonl`/`windows.jsonl`, và một file lệnh
dựng lại từng bảng và hình của bài. Mục Evidence Locations của supplementary được viết lại theo đường dẫn
trong gói này.

### 12.9. Test và tiêu chí xong bổ sung

- Mỗi campaign mới có dry-run và một bản thu nhỏ chạy được trong test.
- `report --scaling-sensitivity` đọc ba thư mục và báo đúng ba cách đọc trên dữ liệu dựng sẵn.
- Chọn tiêu chí theo khối giữ riêng không bao giờ đọc ARI của khối được đánh giá.
- Kiểm định tương đương khớp một ví dụ tính tay; ngưỡng khác manifest bị từ chối.
- `followup replay` từ chối khi ba đại lượng khác tập cửa sổ.
- Bộ đọc shadow dùng đúng các dòng trong `shadow/`.
- Phân tích theo yếu tố trả đúng hiệu ứng cài sẵn trên dữ liệu dựng.
- Thời gian học cộng thời gian đoán không vượt thời gian mô hình của cửa sổ; tổng bộ nhớ bằng tổng các thành viên.
- Gói phát hành chứa đủ các thành phần liệt kê, và mã băm trong gói khớp manifest.

### 12.10. Thứ tự chạy

1. Kiểm tra trước khi khoá (mục 6) và kiểm tra lặp lại trên cùng máy (mục 5.3).
2. `full_v2` giai đoạn 1, rồi hai phép đọc của mục 12.1.
3. `full_v2` giai đoạn 2 và 3.
4. `e3_mechanism_v2`, `full_v2_prefix`, `fidelity_v2`.
5. `signals_v2`, `budgets_v2`, `e8_factorial`.
6. Report, gói phát hành, rồi cập nhật kết quả trong bài.

## 13. Chi phí khi không cắt giảm

User chốt 12/11: mọi campaign giữ đủ seed, đủ bản sinh và đủ độ dài luồng như `full_v2`. Hệ quả lớn nhất là
`e8_factorial`: 54 luồng × 10 bản sinh × 9 thuật toán × 3 arm ≈ 14 600 lần chạy, nhiều hơn cả `full_v2`.
`runall --dry-run` phải in ước lượng giờ tiến trình của từng bước trước khi chạy thật, để user biết máy cần
chạy bao lâu.
