# Các thay đổi pipeline trước khi khoá code (ECML 2027)

Ngày 19/11/2026. Nguồn: `docs/ECML2027_WEAKNESSES_AND_PLAN.md` (gói việc 1, 2, 4 và mục 6.1) và một lượt
đọc code chỉ để lập kế hoạch (không sửa file nào). Tài liệu này là bản thiết kế chung; mỗi kế hoạch thực hiện
trong `docs/superpowers/plans/2026-11-19-prelock-plan-*.md` bám vào một phần của nó. Chỗ đánh dấu
**[xác nhận]** là quyết định của tác giả; code chỉ phơi tham số và ghi giá trị vào manifest.

## 0. Ràng buộc chung

- Không sửa cây `river/` (`AGENTS.md`).
- File campaign được sinh từ `conf_pipeline/campaigns/build_v2.py`, không sửa tay;
  `tests/test_v2_campaign_files.py` kiểm file trên đĩa khớp bộ sinh.
- Job lỗi hoặc quá thời gian không chạy lại; campaign từ chối resume khi bất kỳ file `.py` nào dưới
  `benchmark/` hay `conf_pipeline/` đổi. Mọi thứ dưới đây phải xong trước commit khoá.
- Giá trị là quyết định nghiên cứu thì là tham số, mặc định ghi rõ là giá trị tạm, và được ghi vào manifest.
- Mỗi thay đổi có test; chạy bằng `PYTHONHASHSEED=0 .venv/bin/python -m pytest`.
- Commit chỉ khi tác giả bảo.

## 1. Những điều lượt đọc code phát hiện

1. Chỉ một phép đọc của `full_v2` chặn kế hoạch: `challenger timing audit`. `partition identity on the run`
   không chặn.
2. Cả 20 bước đọc và báo cáo hiện đứng sau campaign cuối cùng. Nếu các campaign ngân sách bị cắt giữa chừng
   thì chưa phép đọc nào chạy.
3. `release.RESULT_FILES` không chép `label_reach.jsonl`. `protocol.equivalence_margin` có trong manifest
   nhưng không bộ đọc nào kiểm nó.
4. Phép kiểm đổi dấu chính xác hai phía không thể cho p nhỏ hơn 2/2ⁿ: 0,0156 với 7 khối, 0,125 với 4 luồng
   drift tham số, 0,25 với 3 luồng tổng hợp khác. Ở mức luồng, hai nhóm tổng hợp không bao giờ bác bỏ được.
5. `manifest.build` chỉ cho một `lam` cho mỗi thư mục kết quả, nên nhóm chạy với λ = 0,05 cần thư mục riêng.
6. `lam = 0.05` là mặc định của `EnsembleConfig`; giao thức thay nó bằng `C.lambda_for`
   (1/round(`half_life_frac` × số cửa sổ): 0,1 với 100 cửa sổ, 0,25 trên Electricity, 0,5 trên INSECTS
   gradual). Độ rộng lấy mẫu co theo từng thế hệ con, không theo cửa sổ.
7. `selection.LOBO_PRIMARY` là cách chọn theo scaled default; bài chính viết theo default.
8. Sáu luồng tĩnh của `e8_factorial` (`fd_stationary_*`, `stationary_k4`, `stationary_k10`) thuộc nhóm
   `other_synth` nên được chuẩn hoá theo cửa sổ, trong khi 48 luồng drift sinh đồng bộ với chúng thuộc nhóm
   `param_drift` và giữ toạ độ gốc (`C.stream_scaling_of`). Đối chứng tĩnh vì thế khác luồng drift cả ở tiền xử
   lý. **[xác nhận]** quy tắc scaling cho các đối chứng; nếu đổi thì thuộc việc N.
9. Các thủ tục cơ chế không rẽ nhánh từ một trạng thái đã lưu: mỗi thủ tục chạy lại đoạn đầu, và việc chúng
   trùng nhau tới hết cửa sổ 20 được kiểm trên log bằng mã băm dự đoán (`followup prefix-identity`). Bài phải
   viết đúng như vậy (đã sửa trong bản thảo).
10. Phép tách seed của `selection` vẫn mặc định seed 1 so với 2–3; với seed 101–105 và 10 bản sinh của v2 thì
    phép tách này chưa được định nghĩa. Gộp vào việc F hoặc bỏ phép đọc đó.

## 2. Các việc

Cỡ: S dưới nửa ngày, M khoảng một ngày, L vài ngày (ước cho người làm).

| Việc | Nội dung | File chính | Hệ quả lên số job hoặc số bước | Cỡ |
|---|---|---|---|---|
| A | Đổi thứ tự: `full_v2`, `e3_mechanism_v2`, `e8_factorial`, `freeze_v2_k*`, `full_v2_prefix`, `signals_v2`, `fidelity_v2_*`, rồi năm `budgets_v2_*`. Mỗi phép đọc được đặt ngay sau campaign cuối cùng mà nó đọc. Thêm trường `phase` và `runall --phase prelock`. Bảng chất lượng theo chi phí ghi thêm `workers`, `cpu_model` và cờ `comparable`, vì e3 và các ngân sách sẽ chạy cách nhau nhiều tuần. | `build_v2.plan()`, `runall.py`, `readings_v2.budget_table` | 57 bước thành khoảng 74 khi đủ mọi việc | S |
| B | Mốc k-means theo cửa sổ cho cả 13 luồng thật, ghi vào `conf_pipeline/out/full_v2` (nơi `robustness` tìm), theo h, giới hạn điểm và scaling của giao thức. Thêm file vào `release.RESULT_FILES`. `robustness.reach_table` đang mặc định vùng chấm từ 20, v2 là 22. Phép đọc `sources`: theo khối nguồn, mốc trung bình, cờ vượt ngưỡng, số nguồn đạt. | `build_v2.plan()`, `label_reach.py`, `release.py`, `readings_declared.py` | 1 bước thay 1 bước | S |
| C | File khai báo phân tích `campaigns/declared_v2.json` do `build_v2` sinh; mỗi campaign ghi `declared_analysis: {file, sha256}`; resume bị từ chối khi nó đổi. Module `declared.py` (nạp, kiểm mã băm với manifest, từ chối giá trị khác khai báo) và `inference.py` (đổi dấu chính xác, khoảng t, sai số chuẩn). Phép đọc `primary`: các so sánh chính ở mức khối, Holm trong từng họ, in mọi giá trị theo khối. | `build_v2.py`, `campaign.check_resume`, `declared.py`, `inference.py`, `readings_declared.py` | mọi file campaign đổi mã băm; thêm 1 bước | M |
| D | Điểm chuẩn hoá trong khối nguồn, (Q − Q ngẫu nhiên)/(Q tốt nhất − Q ngẫu nhiên). Dùng cho phép đọc tương đương (`--scale absolute|normalised`, `--relative-margin`) và cho chọn thuật toán trên nguồn giữ riêng (`--lobo-score`, `--lobo-comparator`); in thuật toán được chọn ở từng lần gập. | `analysis_support.py`, `followup.py`, `selection.py` | không | M |
| E | Quy tắc dư địa cho các so sánh cơ chế: thêm tập con `headroom` cạnh `all` và bảng `headroom_pairs`; cờ `--headroom-gap`, `--headroom-ceiling`, kiểm với file khai báo. Rủi ro: bộ lọc đặt điều kiện trên chính tổng mà các so sánh cộng lại; cần thêm lựa chọn lọc trên một phần seed và đọc trên phần còn lại. | `report.contrast_tables`, `report.write_contrasts` | không | S |
| F | Mức trần cho τ: τ giữa hai nửa seed trong cùng một chế độ, theo luồng. Ô chỉ có một lần chạy ghi "no replicate". | `robustness.py` | không | S |
| G | Hiệu ghép cặp theo seed kèm sai số chuẩn (`se`, `n_replicates`, `replicate_status`); dải nhiễu giữ làm cột phụ. Hiệu ứng theo thuật toán và phép bỏ lần lượt từng thuật toán. | `analysis_support.aggregate_contrast`, `analyze.py`, `followup.py`, `readings_v2.py` | không | M |
| H | Static reference chọn trên các khối 5 cửa sổ xen kẽ và đọc trên phần còn lại; biến thể không có ứng viên lấy từ tune liên tục. Luồng có vùng chấm quá ngắn được đếm và loại. | `robustness.py`, `readings_declared.py` | thêm 1 bước | S–M |
| I | Bộ đọc cho ba thư mục `fidelity_v2_*` (`readings_v2 variant --base --variant --differs-in`), dùng lại cho L và M. `lag_ari_all_win` vào `report`. | `readings_v2.py`, `report.py`, `analysis_support.METRICS` | thêm 3 bước | S–M |
| J | Các nhánh cơ chế trên một phần luồng nhân tố: cho phép mỗi nhóm của campaign có danh sách `arms` riêng; nhóm thứ hai trong `e8_factorial`. Thêm `frozen_reinit` vào `e3_mechanism_v2` chỉ là đổi cấu hình. Campaign thăm dò dư địa `headroom_probe_v2` chạy trên bản chọn (data seed 1000) nên không nhìn bản đánh giá nào. | `campaign.run_argv`, `campaign.check_config`, `build_v2.py` | ví dụ abrupt × 4 cơ chế × {overlap, noise} + 2 đối chứng: +2 700 job; `frozen_reinit`: +1 215 | M |
| K | Bộ giữ lại 5 và 10 mô hình: thêm `frozen_ensemble`, `portfolio_renewal` vào hai ngân sách `ec5_2`, `ec10_5`. | `build_v2.plan()`, `readings_v2.BUDGET_ARMS` | +4 860 job | S |
| L | Nhóm chạy với λ = 0,05: campaign `lam_v2` (thư mục riêng), đọc bằng bộ đọc của I so với nhánh tune liên tục của `e8_factorial`. | `build_v2.py`, `run.py` (ghi `lam_rule`) | 24 luồng có thay đổi muộn: +2 160 job | S |
| M | Mô hình con thừa kế trạng thái: `benchmark/tuning/inherit.py`, `EnsembleConfig.child_init`, nhánh `confstream_inherit`. Làm thử hai ngày trước khi quyết định. | `benchmark/tuning/`, `run.py`, `_common.py`, `manifest.py` | 3 thuật toán, 7 nguồn thật, 4 luồng drift: +225 job | L |
| N | Sửa trước khi khoá: `campaign.OPEN_CONDITIONS` thành bảng id và lời, thêm khoá `closed_conditions` trong cấu hình; bước chặn `data_check` nạp và băm cả 13 luồng thật; campaign thăm dò timeout cho CluStream trên KDD99. | `campaign.py`, `data_check.py`, `build_v2.py` | thêm 2–3 bước đầu kế hoạch | S–M |
| O | Nhân bản cha (ZPR): `freeze_mode="clone"`, thủ tục `clone_after_prefix` trong `e3_mechanism_v2` và nhóm cơ chế của `e8_factorial`; chuỗi P → K → R → ZPR → T; so sánh chính thứ hai thành T − ZPR; bộ đọc chuỗi trong `report --contrasts` và lệnh `readings_v2 diversity` | `confstream.py`, `_common.py`, `report.py`, `readings_v2.py`, `build_v2.py` | +2 115 job; bốn bước độ đa dạng (trên e3 và e8, mỗi thư mục một bước thật và một bước chạy thử) | M |
| P | Ba nhánh cơ chế dưới scaler cố định: `frozen_reinit`, `frozen_ensemble`, `portfolio_renewal` trong `full_v2_prefix`; campaign vào `CONTRAST_CAMPAIGNS`; phép kiểm đoạn đầu so thêm `s` và scaler đã khớp | `build_v2.py`, `run.py`, `followup.py` | +1 755 job; sáu bước (so sánh, kiểm đoạn đầu và độ đa dạng trên `full_v2_prefix`, mỗi phép một bước thật và một bước chạy thử) | S |
| Q | Tham số quên của SOStream (`fading_factor`, `log` trong [0,001; 0,1], khoảng của DBSTREAM) và CluStream (`time_window`, `log_int` trong [100; 1 000], cận trên dừng ở mặc định của River vì vượt quá nó chi phí tăng một bậc) vào không gian tìm kiếm, để mọi bản cài có cơ chế quên đều được tìm đúng một tham số quên | `spaces.py` | không đổi số job hay số bước; đổi cấu hình được lấy mẫu của SOStream và CluStream ở mọi campaign | S |

Tất cả các lựa chọn cộng lại thêm khoảng 11 160 job. Tổng công ước 15 ngày người, cộng 2 ngày tích hợp và
một lượt chạy thử trước khi khoá; riêng M chiếm 4–5 ngày.

### Việc M: mức khả thi theo từng thuật toán (đọc code, chưa chạy)

| Mức | Thuật toán | Ghi chú |
|---|---|---|
| Chính xác | SOStream, DBSTREAM | Tham số được đọc tại lúc dùng; DBSTREAM cần xả các lần giảm trọng số còn treo trước khi đổi `fading_factor`. |
| Cần cẩn thận | DenStream, HPStreamStableLabels, CluStream, BIRCH | DenStream: tính lại `_time_period`, đặt lại `decaying_factor` của từng micro-cluster, bỏ cache của bản vá; `n_samples_init` vô tác dụng sau khởi tạo. CluStream: `max_micro_clusters` không đổi được sau khởi tạo. BIRCH: đổi `threshold` hay `branching_factor` phải chèn lại các lá, và các lần gộp không hoàn tác được. |
| Không làm được nếu không đặt quy tắc mới | STREAMKMeans, RepStream | `n_clusters` và `k` gắn vào cấu trúc lúc dựng. |

### Rủi ro của việc J

Trong nửa phân số 48 luồng, bất kỳ tập con nào chọn theo mức của yếu tố cũng làm lẫn yếu tố thời điểm với các
yếu tố khác. Ở ví dụ trên, location và density rơi vào thay đổi sớm, scale và count rơi vào thay đổi muộn.
Chọn tập con phải tính tới điều này.

## 3. Các lô (không đụng chung file)

| Lô | Việc | File |
|---|---|---|
| 1. Lõi thống kê | C; phần lõi của D và G; phép đọc của B và H | `inference.py`, `declared.py`, `readings_declared.py`, `analysis_support.py` |
| 2. Báo cáo | E, G, I | `report.py`, `analyze.py` |
| 3. Chọn thuật toán và tương đương | D | `selection.py`, `followup.py` |
| 4. Robustness | F, H | `robustness.py` |
| 5. Bộ đọc ghép thư mục | I, K, B | `readings_v2.py`, `label_reach.py`, `release.py` |
| 6. Máy chạy | N, phần lược đồ của J, A | `campaign.py`, `runall.py`, `data_check.py` |
| 7. Bộ tune | M, L | `benchmark/tuning/`, `run.py`, `_common.py`, `manifest.py` |
| 8. Tích hợp (một người, sau cùng) | mọi thay đổi của bộ sinh | `build_v2.py`, các file JSON sinh ra, `tests/test_v2_campaign_files.py`, `docs/FULL_RUN_V2.md` |

Chữ ký hàm của lô 1 phải chốt trước; lô 2 đến 7 sau đó làm song song được; rồi chạy thử, các campaign thăm
dò, chốt ngưỡng, khoá.

## 4. Các kế hoạch thực hiện

Mỗi kế hoạch được viết khi kế hoạch trước nó xong, vì nó dựa vào tên hàm mà kế hoạch trước chốt.

| # | Kế hoạch | Việc | Phụ thuộc |
|---|---|---|---|
| 1 | Lõi suy luận và file khai báo phân tích (đã thực hiện 19/11, commit `e01d8b8`) | C | – |
| 2 | Mốc k-means, điểm chuẩn hoá, sai số chuẩn ghép cặp. Task đầu sửa câu ghi chú nói quá của `readings_declared.notes_for` (xem phần "Sửa sau lượt rà toàn bộ" của kế hoạch 1). Đã viết 19/11 (`docs/superpowers/plans/2026-11-19-prelock-plan-2-anchor-normalised-se.md`, bảy task), đã thực hiện 20/11 (chưa commit): mỗi task một lượt rà, một lượt rà toàn bộ, một lượt sửa F1–F8 và một lượt rà lại; kế hoạch chạy 63 bước. Phần còn treo ghi ở cuối file kế hoạch 2. | B, D, G | 1 |
| 3 | Thuật toán trên thư mục v2, dư địa, mức trần của τ. Đã viết 20/11 (`docs/superpowers/plans/2026-11-20-prelock-plan-3-v2-algorithms-headroom-tau.md`, năm task), đã thực hiện 20/11 và vào repo ở commit `c141be6`: mỗi task một lượt rà, một lượt rà toàn bộ, một lượt sửa F1–F5 và một lượt rà lại; kế hoạch chạy 64 bước. Những chỗ code đi khác câu chữ của kế hoạch và phần còn treo ghi ở cuối file kế hoạch 3. Task 1 sửa ba chỗ chữ trong file `.py` mà lượt rà lại của kế hoạch 2 để lại. Task 2 thực hiện quyết định của tác giả ngày 20/11: trên thư mục v2 các bộ đọc cũ đọc `HPStreamStableLabels` ở chỗ của HPStream (một biến thể nhãn chỉ bị loại khi thuật toán gốc cũng có mặt). Task 3 là việc E (giá trị tạm của cách tách lần lặp là `cross`: mỗi nửa lọc cho nửa kia rồi gộp), task 4 là việc F. Task 5 thực hiện quyết định thứ hai của tác giả ngày 20/11: bảng và báo cáo in `HPStream`. | E, F | 1 |
| 3b | Static reference chọn và đọc trên các khối cửa sổ xen kẽ; bộ đọc ghép thư mục biến thể với thư mục gốc và `lag_ari_all_win` trong báo cáo. Tách khỏi kế hoạch 3 vì cần đọc kỹ cách sweep của v2 chạy theo từng bản sinh và cách một giá trị ghim đi vào `runs.jsonl`. Lượt rà của kế hoạch 3 chuyển sang đây hai việc: (a) trên thư mục có cả `HPStream` lẫn `HPStreamStableLabels` (chỉ gặp khi ghép thư mục biến thể với thư mục gốc), vài bộ đọc tính tập thuật toán bị loại trên những bảng đã lọc khác nhau (`robustness.load_inputs`, `seedless_pairs`, `selection.load_windows` so với `seed_values`, `followup.survivor_summary`, `feasibility_summary`), cần tính một lần từ toàn bộ dòng chạy của thư mục rồi truyền xuống; (b) nếu tác giả chọn, bản không chệch của cách tách `cross` cho quy tắc dư địa: tổng hợp riêng từng chiều (nửa này lọc, nửa kia đọc) rồi lấy trung bình hai chiều, thay cho việc gộp các dòng như hiện nay. Đã viết và thực hiện 20/11 (`docs/superpowers/plans/2026-11-20-prelock-plan-3b-reference-variants-crossfit.md`, bốn task; chưa commit): mỗi task một lượt rà, ba task có một vòng sửa, rồi một lượt rà toàn bộ, một lượt sửa và một lượt rà lại; cả bộ test 2 524 qua. Phép đọc static reference có bốn cách dựng (thêm `current_on_reporting_blocks`). Phần còn treo ghi ở cuối file kế hoạch 3b. Bốn task: cách đọc tập con dư địa theo hai chiều (`crossfit`, tác giả đồng ý 20/11) làm giá trị khai báo; static reference chọn và đọc trên các khối cửa sổ xen kẽ (phép đọc `readings_declared reference`, khoá khai báo `static_reference`); bộ đọc `readings_v2 variant` cho ba thư mục `fidelity_v2_*`; bảng ARI trên mọi cửa sổ có nhãn trong `report`. Kế hoạch chạy thành 70 bước. Việc (a) không được làm: không thư mục nào của v2 chứa cả hai tên (lý do ghi ở cuối file kế hoạch 3b). | H, I | 1, 3 |
| 4 | Các sửa bộ đọc, cổng khai báo và thứ tự trước khi khoá: phần của hàng này không cần quyết định của tác giả. Đã thực hiện 20/11 (`docs/superpowers/plans/2026-11-20-prelock-plan-4-reader-gates-prelock-order.md`, năm task), đã vào repo ở commit `235f6d0`; cả bộ test: 2 552 qua, 1 bỏ qua, 19 lỗi đã biết trước. Năm task: chi phí chọn của static reference đo ngay trong lượt quét (`selection_cost`: con số sạch cho cả ba thuật toán dùng seed của mô hình); cờ `--require-declared` cho `report --contrasts`, `followup equivalence`, `selection --lobo`, truyền qua các danh sách đối số của kế hoạch chạy; hai pha của kế hoạch chạy (`phase`, `runall --phase`), mốc của bước mang dấu vân tay mã, thư mục cũ của pha trước khi khoá được đổi tên rồi làm lại, mốc k-means được đọc lại khi mã đổi, không chạy pha chính khi file khai báo còn giá trị tạm, bước `preflight primary contrasts` sinh từ `DECLARED["families"]`; bước chạy thử đi qua ba chỗ còn sót (kế hoạch chạy thành 73 bước); bốn chỗ chữ của kế hoạch 3, danh sách `placeholders` ghi từng giá trị, và runbook viết lại mục 2 và 3. Các việc lượt rà chuyển sang hàng này đều nằm trong năm task đó. Sau các lượt rà, `runall` có thêm năm quy tắc, ghi ở mục "Sửa sau các lượt rà" của kế hoạch: một bước của pha `prelock` trả lời cho cả mã lẫn file khai báo; các bước lệnh đứng sau một bước vừa chạy lại cũng chạy lại; lệnh `--execute` dừng khi mã đổi sau lúc pha `run` đã bắt đầu; thư mục chứa kết quả của pha `run` không bao giờ bị đổi tên; kế hoạch có file khai báo không đọc được thì bị từ chối. | một phần của A | 1 |
| 4b | Lược đồ campaign: việc J (các nhánh cơ chế trên một phần luồng nhân tố, `frozen_reinit`, campaign thăm dò dư địa), việc N (bảng `OPEN_CONDITIONS` và khoá `closed_conditions`, bước nạp và băm 13 luồng thật, campaign thăm dò timeout của CluStream trên KDD99), và phần còn lại của việc A (mỗi phép đọc đứng ngay sau campaign cuối cùng mà nó đọc; ba cột mới của bảng chất lượng theo chi phí). Tách khỏi kế hoạch 4 vì mỗi việc cần một quyết định của tác giả ở mục 5. Đã viết và thực hiện 21/11 (`docs/superpowers/plans/2026-11-21-prelock-plan-4b-campaign-schema-probes-order.md`, tám task), đã vào repo ở commit `19cbc98`: mỗi task một tác tử áp và một lượt rà, năm task cần sửa, ba lượt sửa vào repo (bảy bản sửa, rồi bốn bản sau các lượt rà lại, rồi hai bản sau lượt rà toàn bộ và một lượt rà lại cuối); cả bộ test: 2 691 qua, 1 bỏ qua, 19 lỗi đã biết trước; kế hoạch chạy 83 bước (31 `prelock`, 4 `probe`, 48 `run`). Những chỗ code đi khác câu chữ của kế hoạch và phần còn treo ghi ở mục "Sửa sau các lượt rà" của file kế hoạch 4b. Trước khi thực hiện, cả tám task đã được dựng thử trên bản sao và chính văn bản của kế hoạch đã được áp lại lên một bản sao mới, trùng từng byte với bản đã thử. Ngày 21/11 tác giả chốt 13 quyết định theo đề xuất và uỷ quyền các mục còn lại (bảng ở đầu kế hoạch). Tám task: điều kiện của campaign thành bảng đóng được; nhóm cơ chế của `e8_factorial` (mười luồng, sáu thủ tục), `frozen_reinit` trong `e3_mechanism_v2`, đối chứng tĩnh đọc trên toạ độ gốc; phép kiểm file campaign và dữ liệu thật trước khi chạy; pha `probe` với phép đo timeout và phép đo dư địa; mỗi phép đọc đứng ngay sau campaign của nó; mốc của phép đọc trả lời cho thư mục nó đọc; bảng chất lượng theo chi phí ghi máy đã chạy; runbook. Kế hoạch chạy thành 83 bước (31 `prelock`, 4 `probe`, 48 `run`); `e8_factorial` 17 820 job, `e3_mechanism_v2` 8 505 job. Lượt rà của kế hoạch 4 chuyển sang đây (đều nằm trong tám task, trừ mục cuối): một bước chặn đầu tiên của pha `prelock` so các file campaign trên đĩa với thứ `build_v2.py` sinh ra; mốc của một bước lệnh thuộc pha `run` trả lời cho thư mục nó đọc; có coi một thay đổi của các gói đã cài là làm cũ pha `prelock` hay không; một dòng báo khi `--phase run` hoặc `--only` bỏ qua một pha `prelock` còn cũ; ghi mốc qua một file tạm; một test chạy thật một giai đoạn `prelock` hai lần dưới `runall`; timeout của hai bản thu nhỏ BIRCH (mỗi job khoảng 750 giây trên 1 800 giây); cách coi giai đoạn sweep là xong bằng thời điểm sửa của hai file. | N, J, A | 1, 4 |
| 5 | Bộ giữ lại nhỏ và λ = 0,05. Đã viết 21/11 và thực hiện 22/11 (`docs/superpowers/plans/2026-11-21-prelock-plan-5-kept-sets-fixed-schedule-readings.md`, bảy task; commit 22/11, `2591d2b`): mỗi task một tác tử áp và một lượt rà, năm task cần sửa, một lượt sửa chung trực tiếp trong repo, một lượt rà toàn bộ (kết luận sẵn sàng) và một lượt rà lại các chỗ sửa sau đó; cả bộ test 2 755 qua, 1 bỏ qua, 19 lỗi đã biết trước; kế hoạch chạy 96 bước (39 `prelock`, 4 `probe`, 53 `run`). Những chỗ code đi khác kế hoạch và phần còn treo ghi ở mục "Sửa sau các lượt rà" của file kế hoạch 5; còn treo cần tác giả quyết định trước khi khoá: việc ghi thời lượng vào dòng của job lỗi, và so sánh bộ giữ lại nhỏ ở cùng ngân sách. Bản sinh đôi trên luồng thật cho `lam_v2` đã được thêm ngày 22/11 theo lời tác giả (chưa commit): campaign `lam_real_v2` chạy hai thủ tục dưới λ = 0,05 trên tám luồng thật kết thúc trước mức giới hạn, là mọi luồng mà độ dài của chính luồng đã đẩy quy tắc của giao thức ra khỏi 0,1 (640 job, bốn khối nguồn), đọc cạnh `e3_mechanism_v2`; kế hoạch chạy thành 100 bước (41 `prelock`, 4 `probe`, 55 `run`). Mười quyết định ở đầu kế hoạch là của người viết kế hoạch và chờ tác giả duyệt cùng nó; hai quyết định có chi phí là bộ giữ lại nhỏ (thêm 4 860 job) và nhóm chạy với λ cố định (3 840 job). Kế hoạch chạy đi từ 83 lên 96 bước (39 `prelock`, 4 `probe`, 53 `run`). Sáu task đầu đã được dựng thử trên bản sao trước khi tác giả bảo từ nay viết kế hoạch thì không chạy test (lời ngày 21/11); văn bản của kế hoạch đã được áp lại lên một bản sao mới và trùng từng byte với bản đã dựng. Mười ba phép đọc của pha `run` còn thiếu bước chạy thử được chuyển sang kế hoạch 7. Từ các lượt rà của kế hoạch 4b, hàng này nhận thêm: (a) task đầu sửa ba chỗ chữ trong `build_v2.py` mà lượt rà lại cuối của kế hoạch 4b để lại (những gì hệ số của timeout phải gánh chưa nêu các thiết lập bị ghim của ba campaign `fidelity_v2_*`; một cụm của ghi chú đóng `timeout_measured` được gõ tay; lời chỉ cách đi tiếp của `build_v2 --check` chưa nói từng bước của việc đo lại khi danh sách `placeholders` đã rỗng) và thêm test cho ba trường hợp của cách dựng ghi chú đó; (b) phép đọc ghép cặp của hai biến thể cùng danh tính trong `e8_factorial` với thiết kế gốc của chúng trong `e3_mechanism_v2` (ghép theo thuật toán và bản sinh), kèm một bước của pha `run`, và tác giả chọn nó là phép đọc độ nhạy hay một so sánh đã khai báo; (c) một bước `prefix identity` trên `e8_factorial`; (d) các bước chạy thử trước khi khoá cho `readings_v2 factors`, `readings_v2 budgets` và `followup prefix-identity`. Trước khi dùng lại bộ đọc biến thể của kế hoạch 3b cho nhóm chạy với λ khác: bổ sung các trường còn thiếu vào `readings_v2.VARIANT_PROTOCOL` và cho bảng theo nhóm lấy trung bình theo thuật toán trước rồi mới theo khối. | K, L | 3, 4 |
| 6 | Thừa kế trạng thái (thử trước, rồi quyết định). Đã viết 23/11 (`docs/superpowers/plans/2026-11-23-prelock-plan-6-state-inheritance.md`, tám task, viết trên `4213a04`, không dựng thử, không chạy test); tác giả bảo làm cả hai phần "theo kế hoạch của bạn" và kế hoạch đã được thực hiện 23/11 (chưa commit): mỗi task một tác tử làm và một lượt rà, rồi một lượt rà toàn bộ và một lượt sửa chung; cả bộ test 2 827 qua, 1 bỏ qua, 19 xfail. Lượt thử (`docs/INHERIT_PILOT.md`): SOStream, DBSTREAM, DenStream đặt tại chỗ 100% con, không lỗi; CluStream dưới 1% (đổi `max_micro_clusters`), nên ở cổng `inherit_v2` chạy ba thuật toán, 450 job; kế hoạch chạy 106 bước (44 `prelock`, 4 `probe`, 58 `run`); ba bước chạy thử của `inherit_v2` đã chạy đạt trên một bản sao. Những chỗ code đi khác kế hoạch ghi ở mục "Sửa sau các lượt rà" cuối file kế hoạch 6. Phần A (Task 1–4): `benchmark/tuning/inherit.py` với quy tắc cho SOStream, DBSTREAM, DenStream (cả hai lớp vá) và CluStream; `EnsembleConfig.child_init` (`fresh` mặc định, `inherit`); `run --child-init` và bộ đếm đường đi của từng con trên dòng tóm tắt; phép đọc `readings_v2 inheritance`; lượt thử 24 job vào `conf_pipeline/out/_inherit_pilot/`. Task 5 là cổng của tác giả. Phần B (Task 6–8, chỉ khi tác giả quyết định chạy): campaign `inherit_v2` (hai thủ tục, một luồng thật mỗi khối nguồn và bốn luồng drift tham số; 450 job với ba thuật toán sau cổng), đọc bằng `readings_v2 variant --differs-in child_init --gains`, kế hoạch chạy thành 106 bước. Khác câu chữ ở trên: thừa kế là thiết lập `child_init` của giao thức chứ không phải nhánh `confstream_inherit`, và DBSTREAM không xả phần suy giảm còn treo (bước gom cụm của nó đọc trọng số chưa suy giảm, nên xả cũng đổi hành vi); cả hai là quyết định ở đầu kế hoạch, tác giả chấp nhận ngày 23/11 ("theo kế hoạch của bạn"). | M | 4 |
| 7 | Nhân bản cha, các nhánh dưới scaler cố định, tham số quên. Đã viết 23/11 (`docs/superpowers/plans/2026-11-23-prelock-plan-7-parent-clone-fixed-scaler-branches.md`, chín task, viết trên `4213a04` cộng phần chưa commit của kế hoạch 6, không dựng thử, không chạy test). Căn cứ: `GPT-feedback.md` và `GPT-feedback-2.md` ngày 23/11, và `GPT-review-2.md` mục 2.3 cho tham số quên (Task 0, thêm theo lời tác giả). Tác giả bảo thêm tham số quên rồi "thực hiện luôn kế hoạch 7" ngày 23/11, nên mười bốn quyết định ở đầu kế hoạch được làm như đề xuất; kế hoạch được thực hiện ngay trong phiên (không tác tử phụ), chưa commit. Quyết định 5 (so sánh chính thứ hai thành T − ZPR) phải vào repo trước khi mở kết quả của `e3_mechanism_v2`. Kế hoạch chạy thành 116 bước (49 `prelock`, 4 `probe`, 63 `run`); +3 870 job. | O, P, Q | 6 |
| 8 | Tích hợp, chạy thử, đồng bộ bài. Từ lượt rà của kế hoạch 4: viết lại mười phép kiểm khẳng định một giá trị còn nằm trong `placeholders` (`tests/test_v2_campaign_files.py`, `tests/test_conf_campaign.py`), để chúng đúng cả sau khi tác giả quyết định; cho tới lúc đó chúng hỏng vào ngày khoá. | – | 1–7 |

## 5. Quyết định của tác giả theo từng việc

- **A:** J, L, M chạy ở đâu trong thứ tự; `partition identity` có chặn không.
- **B:** ngưỡng; chỉ k-means hay lấy cách tốt nhất trong ba cách của `reach_raw`; trung bình hay lớn nhất
  trong một khối; nguồn không đạt có rời họ so sánh chính không.
- **C:** ba so sánh của mỗi nhóm; đơn vị trên hai nhóm tổng hợp (10 bản sinh, hay không kiểm được); một phía
  hay hai phía.
- **D:** ngưỡng tương đối (đề xuất 0,25); mẫu số nhỏ nhất; điểm huấn luyện chuẩn hoá theo chế độ của cách chọn
  hay của đích; cách chọn đối chứng.
- **E:** hai ngưỡng; lọc và đọc trên cùng seed hay tách.
- **F:** τ nửa mẫu thô hay hiệu chỉnh Spearman–Brown.
- **G:** mức tin cậy cho thắng, hoà, thua.
- **H:** độ dài khối; số khối tối thiểu mỗi nửa.
- **J:** các mức của yếu tố; số bản sinh; có CluStream không; có `frozen_reinit` không.
- **K:** tune đoạn đầu ở ngân sách nhỏ, hay lấy k cấu hình tốt nhất của bộ 20 (cần trường mới `freeze_keep`).
- **L:** luồng nào.
- **M:** làm hay không sau khi thử; thuật toán nào; tham số vô tác dụng giữ hay bỏ.
- **N:** điều kiện kiểm giữa hai máy (chưa từng chạy: bỏ theo quyết định, hay giữ làm giới hạn được nêu);
  giá trị timeout.
- **O:** tên thủ tục; ZPR có chạy trong `e8_factorial` không; so sánh chính thứ hai; bộ đọc chuỗi trong báo cáo so sánh hay lệnh riêng.
- **P:** có thêm ZPR vào `full_v2_prefix` không; trần của quy tắc dư địa dưới scaler cố định có gồm `default` và `scaled_default` không.
- **Q:** khoảng tìm của hai tham số quên (đề xuất: khoảng của DBSTREAM cho SOStream, từ một phần mười giá trị mặc định đến chính nó cho CluStream, chốt ngày 23/11 sau khi đo chi phí của cửa sổ dài).
