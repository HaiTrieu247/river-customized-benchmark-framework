# Chạy full run v2

Spec: `docs/superpowers/specs/2026-11-12-full-run-v2-design.md`. Mọi thứ chạy trên một máy, bằng một lệnh.

## 1. Chuẩn bị

- Cài môi trường của repo (`.venv`) và River fork đúng commit.
- Dữ liệu: các luồng thật của `_common.REAL_FOLDS_V2`, gồm Rialto và Sensor (`benchmark/datasets/real/drift_streams.py`).
  Bước `label reach of the real streams` đọc cả 13 luồng này trước khi khoá (mốc k-means theo cửa sổ, dưới `h`, giới hạn điểm và cách chuẩn hoá của giao thức) và ghi `conf_pipeline/out/full_v2/label_reach.jsonl`; thiếu dữ liệu của luồng nào thì bước này dừng kế hoạch.
- Các file campaign được sinh từ `conf_pipeline/campaigns/build_v2.py`. Sửa giao thức thì sửa ở đó rồi chạy
  `python -m conf_pipeline.campaigns.build_v2`; test `tests/test_v2_campaign_files.py` kiểm file khớp bộ sinh.

## 2. Xem trước

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json

In 63 bước (15 bước preflight, 24 bước chạy, một lần đọc mốc k-means theo khối nguồn trước khi khoá, 12 phép đọc, 10 bước báo cáo và bước cuối là gói phát hành), bước nào đã xong và số job của từng giai đoạn. Không chạy gì.
Trong 15 bước preflight có 12 campaign thu nhỏ và ba lần đọc thử: các so sánh chính đã khai báo trên bản thu nhỏ
của `e3_mechanism_v2` (`preflight primary contrasts`), phép đọc tương đương (`preflight equivalence`) và phép chọn
trên khối nguồn giữ riêng (`preflight held-out choice`) trên bản thu nhỏ của `full_v2`, hai bước sau nhận đúng các
tham số đã khai báo của bước thật. Cả ba bước đều chặn, để phép đọc hỏng hay bị từ chối thì lộ ra trước khi khoá.
(Lệnh này ghi các config dẫn xuất vào `conf_pipeline/out/_runall/v2_all/configs/`.)

Số job (12/11/2026): `full_v2` 5 860, cộng sweep 9 207 điểm thiết kế và tối đa khoảng 7 560 incumbent, cộng
1 170 lần chạy lại reference; `e3_mechanism_v2` 7 290; `full_v2_prefix` 1 378; `fidelity_v2_birch_global5/20`
13 mỗi cái (chỉ arm default); `fidelity_v2_hpstream_init2000` 78; `signals_v2` 2 925; năm ngân sách
`budgets_v2_*` 3 645 mỗi cái; ba điểm dừng `freeze_v2_k10/k40/k60` 1 215, 1 080 và 990; `e8_factorial` 15 120.

Ngân sách thứ sáu, đúng ngân sách của giao thức (20 thành viên, 10 challenger), không được chạy lại: trên ba arm
của campaign ngân sách (online, frozen prefix, frozen prefix khớp ngân sách), các job của nó trùng hoàn toàn với
job của `e3_mechanism_v2`, cùng giao thức, seed và luồng. Phép đọc chất lượng theo chi phí lấy điểm đó từ thư
mục `e3_mechanism_v2`; `tests/test_v2_campaign_files.py` kiểm hai danh sách job vẫn trùng. Vì trục chi phí là
giờ tiến trình, `e3_mechanism_v2` và năm campaign ngân sách phải chạy trên cùng một loại máy.

Điểm dừng của frozen (cửa sổ 20) là điểm đã khai báo của giao thức và không được chọn lại từ kết quả. Ba campaign
`freeze_v2_k*` chỉ chạy lại arm frozen, dừng sau cửa sổ 10, 40 và 60, để đọc độ nhạy của kết luận theo điểm dừng.
Arm online không phụ thuộc điểm dừng (`run.arm_config`), nên phép đọc ghép mỗi điểm dừng với arm online của
`e3_mechanism_v2`, và lấy điểm dừng 20 cũng từ đó. Mỗi điểm dừng chỉ chạy trên các luồng có ít nhất 10 cửa sổ
chấm sau nó (`build_v2.STREAM_WINDOWS`, `freeze_folds`): điểm 10 cả 20 luồng, điểm 40 bỏ Electricity, Shuttle và
INSECTS gradual balanced, điểm 60 bỏ thêm INSECTS abrupt balanced và incremental balanced. Ước khoảng 1 400 giờ
CPU, 2,4 ngày trên 24 worker. Phép đọc kiểm rằng mỗi lần chạy frozen trùng dự đoán với lần chạy online tới hết
cửa sổ dừng; nếu `freeze_v2_k*` chạy trên máy khác `e3_mechanism_v2`, phép kiểm này cũng bắt được lệch giữa máy.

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
- Bảng mốc k-means theo khối nguồn nằm ở `conf_pipeline/out/full_v2/report/exploratory/sources/sources.md`; ngưỡng `informative_source.min_ari` được chốt từ bảng này, vì nó không dùng kết quả của thủ tục nào.
- Sau lượt này: ước giờ bằng `cost`, đặt `timeout_s` trong `build_v2.OPERATIONAL` (đang là 48 giờ, giá trị tạm),
  chạy `python -m conf_pipeline.campaigns.build_v2`, rồi commit. **Từ đây không sửa code nữa** (xem mục 4).
  Trước lần commit này, mọi khoá còn liệt kê trong `placeholders` của `conf_pipeline/campaigns/declared_v2.json`
  phải đã được tác giả quyết định: sửa giá trị trong `build_v2.DECLARED`, làm rỗng danh sách `placeholders`, rồi
  sinh lại các file. Mỗi lần một campaign khởi động (chạy thử hay chạy thật), nó in ra các khoá còn chưa quyết
  định trong file đó, và từ chối chạy nếu file khai báo không còn đúng mã băm mà config của nó ghi.
- File `conf_pipeline/out/full_v2/label_reach.jsonl` chỉ được ghi một lần, ở lượt này. Nếu sau lượt 1 code dưới
  `benchmark/` hay `conf_pipeline/` thay đổi, hoặc thư mục `conf_pipeline/out/full_v2/` bị xoá, thì xoá file đó cùng
  hai marker của hai bước label reach (`label reach of the real streams` và `label reach by source block
  (pre-lock)`) trong `conf_pipeline/out/_runall/v2_all/done/`, để bước này đọc lại các luồng. Bước đó từ chối chạy
  tiếp một file đã đọc dưới `h`, giới hạn điểm hay cách chuẩn hoá khác; nó không tự phát hiện code đã đổi. Phép đọc
  `readings_declared sources` có khai báo in ra file và các lần chạy có cùng code hay không (`same code`,
  `DIFFERENT code` hoặc `not comparable`).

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
- Bước `label reach of the real streams` chặn: cả 13 luồng thật đều là đầu vào của `full_v2`, nên thiếu dữ liệu phải lộ ra ở lượt 1. Bước chạy lại được: luồng nào đã có dòng `fold` trong file thì được bỏ qua.

## 5. Những gì chưa nằm trong kế hoạch chạy

- Lịch lấy mẫu không phụ thuộc horizon (`lam` cố định): chưa có giá trị `lam` được chốt.
- BIRCH có pha toàn cục chỉ chạy arm default: pha này phân cụm lại ở mỗi lần dự đoán (khoảng 0,25 giây mỗi
  điểm), nên một arm online 20 thành viên không chạy xong trong timeout.
- Các campaign kèm theo không có static reference riêng: `sweep` chưa nhận prefix scaling và pin, và các so sánh
  của chúng không dùng reference.

Ngưỡng tương đương (0,05 theo ARI và 0,25 trên thang của khối nguồn) không còn nằm ngoài kế hoạch: nó nằm trong file
khai báo, bước `full_v2 equivalence` nhận đúng các giá trị đó và phép đọc từ chối giá trị khác, trừ khi gọi với
`--exploratory`.

## 6. Các phép đọc ở cuối kế hoạch

Mười hai bước đọc sau các campaign chỉ đọc kết quả, không chặn, và chạy lại được:

- `readings_declared sources` trên `full_v2`: theo quy tắc `informative_source` của file khai báo, mốc k-means của từng luồng thật, giá trị của từng khối nguồn và số khối đạt ngưỡng. Khối có luồng chưa đọc được ghi là chưa đủ, không tính là đạt hay không đạt.
- `followup survivors`, `lagged-validity`, `equivalence` (đọc theo ARI với ngưỡng 0,05 và trên thang của từng khối nguồn với ngưỡng tương đối đã khai báo; khối mà các thuật toán gần bằng nhau không có thang và được đếm riêng) và `recovery` trên `full_v2`;
- `followup prefix-identity` trên `e3_mechanism_v2`: các nhánh có thật sự chung prefix với arm online không;
- `readings_v2 replay`: online, phát lại bằng nhãn và static reference trên cùng tập cửa sổ; `shadow_gain` là
  phần phát lại được thêm khi tập ứng viên gồm cả các thành viên đã bị loại;
- `readings_v2 scaling`: mỗi nguồn thật đọc theo ba cách (không scale, thống kê của cửa sổ đầu, scaler theo
  cửa sổ);
- `readings_v2 criterion`: tiêu chí được chọn trên các khối nguồn khác rồi đọc trên khối giữ riêng;
- `readings_v2 factors`: mức tăng online so với frozen ở từng mức của từng yếu tố thiết kế, và trên đối chứng tĩnh;
- `readings_v2 freeze`: online trừ frozen ở điểm dừng 10, 20, 40, 60, trên vùng của từng điểm dừng, trên một vùng
  chung sau điểm dừng muộn nhất, và theo số cửa sổ kể từ điểm dừng; bảng ở
  `conf_pipeline/out/e3_mechanism_v2/report/readings_v2/freeze/`;
- `readings_declared primary` trên `e3_mechanism_v2`: các so sánh chính đã khai báo trong
  `conf_pipeline/campaigns/declared_v2.json`, một giá trị cho mỗi khối nguồn, kiểm đổi dấu chính xác và hiệu
  chỉnh Holm trong từng họ. Phép đọc từ chối thư mục không được tạo dưới đúng file khai báo đó; `--exploratory`
  đọc được nhưng ghi vào `report/exploratory/`.

Bảng kết quả nằm ở `<thư mục kết quả>/report/followup/…`, `…/report/readings_v2/…` và
`…/report/readings_declared/…`.

## 7. Các bước báo cáo và gói phát hành

Mười bước tiếp theo dựng các bảng và hình mà bài đọc: `report` (bảng chính, contrast, độ nhạy theo scaling),
`analyze`, `robustness`, `selection` (cả chọn trên khối nguồn giữ riêng), dữ liệu hình 1 (`followup figure`),
contrast của campaign cơ chế, và đường chất lượng theo chi phí của sáu ngân sách
(`readings_v2 budgets`; ngân sách của giao thức đọc từ `e3_mechanism_v2`, bảng và hình ở
`conf_pipeline/out/e3_mechanism_v2/report/readings_v2/budgets/`).

Báo cáo contrast (`report --contrasts`, trên `full_v2` và `e3_mechanism_v2`) nay ghi thêm, cho từng cặp (thuật
toán, luồng), sai số chuẩn của hiệu ghép cặp qua các lần lặp và một kết luận (`above`, `below`, `undecided`, hoặc
`no replicate`), hiệu ứng của từng thuật toán và giá trị gộp khi bỏ từng thuật toán ra. Bước `analyze` ghi thêm
`paired_win_tie_loss_<arm>.csv`: thắng, hoà, thua so với default đọc trên chính các hiệu ghép cặp, bên cạnh bảng
theo dải nhiễu seed cũ. Mức của khoảng Student trong cả ba phép đọc này (và trong phép đọc tương đương) là
`replicates.level` của file khai báo, kế hoạch truyền nó qua `--level`.

Ở bước `full_v2 held-out choice`: đối chứng của hiệu chính, cách tính điểm huấn luyện, mẫu số nhỏ nhất, các chế độ mà bảng huấn luyện của mọi bộ chọn phải có và dải chọn lấy từ khoá `heldout_choice` của file khai báo (đều còn là giá trị tạm). Ngoài các bảng theo ARI, bước này ghi `lobo_normalised*.csv`: cùng phép đọc trên thang của từng khối giữ riêng, kèm p đổi dấu chính xác trên các khối có thang.

Bước cuối ghi gói phát hành vào `conf_pipeline/out/release_v2/`:

    python -m conf_pipeline.release --plan conf_pipeline/campaigns/v2_all.json --into conf_pipeline/out/release_v2

- Gói gồm `MANIFEST.json` (mọi file với kích thước và SHA-256, commit của framework và River), danh sách gói
  Python, mã nguồn của cả hai repo (`git archive HEAD`), mọi file config (cả config gốc lẫn config dẫn xuất),
  kết quả và log của mọi thư mục của kế hoạch, mã băm dữ liệu, nhật ký của `runall`, `rebuild.sh` và `README.md`.
  Kết quả nằm ở `results/<đường dẫn dưới conf_pipeline/out>/`, nên bản preflight (`results/_preflight/full_v2/`)
  và bản thật (`results/full_v2/`) không đè nhau; thư mục của bước kiểm tra dữ liệu cũng có mặt nếu nó đã được ghi.
- Gói được ghi vào một thư mục ẩn cạnh đích rồi đổi tên ở cuối: lỗi giữa chừng không để lại gói dở. Gói chỉ ghi
  một lần, vào thư mục mới, mọi file chỉ đọc.
- Mã băm của `MANIFEST.json` được ghi ra ngoài gói, ở `conf_pipeline/out/release_v2.MANIFEST.sha256`, và in ra
  khi dựng xong. Giữ hoặc công bố mã băm đó riêng: chỉ nó bắt được trường hợp một file bị sửa cùng với manifest.
  Kiểm lại: `python -m conf_pipeline.release --verify conf_pipeline/out/release_v2` (hoặc thêm
  `--manifest-sha256 <mã băm đã công bố>`).
- Gói bị từ chối khi cây của framework hoặc của River có thay đổi chưa commit, hoặc khi một trong hai không phải
  repo git. Vì vậy phải commit trước lượt 2 (mục 3). Phạm vi kiểm của framework là `benchmark/` và
  `conf_pipeline/`.
- Mỗi thư mục trong gói ghi `code_matches_release`: các lần chạy của nó có dùng đúng code của gói hay không. Các
  thư mục của lượt 1 (preflight, mẫu lặp lại) sẽ ghi `false` nếu bạn commit lại sau lượt 1, ví dụ khi đổi
  timeout; điều đó được ghi lại chứ không chặn.
- Gói có cả log thành viên nên lớn bằng các thư mục kết quả cộng lại. Muốn bỏ log: `--logs none` (khi đó các
  bước đọc log thành viên trong `rebuild.sh` sẽ hỏng).
- `rebuild.sh` chép kết quả sang một thư mục làm việc cạnh gói (`<gói>.rebuilt/`) rồi chạy lại mọi bước đọc;
  bước nào hỏng được liệt kê ở cuối, các bước khác vẫn chạy. Không có gì được ghi vào trong gói. Cách giải nén mã
  nguồn và dựng River nằm trong `README.md` của gói.
- Đã thử ngày 13/11/2026 bằng `--out-dirs` trên các thư mục preflight: dựng, `--verify`, chạy `rebuild.sh` rồi
  `--verify` lại đều khớp. Chế độ `--plan` được kiểm bằng test, trên một kế hoạch có cả preflight lẫn bản thật.
