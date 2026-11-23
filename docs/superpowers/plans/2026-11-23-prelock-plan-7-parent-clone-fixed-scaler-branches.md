# Trước khi khoá, kế hoạch 7/8: tune liên tục sinh con bằng bản chép cấu hình của cha, và các nhánh cơ chế dưới scaler cố định

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thêm hai việc mà hai lượt góp ý ngày 23/11 (`GPT-feedback.md`, `GPT-feedback-2.md`) đưa tới và tác giả đã chốt. Việc O: một thủ tục mới, tune liên tục mà mỗi con sau cửa sổ 20 là một mô hình mới mang bản chép đúng cấu hình của cha (gọi là *nhân bản cha*, ZPR trong bài), chạy trong `e3_mechanism_v2` và nhóm cơ chế của `e8_factorial`, để chuỗi phân rã thành P → K → R → ZPR → T và so sánh chính thứ hai thành T − ZPR; kèm bộ đọc chuỗi trên các cửa sổ chung của mọi thủ tục và bộ đọc độ đa dạng cấu hình. Việc P: chạy ba nhánh cơ chế (thay mới một cấu hình, giữ bộ, thay mới bộ) trong `full_v2_prefix`, nơi luồng thật được chuẩn hoá bằng thống kê của cửa sổ đầu rồi giữ cố định, kèm phép kiểm đoạn đầu, scaler và đơn vị khoảng cách `s` giống nhau giữa các nhánh.

**Architecture:** Nhân bản cha là một chế độ mới của `EnsembleConfig.freeze_mode` (`"clone"`), như ba nhánh đã có: tới hết cửa sổ dừng mọi chế độ chạy đúng một bộ tune; sau đó cha được rút bằng cùng trọng số roulette như tune liên tục, con nhận bản chép đúng `u` và `params` của cha (không gọi bộ lấy mẫu, không đặt lại độ rộng), được dựng mới và học lại cửa sổ vừa qua, rồi thách đấu theo đúng luật thay thế của tune liên tục. Tên thủ tục `clone_after_prefix` vào `_common.BRANCH_ARMS`, nên `run.py`, manifest, phép kiểm đoạn đầu và bảng chi phí nhận nó mà không cần sửa. Bộ đọc chuỗi là một bảng mới của `report --contrasts` (`chain.csv`), không phải một bước mới. Bộ đọc độ đa dạng là lệnh mới `readings_v2 diversity`, đọc log thành viên. `full_v2_prefix` vào `CONTRAST_CAMPAIGNS`, nên nhận các bước so sánh, kiểm đoạn đầu và độ đa dạng, cả bước thật lẫn bước chạy thử trên bản thu nhỏ.

**Tech Stack:** Python 3 (venv của repo), pytest, numpy, pandas; River ở cây `river/` bên cạnh (chỉ đọc).

**Spec:** `docs/superpowers/specs/2026-11-19-prelock-design.md` (bảng việc ở mục 2, bảng kế hoạch ở mục 4; kế hoạch này thêm việc O và P, xem Task 7). Căn cứ của từng quyết định: `GPT-feedback.md` (hai quyết định trước khi khoá), `GPT-feedback-2.md` (mục 1.4 ba điểm kỹ thuật của ZPR, mục 1.5 số ngẫu nhiên, mục 2.3 ba phép kiểm bắt buộc, mục 3 hai lưu ý trước khi khoá), và bản thảo `result/otb_full/ecml2027_draft/` (đoạn `\authornote` về luật thay thế ở mục Procedures và về scaler cố định ở mục Scale). Kế hoạch 1 tới 5 đã vào repo; kế hoạch 6 đã thực hiện nhưng chưa commit. Kế hoạch này viết trên commit `4213a04` cộng các thay đổi chưa commit của kế hoạch 6 (bảng `git status` lúc viết: `confstream.py`, `campaign.py`, `build_v2.py`, `v2_all.json`, `manifest.py`, `readings_v2.py`, `run.py`, runbook, bản thiết kế, ba file test, cùng các file mới của kế hoạch 6). Hàng 7 cũ của bảng kế hoạch (tích hợp, chạy thử, đồng bộ bài) chuyển thành hàng 8.

## Cách kế hoạch này được viết

Theo lời tác giả ngày 21/11/2026, kế hoạch này chỉ đọc mã để viết đúng tên hàm và chỗ sửa; không có đoạn nào được dựng thử, không test nào được chạy lúc viết. Mã trong các task là mã phác thảo: tên, chữ ký, quy tắc và test là phần đã cân nhắc; chi tiết như vị trí chèn chính xác trong một hàm dài được nêu bằng lời kèm chỗ neo, người thực hiện đọc chỗ đó rồi chèn. Mọi bước "chạy, thấy hỏng" và "chạy lại" làm lúc thực hiện, trong repo. Số job ghi trong kế hoạch được tính từ inventory của các file campaign hiện có (một lệnh đọc, không chạy job nào): `e3_mechanism_v2` 1 215 job mỗi thủ tục, nhóm cơ chế của `e8_factorial` 900 job mỗi thủ tục, `full_v2_prefix` 585 job mỗi thủ tục được tune.

## Các quyết định chờ tác giả duyệt

Mười ba quyết định dưới đây là đề xuất của tôi. Năm quyết định đầu đổi mã của Task 1 và Task 6 nên cần duyệt trước khi thực hiện; quyết định 5 phải được commit trước khi mở bất kỳ kết quả nào của `e3_mechanism_v2` (lưu ý 3.2 của `GPT-feedback-2.md`).

| # | Quyết định | Đề xuất | Phương án khác và cái giá |
|---|---|---|---|
| 1 | Tên trong mã | Thủ tục `clone_after_prefix`, chế độ `freeze_mode="clone"`, nguồn gốc của lần sinh `"clone_copy"`. Trong bài: *parent-clone renewal* (ZPR), hai mắt xích là *renewal-policy transition* (ZPR − R) và *configuration perturbation under parent-clone renewal* (T − ZPR) | `parent_clone_renewal`: rõ nghĩa hơn nhưng lệch lối đặt tên `random_after_prefix` của nhánh cùng họ (tune tiếp sau đoạn đầu với một cách sinh con khác) |
| 2 | Nơi chạy ZPR | `e3_mechanism_v2` (mọi thuật toán, 13 luồng thật × 5 seed, 7 luồng tổng hợp × 10 bản sinh: +1 215 job) và nhóm cơ chế của `e8_factorial` (10 luồng × 10 bản sinh: +900 job). Không chạy trong `full_v2_prefix` | Thêm vào `full_v2_prefix` (+585 job): đo được T − ZPR dưới scaler cố định; `GPT-feedback-2.md` mục 2.2 đồng ý không cần, và bài ghi đó là một giới hạn |
| 3 | Cách rút cha và số ngẫu nhiên | Cha được rút bằng `roulette_weights` trên điểm của tập hoạt động, đúng như tune liên tục; không có lần rút đặt lại, không có lần rút của bộ lấy mẫu. Hai nhánh chung seed và đoạn đầu nhưng không chung dãy số ngẫu nhiên sau cửa sổ 20; không tách dòng con của bộ sinh số (`GPT-feedback-2.md` mục 1.5 đồng ý) | Tách dòng con cho việc rút cha để hai nhánh rút cùng cha ở cửa sổ đầu sau khi dừng: chỉ khớp được một cửa sổ, vì tập hoạt động tách nhau ngay sau đó, và phải đổi bộ sinh của mọi chế độ khác |
| 4 | Mô hình của con | Mô hình mới, học lại cửa sổ vừa qua (`warm_start`), như mọi con của tune liên tục dưới `child_init="fresh"`; cả dưới `child_init="inherit"` con nhân bản vẫn được dựng mới, vì `"clone_copy"` không nằm trong `INHERITING_ORIGINS`. Trạng thái bộ lấy mẫu của con là của cha, không bao giờ được dùng | Chép mô hình đang chạy của cha: con sẽ là bản sao của cha, và mắt xích ZPR − R đo thêm việc giữ trạng thái chứ không còn là chuyển luật thay mới |
| 5 | So sánh chính của họ `real` | Đổi so sánh thứ hai từ `confstream − portfolio_renewal` thành `confstream − clone_after_prefix` trong `DECLARED["families"]`: ba so sánh chính là T − P, T − ZPR, K − P. `families` vẫn trong `placeholders` cho tới khi tác giả gỡ nó lúc khoá | Giữ T − R làm so sánh chính và đọc T − ZPR là phép đọc phụ: so sánh chính khi đó vẫn mang khác biệt về luật thay thế mà bài đang phải nói rõ |
| 6 | So sánh thêm vào `report.CONTRASTS` | ZPR − R, T − ZPR, ZPR − P, và ZPR so với tune đoạn đầu khớp ngân sách. Giữ T − R (nay là một so sánh mô tả) | Thêm cả ZPR − K: bằng tổng R − K và ZPR − R trên các cửa sổ chung, không thêm thông tin |
| 7 | Bộ đọc chuỗi | Bảng `chain.csv` của `report --contrasts`, không phải bước mới. Hai chuỗi: chính P → K → R → ZPR → T và đường thay mới một cấu hình P → SCR → T. Mỗi lần lặp được đọc trên các cửa sổ mà mọi thủ tục của chuỗi đều chấm, nên các mắt xích cộng đúng thành hiệu hai đầu; bảng ghi thêm hiệu hai đầu đọc theo cặp như bảng so sánh và phần dư giữa hai cách đọc. Đọc trên mọi ô và trên ô có dư địa theo đúng cách tách đã khai báo. Thủ tục nào vắng thì chuỗi bỏ nó (ví dụ `full_v2_prefix` đọc P → K → R → T) | Lệnh riêng `readings_v2 chain`: thêm sáu bước (ba thật, ba chạy thử) và phải dựng lại phần dư địa |
| 8 | Bộ đọc độ đa dạng | Lệnh mới `readings_v2 diversity`, đọc log thành viên (`members/`), không đọc log vòng đời: log thành viên ghi tham số của mọi thành viên ở mọi cửa sổ, nên tập hoạt động của một cửa sổ đọc thẳng được mà không phải dựng lại từ các sự kiện. Ba chỉ số trên vùng chấm (từ `tail_from`): số cấu hình khác nhau trong tập hoạt động mỗi cửa sổ, tỉ lệ challenger được nhận mà trùng một cấu hình đang có, tỉ lệ challenger được nhận mà mang cấu hình mới. Hai cấu hình so theo tham số của hàm dựng đã chuẩn hoá (`canonical_params`), không theo `u` | Đọc log vòng đời: file nhỏ hơn, nhưng phải dựng lại tập hoạt động từ lần sinh, lần thách đấu và lần dừng, và một lỗi dựng lại sẽ không lộ ra |
| 9 | `full_v2_prefix` | Thêm `frozen_reinit`, `frozen_ensemble`, `portfolio_renewal` (+1 755 job; tổng 3 133). Campaign vào `CONTRAST_CAMPAIGNS` với tên ngắn `fixed-scaler`, nên có bước so sánh, bước kiểm đoạn đầu và bước độ đa dạng, mỗi bước có bước chạy thử trên bản thu nhỏ. Bản thu nhỏ chạy hai seed (cách tách dư địa cần hai nửa) trên ba luồng thật của ba khối nguồn: covtype, electricity, rialto (khoảng thời gian chỉ tính được trên ba khối trở lên) | Một campaign scaler cố định riêng: thêm một thư mục, một bộ đọc ghép thư mục và lặp lại các thủ tục chính đã có trong `full_v2_prefix` |
| 10 | Mức trần của quy tắc dư địa trên `full_v2_prefix` | Giữ đúng quy tắc đã khai báo, như trên `full_v2`: trần được kiểm trên mọi thủ tục của mọi so sánh đọc được trong thư mục, nên gồm cả `default` và `scaled_default`. Vì thế tập ô có dư địa dưới scaler cố định không cùng định nghĩa với tập của `e3_mechanism_v2`; phép so hai cách chuẩn hoá chỉ là mô tả | Thêm cờ `--arms` cho `report --contrasts` để giới hạn trần vào các thủ tục cơ chế: tập ô giống định nghĩa của e3, nhưng thêm một cờ mà `--require-declared` phải kiểm |
| 11 | Ba phép kiểm bắt buộc (`GPT-feedback-2.md` mục 2.3) | Phép kiểm đoạn đầu (`followup prefix-identity --strict`) thêm hai cột cho mỗi cặp nhánh: `s_identical` (cùng `s_online`) và `scaling_identical` (cùng cách chuẩn hoá luồng, cùng cách chuẩn hoá đoạn đầu, cùng mã băm của trung bình và độ lệch đã khớp). `PrefixStandardised.summary()` ghi thêm mã băm đó (`fit_sha`). Với `--strict`, một cặp mang giá trị khác thì làm bước thất bại; một cặp thiếu giá trị (lần chạy có trước mã băm) được ghi trong báo cáo, không làm thất bại | Coi thiếu giá trị cũng là thất bại: chặt hơn, nhưng làm hỏng mọi test và thư mục cũ dựng lần chạy không có hai trường đó |
| 12 | `LIFECYCLE_SCHEMA` | Giữ 1: lần sinh của ZPR chỉ thêm một giá trị mới (`"clone_copy"`) cho trường `origin` đã có | Nâng lên 2: mọi bộ đọc kiểm phiên bản phải nhận cả hai |
| 13 | Tên nhóm của `e8_factorial` | Đổi `mechanism_streams_six_arms` thành `mechanism_streams_seven_arms` cho đúng số thủ tục; chưa job v2 nào chạy nên đổi tên không làm lệch manifest nào | Giữ tên cũ: tên nói sai số thủ tục |
| 14 | Tham số quên của SOStream và CluStream (thêm 23/11 theo lời tác giả, sau `GPT-review-2.md` mục 2.3; Task 0) | Mọi bản cài có cơ chế quên được tìm đúng một tham số quên. SOStream: `fading_factor` từ `fixed` vào không gian, `log` trong [0,001; 0,1], đúng khoảng của DBSTREAM vì hai bản cài cùng hàm suy giảm `2^(−λΔt)` với Δt đếm theo mẫu (`stream_speed=1`); `fade_threshold`, `fading_interval`, `stream_speed` vẫn ghim. CluStream: `time_window` vào không gian, `log_int` trong [100; 1 000], từ một phần mười giá trị mặc định 1 000 của River (một cửa sổ) đến chính nó. Bản đầu là [100; 10 000]; tác giả chốt 1 000 ngày 23/11 sau khi đo: với 800 micro-cluster, 20 000 điểm, covtype mất 56 s ở 1 000 và 1 013 s ở 10 000, kdd99 mất 284 s ở 1 000 và quá 39 phút chưa xong ở 10 000, vì cửa sổ dài thì không micro-cluster nào đủ cũ để xoá nên gần như điểm nào cũng gộp cặp gần nhất. Phía quên nhanh, phía drift cần, vẫn được tìm đủ, và một mô hình mới sinh chạy như nhau với mọi giá trị từ 1 000 trở lên trong cửa sổ đầu; `time_gap` vẫn ghim (chu kỳ của bước k-means, không phải tham số quên). Điểm xuất phát giữ giá trị mặc định của River (0,1 và 1 000) | Giữ cố định và nói rõ trong bài: các so sánh cơ chế trên SOStream khi đó không đo được giá trị của trạng thái, vì với 0,1 mô hình xoá một micro-cluster không nhận điểm nào sau chừng 70 đến 170 mẫu |

Về chi phí. Thêm 3 870 job: 1 215 (ZPR trong `e3_mechanism_v2`), 900 (ZPR trong nhóm cơ chế của `e8_factorial`), 1 755 (ba nhánh trong `full_v2_prefix`). ZPR sinh và chấm đúng số mô hình mỗi cửa sổ như tune liên tục, nên một job của nó tốn khoảng như một job tune liên tục; theo tỉ lệ đo ở kế hoạch 5 (1,04 giờ mỗi job tune liên tục, 0,30 giờ mỗi job tune đoạn đầu), 2 115 job ZPR là khoảng 2 200 giờ máy. Ba nhánh của `full_v2_prefix` cũng giữ E hoặc E + C mô hình sau cửa sổ 20, nên ước khoảng 1 700 giờ. Tổng khoảng 3 900 giờ máy, chừng một tuần trên 24 worker; CluStream chiếm phần lớn như mọi campaign. Kế hoạch chạy đi từ 106 lên 116 bước (49 `prelock`, 4 `probe`, 63 `run`).

## Global Constraints

- Không sửa cây `river/` (`AGENTS.md`).
- Mặc định không đổi: mọi chế độ đã có của `freeze_mode` chạy đúng như trước, từng lần sinh, từng lần rút số ngẫu nhiên; một job của thủ tục đã có không có trường mới nào trên dòng tóm tắt, trừ `prefix_scaling_stats.fit_sha` khi job chạy với `--prefix-scaling standard`.
- Tới hết cửa sổ dừng, `clone_after_prefix` chạy đúng một bộ tune với `confstream`, `frozen_prefix` và các nhánh khác (cùng seed, giao thức tất định); test `test_every_freeze_mode_is_identical_to_the_tuner_up_to_the_boundary` phủ nó vì nó lặp qua `FREEZE_MODES`.
- Con của ZPR không bao giờ gọi `SamplerState.offspring` hay `SamplerState.reset`, và không rút số đặt lại.
- File campaign là file sinh: sửa `conf_pipeline/campaigns/build_v2.py` rồi chạy `.venv/bin/python -m conf_pipeline.campaigns.build_v2`; không sửa tay file JSON. Đổi `DECLARED` làm đổi mã băm của `declared_v2.json` trong mọi campaign: đó là điều mong đợi.
- Kế hoạch này không gỡ giá trị nào khỏi `DECLARED["placeholders"]`: việc đó là của tác giả lúc khoá.
- KHÔNG chạy `python -m conf_pipeline.runall --execute` trên `conf_pipeline/campaigns/v2_all.json`, và không chạy `label_reach` vào `conf_pipeline/out/`.
- Mọi chỉ dẫn sửa nằm trong một hàm hoặc một danh sách; giữ nguyên mọi thứ kế hoạch không nhắc tới, nhất là dòng `if __name__ == "__main__":` ở cuối module.
- Lệnh con mới của `readings_v2` có ít nhất một test đi qua `main([...])` và một test chạy qua `subprocess`.
- Chạy test bằng `PYTHONHASHSEED=0 .venv/bin/python -m pytest` từ gốc repo. Không chạy vòng chờ nền kiểu `while pgrep -f pytest`.
- Docstring và chú thích trong code viết bằng tiếng Anh; đoạn của `docs/FULL_RUN_V2.md` và bản thiết kế viết bằng tiếng Việt, văn xuôi; đoạn của bài viết bằng tiếng Anh.
- Không commit, không stage, không stash: tác giả tự commit. Bước cuối của mỗi task ghi câu commit gợi ý vào báo cáo.

## Review Focus

Năm loại đầu vào mà hai lượt góp ý ngầm đòi nhưng dễ hỏng nhất, mỗi loại đã có test ở task sở hữu nó:

1. **Tham số chọn trong danh sách (`choice`) dưới ZPR:** bộ lấy mẫu rút lại tham số này dù độ rộng bằng bao nhiêu; con của ZPR phải mang đúng giá trị của cha, kể cả khi `lam` lớn và `p_reset` bằng 1 (Task 1).
2. **Cha bị thay ngay trong cửa sổ con của nó được chấm:** cấu hình của con vẫn có trong tập hoạt động lúc đầu cửa sổ đó, nên lần nhận con được tính là trùng, không phải mới (Task 5).
3. **Lần chạy có trước mã băm của scaler** (dưới `prefix_scaling="standard"` mà không có `fit_sha`): cặp được ghi là chưa kiểm, không làm phép kiểm thất bại; một cặp có mã băm khác thì làm thất bại (Task 3).
4. **Một thủ tục của chuỗi thiếu một lần lặp** (job lỗi): lần lặp đó rời mọi mắt xích, các mắt xích vẫn cộng đúng thành hiệu hai đầu trên chuỗi, và phần dư so với hiệu đọc theo cặp cho thấy độ lệch (Task 4).
5. **Challenger ở cửa sổ cuối của luồng:** không có cửa sổ sau để biết nó có được nhận hay không; nó được đếm ở `n_unresolved`, không vào mẫu số của hai tỉ lệ (Task 5).

## Định nghĩa dùng trong kế hoạch này

- **P, K, R, SCR, ZPR, T:** tune đoạn đầu (`frozen_prefix`), giữ bộ (`frozen_ensemble`), thay mới bộ (`portfolio_renewal`), thay mới một cấu hình (`frozen_reinit`), nhân bản cha (`clone_after_prefix`), tune liên tục (`confstream`).
- **Nhân bản cha** (`freeze_mode="clone"`): sau cửa sổ dừng, mỗi cửa sổ sinh `e_test` con; mỗi con có cha rút bằng roulette trên tập hoạt động, mang bản chép đúng `u` và `params` của cha, là mô hình mới học lại cửa sổ vừa qua, và thách đấu như con của tune liên tục (lấp chỗ trống nếu tập hoạt động thiếu, rồi đấu với một nạn nhân rút ngoài thành viên tốt nhất).
- **Chuỗi:** dãy thủ tục mà mỗi bước thêm một thành phần; *mắt xích* là hiệu của hai thủ tục liền nhau, đọc trên các cửa sổ mà mọi thủ tục của chuỗi đều chấm; *hiệu hai đầu theo chuỗi* là hiệu của thủ tục cuối và thủ tục đầu trên chính các cửa sổ đó; *hiệu hai đầu theo cặp* là hiệu ấy đọc như bảng so sánh (các cửa sổ hai thủ tục cùng chấm); *phần dư* là hiệu theo cặp trừ hiệu theo chuỗi.
- **Cấu hình chuẩn hoá** (`canonical_params`): tham số của hàm dựng sắp theo tên, số thực viết với 12 chữ số có nghĩa (số thực mang giá trị nguyên viết như số nguyên).

## Bản đồ file

| File | Việc | Task |
|---|---|---|
| `conf_pipeline/spaces.py` | `fading_factor` của SOStream và `time_window` của CluStream vào không gian, docstring đầu module | 0 |
| `tests/test_conf_pipeline.py`, `tests/test_tuning_inherit.py` | Test của nguyên tắc một tham số quên; cặp tham số B khác A ở hai tham số mới | 0 |
| `benchmark/tuning/confstream.py` | `"clone"` vào `FREEZE_MODES`, `"clone_copy"` vào `BIRTH_ORIGINS`, nhánh sinh con | 1 |
| `tests/test_mechanism_branches.py` | Test của chế độ mới, của thủ tục mới và của `fit_sha` | 1, 2, 3 |
| `conf_pipeline/_common.py` | `clone_after_prefix` vào `BRANCH_ARMS` và chú thích | 2 |
| `conf_pipeline/report.py` | Bốn so sánh mới; `CHAINS`, `chain_arms`, `chain_pairs`, `chain_table`; bảng `chain` và mục "Chains" của `contrasts.md` | 2, 4 |
| `conf_pipeline/run.py` | `PrefixStandardised.fit_sha`, trường `fit_sha` của `summary()` | 3 |
| `conf_pipeline/followup.py` | `_scaling_of`, hai cột mới của `prefix_table`, `prefix_verdict` | 3 |
| `tests/test_conf_followup.py` | Test của hai cột và của phán quyết | 3 |
| `tests/test_contrast_chain.py` (mới) | Test của bộ đọc chuỗi | 4 |
| `conf_pipeline/readings_v2.py` | `canonical_params`, `run_diversity`, `diversity_tables`, lệnh `diversity` | 5 |
| `tests/test_v2_readings.py` | Test của bộ đọc độ đa dạng | 5 |
| `conf_pipeline/campaigns/build_v2.py` và các file sinh | Danh sách thủ tục, `DECLARED`, `full_v2_prefix`, `CONTRAST_CAMPAIGNS`, bản thu nhỏ, `diversity_step`, các bước | 6 |
| `tests/test_v2_campaign_files.py` | Số job, tên nhóm, số và thứ tự bước | 6 |
| `docs/FULL_RUN_V2.md`, `docs/superpowers/specs/2026-11-19-prelock-design.md` | Runbook, việc O và P, hàng 7 mới, hàng 8 | 7 |
| `result/otb_full/ecml2027_draft/main.tex`, `supplementary.tex` (ngoài git) | Đồng bộ bài | 8 |

---

### Task 0: Tham số quên của SOStream và CluStream vào không gian tìm kiếm (quyết định 14)

**Files:**
- Modify: `conf_pipeline/spaces.py` (docstring đầu module; `SPACES["CluStream"]`, `SPACES["SOStream"]`)
- Test: `tests/test_conf_pipeline.py`, `tests/test_tuning_inherit.py`

**Interfaces:**
- Produces: `SPACES["SOStream"].names` có `"fading_factor"` (cuối tuple, `log` 0,001–0,1) và `SPACES["SOStream"].fixed` không còn khoá đó; `SPACES["CluStream"].names` có `"time_window"` (cuối tuple, `log_int` 100–1 000). `start_params` cho đúng giá trị cũ (0,1 và 1 000). Quy tắc thừa kế (`benchmark/tuning/inherit.py`) không đổi: SOStream đọc `fading_factor` lúc dùng (suy giảm lười theo thời gian từ lần cập nhật cuối, dưới hệ số của con), CluStream đọc `time_window` lúc dùng.

- [ ] **Step 1: Viết test trước**

Trong `tests/test_conf_pipeline.py`, sau `test_hpstream_start_snaps_its_2000_sample_initialisation_into_the_space`:

```python
#: The forgetting parameter of every protocol implementation that forgets (BIRCH does not).
FORGETTING = {"DenStream": "decaying_factor", "DBSTREAM": "fading_factor", "HPStream": "decaying_factor",
              "RepStream": "decay_rate", "STREAMKMeans": "halflife", "SOStream": "fading_factor",
              "CluStream": "time_window"}


def test_every_implementation_that_forgets_searches_its_forgetting_parameter_and_starts_at_rivers_default():
    for algo, name in FORGETTING.items():
        assert name in spaces.SPACES[algo].names and name not in spaces.SPACES[algo].fixed, algo
    by = lambda algo, name: next(p for p in spaces.SPACES[algo].params if p.name == name)  # noqa: E731
    # SOStream and DBSTREAM decay a weight by 2^(-lambda * samples): one range for both
    so, db = by("SOStream", "fading_factor"), by("DBSTREAM", "fading_factor")
    assert (so.kind, so.lo, so.hi) == (db.kind, db.lo, db.hi) == ("log", 0.001, 0.1)
    tw = by("CluStream", "time_window")
    assert (tw.kind, tw.lo, tw.hi) == ("log_int", 100, 1_000)
    assert spaces.start_params("SOStream", h=1000, d=2)["fading_factor"] == 0.1
    assert spaces.start_params("CluStream", h=1000, d=2)["time_window"] == 1000
    assert spaces.SPACES["CluStream"].fixed == {"time_gap": 100}
    assert spaces.SPACES["SOStream"].fixed == {"fade_threshold": 0.1, "fading_interval": 100, "stream_speed": 1}
```

Trong `tests/test_tuning_inherit.py`, `PARAMS` cho tham số B khác A ở hai tham số mới (câu chú thích "B differs from A in every tuned parameter" giữ đúng): SOStream B thêm `"fading_factor": 0.01`; CluStream A thêm `"time_window": 1000`, B thêm `"time_window": 3000`.

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_pipeline.py -q -k forgetting`
Expected: FAIL (`fading_factor` còn trong `fixed` của SOStream; CluStream chưa có `time_window`).

- [ ] **Step 3: Sửa `spaces.py`**

`SPACES["CluStream"]` thêm cuối tuple `Param("time_window", "log_int", 100, 1_000),`. `SPACES["SOStream"]` thêm cuối tuple `Param("fading_factor", "log", 0.001, 0.1),` và `fixed={"fade_threshold": 0.1, "fading_interval": 100, "stream_speed": 1}`. Docstring đầu module: câu "The ranges of DenStream, CluStream and RepStream are the ones ``hpo_pipeline/space.py`` searches" thêm vế "(CluStream's ``time_window`` excepted, searched here only)"; thêm một đoạn: "Every implementation that forgets searches one forgetting parameter: DenStream's and HPStream's ``decaying_factor``, DBSTREAM's and SOStream's ``fading_factor`` (the same decay, 2^(-lambda * samples), so the same range), RepStream's ``decay_rate``, STREAMKMeans' ``halflife`` and CluStream's ``time_window`` (a micro-cluster whose relevance stamp is older is deleted to make room), from a tenth of River's 1000 up to it, with the measured cost of a longer window (sửa ngày 23/11, xem quyết định 14). BIRCH does not forget. The other settings of a forgetting mechanism (SOStream's ``fade_threshold`` and ``fading_interval``, the ``stream_speed`` of three of them) stay pinned."

- [ ] **Step 4: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_pipeline.py tests/test_tuning_inherit.py tests/test_child_init.py tests/test_tuning_space.py -q`
Expected: PASS. Nếu một test khác khẳng định nguyên danh sách tham số của SOStream hay CluStream, sửa giá trị mong đợi theo không gian mới, không sửa gì khác.

- [ ] **Step 5: Câu commit gợi ý**

`feat(prelock): SOStream's fading_factor and CluStream's time_window enter the search spaces, one forgetting parameter for every implementation that forgets`

---

### Task 1: Chế độ nhân bản cha trong bộ tune (`freeze_mode="clone"`)

**Files:**
- Modify: `benchmark/tuning/confstream.py` (khối chú thích và hằng ở dòng 142–171; vòng sinh con trong `process_window`, chỗ neo `if not self.frozen or mode == "random":`)
- Test: `tests/test_mechanism_branches.py`

**Interfaces:**
- Consumes: `ConfStreamEnsemble._new_member(u, params, state, parent_id, born_window, buffer, origin=..., reset=None, parent=None)`; `roulette_weights`; `Member.u`, `Member.params`, `Member.state`, `Member.id`.
- Produces: `FREEZE_MODES == ("single", "ensemble", "portfolio", "random", "clone")`; `BIRTH_ORIGINS` có `"clone_copy"` ở cuối; `INHERITING_ORIGINS` không đổi (`("evolutionary",)`); sự kiện sinh của con nhân bản có `origin == "clone_copy"`, `reset is None`, `parent_id` là id của cha, không có khoá `init`.

- [ ] **Step 1: Viết test trước**

Trong `tests/test_mechanism_branches.py`, thêm `SamplerState` và hai hằng vào phần import, `BIRTH_ORIGINS` và `INHERITING_ORIGINS` vào dòng import từ `confstream`:

```python
from benchmark.tuning.confstream import (BIRTH_ORIGINS, FREEZE_MODES, INHERITING_ORIGINS, ConfStreamEnsemble,
                                         EnsembleConfig)
from benchmark.tuning.space import Param, ParamSpace, SamplerState, SpaceContext
```

Thêm sau `_trace`:

```python
#: KMeans with a categorical parameter (Minkowski p): the sampler redraws it whatever its width.
SPACE_CHOICE = ParamSpace(
    "KMeans",
    (Param("n_clusters", "log_int", 2, 8), Param("halflife", "log", 0.01, 0.9), Param("p", "choice", values=(1, 2))),
)


def _ensemble_on(space, seed=0, **kw):
    cfg = EnsembleConfig(**{"e_size": 4, "e_test": 2, "lam": 0.05, "p_reset": 0.0, "runtime_factor": None, **kw})
    names = {p.name for p in space.params}
    start = {k: v for k, v in {**START, "p": 2}.items() if k in names}
    return ConfStreamEnsemble(space=space, ctx=CTX, make_adapter=_make_adapter, start_params=[start],
                              config=cfg, rng=np.random.default_rng(seed), seed=seed)


def _run_recording(ens, n_windows=8, h=60):
    """``_run``, recording after each window every live member's ``(u, params)`` by id: a parent is live when its
    child is born, so both are recorded."""
    seen = {}
    record = lambda: seen.update({m.id: (dict(m.u), dict(m.params)) for m in ens.active + ens.test})  # noqa: E731
    ens.initialise(_blob_window(h, 100), window_index=0)
    record()
    reports = []
    for t in range(1, n_windows + 1):
        reports.append(ens.process_window(_blob_window(h, 100 + t), t))
        record()
    return reports, seen


def test_the_clone_mode_and_its_origin_are_declared_and_a_clone_never_inherits_a_model():
    assert FREEZE_MODES[-1] == "clone" and BIRTH_ORIGINS[-1] == "clone_copy"
    assert "clone_copy" not in INHERITING_ORIGINS


def test_parent_clone_children_copy_their_parents_u_and_params_exactly_the_categorical_one_too():
    # a wide width and a reset on every draw would move every child of the tuner; a clone moves nowhere
    ens = _ensemble_on(SPACE_CHOICE, freeze_after_window=2, freeze_mode="clone", lam=0.5, p_reset=1.0)
    reports, seen = _run_recording(ens)
    births = [e for e in ens.drain_events() if e["event"] == "birth" and e["window"] >= 2]
    assert births and all(e["origin"] == "clone_copy" for e in births)
    for e in births:
        assert e["parent_id"] is not None and e["reset"] is None
        assert seen[e["member_id"]] == seen[e["parent_id"]]
    assert all(r.n_reset == 0 for r in reports if r.window_index >= 2)


def test_parent_clone_draws_nothing_from_the_sampler_after_the_freeze(monkeypatch):
    ens = _ensemble_on(SPACE_CHOICE, freeze_after_window=2, freeze_mode="clone")
    ens.initialise(_blob_window(60, 100), window_index=0)
    ens.process_window(_blob_window(60, 101), 1)

    def no_draw(*a, **k):
        raise AssertionError("a parent-clone child drew from the sampler")

    # the freeze happens on window 2, before that window's children are spawned: every later child is a clone
    monkeypatch.setattr(SamplerState, "offspring", no_draw)
    monkeypatch.setattr(SamplerState, "reset", no_draw)
    for t in range(2, 7):
        ens.process_window(_blob_window(60, 100 + t), t)


@pytest.mark.parametrize("child_init", ["fresh", "inherit"])
def test_a_parent_clone_child_is_a_new_model_warm_started_on_the_window_under_either_child_init(child_init):
    ens = _ensemble_on(SPACE_CHOICE, freeze_after_window=2, freeze_mode="clone", child_init=child_init)
    _run(ens, n_windows=5)
    clones = [e for e in ens.drain_events() if e["event"] == "birth" and e["origin"] == "clone_copy"]
    assert clones and all(e["warm_start_samples"] == 60 and "init" not in e for e in clones)
    live = {m.id: m for m in ens.active + ens.test}
    pairs = [(live[e["member_id"]], live[e["parent_id"]]) for e in clones
             if e["member_id"] in live and e["parent_id"] in live]
    assert pairs
    for child, parent in pairs:
        assert child.adapter is not parent.adapter and child.adapter.model is not parent.adapter.model


def test_parent_clone_keeps_the_tuners_replacement_rule_and_no_configuration_outside_the_kept_ensemble():
    ens = _ensemble_on(SPACE_CHOICE, freeze_after_window=2, freeze_mode="clone", lam=0.5)
    _, seen = _run_recording(ens)
    events = ens.drain_events()
    freeze = next(e for e in events if e["event"] == "freeze")
    kept = {str(sorted(seen[i][1].items())) for i in freeze["kept_member_ids"]}
    assert all(str(sorted(m.params.items())) in kept for m in ens.active + ens.test)
    after = [e for e in events if e["event"] == "challenge" and e["window"] > 2]
    assert after and all("slot" not in e for e in after)        # not portfolio renewal's own-slot rule
    assert len(ens.active) == 4
```

Trong `test_freeze_modes_are_validated`, thêm trước khối `shadow_size`:

```python
    with pytest.raises(ValueError):
        EnsembleConfig(freeze_mode="clone")
    with pytest.raises(ValueError):
        EnsembleConfig(freeze_mode="clone", freeze_after_window=2, reinit_after_freeze=True)
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_mechanism_branches.py -q`
Expected: các test mới FAIL (`freeze_mode must be one of ...`, `FREEZE_MODES[-1] == "random"`); test ranh giới vẫn qua, vì nó chỉ lặp qua các chế độ đã có và chưa phủ chế độ mới.

- [ ] **Step 3: Sửa `confstream.py`**

Ở dòng 145–150, câu chú thích của `BIRTH_ORIGINS` thêm vế cuối và tuple thêm phần tử:

```python
#: Where a member came from (``birth`` events): one of the explicit starts, an offspring of a start
#: drawn when the ensemble is filled, a child of the evolutionary or the uniform sampler, a fresh
#: copy of the frozen configuration (``reinit_after_freeze``), a fresh copy of one configuration
#: of the frozen portfolio (``freeze_mode="portfolio"``), or a fresh model with an exact copy of
#: the configuration of a parent drawn as the tuner draws it (``freeze_mode="clone"``).
BIRTH_ORIGINS: tuple[str, ...] = ("start", "initial_offspring", "evolutionary", "uniform", "reinit_copy",
                                  "portfolio_copy", "clone_copy")
```

Trong khối chú thích của `FREEZE_MODES`, thêm sau gạch đầu dòng `random`:

```python
#: - ``clone``: parent-clone renewal. Tuning goes on with the same schedule, the same roulette draw of a
#:   parent and the same replacement rule (fill, then challenge a member other than the best), but every
#:   later child is a fresh model, warm-started on the window, of an exact copy of its parent's ``u`` and
#:   ``params``: no draw from the sampler, so the categorical parameters, which the sampler redraws
#:   whatever its width, are copied as well, and no reset. Only the configurations held at the freeze
#:   can ever be active again; continued tuning minus this mode is configuration perturbation under
#:   parent-clone renewal.
FREEZE_MODES: tuple[str, ...] = ("single", "ensemble", "portfolio", "random", "clone")
```

Câu chú thích của `INHERITING_ORIGINS` thêm `clone_copy` vào danh sách các lần sinh luôn dựng mới: "... and the renewals after a freeze (``reinit_copy``, ``portfolio_copy``, ``clone_copy``, fresh models by definition) are built anew under either setting; ...". Tuple giữ nguyên.

Trong `process_window`, ở chỗ tính `n_spawn`:

```python
        if not self.frozen or mode in ("random", "clone"):
            n_spawn = self.cfg.e_test
```

Trong vòng `for _ in range(n_spawn):`, chèn ngay sau khối `if self.frozen and mode == "portfolio": ... continue` và trước dòng `reset = None`:

```python
            if self.frozen and mode == "clone":
                # parent-clone renewal: the parent drawn as the tuner draws it, its configuration copied exactly
                # (no sampler call, no reset); the child is a fresh model, never the parent's state
                parent = self.active[int(self.rng.choice(len(self.active), p=parent_w))]
                self.test.append(self._new_member(dict(parent.u), dict(parent.params), parent.state, parent.id,
                                                  window_index, buffer, origin="clone_copy"))
                continue
```

Không truyền `parent=` cho `_new_member`: tham số đó chỉ dùng để thừa kế mô hình, và con nhân bản không thừa kế.

- [ ] **Step 4: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_mechanism_branches.py tests/test_confstream.py tests/test_child_init.py -q`
Expected: PASS. Nếu `test_confstream.py` có test khẳng định nguyên `BIRTH_ORIGINS` hay `FREEZE_MODES` (dòng 988 nhắc `random_after_prefix`), sửa giá trị mong đợi theo hai tuple mới, không sửa gì khác.

- [ ] **Step 5: Câu commit gợi ý**

`feat(prelock): parent-clone renewal, a freeze mode whose children copy their parent's configuration exactly`

---

### Task 2: Thủ tục `clone_after_prefix` và các so sánh của nó

**Files:**
- Modify: `conf_pipeline/_common.py` (chú thích và `BRANCH_ARMS`, dòng 234–243)
- Modify: `conf_pipeline/report.py` (docstring đầu module dòng 24–30; `CONTRASTS` dòng 1496–1525)
- Test: `tests/test_mechanism_branches.py`

**Interfaces:**
- Consumes: `FREEZE_MODES` có `"clone"` (Task 1); `run.arm_config` (nhánh `elif arm in C.BRANCH_ARMS:` không đổi).
- Produces: `C.BRANCH_ARMS == {"frozen_ensemble": "ensemble", "portfolio_renewal": "portfolio", "clone_after_prefix": "clone", "random_after_prefix": "random"}` (đúng thứ tự này: Task 6 dựa vào nó); bốn hàng mới trong `report.CONTRASTS`.

- [ ] **Step 1: Viết test trước**

Thêm vào `tests/test_mechanism_branches.py`:

```python
def test_the_parent_clone_arm_is_a_branch_arm_read_against_renewal_prefix_and_the_tuner():
    from conf_pipeline import report

    assert list(C.BRANCH_ARMS.items()) == [("frozen_ensemble", "ensemble"), ("portfolio_renewal", "portfolio"),
                                           ("clone_after_prefix", "clone"), ("random_after_prefix", "random")]
    pairs = {(a, b) for a, b, _ in report.CONTRASTS}
    assert {("clone_after_prefix", "portfolio_renewal"), ("confstream", "clone_after_prefix"),
            ("clone_after_prefix", "frozen_prefix"), ("clone_after_prefix", "frozen_prefix_matched")} <= pairs
    assert ("confstream", "portfolio_renewal") in pairs                       # kept, now descriptive
    assert "clone_after_prefix" in report.ceiling_arms(
        ["frozen_prefix", "frozen_ensemble", "portfolio_renewal", "clone_after_prefix", "confstream"])


def test_a_parent_clone_job_runs_end_to_end_and_records_its_mode(tmp_path):
    from conf_pipeline.spaces import SPACES, start_params

    algo = "STREAMKMeans"
    data = [({"a": 5.0 * (i % 2) + random.Random(i).gauss(0, 0.1), "b": random.Random(-i).gauss(0, 0.1)}, i % 2)
            for i in range(800)]
    member_log = tmp_path / "m.jsonl"
    rows = R.run_ensemble(algo=algo, space=SPACES[algo], start=[start_params(algo, 100, d=2)], dataset=data,
                          fold="static_easy", seed=1, arm="clone_after_prefix",
                          cfg=EnsembleConfig(e_size=3, e_test=2, runtime_factor=None), h=100, n_samples=800,
                          lam=0.05, member_log=member_log, freeze_after_window=3)
    summary = rows[-1]
    assert summary["status"] == "ok" and summary["freeze_mode"] == "clone"
```

`test_branch_arms_are_runnable_and_map_to_their_mode` (đã có) phủ việc `run.arm_config` đặt `freeze_mode="clone"` và `freeze_after_window=20`, vì nó lặp qua `C.BRANCH_ARMS`.

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_mechanism_branches.py -q -k "parent_clone_arm or parent_clone_job"`
Expected: FAIL (`KeyError`/khác danh sách).

- [ ] **Step 3: Sửa `_common.py`**

Trong khối chú thích trên `BRANCH_ARMS`, thêm sau vế của `portfolio_renewal`: "``clone_after_prefix`` goes on tuning with children that copy their parent's configuration exactly (fresh models, the tuner's parent draw and replacement rule: parent-clone renewal)," rồi giữ vế `random_after_prefix`. Câu cuối của khối ("every branch and ``confstream``/... share the same ensemble up to the boundary") giữ nguyên. Thay dict:

```python
BRANCH_ARMS: dict[str, str] = {"frozen_ensemble": "ensemble", "portfolio_renewal": "portfolio",
                               "clone_after_prefix": "clone", "random_after_prefix": "random"}
```

- [ ] **Step 4: Sửa `report.py`**

Trong `CONTRASTS`, chèn ngay sau hàng `("confstream", "portfolio_renewal", ...)`:

```python
    ("clone_after_prefix", "portfolio_renewal", "branch: the renewal-policy transition: the tuner's renewal (a parent "
                                                "drawn by roulette, a fresh model of its configuration replacing any "
                                                "member but the best) against renewing the kept portfolio in "
                                                "rotation, each fresh model meeting its own configuration's"),
    ("confstream", "clone_after_prefix", "branch: configuration perturbation under parent-clone renewal: the "
                                         "tuner's children against exact copies of their parents' configurations, "
                                         "same parent draw, schedule and replacement rule"),
```

Sửa câu của hàng `("confstream", "portfolio_renewal", ...)` thành: `"branch: changing configurations beyond renewing the portfolio (with the difference of replacement rule; the chain reads it as the two links through clone_after_prefix)"`.

Chèn sau hàng `("random_after_prefix", "frozen_prefix", ...)`:

```python
    ("clone_after_prefix", "frozen_prefix", "branch: parent-clone renewal against the frozen single model"),
```

Chèn sau hàng `("portfolio_renewal", "frozen_prefix_matched", ...)`:

```python
    ("clone_after_prefix", "frozen_prefix_matched", "equal budget: parent-clone renewal against the same budget "
                                                    "spent before the freeze"),
```

Docstring đầu module (dòng 24–30): thêm `clone_after_prefix` vào danh sách các nhánh được đọc so với `frozen_prefix`, và thêm `clone_after_prefix-portfolio_renewal`, `confstream-clone_after_prefix` vào danh sách các so sánh giữa nhánh; câu khác giữ nguyên.

- [ ] **Step 5: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_mechanism_branches.py tests/test_mechanism_costs.py tests/test_conf_followup.py tests/test_conf_campaign.py -q`
Expected: PASS.

- [ ] **Step 6: Câu commit gợi ý**

`feat(prelock): the parent-clone arm and its contrasts against renewal, prefix and the tuner`

---

### Task 3: Phép kiểm scaler và `s` giống nhau giữa các nhánh

**Files:**
- Modify: `conf_pipeline/run.py` (`PrefixStandardised`, dòng 895–950; thêm `import hashlib` vào khối import đầu file)
- Modify: `conf_pipeline/followup.py` (`PREFIX_COLS` dòng 679; `prefix_table` dòng 733–819; `prefix_verdict` dòng 2275–2305; phần viết `prefix-identity.md` trong `cmd_prefix_identity`)
- Test: `tests/test_mechanism_branches.py`, `tests/test_conf_followup.py`

**Interfaces:**
- Consumes: dòng tóm tắt của `run.py`: `s_online` (luôn ghi), `stream_scaling` (luôn ghi), `prefix_scaling` và `prefix_scaling_stats` (khi chạy với `--prefix-scaling`).
- Produces: `PrefixStandardised.fit_sha() -> str | None`; `summary()["fit_sha"]`; `followup._scaling_of(runs) -> dict[str, tuple]`; hai cột cuối mới của `PREFIX_COLS`: `"s_identical"`, `"scaling_identical"` (True, False hoặc rỗng); `prefix_verdict` trả False khi một cột mang False, và câu của nó thêm vế `"N with another s"`, `"N with another scaling"`.

- [ ] **Step 1: Viết test trước**

Trong `tests/test_mechanism_branches.py`, cuối `test_prefix_standardised_fits_on_the_first_window_only`:

```python
    sha = summ["fit_sha"]
    assert isinstance(sha, str) and len(sha) == 16
    assert R.PrefixStandardised(data, h=4).fit_sha() is None                     # nothing fitted before the stream is read
    again = R.PrefixStandardised(data, h=4)
    list(again)
    assert again.fit_sha() == sha                                                # the same first window, the same hash
    other = R.PrefixStandardised(data, h=5)
    list(other)
    assert other.fit_sha() != sha
```

Trong `test_run_ensemble_writes_shadow_and_prediction_logs_and_the_cost_fields`, thêm sau dòng khẳng định `prefix_scaling_stats`:

```python
    assert len(summary["prefix_scaling_stats"]["fit_sha"]) == 16
```

Trong `tests/test_conf_followup.py`, sau `test_prefix_identity_strict_fails_after_writing_its_tables_when_a_pair_parts_before_the_freeze`:

```python
def test_prefix_identity_strict_fails_when_two_branches_read_another_s_or_another_scaling(tmp_path, capsys):
    out = _arms_dir(tmp_path, layout={"k_drift": ("default", "confstream", "frozen_prefix")})
    rows = list(C.read_jsonl(out / "runs.jsonl"))
    for r in rows:
        r.update(s_online=0.5, stream_scaling="none", prefix_scaling="standard",
                 prefix_scaling_stats={"fitted_on_samples": 1000, "fit_sha": "aaaaaaaaaaaaaaaa"})
    _write(out / "runs.jsonl", rows)
    assert _strict(out, capsys) == (0, "prefix identity: 2 of 2 pairs identical through the freeze by pred_sha")
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    assert t["s_identical"].all() and t["scaling_identical"].all()
    frozen = next(i for i, r in enumerate(rows) if r["arm"] == "frozen_prefix" and r["seed"] == 1)
    rows[frozen]["s_online"] = 0.6
    _write(out / "runs.jsonl", rows)
    code, line = _strict(out, capsys)
    assert code == 1 and line.endswith("; 1 with another s")
    rows[frozen].update(s_online=0.5, prefix_scaling_stats={"fitted_on_samples": 1000, "fit_sha": "bbbbbbbbbbbbbbbb"})
    _write(out / "runs.jsonl", rows)
    code, line = _strict(out, capsys)
    assert code == 1 and line.endswith("; 1 with another scaling")


def test_a_pair_whose_runs_predate_the_scaling_hash_is_reported_unchecked_not_failed(tmp_path, capsys):
    out = _arms_dir(tmp_path, layout={"k_drift": ("default", "confstream", "frozen_prefix")})
    rows = list(C.read_jsonl(out / "runs.jsonl"))
    for r in rows:
        r.update(s_online=0.5, prefix_scaling="standard", prefix_scaling_stats={"fitted_on_samples": 1000})
    _write(out / "runs.jsonl", rows)
    assert _strict(out, capsys)[0] == 0
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    assert t["s_identical"].all() and t["scaling_identical"].isna().all()
    md = (out / "report" / "followup" / "prefix-identity" / "prefix-identity.md").read_text(encoding="utf-8")
    assert "2 pairs could not be checked for one scaling" in md
```

`_arms_dir` mặc định không ghi `s_online` hay trường scaler nào, nên mọi test cũ của phép kiểm đoạn đầu giữ nguyên câu cuối: hai cột mới để trống, không làm thất bại và không thêm vế nào.

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_mechanism_branches.py tests/test_conf_followup.py -q -k "prefix_standardised or shadow_and_prediction or another_s or predate"`
Expected: FAIL (`KeyError: 'fit_sha'`, thiếu cột).

- [ ] **Step 3: Sửa `run.py`**

Thêm `import hashlib` vào khối import chuẩn đầu file (sau `import argparse`). Trong `PrefixStandardised`, thêm phương thức trước `summary` và thêm khoá vào `summary`:

```python
    def fit_sha(self) -> str | None:
        """A hash of the statistics fitted on the first window (feature -> mean, scale): two runs with the same hash
        read the same transformation. None before the stream is read."""
        if self.mean is None:
            return None
        blob = json.dumps({"mean": self.mean, "scale": self.scale}, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def summary(self) -> dict:
        return {"fitted_on_samples": self.h, "n_features": len(self.mean or {}),
                "n_constant_features": int(self.n_constant), "n_passthrough_values": int(self.n_passthrough),
                "fit_sha": self.fit_sha()}
```

- [ ] **Step 4: Sửa `followup.py`**

`PREFIX_COLS` thêm hai phần tử cuối: `"s_identical", "scaling_identical"`.

Thêm trước `prefix_table`:

```python
def _scaling_of(runs: pd.DataFrame) -> dict:
    """jobkey -> (s, scaling) of each run: ``s_online``, the distance unit the run's search space was set in, and
    (stream scaling, prefix scaling, hash of the statistics the prefix scaling fitted). A field a run lacks reads
    None; under a prefix scaling, a run without the hash (made before it was logged) has scaling None."""
    out = {}
    for key, r in zip(_jobkeys(runs), runs.to_dict("records")):
        s = report._num(r.get("s_online"))
        prefix = report._none(r.get("prefix_scaling"))
        stats = r.get("prefix_scaling_stats")
        fit = stats.get("fit_sha") if isinstance(stats, dict) else None
        stream = report._none(r.get("stream_scaling")) or "none"
        out[key] = (s, None if prefix is not None and fit is None else (stream, prefix, fit))
    return out


def _same(a, b) -> bool | None:
    """True or False when both sides carry a value, None when either lacks one."""
    return None if a is None or b is None else a == b
```

Trong `prefix_table`, sau dòng `freeze = frozen_windows(runs)`: `scaling = _scaling_of(runs)`. Trong vòng `for a, b in pairs:`, ngay sau khi dựng `row = {...}` và trước khối `if ma is None or mb is None:`:

```python
            (sa, ka), (sb, kb) = scaling.get(ja, (None, None)), scaling.get(jb, (None, None))
            row.update(s_identical=_same(sa, sb), scaling_identical=_same(ka, kb))
```

Docstring của `prefix_table` thêm một gạch đầu dòng: "``s_identical`` / ``scaling_identical``: whether the two runs set their search space in the same distance unit ``s`` and read the stream through the same scaling (the stream scaling, the prefix scaling and the hash of the statistics it fitted); empty when either run does not record it. The branches share the stream, so these hold unless a run was made under another protocol."

Trong `prefix_verdict`, sau dòng tính `unhashed`:

```python
    flag = lambda c: t[c].astype(str).eq("False") if c in t else pd.Series(False, index=t.index)  # noqa: E731
    other_s, other_scaling = flag("s_identical"), flag("scaling_identical")
```

thêm vào cuối danh sách `parts`, trước vòng `for status, n in ...`:

```python
    if other_s.any():
        parts.append(f"{int(other_s.sum())} with another s")
    if other_scaling.any():
        parts.append(f"{int(other_scaling.sum())} with another scaling")
```

và đổi dòng trả về thành `return bool((identical & ~parted & ~other_s & ~other_scaling).all()), "; ".join(parts)`. Thêm vào docstring: "A pair whose two runs record another ``s`` or another scaling (``s_identical`` or ``scaling_identical`` False) is not certified; one that does not record them is not held against."

Thứ tự vế trong câu: đặt hai vế mới trước các vế `sha_status` khác "logged", để test ở Step 1 (`line.endswith("; 1 with another s")`) đúng khi mọi cặp đều logged.

Trong `cmd_prefix_identity`, sau đoạn "## Certification by `pred_sha`" (sau khối `if table.empty: ... else: ...`), thêm:

```python
    if len(table) and "s_identical" in table:
        miss = int((table["s_identical"].isna() | table["scaling_identical"].isna()).sum())
        bad_s = int(table["s_identical"].astype(str).eq("False").sum())
        bad_k = int(table["scaling_identical"].astype(str).eq("False").sum())
        lines += ["## The same distance unit and scaling", "",
                  "Each pair's two runs must set their search space in the same `s` (`s_online`) and read the "
                  "stream through the same scaling: the stream scaling, the prefix scaling and the hash of the "
                  "statistics it fitted on the first window (`prefix_scaling_stats.fit_sha`). "
                  f"{bad_s} pairs record another `s` and {bad_k} another scaling; both fail `--strict`. "
                  + (f"{miss} pairs could not be checked for one scaling or one `s` (a run that does not record it, "
                     "made before it was logged); they are not held against." if miss else ""), ""]
```

Câu trong test thứ hai của Step 1 khớp với vế "`{miss} pairs could not be checked for one scaling`".

- [ ] **Step 5: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_mechanism_branches.py tests/test_conf_followup.py -q`
Expected: PASS, kể cả mọi test cũ của `prefix-identity` (câu cuối của chúng không đổi).

- [ ] **Step 6: Câu commit gợi ý**

`feat(prelock): prefix identity also checks that the branches share s and the scaling fitted on the first window`

---

### Task 4: Bộ đọc chuỗi trong `report --contrasts`

**Files:**
- Modify: `conf_pipeline/report.py` (sau `ceiling_arms`; cuối `contrast_tables` và dict trả về; `write_contrasts` trước dòng `lines += ["## Coverage per arm", ...]`)
- Create: `tests/test_contrast_chain.py`

**Interfaces:**
- Consumes: `analysis_support.arm_windows(tw, arm, metric)` (cột `algo, fold, replicate, model_seed, window, value`), `analysis_support.paired_contrast`, `analysis_support.aggregate_contrast` (bảng `groups`: hàng `level == "group"`, `unit` là nhóm luồng hoặc `all`, `delta_block_mean`, `ci_low`, `ci_high`, `n_blocks`, `n_cells`), `analysis_support.crossfit_groups`, `analysis_support._group_block`, `AS.METRICS`, `HEADROOM_SUBSET`; danh sách `readings` mà `contrast_tables` dựng (`(tên nửa lọc, cửa sổ đọc, tập ô)`).
- Produces: `CHAINS: dict[str, tuple[str, ...]]`, `CHAIN_COLS`, `chain_arms(chain, present) -> list[str]`, `chain_pairs(tw, arms, metric) -> dict[str, pd.DataFrame]` (khoá `"<a>-<b>"`), `chain_table(filled_tw, readings, split, threshold, n_boot, boot_seed, level) -> pd.DataFrame`; khoá `"chain"` trong dict của `contrast_tables`, file `chain.csv`.

- [ ] **Step 1: Viết test trước**

Tạo `tests/test_contrast_chain.py`:

```python
"""The chain reading of the mechanism contrasts (report.chain_table): links read on the windows every arm of the
chain scores, so that they sum to the chain's two ends, and the residual against the pairwise reading."""

from __future__ import annotations

import pandas as pd
import pytest

from conf_pipeline import report

MAIN = list(report.CHAINS["main"])


def _tw(values: dict, windows=range(22, 26), drop=()) -> pd.DataFrame:
    """Tail windows of one algorithm on three real streams (three source blocks), two tuner seeds: ``values[arm]`` is
    the arm's ARI on every window; ``drop`` holds (arm, fold, seed, window) left out."""
    rows = []
    for fold in ("covtype", "electricity", "rialto"):
        for seed in (101, 102):
            for arm, v in values.items():
                for w in windows:
                    if (arm, fold, seed, w) in drop:
                        continue
                    rows.append({"algo": "SOStream", "fold": fold, "arm": arm, "seed": seed, "tuner_seed": seed,
                                 "model_seed": 201, "config_id": None, "window": w, "lag_ari_win": v,
                                 "lag_nmi_win": None})
    return pd.DataFrame(rows)


def test_a_chain_needs_its_two_ends_and_one_arm_between():
    assert report.chain_arms("main", MAIN) == MAIN
    assert report.chain_arms("main", ["frozen_prefix", "frozen_ensemble", "portfolio_renewal", "confstream"]) == \
        ["frozen_prefix", "frozen_ensemble", "portfolio_renewal", "confstream"]          # full_v2_prefix
    assert report.chain_arms("main", ["frozen_prefix", "confstream"]) == []
    assert report.chain_arms("single_configuration", ["frozen_prefix", "frozen_reinit"]) == []


def test_the_links_sum_to_the_chain_anchor_on_every_replicate():
    tw = _tw(dict(zip(MAIN, (0.1, 0.2, 0.25, 0.4, 0.5))))
    found = report.chain_pairs(tw, MAIN, "lag_ari_win")
    links = [f"{b}-{a}" for a, b in zip(MAIN, MAIN[1:])]
    assert list(found) == [*links, "confstream-frozen_prefix"]
    total = sum(found[k].set_index(["fold", "replicate"])["delta"] for k in links)
    anchor = found["confstream-frozen_prefix"].set_index(["fold", "replicate"])["delta"]
    assert (total - anchor).abs().max() == pytest.approx(0.0, abs=1e-12)
    assert found["clone_after_prefix-portfolio_renewal"]["delta"].tolist() == pytest.approx([0.15] * 6)


def test_a_window_one_arm_lacks_leaves_every_link_and_the_residual_shows_it():
    # clone_after_prefix lacks window 25 of one replicate; confstream reads much higher there
    values = dict(zip(MAIN, (0.1, 0.2, 0.25, 0.4, 0.5)))
    tw = _tw(values, drop={("clone_after_prefix", "covtype", 101, 25)})
    tw.loc[(tw["arm"] == "confstream") & (tw["fold"] == "covtype") & (tw["seed"] == 101) & (tw["window"] == 25),
           "lag_ari_win"] = 0.9
    found = report.chain_pairs(tw, MAIN, "lag_ari_win")
    row = lambda k: found[k][(found[k]["fold"] == "covtype") & (found[k]["replicate"] == 101)].iloc[0]  # noqa: E731
    assert row("confstream-frozen_prefix")["n_common"] == 3 and row("confstream-frozen_prefix")["delta"] == \
        pytest.approx(0.4)
    table = report.chain_table(tw, [], None, 0.05, 200, 0, 0.95)
    main = table[(table["chain"] == "main") & (table["subset"] == "all") & (table["group"] == "all")]
    by = main.set_index("term")["delta"]
    assert by["residual"] == pytest.approx(by["pairwise_anchor"] - by["chain_anchor"])
    assert by["residual"] > 0                                     # the pairwise reading holds the window the chain left out
    links = main[main["term"] == "link"]["delta"].sum()
    assert links == pytest.approx(by["chain_anchor"])


def test_the_chain_table_has_its_columns_and_its_four_terms():
    tw = _tw(dict(zip(MAIN, (0.1, 0.2, 0.25, 0.4, 0.5))))
    table = report.chain_table(tw, [], None, 0.05, 200, 0, 0.95)
    assert list(table.columns) == report.CHAIN_COLS
    assert set(table["chain"]) == {"main"}                        # no frozen_reinit here: one chain only
    assert set(table["term"]) == {"link", "chain_anchor", "pairwise_anchor", "residual"}
```

Test cuối kiểm hình bảng. Test tích hợp với `write_contrasts` nằm ở Task 6 (bước chạy thử của `e3 contrasts` trên bản thu nhỏ đi qua mã này).

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_contrast_chain.py -q`
Expected: FAIL (`AttributeError: module 'conf_pipeline.report' has no attribute 'CHAINS'`).

- [ ] **Step 3: Viết mã trong `report.py`**

Thêm ngay sau `ceiling_arms`:

```python
#: The chains the mechanism contrasts are read along (``chain.csv`` of ``report --contrasts``): each adds one
#: ingredient per link, from prefix tuning to continued tuning. ``main``: continued selection (kept ensemble),
#: portfolio renewal, the renewal-policy transition (parent-clone renewal) and configuration perturbation under
#: parent-clone renewal; ``single_configuration``: renewal of the one selected configuration, then every other
#: configuration under the tuner's replacement rule. A dir that lacks an arm between the two ends reads the chain
#: without it (full_v2_prefix runs no parent-clone renewal).
CHAINS: dict[str, tuple[str, ...]] = {
    "main": ("frozen_prefix", "frozen_ensemble", "portfolio_renewal", "clone_after_prefix", "confstream"),
    "single_configuration": ("frozen_prefix", "frozen_reinit", "confstream"),
}
CHAIN_COLS = ["chain", "arms", "metric", "subset", "group", "term", "contrast", "delta", "ci_low", "ci_high",
              "n_blocks", "n_cells"]
#: ``model_seed`` of a run without one, while the arms' windows are matched (a null key matches nothing reliably).
_NO_MODEL_SEED = -1


def chain_arms(chain: str, present) -> list[str]:
    """The arms of ``CHAINS[chain]`` that ``present`` holds, in the chain's order, when both ends are among them and
    at least one arm between (without one the chain is the anchor contrast alone); else []."""
    have = set(present)
    arms = [a for a in CHAINS[chain] if a in have]
    first, last = CHAINS[chain][0], CHAINS[chain][-1]
    return arms if len(arms) >= 3 and arms[0] == first and arms[-1] == last else []


def chain_pairs(tw: pd.DataFrame, arms: list[str], metric: str) -> dict[str, pd.DataFrame]:
    """Per link of ``arms`` (each arm minus the one before it, keyed ``"<a>-<b>"``) and for the anchor (last minus
    first): rows shaped as ``analysis_support.paired_contrast``'s (``algo, fold, group, block, replicate,
    model_seed, delta, n_common``), every replicate read on the windows that EVERY arm of the chain scores for it,
    so that on each replicate the links sum to the anchor. A replicate one arm lacks is in no row."""
    from . import analysis_support as AS

    key = ["algo", "fold", "replicate", "model_seed"]
    per = {}
    for a in arms:
        w = AS.arm_windows(tw, a, metric)
        per[a] = w.assign(model_seed=w["model_seed"].astype(object).where(w["model_seed"].notna(), _NO_MODEL_SEED))
    common = None
    for a in arms:
        k = per[a][[*key, "window"]]
        common = k if common is None else common.merge(k, on=[*key, "window"])
    n_common = common.groupby(key).size().rename("n_common")
    means = {a: per[a].merge(common, on=[*key, "window"]).groupby(key)["value"].mean() for a in arms}
    out = {}
    for a, b in [*((hi, lo) for lo, hi in zip(arms, arms[1:])), (arms[-1], arms[0])]:
        d = (means[a] - means[b]).rename("delta").to_frame().join(n_common).reset_index()
        gb = [AS._group_block(f) for f in d["fold"]]
        d["group"], d["block"] = [g for g, _ in gb], [blk for _, blk in gb]
        d["model_seed"] = d["model_seed"].where(d["model_seed"] != _NO_MODEL_SEED, None)
        out[f"{a}-{b}"] = d
    return out


def chain_table(filled_tw: pd.DataFrame, readings, split, threshold: float, n_boot: int, boot_seed: int,
                level: float) -> pd.DataFrame:
    """Per chain of ``CHAINS`` the dir holds (``chain_arms``), metric and subset, per stream group (and ``all``):

    - ``link``: each arm minus the one before it, on the windows all arms of the chain score (``chain_pairs``);
    - ``chain_anchor``: last minus first on those windows, which the links sum to;
    - ``pairwise_anchor``: last minus first as the contrast table reads it (``paired_contrast``: the windows the
      two score);
    - ``residual``: pairwise minus chain anchor: what the windows and replicates an arm of the chain lacks move.

    Every term is aggregated by ``aggregate_contrast`` (its ``group`` rows: cells, algorithms within a source
    block, blocks), so ``delta`` is on the scale of the contrast table's ``delta_block_mean``. Subsets: ``all``,
    and ``headroom`` when the headroom rule let cells in (``readings``, as ``contrast_tables`` builds them): each
    filtering half's cells read on the other half's windows; under ``crossfit`` each direction aggregated apart
    and the two averaged (``crossfit_groups``), otherwise the readings pooled, as for the contrasts."""
    from . import analysis_support as AS

    rows = []
    present = set(filled_tw["arm"]) if len(filled_tw) else set()
    for chain in CHAINS:
        arms = chain_arms(chain, present)
        if not arms:
            continue
        anchor = f"{arms[-1]}-{arms[0]}"
        for metric, col in AS.METRICS.items():
            if col not in filled_tw or filled_tw[col].notna().sum() == 0:
                continue
            subsets = [("all", [("all", filled_tw, None)])]
            if any(ok for _, _, ok in readings):
                subsets.append((HEADROOM_SUBSET, list(readings)))
            for subset, parts in subsets:
                terms: dict[str, list[pd.DataFrame]] = {}
                for _, read_tw, ok in parts:
                    found = chain_pairs(read_tw, arms, col)
                    found["pairwise"] = AS.paired_contrast(read_tw, arms[-1], arms[0], col)
                    for term, q in found.items():
                        if ok is not None:
                            q = q[[(al, f) in ok for al, f in zip(q["algo"], q["fold"])]]
                        terms.setdefault(term, []).append(q)
                got = {}
                for term, qs in terms.items():
                    if subset == HEADROOM_SUBSET and split == "crossfit":
                        both = {name: AS.aggregate_contrast(q, threshold, n_boot, boot_seed, level)
                                for (name, _, _), q in zip(parts, qs)}
                        g = AS.crossfit_groups(both, n_boot, boot_seed)
                    else:
                        g = AS.aggregate_contrast(pd.concat(qs, ignore_index=True), threshold, n_boot, boot_seed,
                                                  level)["groups"]
                    got[term] = g[g["level"] == "group"].set_index("unit") if len(g) else pd.DataFrame()
                base = {"chain": chain, "arms": ",".join(arms), "metric": metric, "subset": subset}
                for term, g in got.items():
                    kind = ("pairwise_anchor" if term == "pairwise" else "chain_anchor" if term == anchor
                            else "link")
                    for unit, r in g.iterrows():
                        rows.append({**base, "group": unit, "term": kind,
                                     "contrast": anchor if term == "pairwise" else term,
                                     "delta": r["delta_block_mean"], "ci_low": r.get("ci_low"),
                                     "ci_high": r.get("ci_high"), "n_blocks": r.get("n_blocks"),
                                     "n_cells": r.get("n_cells")})
                pw, ca = got.get("pairwise", pd.DataFrame()), got.get(anchor, pd.DataFrame())
                for unit in [u for u in pw.index if u in ca.index]:
                    rows.append({**base, "group": unit, "term": "residual", "contrast": anchor,
                                 "delta": pw.at[unit, "delta_block_mean"] - ca.at[unit, "delta_block_mean"],
                                 "ci_low": None, "ci_high": None, "n_blocks": pw.at[unit, "n_blocks"],
                                 "n_cells": pw.at[unit, "n_cells"] if "n_cells" in pw else None})
    return pd.DataFrame(rows, columns=CHAIN_COLS)
```

Trong `contrast_tables`, ngay trước dòng `cat = lambda xs: ...`:

```python
    chain = chain_table(filled_tw, readings, split, threshold, n_boot, boot_seed, level)
```

và thêm `"chain": chain,` vào dict trả về, sau `"groups": cat(groups),`. Docstring của `contrast_tables` thêm một câu: "``chain``: the contrasts read along ``CHAINS`` (``chain_table``)."

Vòng ghi CSV của `write_contrasts` ghi `chain.csv` mà không cần sửa. Trong `write_contrasts`, ngay trước `lines += ["## Coverage per arm", ...]`:

```python
    ch = t["chain"]
    if len(ch):
        lines += ["## Chains", "",
                  "Each chain adds one ingredient per link, from prefix tuning to continued tuning (`CHAINS`). The "
                  "links are read on the windows every procedure of the chain scores, replicate by replicate, so "
                  "they sum to the chain anchor (last minus first on those windows). The pairwise anchor is the same "
                  "difference as the contrast above reads it, on the windows the two procedures score; the residual "
                  "(pairwise minus chain anchor) is what the windows and replicates a procedure of the chain lacks "
                  "move. The links are not an additive causal decomposition: another order of the ingredients would "
                  "give each another share. Per link: `chain.csv`.", "",
                  _md_table(ch[(ch["term"] != "link") & (ch["metric"] == "ari")],
                            ["chain", "subset", "group", "term", "delta", "n_blocks", "n_cells"], 4), ""]
```

- [ ] **Step 4: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_contrast_chain.py tests/test_mechanism_costs.py tests/test_conf_report.py tests/test_point_support.py -q`
Expected: PASS. Hai file cuối là những file test gọi `contrast_tables` hay `write_contrasts`; một test so nguyên tập khoá của dict trả về thì thêm `"chain"` vào tập đó.

- [ ] **Step 5: Câu commit gợi ý**

`feat(prelock): the contrast report reads the mechanism chains on the windows every procedure scores, with the residual of the pairwise reading`

---

### Task 5: Bộ đọc độ đa dạng cấu hình (`readings_v2 diversity`)

**Files:**
- Modify: `conf_pipeline/readings_v2.py` (docstring đầu module; một mục mới trước `_save`; parser và nhánh của `main`; dict `read` cuối `main`)
- Test: `tests/test_v2_readings.py`

**Interfaces:**
- Consumes: `ok_runs(out_dir)` (đã có trong module, có `tail_from`); `followup.member_logs(out_dir) -> dict[jobkey, Path]`; `followup._jobkeys(df)`; `C.read_jsonl`, `C.stream_group`, `C.tail_start`, `C.FREEZE_AFTER_WINDOW`, `C.STREAM_GROUPS`; `_save`.
- Produces: `canonical_params(params) -> tuple`, `run_diversity(rows: list[dict], from_window: int) -> dict`, `diversity_tables(out_dir, workers=None) -> dict[str, pd.DataFrame]` (khoá `runs`, `cells`, `groups`), lệnh `diversity --out-dir D [--workers N] [--strict]`, báo cáo `<D>/report/readings_v2/diversity/`.

- [ ] **Step 1: Viết test trước**

Thêm vào `tests/test_v2_readings.py` (dùng `json`, `sys`, `Path` mà file đã import; nếu thiếu thì thêm):

```python
def _member_rows(arm, seed, plan, fold="covtype"):
    """Member-log rows of one run: ``plan[window]`` = (active [(id, params)], test [(id, params)])."""
    rows = []
    for w, (active, test) in plan.items():
        for is_test, members in ((False, active), (True, test)):
            for mid, params in members:
                rows.append({"algo": "SOStream", "fold": fold, "seed": seed, "arm": arm, "config_id": None,
                             "tuner_seed": seed, "model_seed": 201, "member_id": mid, "window": w,
                             "is_test": is_test, "params": params})
    return rows


A, B, NEW = {"alpha": 0.1, "min_pts": 2}, {"alpha": 0.2, "min_pts": 3}, {"alpha": 0.3000000000001, "min_pts": 2.0}


def test_canonical_params_reads_the_constructor_arguments_not_their_serialisation():
    assert RV.canonical_params({"min_pts": 2.0, "alpha": 0.1}) == RV.canonical_params({"alpha": 0.1, "min_pts": 2})
    assert RV.canonical_params({"alpha": 0.30000000000001}) == RV.canonical_params({"alpha": 0.3})
    assert RV.canonical_params({"alpha": 0.3}) != RV.canonical_params({"alpha": 0.31})
    assert RV.canonical_params(None) == ()


def test_run_diversity_counts_duplicates_novelty_and_the_challengers_of_the_last_window():
    plan = {
        22: ([(1, A), (2, B)], [(3, A), (4, NEW)]),       # 3 copies A (admitted), 4 is new (admitted)
        23: ([(3, A), (4, NEW)], [(5, B)]),               # parents 1 and 2 were replaced on 22; 5 copies B: new now
        24: ([(3, A), (5, B)], [(6, A)]),                 # 6 is on the last window: its fate is unknown
    }
    d = RV.run_diversity(_member_rows("clone_after_prefix", 101, plan), from_window=22)
    assert d["n_windows"] == 3 and d["unique_active_last"] == 2
    assert d["unique_active_mean"] == pytest.approx(2.0)
    assert (d["n_challengers"], d["n_admitted"], d["n_unresolved"]) == (3, 3, 1)
    # 3 duplicates A held on 22; 4 is new; 5 duplicates nothing held on 23 (B was gone), so it is new
    assert (d["n_admitted_duplicate"], d["n_admitted_novel"]) == (1, 2)
    assert d["admitted_duplicate_rate"] == pytest.approx(1 / 3) and d["admitted_novel_rate"] == pytest.approx(2 / 3)


def test_a_parent_replaced_on_the_window_its_clone_is_scored_still_makes_the_clone_a_duplicate():
    # the clone 3 of parent 1 is scored on 22; 1 is replaced on 22 by another challenger: the clone's configuration
    # was held when it was challenged, so its admission brings nothing new
    plan = {22: ([(1, A), (2, B)], [(3, A), (4, NEW)]), 23: ([(3, A), (4, NEW)], [])}
    d = RV.run_diversity(_member_rows("clone_after_prefix", 101, plan), from_window=22)
    assert (d["n_admitted"], d["n_admitted_duplicate"]) == (2, 1)


def test_a_run_without_challengers_has_no_rate():
    plan = {22: ([(1, A)], []), 23: ([(1, A)], [])}
    d = RV.run_diversity(_member_rows("frozen_prefix", 101, plan), from_window=22)
    assert d["n_challengers"] == 0 and d["admitted_duplicate_rate"] is None and d["unique_active_mean"] == 1.0


def _diversity_dir(root: Path) -> Path:
    plans = {"confstream": {22: ([(1, A), (2, B)], [(3, NEW)]), 23: ([(1, A), (3, NEW)], [])},
             "clone_after_prefix": {22: ([(1, A), (2, B)], [(3, A)]), 23: ([(1, A), (3, A)], [])}}
    (root / "members").mkdir(parents=True)
    runs = []
    for arm, plan in plans.items():
        for seed in (101, 102):
            rows = _member_rows(arm, seed, plan)
            (root / "members" / f"SOStream__covtype__seed{seed}__{arm}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows))
            runs.append({"kind": "run", "algo": "SOStream", "fold": "covtype", "arm": arm, "seed": seed,
                         "tuner_seed": seed, "model_seed": 201, "config_id": None, "status": "ok", "tail_from": 22})
    (root / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    return root


def test_the_diversity_command_writes_runs_cells_and_groups(tmp_path):
    out = _diversity_dir(tmp_path / "e3")
    RV.main(["diversity", "--out-dir", str(out), "--workers", "1", "--strict"])
    rep = out / "report" / "readings_v2" / "diversity"
    groups = pd.read_csv(rep / "groups.csv").set_index(["arm", "group"])
    assert groups.loc[("clone_after_prefix", "real"), "admitted_novel_rate"] == 0.0
    assert groups.loc[("confstream", "real"), "admitted_novel_rate"] == 1.0
    assert len(pd.read_csv(rep / "runs.csv")) == 4


def test_the_diversity_command_runs_from_the_command_line_and_strict_fails_on_an_empty_dir(tmp_path):
    import subprocess

    out = _diversity_dir(tmp_path / "e3")
    ok = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_v2", "diversity", "--out-dir", str(out),
                         "--workers", "1"], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "runs.jsonl").write_text("")
    bad = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_v2", "diversity", "--out-dir", str(empty),
                          "--strict"], capture_output=True, text=True)
    assert bad.returncode != 0 and "no ok run with a member log" in bad.stderr
```

`RV` là bí danh của `conf_pipeline.readings_v2` mà file test đã dùng (dòng 6). Tên file log thành viên phải khớp với cách `followup.member_logs` đọc (nó đọc khoá job từ dòng đầu của file, không từ tên file), nên tên file ở đây chỉ cần duy nhất.

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings.py -q -k "canonical or diversity or without_challengers or parent_replaced"`
Expected: FAIL (`AttributeError: ... 'canonical_params'`).

- [ ] **Step 3: Viết mã trong `readings_v2.py`**

Thêm `import os` và `from multiprocessing import Pool` vào khối import. Thêm một dòng vào docstring đầu module, sau dòng `inheritance`:

```
    python -m conf_pipeline.readings_v2 diversity --out-dir conf_pipeline/out/e3_mechanism_v2 [--strict]
```

và một gạch đầu dòng cuối: "- ``diversity``: per run of a dir, from its member log, how many distinct configurations its active set holds and how many admitted challengers bring a configuration the set did not hold, on the evaluation windows."

Thêm một mục trước `_save`:

```python
# --- configuration diversity of the mechanism procedures --------------------------------------------------

DIVERSITY_STATS: tuple[str, ...] = ("unique_active_mean", "unique_active_last", "admitted_duplicate_rate",
                                    "admitted_novel_rate")
DIVERSITY_COUNTS: tuple[str, ...] = ("n_windows", "n_challengers", "n_admitted", "n_admitted_duplicate",
                                     "n_admitted_novel", "n_unresolved")
DIVERSITY_RUN_COLS = ["algo", "fold", "group", "arm", "seed", "model_seed", "from_window", *DIVERSITY_COUNTS,
                      *DIVERSITY_STATS]


def canonical_params(params) -> tuple:
    """A constructor configuration as the key two configurations are compared by: its items sorted by name; a float
    written with 12 significant digits, an integer-valued one as the integer; an int, a bool, a string or None as it
    is. Two children whose draws differ but resolve to the same constructor arguments (a rounded integer, the same
    categorical value) are one configuration; ``u`` is never compared."""
    def one(v):
        if v is None or isinstance(v, (bool, str)):
            return v
        if isinstance(v, (int, np.integer)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            f = float(v)
            return int(f) if f.is_integer() else float(f"{f:.12g}")
        return repr(v)

    return tuple(sorted((str(k), one(v)) for k, v in (params or {}).items()))


def run_diversity(rows: list[dict], from_window: int) -> dict:
    """One run's member-log rows (one per member and window; ``is_test`` true for a challenger scored on the
    window), on the windows >= ``from_window``:

    - ``unique_active_mean`` / ``unique_active_last``: the distinct configurations (``canonical_params``) among
      the window's active members, averaged over the windows / on the last one;
    - ``n_challengers``: the challengers scored on such a window whose fate the log shows (it has the next
      window); ``n_unresolved``: those of a window without a next one;
    - ``n_admitted``: the challengers active on the next window (accepted or filled); ``n_admitted_duplicate``:
      those whose configuration an active member of the window they were challenged on held (so a parent replaced
      on that same window still makes its clone a duplicate); ``n_admitted_novel``: the others;
    - ``admitted_duplicate_rate`` / ``admitted_novel_rate``: per challenger, None without one."""
    by_w: dict[int, dict[str, list]] = {}
    for r in rows:
        w = r.get("window")
        if w is None or int(w) < from_window:
            continue
        by_w.setdefault(int(w), {"active": [], "test": []})["test" if r.get("is_test") else "active"].append(r)
    windows = sorted(by_w)
    uniq = [len({canonical_params(r.get("params")) for r in by_w[w]["active"]}) for w in windows]
    n_ch = n_adm = n_dup = n_unres = 0
    for w in windows:
        nxt = by_w.get(w + 1)
        held = {canonical_params(r.get("params")) for r in by_w[w]["active"]}
        later = {r.get("member_id") for r in nxt["active"]} if nxt is not None else set()
        for r in by_w[w]["test"]:
            if nxt is None:
                n_unres += 1
                continue
            n_ch += 1
            if r.get("member_id") in later:
                n_adm += 1
                n_dup += canonical_params(r.get("params")) in held
    rate = lambda n: n / n_ch if n_ch else None  # noqa: E731
    return {"from_window": from_window, "n_windows": len(windows),
            "unique_active_mean": float(np.mean(uniq)) if uniq else None,
            "unique_active_last": uniq[-1] if uniq else None, "n_challengers": n_ch, "n_admitted": n_adm,
            "n_admitted_duplicate": n_dup, "n_admitted_novel": n_adm - n_dup, "n_unresolved": n_unres,
            "admitted_duplicate_rate": rate(n_dup), "admitted_novel_rate": rate(n_adm - n_dup)}


def _diversity_of_file(task) -> dict | None:
    path, from_window = task
    rows = list(C.read_jsonl(Path(path)))
    if not rows:
        return None
    first = rows[0]
    return {**{k: first.get(k) for k in ("algo", "fold", "arm", "seed", "model_seed")},
            **run_diversity(rows, from_window)}


def _group_of(fold) -> str:
    try:
        return C.stream_group(fold)
    except ValueError:
        return "other"


def diversity_tables(out_dir: Path, workers: int | None = None) -> dict[str, pd.DataFrame]:
    """``runs``: ``run_diversity`` of every ok run of ``out_dir`` with a member log, from its ``tail_from`` (the
    protocol's evaluation region when the row has none); ``cells``: per (algo, fold, arm), the mean over its runs;
    ``groups``: per (arm, stream group, and ``all``), the mean over its cells and ``n_cells``. Runs without a member
    log are left out and counted in ``groups`` (``n_runs_without_log``)."""
    from . import followup as F

    runs = ok_runs(out_dir)
    logs = F.member_logs(out_dir) if len(runs) else {}
    start = C.tail_start(C.FREEZE_AFTER_WINDOW)
    tails = runs["tail_from"] if "tail_from" in runs else pd.Series([None] * len(runs))
    todo, missing = [], {}
    for key, arm, t in zip(F._jobkeys(runs) if len(runs) else [], runs.get("arm", []), tails):
        t = pd.to_numeric(t, errors="coerce")
        if key in logs:
            todo.append((str(logs[key]), int(t) if pd.notna(t) else start))
        else:
            missing[arm] = missing.get(arm, 0) + 1
    n = workers if workers is not None else min(8, os.cpu_count() or 1)
    if n > 1 and len(todo) > 4:
        with Pool(n) as pool:
            parts = pool.map(_diversity_of_file, sorted(todo), chunksize=4)
    else:
        parts = [_diversity_of_file(t) for t in sorted(todo)]
    per = pd.DataFrame([p for p in parts if p is not None])
    if per.empty:
        empty = pd.DataFrame(columns=DIVERSITY_RUN_COLS)
        return {"runs": empty, "cells": empty, "groups": pd.DataFrame(columns=["arm", "group", "n_cells"])}
    per.insert(2, "group", [_group_of(f) for f in per["fold"]])
    per = per[DIVERSITY_RUN_COLS]
    for c in DIVERSITY_STATS:                    # a column of None only (no challenger anywhere) is not numeric
        per[c] = pd.to_numeric(per[c], errors="coerce")
    cells = (per.groupby(["algo", "fold", "group", "arm"], sort=True)
             .agg(n_runs=("seed", "size"), **{c: (c, "mean") for c in DIVERSITY_STATS},
                  n_challengers=("n_challengers", "sum"), n_unresolved=("n_unresolved", "sum"))
             .reset_index())
    rows = []
    for arm, g in cells.groupby("arm", sort=True):
        for group in [*C.STREAM_GROUPS, "all"]:
            sub = g if group == "all" else g[g["group"] == group]
            if sub.empty:
                continue
            rows.append({"arm": arm, "group": group, "n_cells": int(len(sub)),
                         **{c: float(sub[c].mean()) if sub[c].notna().any() else None for c in DIVERSITY_STATS},
                         "n_challengers": int(sub["n_challengers"].sum()),
                         "n_unresolved": int(sub["n_unresolved"].sum()),
                         "n_runs_without_log": int(missing.get(arm, 0))})
    return {"runs": per, "cells": cells, "groups": pd.DataFrame(rows)}
```

Trong `main`, thêm parser sau parser `inheritance`:

```python
    sp = sub.add_parser("diversity")
    sp.add_argument("--out-dir", type=Path, required=True)
    sp.add_argument("--workers", type=int, default=None, help="processes that read the member logs")
    sp.add_argument("--strict", action="store_true",
                    help="exit 1, after writing, when no ok run of the dir has a member log to read")
```

và nhánh, đặt trước nhánh `elif a.command == "same-identity":`:

```python
    elif a.command == "diversity":
        tables = diversity_tables(a.out_dir, a.workers)
        rep = _save(a.out_dir, "diversity", tables, [
            "Per run, from its member log, on the evaluation windows (from `tail_from`): `unique_active_*`, the "
            "distinct configurations among the active members of a window; `admitted_duplicate_rate`, the share of "
            "challengers admitted (active on the next window) whose configuration an active member of the window "
            "they were challenged on already held; `admitted_novel_rate`, the share admitted with a configuration "
            "that window's active set did not hold. Configurations are compared on their constructor arguments "
            "(floats to 12 significant digits), never on the sampler's coordinates. A challenger of the last "
            "window has no next window and is counted in `n_unresolved`, in neither rate. `cells`: the mean over a "
            "cell's runs; `groups`: the mean over cells, per procedure and stream group. Descriptive: no interval, "
            "no test."])
        if a.strict and tables["runs"].empty:
            C.relabel_reports([rep], a.out_dir)
            raise SystemExit(f"{a.out_dir}: no ok run with a member log to read (--strict)")
```

Trong dict `read` cuối `main`, thêm `"diversity": lambda: [a.out_dir],`.

- [ ] **Step 4: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings.py -q`
Expected: PASS. Nếu `tests/test_v2_readings.py` có test liệt kê mọi lệnh con của `readings_v2` (danh sách viết tay), thêm `"diversity"` vào danh sách đó.

- [ ] **Step 5: Câu commit gợi ý**

`feat(prelock): readings_v2 diversity, the configurations an ensemble holds and admits, from the member logs`

---

### Task 6: Campaign: ZPR trong e3 và e8, ba nhánh trong `full_v2_prefix`, các bước

**Files:**
- Modify: `conf_pipeline/campaigns/build_v2.py` (`E3_ARMS`, `E8_BRANCH_ARMS` dòng 37–43; `DECLARED["families"]` dòng 190–194; `campaigns()` ở `e3_mechanism_v2`, `full_v2_prefix`, `e8_factorial`; `CONTRAST_CAMPAIGNS` dòng 680; một hằng của bản thu nhỏ cạnh `PREFLIGHT_FOLDS_E3`; `preflight_override`; `prefix_identity_step` và một hàm mới `diversity_step`; khối bước chạy thử trong `plan()` quanh dòng 999–1014; các bước của pha `run` quanh dòng 1131–1170)
- Regenerate: `conf_pipeline/campaigns/*.json`, `declared_v2.json`, `v2_all.json`
- Test: `tests/test_v2_campaign_files.py`

**Interfaces:**
- Consumes: `C.BRANCH_ARMS` theo đúng thứ tự của Task 2; lệnh `readings_v2 diversity` (Task 5); bảng `chain` (Task 4) đi kèm mọi bước `report --contrasts`.
- Produces: `E3_ARMS`, `E8_BRANCH_ARMS`, `FIXED_SCALER_BRANCH_ARMS`, `PREFLIGHT_FOLDS_FIXED_SCALER`, `CONTRAST_CAMPAIGNS` có `"full_v2_prefix": "fixed-scaler"`, `diversity_step(name, root=OUT) -> dict`.

- [ ] **Step 1: Sửa test trước**

Trong `tests/test_v2_campaign_files.py`:

1. Mọi khẳng định `len(plan["steps"]) == 106` (dòng 289, 394, 1000) thành `116`.
2. Trong test ở dòng 2010–2026: `(len(minis), len(trials)) == (15, 27)`; `len(pre) == 2 + len(minis) + len(trials) + 2 + 3 == 49`; `(len(stages), len(readings)) == (21, 39)`; `len(run) == ... == 63`; dòng cuối `== 49 + 4 + 63 == 116`.
3. Test ở dòng 650–668 (e8): `assert cfg["arms"] == [*B.E8_BASE_ARMS, *B.E8_BRANCH_ARMS] == [...]` thêm `"clone_after_prefix"` sau `"portfolio_renewal"`; tên nhóm `mechanism_streams_six_arms` thành `mechanism_streams_seven_arms` ở cả ba chỗ; `(inv["n_runnable"], inv["n_skipped"]) == (18720, 0)`; `inv["by_group"] == {"other_streams_three_arms": 46 * 3 * 90, "mechanism_streams_seven_arms": 10 * 7 * 90}`.
4. Test ở dòng 674–685 (e3): `(inv["n_runnable"], inv["by_arm"]["frozen_reinit"]) == (9720, 1215)`; thêm `assert inv["by_arm"]["clone_after_prefix"] == 1215 and cells("clone_after_prefix") == cells("confstream")`.
5. Test ở dòng 1180–1200 (trần): thêm `"full_v2_prefix": present("full_v2_prefix"),` vào `dirs`; `after["e8_factorial"]` thành `["clone_after_prefix", "confstream", "frozen_ensemble", "frozen_prefix", "portfolio_renewal", "random_after_prefix"]`; thêm `assert after["full_v2_prefix"] == ["confstream", "default", "frozen_ensemble", "frozen_prefix", "frozen_reinit", "portfolio_renewal", "scaled_default"]` (khẳng định `{d for d in dirs if before[d] != after[d]} == {"e8_factorial"}` giữ nguyên: trên `full_v2_prefix` mọi thủ tục đều nằm trong một so sánh đọc được).
6. Test ở dòng 2319–2335 (thứ tự): khối e3 thành
   ```python
   assert names[at:at + 9] == ["preflight e3_mechanism_v2 runs", "preflight primary contrasts",
                               "preflight e3 contrasts", "preflight e3 prefix identity", "preflight e3 diversity",
                               "preflight full_v2_prefix runs", "preflight fixed-scaler contrasts",
                               "preflight fixed-scaler prefix identity", "preflight fixed-scaler diversity"]
   ```
   khối e8 thành `names[at:at + 7] == [..., "preflight e8 prefix identity", "preflight e8 diversity", "preflight budgets_v2 runs"]`; khối pha `run` của e8 thành `names[at:at + 7] == ["e8_factorial runs", "e8 prefix identity", "factor effects", "same-identity variants beside e3_mechanism_v2", "e8 contrasts", "e8 diversity", "freeze_v2 k10"]`.
7. Test ở dòng 2289 (`for camp, short in (("e3_mechanism_v2", "e3"), ("e8_factorial", "e8")):`) lặp thêm `("full_v2_prefix", "fixed-scaler")`. Khẳng định `names.index(f"{camp} runs") + 1 == names.index(real["name"])` vẫn đúng với `full_v2_prefix` vì Step 5 đặt bước kiểm đoạn đầu ngay sau bước chạy.
8. Test ở dòng 361–380 (`test_the_contrast_steps_are_handed_the_declared_headroom_rule_and_run_once_on_the_miniature`): tập tên bước thành `{"preflight e3 contrasts", "preflight e8 contrasts", "preflight fixed-scaler contrasts", "full_v2 contrasts", "e3 contrasts", "e8 contrasts", "fixed-scaler contrasts"}`.
9. Test ở dòng 392–405 (`test_only_the_miniatures_the_contrast_report_reads_...`): thêm `"preflight full_v2_prefix runs"` vào tập `two` (bản thu nhỏ của nó nay chạy hai seed vì campaign vào `CONTRAST_CAMPAIGNS`), và sửa câu chú thích của test cho khớp.
10. Thêm test mới:

```python
def test_the_fixed_scaler_campaign_runs_the_three_branches_beside_the_main_arms_on_every_real_stream():
    cfg = K.load_config(DIR / "full_v2_prefix.json")
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert cfg["arms"] == [*B.MAIN_ARMS, *B.FIXED_SCALER_BRANCH_ARMS]
    assert B.FIXED_SCALER_BRANCH_ARMS == ["frozen_reinit", "frozen_ensemble", "portfolio_renewal"]
    assert "clone_after_prefix" not in cfg["arms"]                          # GPT-feedback-2, 2.2: not here
    assert inv["n_runnable"] == 1378 + 3 * 585 == 3133
    assert {a: inv["by_arm"][a] for a in B.FIXED_SCALER_BRANCH_ARMS} == dict.fromkeys(B.FIXED_SCALER_BRANCH_ARMS, 585)
    assert cfg["protocol"]["prefix_scaling"] == "standard" and cfg["protocol"]["stream_scaling"] == "none"
    cells = lambda arm: {(j["algo"], j["fold"], j["seed"]) for j in inv["jobs"] if j["arm"] == arm}  # noqa: E731
    assert all(cells(a) == cells("confstream") for a in B.FIXED_SCALER_BRANCH_ARMS)


def test_zpr_runs_wherever_portfolio_renewal_runs_except_under_the_fixed_scaler_and_is_a_declared_primary():
    assert B.E3_ARMS == ["frozen_prefix", "frozen_reinit", "frozen_ensemble", "portfolio_renewal",
                         "clone_after_prefix", "random_after_prefix", "confstream", "frozen_prefix_matched"]
    assert B.E8_BRANCH_ARMS == list(C.BRANCH_ARMS)
    real = next(f for f in B.DECLARED["families"] if f["name"] == "real")
    assert real["contrasts"] == [["confstream", "frozen_prefix"], ["confstream", "clone_after_prefix"],
                                 ["frozen_ensemble", "frozen_prefix"]]
    assert "families" in B.DECLARED["placeholders"]                          # the author takes it off at the lock


def test_the_fixed_scaler_miniature_reads_three_source_blocks_on_two_seeds():
    cfg = B.campaigns()["full_v2_prefix"]
    mini = B.preflight_override("full_v2_prefix", cfg)
    assert mini["folds"] == list(B.PREFLIGHT_FOLDS_FIXED_SCALER) == ["covtype", "electricity", "rialto"]
    assert len({C.source_block(f) for f in mini["folds"]}) == 3
    assert mini["groups"][0]["tuner_seeds"] == B.PREFLIGHT_SEEDS_SPLIT


def test_diversity_is_read_after_each_campaign_that_runs_the_branches_and_tried_on_its_miniature():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    for camp, short in B.CONTRAST_CAMPAIGNS.items():
        d, mini = f"{B.OUT}/{camp}", f"{B.OUT}/_preflight/{camp}"
        assert steps[f"{short} diversity"] == {**B.diversity_step(camp), "phase": "run"}
        assert steps[f"{short} diversity"]["args"] == ["diversity", "--out-dir", d, "--strict"]
        assert steps[f"{short} diversity"]["blocking"] is False
        assert steps[f"preflight {short} diversity"] == {**B.diversity_step(camp, f"{B.OUT}/_preflight"),
                                                         "phase": "prelock"}
        assert steps[f"preflight {short} diversity"]["args"] == ["diversity", "--out-dir", mini, "--strict"]
```

Nếu test ở dòng 2340–2360 (mỗi phép đọc của pha `run` có bước chạy thử) có danh sách viết tay các phép đọc chưa có bước chạy thử, ba bước mới của `fixed-scaler` và hai bước `diversity` đều có bước chạy thử nên không thêm vào danh sách đó. Dòng `"three scalings": "not tried: ..."` giữ nguyên.

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_campaign_files.py -q -x`
Expected: FAIL ở số bước hoặc số job.

- [ ] **Step 3: Sửa danh sách thủ tục và `DECLARED`**

```python
E3_ARMS = ["frozen_prefix", "frozen_reinit", "frozen_ensemble", "portfolio_renewal", "clone_after_prefix",
           "random_after_prefix", "confstream", "frozen_prefix_matched"]
#: The factorial's arms on every stream of its design, and the mechanism branches (those of ``E3_ARMS``, the keys
#: of ``_common.BRANCH_ARMS``) it runs on a part of the design besides (``e8_mechanism_folds``).
E8_BASE_ARMS = ["default", "confstream", "frozen_prefix"]
E8_BRANCH_ARMS = ["frozen_ensemble", "portfolio_renewal", "clone_after_prefix", "random_after_prefix"]
#: The mechanism branches full_v2_prefix runs beside the main arms: the renewal contrasts under a scaler fitted on
#: the first window and then held fixed, where a stored summary keeps its meaning (GPT-feedback-2, 2.1). Parent-clone
#: renewal is not among them (2.2): T - ZPR is read under the rolling scaler and on the designed streams only.
FIXED_SCALER_BRANCH_ARMS = ["frozen_reinit", "frozen_ensemble", "portfolio_renewal"]
```

Trong `DECLARED["families"]`, so sánh thứ hai thành `["confstream", "clone_after_prefix"]`. Ngay trên khoá `"families"` (trong dict, dạng chú thích), thêm: `# the second contrast is continued tuning minus parent-clone renewal (plan 7): configuration perturbation with the replacement rule held fixed; it replaced continued minus portfolio renewal, which carried the difference of replacement rule`.

- [ ] **Step 4: Sửa `campaigns()`**

Mô tả của `e3_mechanism_v2` thành: `"Review point 3: parameter change, renewal and continued selection, branched from one prefix, under the v2 protocol and seeds; parent-clone renewal (clone_after_prefix) holds the tuner's renewal and replacement rule and copies its parents' configurations, so that continued tuning minus it reads configuration perturbation alone."`

`full_v2_prefix`:

```python
    out["full_v2_prefix"] = _campaign(
        "full_v2_prefix", "Review point 4: the real streams standardised with the first window's statistics, then "
        "held fixed, beside full_v2 (rolling) and its *_raw twins (none); with the main arms, the three mechanism "
        "branches of build_v2.FIXED_SCALER_BRANCH_ARMS, so that renewal is also read where a stored summary keeps its "
        "meaning. Parent-clone renewal is not run here: continued tuning minus it is read under the rolling scaler "
        "only. The contrasts, the prefix identity (with s and the fitted scaling) and the diversity reading are those "
        "of e3_mechanism_v2 (CONTRAST_CAMPAIGNS).", REAL, [], [*MAIN_ARMS, *FIXED_SCALER_BRANCH_ARMS],
        protocol={"stream_scaling": "none", "prefix_scaling": "standard"})
```

`e8_factorial`: tên nhóm thứ hai thành `"mechanism_streams_seven_arms"`. Trong mô tả của nó, cụm "the mechanism branches also run on ten of them" giữ nguyên; không câu nào khác nêu số thủ tục (kiểm bằng `grep -n "six" conf_pipeline/campaigns/build_v2.py` lúc thực hiện, và sửa câu nào nói sáu thủ tục).

- [ ] **Step 5: Sửa phần bản thu nhỏ và các bước**

```python
CONTRAST_CAMPAIGNS = {"e3_mechanism_v2": "e3", "e8_factorial": "e8", "full_v2_prefix": "fixed-scaler"}
```

Chú thích trên `CONTRAST_CAMPAIGNS` thêm: "full_v2_prefix joins them with the three branches it runs under the fixed scaler; its diversity reading (``diversity_step``) runs with the other two." Thêm cạnh `PREFLIGHT_FOLDS_E3`:

```python
#: full_v2_prefix's miniature: one real stream of each of three source blocks, for the interval over blocks of its
#: contrast report (the real streams alone are read there, so PREFLIGHT_FOLDS would leave one).
PREFLIGHT_FOLDS_FIXED_SCALER = ("covtype", "electricity", "rialto")
```

Trong `preflight_override`, nhánh `else` thành:

```python
    else:
        wanted = (PREFLIGHT_FOLDS_E3 if name in ("e3_mechanism_v2", "budgets_v2")
                  else PREFLIGHT_FOLDS_FIXED_SCALER if name == "full_v2_prefix" else PREFLIGHT_FOLDS)
        folds = [f for f in cfg["folds"] if f in wanted] or cfg["folds"][:2]
```

Thêm sau `prefix_identity_step`:

```python
def diversity_step(name: str, root: str = OUT) -> dict:
    """``readings_v2 diversity --strict`` on the dir under ``root`` of campaign ``name``, one of ``CONTRAST_CAMPAIGNS``:
    the configurations each procedure holds and admits after the freeze, from the member logs; exit 1 when no ok run
    has a member log. On the campaign's dir (``OUT``) a reading of the run phase, not blocking; on its miniature's
    (``{OUT}/_preflight``) the trial of that reading before the lock, blocking, with the same arguments but the dir."""
    d, trial = f"{root}/{name}", root != OUT
    return {"name": f"{'preflight ' if trial else ''}{CONTRAST_CAMPAIGNS[name]} diversity",
            "module": "conf_pipeline.readings_v2", **({} if trial else {"blocking": False}),
            "args": ["diversity", "--out-dir", d, "--strict"], "reads": [d]}
```

Trong khối bước chạy thử của `plan()` (dòng 1012–1014), thành:

```python
        if name in CONTRAST_CAMPAIGNS:
            # blocking: the check of the prefix the branches share, under --strict, as the run phase reads the dir
            steps.append(prefix_identity_step(name, f"{OUT}/_preflight"))
            # blocking: the diversity reading of the run phase on this miniature
            steps.append(diversity_step(name, f"{OUT}/_preflight"))
```

Pha `run`: sau `steps += declared_readings("e3_mechanism_v2")` thêm `steps.append(diversity_step("e3_mechanism_v2"))`; sau `steps += declared_readings("e8_factorial")` thêm `steps.append(diversity_step("e8_factorial"))`. Trong vòng các campaign đọc cạnh một campaign khác (dòng 1156–1170), thân vòng thành:

```python
        steps.append({"name": f"{name} runs", "campaign": cfg(name), "stage": "runs"})
        if name in CONTRAST_CAMPAIGNS:
            # full_v2_prefix: the branches must share their prefix, s and fitted scaling before any contrast is read
            steps.append(prefix_identity_step(name))
        steps.append({"name": reading, "module": "conf_pipeline.readings_v2", "blocking": False, "args": args,
                      "reads": [base, f"{OUT}/{name}"]})
        steps += declared_readings(name)
        if name in CONTRAST_CAMPAIGNS:
            steps.append(diversity_step(name))
        if name == "lam_v2":
            steps.append(lam_factors_step())
        if name == "inherit_v2":
            steps.append(inheritance_step())
```

`declared_readings("full_v2_prefix")` tự thêm bước `fixed-scaler contrasts` vì campaign đã ở trong `CONTRAST_CAMPAIGNS`, với `contrast_args` trả `CONTRAST_ARGS` (mọi luồng của thư mục).

- [ ] **Step 6: Sinh lại file và chạy test**

Run: `.venv/bin/python -m conf_pipeline.campaigns.build_v2 && .venv/bin/python -m conf_pipeline.campaigns.build_v2 --check`
Expected: in ra các file đã ghi; `--check` không báo lệch.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | tail -5`
Expected: kế hoạch đọc được, 116 bước.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_campaign_files.py tests/test_conf_campaign.py tests/test_mechanism_costs.py -q`
Expected: PASS.

- [ ] **Step 7: Câu commit gợi ý**

`feat(prelock): parent-clone renewal in e3 and e8, the renewal branches under the fixed scaler, T - ZPR as the second primary contrast, diversity readings`

---

### Task 7: Runbook và bản thiết kế

**Files:**
- Modify: `docs/FULL_RUN_V2.md` (mục 2, mục 5 đoạn số job, mục 6)
- Modify: `docs/superpowers/specs/2026-11-19-prelock-design.md` (bảng việc mục 2, bảng kế hoạch mục 4, mục 5)

Không có test; bước cuối là đọc lại hai file.

- [ ] **Step 1: Runbook, mục 2**

"In 106 bước" thành "In 116 bước". Ba gạch đầu dòng thành: pha `prelock` có 49 bước (15 giai đoạn thu nhỏ, 27 phép đọc chạy thử); pha `probe` giữ bốn bước; pha `run` có 63 bước (21 giai đoạn, hai phép kiểm, 39 phép đọc và báo cáo, gói phát hành). "Hai mươi hai phép đọc chạy thử" thành "Hai mươi bảy phép đọc chạy thử". Trong câu liệt kê các bước chạy thử dựng bằng cùng một hàm với bước thật, thêm "của phép đọc độ đa dạng". Câu "Trên bản thu nhỏ của `e3_mechanism_v2`: các so sánh chính đã khai báo, báo cáo so sánh, và phép kiểm chung đoạn đầu." thành "... báo cáo so sánh (kèm bảng chuỗi), phép kiểm chung đoạn đầu và phép đọc độ đa dạng."; câu của `e8_factorial` thêm "và phép đọc độ đa dạng"; thêm một câu: "Trên bản thu nhỏ của `full_v2_prefix` (ba luồng thật của ba khối nguồn, hai seed): báo cáo so sánh, phép kiểm chung đoạn đầu và phép đọc độ đa dạng."

- [ ] **Step 2: Runbook, số job**

`e3_mechanism_v2` 8 505 thành "9 720 (có `frozen_reinit` và `clone_after_prefix`)"; `full_v2_prefix` 1 378 thành "3 133 (bốn thủ tục chính và ba nhánh cơ chế)"; `e8_factorial` 17 820 thành "18 720 (46 luồng với ba thủ tục, mười luồng cơ chế với bảy thủ tục)".

- [ ] **Step 3: Runbook, mục 6**

Gạch đầu dòng của `followup prefix-identity --strict` thêm `full_v2_prefix` (bước `fixed-scaler prefix identity`) vào danh sách thư mục và thêm câu: "Mỗi cặp còn được so ở đơn vị khoảng cách `s` và cách chuẩn hoá (cách chuẩn hoá luồng, cách chuẩn hoá đoạn đầu, mã băm của trung bình và độ lệch đã khớp trên cửa sổ đầu); một cặp khác ở một trong hai thì làm bước thất bại, một cặp có lần chạy không ghi chúng (chạy trước khi chúng được ghi) được nêu trong báo cáo mà không làm thất bại."

Thêm hai gạch đầu dòng sau gạch đầu dòng của `readings_v2 freeze`:

"- `report --contrasts` trên `e3_mechanism_v2`, `e8_factorial` và `full_v2_prefix` ghi thêm bảng `chain.csv`: các so sánh cơ chế đọc dọc hai chuỗi, chuỗi chính từ tune đoạn đầu qua giữ bộ, thay mới bộ, nhân bản cha tới tune liên tục, và đường thay mới một cấu hình. Mỗi mắt xích được đọc trên các cửa sổ mà mọi thủ tục của chuỗi đều chấm, nên các mắt xích cộng đúng thành hiệu hai đầu; bảng ghi thêm hiệu hai đầu đọc theo cặp và phần dư giữa hai cách đọc. Thủ tục nào thư mục không chạy thì chuỗi bỏ qua nó: trên `full_v2_prefix` chuỗi chính đi từ tune đoạn đầu qua giữ bộ, thay mới bộ tới tune liên tục."

"- `readings_v2 diversity` trên ba thư mục đó (bước `e3 diversity`, `e8 diversity`, `fixed-scaler diversity`): từ log thành viên, số cấu hình khác nhau mà tập hoạt động giữ ở mỗi cửa sổ của vùng chấm, tỉ lệ challenger được nhận mà trùng một cấu hình đang có và tỉ lệ được nhận mà mang cấu hình mới; hai cấu hình so theo tham số của hàm dựng. Phép đọc mô tả, không khoảng tin cậy."

Trong gạch đầu dòng của `readings_declared primary`, thêm câu: "Ba so sánh chính của họ `real` là tune liên tục trừ tune đoạn đầu, tune liên tục trừ nhân bản cha, và giữ bộ trừ tune đoạn đầu (kế hoạch 7 thay so sánh thứ hai, trước đó là tune liên tục trừ thay mới bộ); danh sách còn là giá trị tạm cho tới khi tác giả gỡ `families` khỏi `placeholders`."

- [ ] **Step 4: Bản thiết kế**

Bảng việc ở mục 2 thêm hai hàng sau hàng N:

| O | Nhân bản cha (ZPR): `freeze_mode="clone"`, thủ tục `clone_after_prefix` trong `e3_mechanism_v2` và nhóm cơ chế của `e8_factorial`; chuỗi P → K → R → ZPR → T; so sánh chính thứ hai thành T − ZPR; bộ đọc chuỗi trong `report --contrasts` và lệnh `readings_v2 diversity` | `confstream.py`, `_common.py`, `report.py`, `readings_v2.py`, `build_v2.py` | +2 115 job; bốn bước độ đa dạng (trên e3 và e8, mỗi thư mục một bước thật và một bước chạy thử) | M |
| P | Ba nhánh cơ chế dưới scaler cố định: `frozen_reinit`, `frozen_ensemble`, `portfolio_renewal` trong `full_v2_prefix`; campaign vào `CONTRAST_CAMPAIGNS`; phép kiểm đoạn đầu so thêm `s` và scaler đã khớp | `build_v2.py`, `run.py`, `followup.py` | +1 755 job; sáu bước (so sánh, kiểm đoạn đầu và độ đa dạng trên `full_v2_prefix`, mỗi phép một bước thật và một bước chạy thử) | S |

Bốn bước của O và sáu bước của P là mười bước, khớp việc kế hoạch chạy đi từ 106 lên 116 bước.

Bảng kế hoạch ở mục 4: hàng 7 cũ đổi số thành 8 và cột "Dựa vào" thành "1–7". Thêm hàng 7 mới trước nó: "Nhân bản cha và các nhánh dưới scaler cố định. Đã viết 23/11 (`docs/superpowers/plans/2026-11-23-prelock-plan-7-parent-clone-fixed-scaler-branches.md`, tám task, viết trên `4213a04` cộng phần chưa commit của kế hoạch 6, không dựng thử, không chạy test). Căn cứ: `GPT-feedback.md` và `GPT-feedback-2.md` ngày 23/11. Mười ba quyết định ở đầu kế hoạch chờ tác giả duyệt; quyết định 5 (so sánh chính thứ hai thành T − ZPR) phải vào repo trước khi mở kết quả của `e3_mechanism_v2`. Kế hoạch chạy thành 116 bước (49 `prelock`, 4 `probe`, 63 `run`); +3 870 job. | O, P | 6".

Mục 5 thêm hai dòng:

"- **O:** tên thủ tục; ZPR có chạy trong `e8_factorial` không; so sánh chính thứ hai; bộ đọc chuỗi trong báo cáo so sánh hay lệnh riêng."
"- **P:** có thêm ZPR vào `full_v2_prefix` không; trần của quy tắc dư địa dưới scaler cố định có gồm `default` và `scaled_default` không."

- [ ] **Step 5: Đọc lại**

Đọc lại các đoạn vừa sửa của hai file; kiểm số bước (116, 49, 4, 63, 27, 39) và số job (9 720, 3 133, 18 720, +3 870) khớp với Task 6.

- [ ] **Step 6: Câu commit gợi ý**

`docs(prelock): runbook and spec for parent-clone renewal and the branches under the fixed scaler`

---

### Task 8: Đồng bộ bài (`result/otb_full/ecml2027_draft/`, ngoài git)

**Files:**
- Modify: `result/otb_full/ecml2027_draft/main.tex`
- Modify: `result/otb_full/ecml2027_draft/supplementary.tex`

Thư mục `result/` bị git bỏ qua: không có commit. Trước khi sửa, chép hai file vào scratchpad của phiên làm việc. Sau khi sửa, biên dịch cả hai trong thư mục bài (`latexmk -pdf main.tex`, `latexmk -pdf supplementary.tex`), ghi log vào scratchpad, và báo số trang trước và sau (theo lời tác giả: viết đủ trước, rút sau). Không có số kết quả nào được viết: mọi chỗ cần số giữ `\tbd` hoặc `\pending`.

- [ ] **Step 1: Bảng thủ tục của bài chính** (`tab:procedures`, quanh dòng 476–500)

Thêm hàng sau "Portfolio renewal":

```latex
Parent-clone renewal & tuning continues on the same schedule; each
challenger is a new model, trained on that window, of an exact copy
of the configuration of a parent drawn as under continued tuning (no
draw from the sampler, no reset), and replaces a member other than
the best if it scores higher & $E+C$ \\
```

- [ ] **Step 2: Đoạn Contrasts của bài chính** (quanh dòng 509–540)

Câu "periodic renewal the next, search the last and the most expensive" thành "periodic renewal the next, then the tuner's own renewal policy with configurations held fixed, and search the last and the most expensive". Trong `description`, mục "Search" thay bằng hai mục:

```latex
\item[Renewal policy:] parent-clone renewal minus portfolio renewal.
The configurations are those of window 20 under both; what changes is
how a new model is offered and what it may replace: a configuration
drawn by roulette, its model replacing any member but the best,
against every configuration in rotation, its model replacing only
that configuration's.
\item[Configuration perturbation:] continued tuning minus parent-clone
renewal. Parent draw, schedule and replacement rule are the same; a
child's configuration is drawn around its parent, against copied
from it. This contrast measures the whole policy that lets
configurations vary (local moves, categorical redraws, resets and the
shrinking width) against exact copying; it does not show that every
new configuration helps, nor separate local moves from resets.
```

Câu "The first three sum to continued tuning minus prefix tuning on common windows, by construction." thành "The first four sum to continued tuning minus prefix tuning on the windows every procedure of the chain scores, by construction; the same difference read on the windows the two procedures share is reported beside it, with the residual."

- [ ] **Step 3: Đoạn ba nhiễu và `\authornote` về luật thay thế** (quanh dòng 555–579)

Câu "Under portfolio renewal a new model can replace only the model of its own configuration, under continued tuning any member but the best, so the search contrast contains this difference of replacement rule; continued tuning minus single-configuration renewal does not, but it adds the choice among configurations as well as search." thành "Under portfolio renewal a new model can replace only the model of its own configuration, under continued tuning any member but the best. Parent-clone renewal moves this difference of replacement rule into the renewal-policy contrast, so configuration perturbation is read with the rule held fixed; continued tuning minus single-configuration renewal also holds the rule, but adds the choice among configurations as well as search." Xoá `\authornote{a search contrast with the replacement rule held fixed ...}` (dòng 571–579).

Thêm sau câu "and the cost of each procedure after the freeze is reported with every contrast.": "The branches share the tuner's seed and every draw up to window 20 but not the random numbers after it: two procedures that draw differently cannot be held to one sequence of draws beyond the first window after the freeze, so the contrasts are read over replicates rather than draw by draw."

- [ ] **Step 4: Đoạn Scale và `\authornote` về scaler cố định** (quanh dòng 618–632)

Thay câu "On the real streams the mechanism campaign reads the data through the rolling scaler, and continued minus prefix tuning is also reported in the supplied coordinates and with a scaler fitted on the first window and then held fixed (\supp{sec:scaling-sensitivity}); a gain present under the rolling scaler alone points to the coordinates rather than to drift." và `\authornote` theo sau bằng:

```latex
On the real streams the mechanism campaign reads the data through
the rolling scaler. Single-configuration renewal, the kept ensemble
and portfolio renewal are also run there with a scaler fitted on the
first window and then held fixed, beside default, continued and
prefix tuning, so that the renewal contrasts are also read on real
data in a fixed representation; continued minus prefix tuning is
reported in the supplied coordinates as well
(\supp{sec:scaling-sensitivity}). A renewal gain present under the
rolling scaler alone points to the coordinates rather than to drift.
Parent-clone renewal is not run under the fixed scaler, so
configuration perturbation is read on real data under the rolling
scaler only, and in a fixed representation on the designed streams.
```

- [ ] **Step 5: So sánh chính** (quanh dòng 673–681)

`\authornote{the three contrasts; ...}` thành:

```latex
continued minus prefix tuning, continued tuning minus parent-clone
renewal, and kept ensemble minus prefix tuning.
\authornote{declared in the framework, still marked provisional
until the lock; the second replaced continued tuning minus portfolio
renewal, which carried the difference of replacement rule, before
any result of the mechanism campaign was read.}
```

- [ ] **Step 6: Phụ lục**

Trong `supplementary.tex`:
1. Bảng thủ tục (`tab:procedures`, quanh dòng 590–640): hàng mới sau "Portfolio renewal": "Parent-clone renewal & The tuner & The tuner, except that every child is a fresh model, warm-started on the window, of an exact copy of its parent's configuration ($u$ and the constructor arguments, the categorical ones included): no draw from the sampler and no reset; the parent is drawn and a member replaced as under the tuner \\".
2. Đoạn trước bảng so sánh (quanh dòng 760–775): sau câu về "search without renewal does not exist", thêm: "Parent-clone renewal adds the tuner's renewal policy without new configurations; continued tuning minus it is then the variation of configurations under one policy of renewal and replacement."
3. Bảng so sánh (`tab:contrasts`): hàng "Continued tuning $-$ portfolio renewal" giữ, cột "What it does not isolate" thêm "; the chain splits it into the two rows below"; thêm hai hàng sau nó:
   - "Parent-clone renewal $-$ portfolio renewal & The tuner's renewal (a parent drawn by roulette, a fresh model of its configuration replacing any member but the best) against renewal of every kept configuration in rotation, each fresh model meeting only its own configuration's & Which configurations get new models from what a new model may replace; the kept configurations are the same on both sides, but under parent-clone renewal a configuration can leave the ensemble and never return \\"
   - "Continued tuning $-$ parent-clone renewal & Children drawn around their parents (numeric moves, categorical redraws, resets, a shrinking width) against exact copies of their parents' configurations; same parent draw, schedule, replacement rule and number of models evaluated & Local moves from resets and categorical redraws; whether new configurations help one by one \\"
4. Đoạn "Main and conditional estimands": thêm câu cuối: "The chain is read on the windows every procedure of the chain scores, so that its links sum to continued minus prefix tuning; the same difference read pairwise, and the residual between the two readings, are reported beside it, on all pairs and on the pairs with headroom alike."
5. Bảng `tab:mechanism`: thêm hai hàng sau "Continued tuning $-$ portfolio renewal": "Parent-clone $-$ portfolio renewal & \tbd & \tbd & \tbd \\" và "Continued tuning $-$ parent-clone & \tbd & \tbd & \tbd \\".
6. Một đoạn mới sau bảng `tab:mechanism`, trước `\pending`:

```latex
\paragraph{Configuration diversity.}
Beside the contrasts, the member logs give for each procedure after
window 20 the number of distinct configurations its active set holds
per window, the share of challengers admitted with a configuration
the active set already held, and the share admitted with one it did
not; configurations are compared on their constructor arguments, not
on the sampler's coordinates, since two draws can resolve to one
configuration. Under parent-clone renewal and portfolio renewal no
admitted challenger brings a new configuration by construction; the
reading says how often continued tuning does.
\pending{Diversity per procedure and stream group.}
```

7. Đoạn "Renewal and a moving representation" (quanh dòng 1315–1340): thay hai câu "On the real streams the mechanism procedures run under the rolling scaler only; the three scalings above give continued minus prefix tuning, which contains renewal, but not the renewal contrast itself." và `\authornote` theo sau bằng: "On the real streams single-configuration renewal, the kept ensemble and portfolio renewal also run under the scaler fitted on the first window, with the main campaign's seeds, so that the renewal contrasts are read in a fixed representation on real data as well. Every branch of that campaign must share its prefix with continued tuning, and with it the distance scale $s$ and the statistics fitted on the first window; a pair that does not is reported and fails the check. Parent-clone renewal does not run under the fixed scaler, so configuration perturbation is read in a fixed representation on the designed streams only." Câu cuối của đoạn ("A gain of continued over prefix tuning on the real streams that disappears under the fixed scalings ...") giữ nguyên.
8. Bảng campaign (`tab:campaigns`, quanh dòng 1767–1800): hàng Mechanism thêm "parent-clone renewal" vào danh sách thủ tục, số chạy 8\,505 thành 9\,720; hàng "Scaling fitted on the first window" thêm "single-configuration renewal, kept ensemble, portfolio renewal", số chạy 1\,378 thành 3\,133; hàng Factorial (tìm bằng `grep -n "17\\\\,820" supplementary.tex`) số chạy 17\,820 thành 18\,720 và thêm "parent-clone renewal" vào danh sách nhánh của mười luồng.
9. Đoạn mô tả nhóm cơ chế của `e8_factorial` trong mục factorial (tìm "The kept ensemble, portfolio renewal and random search after the prefix also run on ten factorial streams"): thêm "parent-clone renewal" vào danh sách.

- [ ] **Step 6b: Tham số quên (quyết định 14) và những chỗ còn lại cho khớp**

Thêm khi thực hiện, ngày 23/11:
1. `supplementary.tex`, bảng `tab:spaces`: CluStream thêm `\code{time\_window}`: log integer $[100,1\,000]$; SOStream thay "Fading factor 0.1." bằng `\code{fading\_factor}`: log $[0.001,0.1]$ và "Fade threshold 0.1; fading interval 100.". Câu "A parameter that controls forgetting is searched for DBSTREAM, ... fixed for CluStream and SOStream; BIRCH has none." và `\authornote{decide whether the forgetting parameters ...}` thay bằng một đoạn: mọi bản cài có cơ chế quên đều được tìm một tham số quên (liệt kê bảy tham số), các thiết lập khác của cơ chế quên giữ mặc định của River, BIRCH không quên.
2. `main.tex`, đoạn Scope của mục giới hạn: câu "The parameters that govern forgetting are searched for some algorithms and fixed for others" viết lại theo quyết định 14.
3. `supplementary.tex`, mục "What the study leaves out": bỏ "a search contrast with the replacement rule held fixed"; "the mechanism procedures under a fixed scaling of the real streams" thu lại thành "parent-clone renewal, random search after the prefix and budget-matched prefix tuning under a fixed scaling of the real streams"; xoá `\authornote` theo sau.
4. Cho khớp với chuỗi bốn bước: `main.tex` câu "search in the presence of both", đoạn campaign (nhóm cơ chế của factorial thêm parent-clone renewal; campaign scaling có ba thủ tục làm mới), `\pending` của Q2 (chuỗi mới, random search để bên cạnh, độ đa dạng cấu hình), đoạn "What the contrasts do not identify"; `supplementary.tex` đoạn "The contrasts" (bốn bước đầu, thứ tự thiết kế), đoạn "One state at the end of the prefix", đoạn "Scaling fitted on the first window", câu "its seven procedures" thành "eight", và `\authornote` về ba so sánh chính (nay đã khai báo trong framework, còn tạm đến khi khoá).

- [ ] **Step 7: Biên dịch và báo số trang**

Run (trong `result/otb_full/ecml2027_draft/`): `latexmk -pdf -interaction=nonstopmode main.tex > <scratchpad>/main.log 2>&1; latexmk -pdf -interaction=nonstopmode supplementary.tex > <scratchpad>/supp.log 2>&1`
Expected: hai PDF, không lỗi; ghi số trang trước và sau (bản trước: main 19, supplementary 42) và mọi overfull hbox mới.

- [ ] **Step 8: Báo lại**

Không có commit (ngoài git). Báo: các đoạn đã sửa, số trang trước và sau.

---

## Tự rà kế hoạch (ghi lúc viết)

- **Phủ yêu cầu:** ba điểm kỹ thuật của ZPR ở mục 1.4 của `GPT-feedback-2.md` có test ở Task 1 (chép đúng `u` và `params` kể cả tham số `choice`, không gọi bộ lấy mẫu, không đặt lại; mô hình mới học lại cửa sổ) và Task 5 (độ đa dạng ở hai mức: số cấu hình hoạt động, tỉ lệ nhận trùng và nhận mới, so theo tham số đã chuẩn hoá); tên của T − ZPR ở mục 1.4.C vào bài ở Task 8 bước 2; số ngẫu nhiên (mục 1.5) là quyết định 3 và một câu của bài (Task 8 bước 3); ba phép kiểm bắt buộc của mục 2.3: đoạn đầu (đã có, nay chạy cả trên `full_v2_prefix`), scaler và `s` (Task 3); mục 3.1: luồng của e8 đã chọn trước theo mức yếu tố (`e8_mechanism_folds`, không đổi), báo cả mọi ô lẫn ô có dư địa (bảng chuỗi đọc cả hai); mục 3.2: quyết định 5.
- **Từ cấm:** không còn chỗ trống phải điền; hai chỗ dặn "kiểm bằng grep lúc thực hiện" (câu nói sáu thủ tục trong mô tả của e8, dòng 17\,820 của phụ lục) là chỗ neo, không phải nội dung thiếu.
- **Nhất quán tên:** `clone_after_prefix`, `"clone"`, `"clone_copy"`, `CHAINS`, `chain_arms`, `chain_pairs`, `chain_table`, `CHAIN_COLS`, `canonical_params`, `run_diversity`, `diversity_tables`, `diversity_step`, `FIXED_SCALER_BRANCH_ARMS`, `PREFLIGHT_FOLDS_FIXED_SCALER`, `fit_sha`, `_scaling_of`, `s_identical`, `scaling_identical` dùng giống nhau ở mọi task.
- **Đã kiểm lúc rà:** bí danh `RV` của `readings_v2` trong `tests/test_v2_readings.py`; hai file test gọi `contrast_tables` (`tests/test_conf_report.py`, `tests/test_point_support.py`); ba test của `test_v2_campaign_files.py` mà bản đầu của kế hoạch bỏ sót (tập tên bước so sánh, tập bản thu nhỏ chạy hai seed, số bước ở dòng 394) đã vào Task 6 Step 1.
- **Chỗ để người thực hiện kiểm:** một test nào đó của `test_v2_campaign_files.py` có thể khẳng định bước đứng ngay trước `e8_factorial runs` là `e3 contrasts`; nếu có, bước đó nay là `e3 diversity`.
