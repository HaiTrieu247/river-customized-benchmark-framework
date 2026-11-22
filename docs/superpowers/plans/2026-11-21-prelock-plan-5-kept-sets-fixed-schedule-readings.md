# Trước khi khoá, kế hoạch 5/7: bộ giữ lại nhỏ, lịch lấy mẫu không cần độ dài luồng, và các phép đọc kế hoạch 4b để lại

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Làm xong hàng 5 của bản thiết kế trước khi khoá mã: (1) hai thủ tục giữ lại một bộ cấu hình sau đoạn đầu (`frozen_ensemble`, `portfolio_renewal`) chạy thêm ở hai ngân sách nhỏ, và phép đọc chất lượng theo chi phí đặt từng tổ hợp cạnh tune liên tục ở ngân sách của giao thức; (2) một campaign mới chạy tune liên tục và tune đoạn đầu dưới lịch lấy mẫu cố định λ = 0,05, là lịch không cần biết độ dài luồng, trên các luồng có thay đổi muộn, và hai phép đọc của nó; (3) hai biến thể cùng danh tính của `e8_factorial` được đọc ghép cặp với thiết kế gốc của chúng trong `e3_mechanism_v2`; (4) phép kiểm chung đoạn đầu trở thành một phép kiểm có thể không đạt, chạy cả trên `e8_factorial`, và mọi phép đọc mà kế hoạch này thêm hay đụng tới đều được thử trên bản thu nhỏ trước khi khoá; (5) bộ đọc biến thể so đủ các thiết lập của một lần chạy và lấy trung bình theo thuật toán trước; (6) ba chỗ chữ và ba trường hợp chưa có test mà lượt rà lại cuối của kế hoạch 4b để lại trong `build_v2.py`.

**Architecture:** Không có module mới. `build_v2` sinh thêm một campaign (`lam_v2`), cho hai giai đoạn ngân sách chạy năm thủ tục, thêm một luồng vào bản thu nhỏ của `e8_factorial`, và thêm 13 bước vào kế hoạch chạy (83 thành 96 bước). `readings_v2` có một lệnh con mới (phép đọc ghép cặp của các biến thể cùng danh tính), một bảng mới trong phép đọc ngân sách, và bộ đọc biến thể được sửa hai chỗ. `followup prefix-identity` có thêm `--strict`. Mọi thay đổi đều có test, và mỗi phép đọc của pha `run` mà kế hoạch này thêm đều có một bước chạy thử chặn ở pha `prelock`, dựng bằng cùng một hàm với bước thật.

**Tech Stack:** Python 3 (venv của repo), pytest, numpy, pandas, scipy (đã có trong venv).

**Spec:** `docs/superpowers/specs/2026-11-19-prelock-design.md` (hàng 5 của bảng kế hoạch: việc K, việc L, hai việc phải làm trước khi dùng lại bộ đọc biến thể, và bốn việc các lượt rà của kế hoạch 4b chuyển sang), mục 6.1 và 2.5 của `docs/ECML2027_WEAKNESSES_AND_PLAN.md`, và phần "Sửa sau các lượt rà" ở cuối kế hoạch 4b. Kế hoạch 1, 2, 3, 3b, 4 và 4b đã vào repo (`e01d8b8`, `b2df472`, `c141be6`, `a2f1f24`, `235f6d0`, `19cbc98`). Kế hoạch này viết trên commit `19cbc98`.

## Các quyết định mà kế hoạch này dựa vào

Ngày 21/11/2026 tác giả bảo viết kế hoạch này mà không yêu cầu một danh sách quyết định trước. Tôi áp dụng lời uỷ quyền của cùng ngày cho kế hoạch 4b: dùng giá trị được đề xuất, và với mục chưa có đề xuất thì xét đóng góp của nó cho bài rồi tự lên phương án, miễn đủ yêu cầu của một bài nộp hội nghị hạng A/A*. Vì vậy mọi quyết định dưới đây là của tôi và **chờ tác giả duyệt cùng với kế hoạch**; cột cuối ghi phương án khác và cái giá của nó, để tác giả đổi trước khi kế hoạch được thực hiện.

| # | Quyết định | Giá trị trong kế hoạch | Phương án khác |
|---|---|---|---|
| 1 | "Bộ giữ lại nhỏ" là gì (việc K) | Bộ mà tune đoạn đầu để lại ở một ngân sách nhỏ: hai thủ tục `frozen_ensemble` và `portfolio_renewal` chạy thêm ở hai ngân sách `ec10_5` (10 mô hình) và `ec5_2` (5 mô hình). Chỉ đổi cấu hình; thêm 4 860 job | Tune đoạn đầu với 20 mô hình rồi chỉ giữ k cấu hình tốt nhất: cần một trường mới trong bộ tune (`freeze_keep`), tức sửa phần mã mà mọi thủ tục dùng chung, ngay trước khi khoá |
| 2 | Phép đọc của việc K | Phép đọc chất lượng theo chi phí đọc cả hai thủ tục (chúng có ở ba ngân sách: 5, 10 và 20 mô hình) và ghi thêm một bảng đặt từng tổ hợp (ngân sách, thủ tục) cạnh tune liên tục ở ngân sách của giao thức: hiệu ghép cặp, khoảng tin cậy, có nằm trong ngưỡng tương đương đã khai báo hay không, và tỉ lệ số giờ. Cả bốn tổ hợp của bộ giữ lại nhỏ đều được báo; không chọn một tổ hợp sau khi thấy số. Phép đọc này là phụ, nằm ngoài các họ so sánh đã khai báo | Khai báo một tổ hợp duy nhất là "thủ tục đơn giản" của bài trước khi chạy: thêm một giá trị tạm vào file khai báo |
| 3 | Giá trị của lịch cố định (việc L) | λ = 0,05, giá trị bài confStream công bố (đã đối chiếu toàn văn ngày 19/11) | – |
| 4 | Luồng, bản sinh và thuật toán của việc L | 24 luồng có thay đổi muộn của thiết kế nhân tố (tám luồng cho mỗi kiểu drift), mười bản sinh trùng với `e8_factorial` để mọi lần chạy đều có cặp, tám thuật toán mà các phép đọc đọc (không có biến thể cài đặt) | Năm bản sinh: nửa số job; chỉ tám luồng thay đổi đột ngột: một phần ba số job |
| 5 | Thủ tục của việc L | `confstream` và `frozen_prefix`: 3 840 job, trong đó 1 920 job là tune đoạn đầu, rẻ hơn nhiều. Có cả hai thì mức tăng của tune liên tục so với tune đoạn đầu dưới lịch cố định đọc được bằng chính phép đọc theo yếu tố của `e8_factorial` | Chỉ `confstream`: 1 920 job; khi đó chỉ biết điểm của tune liên tục đổi bao nhiêu, không biết mức tăng đổi bao nhiêu |
| 6 | Ghi quy tắc của λ vào từng dòng kết quả (`lam_rule`) | Không. Manifest của campaign đã ghi `protocol.lam` (trống nghĩa là quy tắc theo độ dài luồng), và trên các luồng cùng độ dài quy tắc chỉ cho một giá trị (0,1) | Thêm một trường vào mọi dòng kết quả của mọi campaign |
| 7 | Chỗ của campaign mới trong thứ tự chạy | Sau ba campaign `fidelity_v2_*`, trước các ngân sách | – |
| 8 | Phép đọc ghép cặp của hai biến thể cùng danh tính | Một phép đọc độ nhạy, nằm ngoài các họ so sánh đã khai báo | Một so sánh đã khai báo: thêm một họ vào file khai báo |
| 9 | Phép kiểm chung đoạn đầu | Có thêm `--strict`. Hai bước của pha `run` (trên `e3_mechanism_v2` và `e8_factorial`) dùng `--strict` nhưng không chặn: khi không đạt, bước được in `[fail]`, được nêu ở dòng cuối và giữ gói phát hành lại. Hai bước chạy thử trên bản thu nhỏ thì chặn | Cho hai bước của pha `run` chặn: cả đợt chạy dừng ngay sau campaign đó |
| 10 | Bước chạy thử cho các phép đọc chưa có | Kế hoạch này thêm bước chạy thử cho phép đọc theo yếu tố, phép đọc ngân sách, phép kiểm chung đoạn đầu và mọi phép đọc nó thêm. Các phép đọc còn lại của pha `run` chưa có bước chạy thử được liệt kê trong một test và để cho kế hoạch 7 | Thêm bước chạy thử cho mọi phép đọc ngay trong kế hoạch này |

Hai quyết định của kế hoạch 4b vẫn chờ tác giả và không thuộc kế hoạch này: hệ số của timeout (`TIMEOUT_FACTOR`, phải đặt trước khi chạy pha `probe`) và thứ tự hai nhóm của `e8_factorial`.

Về chi phí. Trên máy và giao thức cũ (lần chạy `e3_mechanism` và `ec_variants` của bản 1), một lần chạy ở 20 mô hình mất trung bình 1,04 giờ với tune liên tục, 0,98 giờ với `portfolio_renewal`, 0,75 giờ với `frozen_ensemble` và 0,30 giờ với tune đoạn đầu; tune liên tục nhanh hơn 1,9 lần ở 10 mô hình và 4,0 lần ở 5 mô hình. Suy thô từ đó: việc K thêm khoảng 1 600 giờ máy, việc L thêm khoảng 2 500 giờ. Đây là ước lượng trên một máy khác và một giao thức cũ hơn; con số dùng được chỉ có sau khi pha `prelock` và pha `probe` chạy trên máy thật.

## Global Constraints

- Không sửa cây `river/` (`AGENTS.md`).
- File campaign là file sinh: sửa `conf_pipeline/campaigns/build_v2.py` rồi chạy `.venv/bin/python -m conf_pipeline.campaigns.build_v2`; không sửa tay file JSON.
- Mọi giá trị là quyết định nghiên cứu mà tác giả chưa chốt là giá trị tạm, phải có tên trong `DECLARED["placeholders"]`. Kế hoạch này không thêm giá trị tạm nào vào file khai báo.
- Kế hoạch này không thêm test nào hỏng vào ngày tác giả làm rỗng `placeholders`: vẫn đúng mười test báo hỏng ngày đó, như runbook ghi.
- Hành vi mặc định của các bộ đọc đang có không đổi: tham số mới có mặc định giữ kết quả cũ, bảng và cột mới được ghi cạnh cái cũ. Các chỗ đổi có chủ ý đều nêu ở task của chúng.
- Mỗi phép đọc của pha `run` mà kế hoạch này thêm có một bước chạy thử chặn ở pha `prelock`, dựng bằng cùng một hàm với bước thật.
- Không lệnh nào trong kế hoạch này xoá file: thứ gì đã cũ thì được đổi tên và để lại.
- Mọi chỉ dẫn sửa đều nằm TRONG một hàm hoặc một danh sách: khi thay một khối thì giữ nguyên mọi thứ kế hoạch không nhắc tới, nhất là dòng `if __name__ == "__main__":` ở cuối module.
- Mỗi đoạn "thay … bằng …" dưới đây chép nguyên văn từ mã đã chạy thử; đoạn cũ xuất hiện đúng một lần trong file ở thời điểm thay, trừ chỗ kế hoạch nói rõ số lần. Thay đúng phần chữ nằm giữa hai dòng rào của khung mã, không thêm bớt dòng trống hay khoảng trắng quanh nó. Nếu không tìm thấy đoạn cũ đúng số lần thì dừng và báo, không tự sửa theo ý mình.
- "Thêm vào cuối" một file test nghĩa là: để hai dòng trống sau dòng cuối của file rồi dán đoạn mới, và file kết thúc bằng đúng một dấu xuống dòng.
- Phép đọc mới hoặc cờ mới của một lệnh mà kế hoạch chạy gọi thì có test đi qua dòng lệnh (`main([...])`), và lệnh con mới có ít nhất một test chạy qua `subprocess`.
- Chạy test bằng `PYTHONHASHSEED=0 .venv/bin/python -m pytest` từ gốc repo. Không chạy vòng chờ nền kiểu `while pgrep -f pytest`.
- KHÔNG BAO GIỜ chạy `python -m conf_pipeline.runall --execute` trên `conf_pipeline/campaigns/v2_all.json` trong repo, và không chạy `python -m conf_pipeline.label_reach` vào `conf_pipeline/out/`: cả hai đổi tên những thứ chúng thấy là đã cũ, và `conf_pipeline/out/` là kết quả của tác giả. Lệnh xem trước (không có `--execute`) thì được.
- Docstring và chú thích trong code viết bằng tiếng Anh. Đoạn của `docs/FULL_RUN_V2.md` viết bằng tiếng Việt, văn xuôi, câu đủ thành phần.
- Không commit, không stage, không stash: tác giả tự commit. Bước cuối của mỗi task chỉ ghi câu commit gợi ý vào báo cáo.

## Định nghĩa dùng trong kế hoạch này

- **Ngân sách:** kích thước của bộ mô hình mà bộ tune giữ (E) và số challenger nó sinh mỗi cửa sổ (C); `variants.EC_GRID` đặt tên chúng (`ec5_2` là 5 mô hình, 2 challenger). Ngân sách của giao thức là `ec20_10`, và các lần chạy của nó nằm trong thư mục của `e3_mechanism_v2`.
- **Bộ giữ lại:** sau cửa sổ dừng, bộ tune không sinh cấu hình mới nữa và chỉ chọn giữa các cấu hình đang có. `frozen_ensemble` giữ nguyên các mô hình; `portfolio_renewal` giữ các cấu hình và dựng lại mô hình của chúng theo vòng.
- **Lịch lấy mẫu:** độ rộng mà bộ tune lấy một cấu hình con quanh cấu hình cha co lại theo hệ số 2^(−λ) sau mỗi thế hệ. Giao thức đặt λ theo độ dài luồng (`_common.lambda_for`: 0,1 trên luồng 100 cửa sổ); lịch cố định dùng một λ cho mọi luồng.
- **Luồng có thay đổi muộn:** luồng của thiết kế nhân tố mà thay đổi xảy ra ở 80% chiều dài (`timing` là `late`); nửa phân số có 24 luồng như vậy.
- **Biến thể cùng danh tính:** `k_drift_same_ids` và `mixed_drift_same_ids`, cùng các điểm với `k_drift` và `mixed_drift` nhưng một cụm giữ nguyên nhãn qua thay đổi.
- **Bước chạy thử:** một bước lệnh của pha `prelock` chạy một phép đọc trên bản thu nhỏ của campaign mà phép đọc thật sẽ đọc.

## Dữ kiện đã kiểm trước khi viết (21/11/2026)

- Sáu task đầu đã được dựng thử trên các bản sao của repo (ở thư mục tạm, không đụng cây làm việc), và các đoạn mã trong kế hoạch này chép nguyên văn từ các bản đó. Sau đó chính VĂN BẢN của kế hoạch được áp, theo đúng thứ tự task, lên một bản sao mới của cây ở commit `19cbc98`, và trạng thái cuối trùng từng byte với bản đã dựng thử. Trên các bản dựng thử, các file test nêu ở bước "Chạy lại" của từng task đều qua; cả bộ test sau Task 6: 2 740 qua, 3 bỏ qua, 19 lỗi đã biết trước (trước kế hoạch này trên bản sao: 2 689). Theo lời tác giả ngày 21/11, từ đây việc chạy test thuộc về lúc thực hiện: khi thực hiện kế hoạch này vẫn phải chạy lại các bước "Chạy, thấy hỏng" và "Chạy lại" của từng task trong repo.
- Bốn bản thu nhỏ đã chạy thật dưới mã của kế hoạch này, mọi job thành công: `e3_mechanism_v2` (378 job), `e8_factorial` (432), `budgets_v2` (135, ở 2 mô hình và 1 challenger, kể cả thủ tục khớp ngân sách), `lam_v2` (32).
- Các bước chạy thử mới đã chạy trên những bản thu nhỏ đó và đều thoát với mã 0: bộ đọc biến thể cho `lam_v2` (32 cặp, cả 32 đọc được; λ là 1,0 ở bên gốc theo quy tắc trên mười cửa sổ và 0,05 ở bên biến thể); phép đọc theo yếu tố trên `lam_v2` và trên `e8_factorial`; phép đọc chất lượng theo chi phí (18 dòng trong `against_protocol`); phép đọc ghép cặp của biến thể cùng danh tính; phép kiểm chung đoạn đầu với `--strict` (810 trên 810 cặp của `e3_mechanism_v2` và 576 trên 576 cặp của `e8_factorial` trùng nhau tới hết cửa sổ dừng).
- Biến thể cùng danh tính: cả 36 cặp trên bản thu nhỏ cho cùng dự đoán ở mọi cửa sổ, nên hiệu giữa biến thể và thiết kế gốc là của riêng cách gán nhãn. Không bước nào trong mã chạy phụ thuộc nhãn, trừ các phép đọc bên ngoài. Chưa kiểm ở độ dài đầy đủ và chưa kiểm trên `mixed_drift`.
- Phép kiểm chung đoạn đầu: trên lần chạy cũ đủ độ dài của `e3_mechanism` (1 440 job, 5,9 GB log thành viên), đỉnh bộ nhớ là 6,3 GB trước Task 6 và 0,3 GB sau, và các bảng giữ nguyên từng byte. Suy ra cho v2: trước là khoảng 37 GB và 78 GB, sau là khoảng 1,1 GB và 2,3 GB.
- Mọi job của `lam_v2` có đúng một job sinh đôi trong `e8_factorial`, và giao thức của hai campaign chỉ khác nhau ở `lam`. Mọi lần chạy của hai biến thể cùng danh tính dưới `confstream` và `frozen_prefix` có lần chạy sinh đôi của thiết kế gốc trong `e3_mechanism_v2`.
- Ngày tác giả ghi số đo timeout và làm rỗng `placeholders` đã được diễn lại trên bản sao sau Task 1 và sau Task 4: vẫn đúng mười test báo hỏng, không test nào của kế hoạch này nằm trong số đó.
- Chưa được chạy thật: mọi thứ ở độ dài đầy đủ, và chi phí của hai việc K và L trên máy thật.

## Review Focus

Năm loại đầu vào dễ làm hỏng phần mới; mỗi dòng có test ở task giữ phần mã đó.

1. Hai thư mục khác nhau ở một thiết lập mà dòng kết quả mang nhưng bộ đọc biến thể không so, hoặc các dòng được ghi trước khi một trường tồn tại: cặp không được thành `ok` ở trường hợp đầu, và vẫn phải ghép được ở trường hợp sau. Test: `test_every_setting_a_run_is_run_under_is_keyed_on_compared_or_left_out_with_its_reason`, `test_rows_written_before_a_setting_existed_pair_and_a_setting_on_one_side_alone_is_a_difference` (Task 2).
2. Một campaign ghim `lam` trong khi campaign gốc dùng quy tắc: giá trị phải tới được lệnh chạy, job và dòng kết quả; một thư mục không được chứa hai lịch; mọi job phải có job sinh đôi ở campaign gốc. Test: `test_a_fixed_lam_reaches_the_command_the_jobs_and_the_rows_and_without_it_the_rows_carry_the_rule`, `test_a_dir_records_the_schedule_of_its_jobs_and_refuses_jobs_under_another`, `test_every_job_of_lam_v2_has_its_twin_in_e8_factorial_and_differs_from_it_in_lam_alone` (Task 3).
3. Một thủ tục chỉ có ở vài ngân sách, một ngân sách gốc được gọi tên sai, hoặc hai ngân sách chạy trên hai máy: thủ tục được đọc trên các ngân sách có nó, tên sai bị từ chối trước khi ghi gì, và tỉ lệ số giờ để trống. Test: `test_the_kept_set_arms_are_read_at_the_budgets_that_ran_them_and_set_against_the_reference_online_arm`, `test_the_budgets_command_follows_the_reference_it_names_and_refuses_an_unknown_one_before_writing`, `test_the_hours_ratio_is_given_only_for_a_budget_comparable_with_the_reference` (Task 4).
4. Một thư mục không có đối chứng tĩnh hay biến thể cùng danh tính (như thư mục của `lam_v2`), hoặc một biến thể không có lần chạy của thiết kế gốc: các bảng rỗng vẫn mở lại được, và cặp thiếu được liệt kê chứ không vào trung bình. Test: `test_every_table_of_the_factors_reading_reads_back_with_its_columns_on_a_dir_without_one_kind_of_stream`, `test_a_same_identity_variant_run_pairs_with_its_designs_run_and_is_meant_to_differ_in_the_streams_digest` (Task 5).
5. Một mô hình bị lỗi trước hoặc sau cửa sổ dừng, một thư mục mà các nhóm chạy những thủ tục khác nhau, hoặc một thư mục không có gì để so: lỗi sau cửa sổ dừng không được làm hỏng một cặp, lỗi ở một bên trước cửa sổ dừng là một chỗ lệch, và `--strict` không đạt khi không cặp nào được so. Test: `test_a_member_that_raised_matches_the_same_member_raising_in_the_other_branch_and_no_row_after_the_freeze_counts`, `test_a_member_that_raised_before_the_freeze_in_one_branch_only_parts_the_pair`, `test_prefix_identity_pairs_each_branch_from_the_arms_it_ran_and_strict_passes_when_every_pair_is_certified`, `test_prefix_identity_strict_fails_when_nothing_was_compared` (Task 6).

---

### Task 1: Ba chỗ chữ và ba trường hợp chưa có test mà kế hoạch 4b để lại trong `build_v2.py`

**Files:**
- Modify: `conf_pipeline/campaigns/build_v2.py`
- Sinh lại: các file JSON dưới `conf_pipeline/campaigns/` (không sửa tay)
- Test: `tests/test_v2_campaign_files.py`

**Vì sao.** Lượt rà lại cuối của kế hoạch 4b duyệt lượt sửa cuối nhưng để lại bốn điểm nhỏ, đều "đúng như đang viết nhưng chưa đủ", trong những câu chữ sẽ bị khoá cùng mã. Thứ nhất, danh sách những gì hệ số của timeout phải gánh (trong ghi chú đóng điều kiện `timeout_measured` và trong chú thích của `TIMEOUT_FACTOR`) đọc như một danh sách đủ nhưng không nêu các thiết lập bị ghim của ba campaign `fidelity_v2_*`, là thứ phép đo timeout không chạy. Thứ hai, trong ghi chú đó cụm "a probe of a few jobs" được gõ tay, đứng cạnh những mục đọc từ config của phép đo. Thứ ba, lời chỉ cách đi tiếp của `build_v2 --check` nói điều kiện để đo lại timeout khi danh sách `placeholders` đã rỗng (danh sách phải có lại một mục) mà không nói từng bước; làm theo đúng câu chữ thì lời này dẫn sang lời từ chối kia, và lời kia dẫn ngược lại. Thứ tư, cách dựng ghi chú đọc luồng và thủ tục theo từng nhóm của phép đo, đọc seed của mọi nhóm, và so `from` với thư mục của phép đo như hai đường dẫn; phép đo hiện chỉ có một nhóm và `from` viết tương đối, nên ba cách làm sai ba chỗ đó không làm test nào hỏng.

**Điều task này làm.**

- Ghi chú đóng `timeout_measured` và chú thích của `TIMEOUT_FACTOR` nêu thêm các thiết lập bị ghim. Trong ghi chú dài (khi `from` là thư mục của phép đo timeout), các thiết lập đó được đọc từ các campaign đã sinh và nêu kèm tên campaign.
- Số job của phép đo trong ghi chú là số job mà `campaign.inventory` đếm trên config của phép đo, không còn là "a few".
- Lời chỉ cách đi tiếp của `--check` kết thúc bằng bảy bước đánh số cho việc đo lại; bước ghi lại một mục vào `placeholders` và bước làm rỗng danh sách chỉ áp dụng khi danh sách đang rỗng, nên lời này đúng cả trước lẫn sau các quyết định. Lời từ chối khi `placeholders` rỗng mà số đo trống có thêm một vế cho trường hợp phải đo trước.
- Ba test mới trên một phép đo dựng tay có hai nhóm (một nhóm mang luồng và thủ tục riêng, seed khác) và `from` viết bằng đường dẫn tuyệt đối và bằng `./`, cùng một test đi qua từng bước của lời chỉ cách đi tiếp.

Không file sinh nào đổi: hôm nay `TIMEOUT_MEASUREMENT` còn là `None`, nên các ghi chú này chưa xuất hiện trong file campaign nào.

**Interfaces:**
- Consumes: `build_v2.closed_conditions(built)`, `build_v2.measurement_problems()`, `campaign.inventory` như kế hoạch 4b để lại.
- Produces: không tên mới nào mà task sau dùng. Task 4 sửa tiếp ghi chú này (thêm campaign ghim lịch lấy mẫu).

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_campaign_files.py`

```python
def test_the_note_of_a_measurement_names_only_the_pins_the_probe_did_not_run(monkeypatch):
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 172800)                  # 3 x 57 000 s, rounded up: 48 h
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source", "3 x the longest job of the timeout probe, rounded up")
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": f"{B.OUT}/timeout_probe_v2", "longest_s": 57000,
                                                   "factor": 3})
    camps = B.campaigns()
    probe = camps["timeout_probe_v2"]
    note = lambda built: B.closed_conditions(built)["timeout_measured"]["note"]  # noqa: E731
    # the campaigns that pin a setting are the fidelity variants; without them the note names no pinned setting
    unpinned = {n: c for n, c in camps.items() if not c["protocol"].get("pins")}
    assert set(camps) - set(unpinned) == set(B.VARIANT_CAMPAIGNS)
    assert "the streams, arms and tuner seeds it did not run, and the load of a full machine, since" in note(unpinned)
    assert "pin" not in note(unpinned)
    # a pin the probe's own protocol carries is one it ran
    pinning = {**camps, "timeout_probe_v2": {**probe, "protocol": {**probe["protocol"],
                                                                   "pins": ["BIRCH.n_macro_clusters=20"]}}}
    assert ("the streams, arms, tuner seeds and pinned settings it did not run (the pins BIRCH.n_macro_clusters=5 of "
            "fidelity_v2_birch_global5 and HPStreamStableLabels.n_samples_init=2000 of fidelity_v2_hpstream_init2000), "
            "and the load of a full machine, since") in note(pinning)
    one = {**camps, "timeout_probe_v2": {**probe, "arms": ["confstream"],
                                         "groups": [{**probe["groups"][0], "algos": ["DBSTREAM"]}]}}
    assert "since a probe of 1 job does not keep every worker busy" in note(one)


def test_the_note_of_a_measurement_reads_the_probe_group_by_group_and_the_dir_it_names_as_a_path(monkeypatch):
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 172800)                  # 3 x 57 000 s, rounded up: 48 h
    monkeypatch.setitem(B.OPERATIONAL, "timeout_source", "3 x the longest job of the timeout probe, rounded up")
    probe_dir = f"{B.OUT}/timeout_probe_v2"
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": probe_dir, "longest_s": 57000, "factor": 3})
    camps = B.campaigns()
    # a probe of two groups: the first with a stream, an arm and a tuner seed of its own, the second on every stream
    # and arm of the campaign with two tuner seeds
    probe = {**camps["timeout_probe_v2"], "folds": ["covtype", "kdd99"],
             "arms": ["confstream", "frozen_prefix_matched", "default"],
             "groups": [{"name": "own", "algos": ["DBSTREAM"], "folds": ["kdd99"], "arms": ["default"],
                         "tuner_seeds": [101]},
                        {"name": "every", "algos": ["CluStream", "BIRCH"], "tuner_seeds": [101, 102]}]}
    K.check_config(probe)
    built = {**camps, "timeout_probe_v2": probe}
    with contextlib.redirect_stdout(io.StringIO()):
        jobs = K.inventory(probe, Path(probe["out_dir"]))["jobs"]
    # the jobs as the campaign plans them: the fixed arm runs once per fixed model seed, or once for a deterministic
    # algorithm, not once per tuner seed
    assert len(jobs) < sum(len(g["algos"]) * len(g.get("folds", probe["folds"])) * len(g.get("arms", probe["arms"]))
                           * len(g["tuner_seeds"]) for g in probe["groups"])
    # the streams and arms in the order the probe's jobs first run them, and every tuner seed of either group
    first = lambda k: [str(x) for x in dict.fromkeys(j[k] for j in jobs if j[k] is not None)]  # noqa: E731
    assert (first("fold"), first("arm"), first("tuner_seed")) == (
        ["kdd99", "covtype"], ["default", "confstream", "frozen_prefix_matched"], ["101", "102"])
    pins = ("the pins BIRCH.n_macro_clusters=5 of fidelity_v2_birch_global5, BIRCH.n_macro_clusters=20 of "
            "fidelity_v2_birch_global20 and HPStreamStableLabels.n_samples_init=2000 of fidelity_v2_hpstream_init2000")
    expected = lambda d: (  # noqa: E731
        f"timeout_s is 3 x the longest job of {d} (57000 s), rounded up to an hour; the factor covers what the "
        f"measurement does not hold: the streams, arms, tuner seeds and pinned settings it did not run ({pins}), and "
        f"the load of a full machine, since a probe of {len(jobs)} jobs does not keep every worker busy as a campaign "
        f"does. {d} is the out dir of the campaign timeout_probe_v2, which runs 3 algorithms on the streams kdd99 and "
        "covtype under the arms default, confstream and frozen_prefix_matched, with tuner seeds 101 and 102 and "
        "full_v2's protocol")
    assert B.closed_conditions(built)["timeout_measured"]["note"] == expected(probe_dir)
    # a stream of the campaign that no group runs is not named: the second group given streams of its own
    idle = {**probe, "folds": ["covtype", "kdd99", "electricity"],
            "groups": [probe["groups"][0], {**probe["groups"][1], "folds": ["covtype", "kdd99"]}]}
    K.check_config(idle)
    assert B.closed_conditions({**camps, "timeout_probe_v2": idle})["timeout_measured"]["note"] == expected(probe_dir)
    # the probe's dir spelled absolutely, or with a leading ./ and a trailing /, is the probe's dir
    for spelled in (str(B.ROOT / probe_dir), f"./{probe_dir}/"):
        monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": spelled, "longest_s": 57000, "factor": 3})
        assert B.closed_conditions(built)["timeout_measured"]["note"] == expected(spelled), spelled


def test_the_way_out_that_makes_the_measurement_again_passes_the_check_at_each_of_its_steps(
        tmp_path, monkeypatch, capsys):
    _copy_of_the_campaign_files(tmp_path, monkeypatch)
    monkeypatch.setattr(B, "ROOT", tmp_path / "mine")

    def check(placeholders, m, timeout_s, timeout_source):
        """The files regenerated under these values of build_v2.py, then --check: its exit code and what it printed."""
        monkeypatch.setitem(B.DECLARED, "placeholders", placeholders)
        monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", m)
        monkeypatch.setitem(B.OPERATIONAL, "timeout_s", timeout_s)
        monkeypatch.setitem(B.OPERATIONAL, "timeout_source", timeout_source)
        assert B.main([]) == 0
        capsys.readouterr()
        return B.main(["--check"]), capsys.readouterr().out

    m = {"from": f"{B.OUT}/timeout_probe_v2", "longest_s": 57000.5, "factor": 3}
    measured = "3 x the longest job of the timeout probe, rounded up"
    before = (172800, f"48 h, a projection; {B.TIMEOUT_PLACEHOLDER_WORDS} by the measurement")
    # the lock day's tree (the list empty, 3 x 57 000.5 s rounded up: 48 h), its measured dir then changed by hand
    d = _measured_dir(m, longest_s=56000.0)
    code, out = check([], m, 172800, measured)
    assert code == 1 and "to go on:" in out and "list one entry in it again" in out
    # the dir to rename is the one --phase probe makes, also for a measurement of another dir
    code, out = check([], {**m, "from": f"{B.OUT}/elsewhere"}, 172800, measured)
    assert code == 1 and f"rename the timeout probe's dir ({B.OUT}/timeout_probe_v2) by hand" in out
    # set back to None with the list still empty: the check refuses it, so the first step lists an entry again
    code, out = check([], None, *before)
    assert code == 1 and out.startswith("the declared analysis lists no placeholder any more")
    assert check(["headroom.gap"], None, *before) == (
        0, f"the {len(B.files())} files in {tmp_path} are what the generator writes\n")
    # the probe's dir renamed by hand: --phase probe would pass its first step and make the dir again
    d.rename(d.with_name("timeout_probe_v2.first"))
    assert check(["headroom.gap"], None, *before)[0] == 0
    _measured_dir(m, longest_s=56000.0)
    # the new measurement filled in (3 x 56 000 s, rounded up: 47 h), and only then the list emptied
    assert check(["headroom.gap"], {**m, "longest_s": 56000.0}, 169200, measured)[0] == 0
    assert check([], {**m, "longest_s": 56000.0}, 169200, measured)[0] == 0
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_campaign_files.py tests/test_conf_campaign.py tests/test_conf_cost.py tests/test_v2_runall.py`
Expected: các test vừa thêm FAIL vì mã chưa có (test nào chỉ ghim một hành vi vốn đã đúng thì PASS ngay: ghi lại tên chúng trong báo cáo); các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
#: the longest job the probe measured, rounded up to an hour: the factor covers the arms, streams and tuner seeds the
#: probe does not run and the load of a full machine. The author's to change.
```

bằng

```python
#: the longest job the probe measured, rounded up to an hour: the factor covers the arms, streams, tuner seeds and
#: pinned settings (a campaign's ``protocol.pins``) the probe does not run and the load of a full machine. The
#: author's to change.
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    measurement names the probe's out dir there, the note also says what the probe runs, read off its config, and
    otherwise only what the measurement states. The timeout probe runs under
```

bằng

```python
    measurement names the probe's out dir there, the note also says what the probe runs, read off its config (its
    jobs counted by ``campaign.inventory``), and names the settings the campaigns pin that it does not; otherwise it
    says only what the measurement states and names what the factor covers by kind. The timeout probe runs under
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        note = (f"timeout_s is {m['factor']} x the longest job of {m['from']} ({m['longest_s']} s), rounded up to an "
                "hour; the factor covers what the measurement does not hold: the streams, arms and tuner seeds it did "
                "not run, and the load of a full machine")
        probe = (built or {}).get("timeout_probe_v2")
        if probe is not None and ROOT / m["from"] == ROOT / probe["out_dir"]:
            def listed(what: str, xs) -> str:
```

bằng

```python
        covered = "the streams, arms, tuner seeds and pinned settings it did not run"
        tail = " as far as its jobs did not keep every worker busy"
        probe = (built or {}).get("timeout_probe_v2")
        if probe is not None and ROOT / m["from"] == ROOT / probe["out_dir"]:
            from conf_pipeline import campaign as K

            def listed(what: str, xs) -> str:
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            note += (f", since a probe of a few jobs does not keep every worker busy as a campaign does. {m['from']} "
                     f"is the out dir of the campaign {probe['name']}, which runs {n_algos} "
                     f"algorithm{'s' if n_algos > 1 else ''} on {listed('the stream', folds)} under "
                     f"{listed('the arm', arms)}, with {listed('tuner seed', seeds)} and {protocol}")
        else:
            note += " as far as its jobs did not keep every worker busy"
        out["timeout_measured"] = {"by": "evidence", "note": note}
```

bằng

```python
            # the settings a campaign's protocol pins (review point 9) and the probe's does not
            pins = [f"{p} of {n}" for n, c in built.items() for p in c["protocol"].get("pins") or []
                    if p not in (probe["protocol"].get("pins") or [])]
            covered = (f"{covered} ({listed('the pin', pins)})" if pins
                       else "the streams, arms and tuner seeds it did not run")
            # its jobs as the campaign plans them: a fixed arm runs once per fixed model seed, or once for a
            # deterministic algorithm, not once per tuner seed
            n_jobs = len(K.inventory(probe, Path(probe["out_dir"]))["jobs"])
            tail = (f", since a probe of {n_jobs} job{'s' if n_jobs > 1 else ''} does not keep every worker busy as a "
                    f"campaign does. {m['from']} is the out dir of the campaign {probe['name']}, which runs {n_algos} "
                    f"algorithm{'s' if n_algos > 1 else ''} on {listed('the stream', folds)} under "
                    f"{listed('the arm', arms)}, with {listed('tuner seed', seeds)} and {protocol}")
        out["timeout_measured"] = {"by": "evidence", "note": (
            f"timeout_s is {m['factor']} x the longest job of {m['from']} ({m['longest_s']} s), rounded up to an hour; "
            f"the factor covers what the measurement does not hold: {covered}, and the load of a full machine{tail}")}
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                  "OPERATIONAL['timeout_source'], then regenerate the files with python -m "
                  "conf_pipeline.campaigns.build_v2")
```

bằng

```python
                  "OPERATIONAL['timeout_source'], then regenerate the files with python -m "
                  "conf_pipeline.campaigns.build_v2. If the measurement has to be made first, list one entry in "
                  "DECLARED['placeholders'] again (this check passes while the list holds one, and the run phase is "
                  "refused while it does), regenerate the files, run the plan with --execute --phase probe, fill in "
                  "TIMEOUT_MEASUREMENT as above, then empty the list again and regenerate the files")
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                  "OPERATIONAL['timeout_s'] and OPERATIONAL['timeout_source'], or set it back to None, with "
                  "OPERATIONAL['timeout_s'] back to the value it had before the measurement and "
                  "OPERATIONAL['timeout_source'] back to the placeholder's text (which holds "
                  f"{TIMEOUT_PLACEHOLDER_WORDS!r}); then regenerate the files with python -m "
                  "conf_pipeline.campaigns.build_v2. With None, --phase probe makes the measurement again (a "
                  "complete probe dir only once it is renamed by hand), but only while DECLARED['placeholders'] "
                  "lists an entry: once the list is empty, this check refuses a TIMEOUT_MEASUREMENT left None, and as "
                  "the plan's first step it stops every --execute, --phase probe included")
```

bằng

```python
                  "OPERATIONAL['timeout_s'] and OPERATIONAL['timeout_source'], then regenerate the files with python "
                  "-m conf_pipeline.campaigns.build_v2; or make the measurement again, in this order: (1) if "
                  "DECLARED['placeholders'] is empty, list one entry in it again (this check refuses a "
                  "TIMEOUT_MEASUREMENT left None once the list is empty, and the run phase is refused while the list "
                  "holds one); (2) set TIMEOUT_MEASUREMENT back to None, with OPERATIONAL['timeout_s'] back to the "
                  "value it had before the measurement and OPERATIONAL['timeout_source'] back to the placeholder's "
                  f"text (which holds {TIMEOUT_PLACEHOLDER_WORDS!r}); (3) regenerate the files; (4) rename the "
                  f"timeout probe's dir ({campaigns()['timeout_probe_v2']['out_dir']}) by hand if it is there; (5) "
                  "run the plan with --execute --phase probe; (6) fill in TIMEOUT_MEASUREMENT from its step 'timeout "
                  "probe reading', with OPERATIONAL['timeout_s'] and OPERATIONAL['timeout_source'], and only then "
                  "empty DECLARED['placeholders'] again if (1) listed an entry; (7) regenerate the files")
```

- [ ] **Step 4: Các phép kiểm cũ đổi theo**

Trong `tests/test_v2_campaign_files.py`, thay

```python
               "OPERATIONAL['timeout_s'] and OPERATIONAL['timeout_source'], or set it back to None, with "
               "OPERATIONAL['timeout_s'] back to the value it had before the measurement and "
               "OPERATIONAL['timeout_source'] back to the placeholder's text (which holds 'to be replaced'); then "
               "regenerate the files with python -m conf_pipeline.campaigns.build_v2. With None, --phase probe makes "
               "the measurement again (a complete probe dir only once it is renamed by hand), but only while "
               "DECLARED['placeholders'] lists an entry: once the list is empty, this check refuses a "
               "TIMEOUT_MEASUREMENT left None, and as the plan's first step it stops every --execute, --phase probe "
               "included")
```

bằng

```python
               "OPERATIONAL['timeout_s'] and OPERATIONAL['timeout_source'], then regenerate the files with python -m "
               "conf_pipeline.campaigns.build_v2; or make the measurement again, in this order: (1) if "
               "DECLARED['placeholders'] is empty, list one entry in it again (this check refuses a "
               "TIMEOUT_MEASUREMENT left None once the list is empty, and the run phase is refused while the list "
               "holds one); (2) set TIMEOUT_MEASUREMENT back to None, with OPERATIONAL['timeout_s'] back to the value "
               "it had before the measurement and OPERATIONAL['timeout_source'] back to the placeholder's text "
               "(which holds 'to be replaced'); (3) regenerate the files; (4) rename the timeout probe's dir "
               f"({B.OUT}/timeout_probe_v2) by hand if it is there; (5) run the plan with --execute --phase probe; (6) "
               "fill in TIMEOUT_MEASUREMENT from its step 'timeout probe reading', with OPERATIONAL['timeout_s'] and "
               "OPERATIONAL['timeout_source'], and only then empty DECLARED['placeholders'] again if (1) listed an "
               "entry; (7) regenerate the files")
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
        "then regenerate the files with python -m conf_pipeline.campaigns.build_v2\n")
```

bằng

```python
        "then regenerate the files with python -m conf_pipeline.campaigns.build_v2. If the measurement has to be made "
        "first, list one entry in DECLARED['placeholders'] again (this check passes while the list holds one, and the "
        "run phase is refused while it does), regenerate the files, run the plan with --execute --phase probe, fill in "
        "TIMEOUT_MEASUREMENT as above, then empty the list again and regenerate the files\n")
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    covers = ("the factor covers what the measurement does not hold: the streams, arms and tuner seeds it did not "
              "run, and the load of a full machine")
```

bằng

```python
    covers = ("the factor covers what the measurement does not hold: the streams, arms, tuner seeds and pinned "
              "settings it did not run, and the load of a full machine")
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    expected = (f"timeout_s is 3 x the longest job of {probe_dir} (57000 s), rounded up to an hour; {covers}, since a "
                "probe of a few jobs does not keep every worker busy as a campaign does. "
```

bằng

```python
    # the settings the campaigns pin, none of them by the probe, and the jobs of its inventory
    pinned = [f"{p} of {n}" for n, c in camps.items() for p in c["protocol"].get("pins") or []]
    assert pinned == ["BIRCH.n_macro_clusters=5 of fidelity_v2_birch_global5",
                      "BIRCH.n_macro_clusters=20 of fidelity_v2_birch_global20",
                      "HPStreamStableLabels.n_samples_init=2000 of fidelity_v2_hpstream_init2000"]
    assert not probe["protocol"].get("pins") and len(inv["jobs"]) == 18
    long_covers = covers.replace("did not run,", f"did not run (the pins {names(pinned)}),")
    expected = (f"timeout_s is 3 x the longest job of {probe_dir} (57000 s), rounded up to an hour; {long_covers}, "
                f"since a probe of {len(inv['jobs'])} jobs does not keep every worker busy as a campaign does. "
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert B.closed_conditions(other)["timeout_measured"]["note"] == expected.split(", which runs ")[0] + (
```

bằng

```python
    assert B.closed_conditions(other)["timeout_measured"]["note"] == expected.split(", which runs ")[0].replace(
        "a probe of 18 jobs", "a probe of 4 jobs") + (
```

- [ ] **Step 5: Sinh lại các file campaign**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: không file nào đổi (`TIMEOUT_MEASUREMENT` còn là `None`).

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_campaign_files.py tests/test_conf_campaign.py tests/test_conf_cost.py tests/test_v2_runall.py`
Expected: mọi test PASS (186 test trên bản dựng thử).

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`fix(prelock): the timeout note names the pinned settings and the probe's job count, and the way out of --check gives the steps`


---

### Task 2: Bộ đọc biến thể so đủ các thiết lập và lấy trung bình theo thuật toán trước

**Files:**
- Modify: `conf_pipeline/readings_v2.py`
- Test: `tests/test_v2_readings.py`
- Test: `tests/test_v2_campaign_files.py`

**Vì sao.** `readings_v2 variant` đặt các lần chạy của một thư mục "biến thể" cạnh các lần chạy của thư mục gốc: một cặp là `ok` khi hai lần chạy khác nhau ở đúng trường được nêu và giống nhau ở mọi trường của `VARIANT_PROTOCOL`. Tới nay nó chỉ đọc ba thư mục `fidelity_v2_*`, mỗi thư mục một thuật toán. Task 3 dùng nó cho một campaign tám thuật toán khác thư mục gốc ở λ. Trước khi dùng lại như vậy, kế hoạch 3b đã ghi hai việc phải làm, và việc thứ ba sinh ra từ chỗ có nhiều thuật toán. Một: `VARIANT_PROTOCOL` chưa chứa mọi thiết lập mà một dòng kết quả mang, nên hai thư mục khác nhau ở một thiết lập bị thiếu vẫn ghép thành `ok`. Hai: bảng theo nhóm lấy trung bình mọi ô (thuật toán, luồng) của một khối nguồn rồi mới lấy trung bình các khối, trong khi mọi phép đọc khác lấy trung bình theo từng thuật toán trong khối trước, để một thuật toán chạy nhiều luồng hơn không nặng hơn. Ba: một thư mục nhiều thuật toán có thể chứa biến thể cài đặt (`_common.IMPL_VARIANTS`), là thứ mọi phép đọc khác để ra ngoài các trung bình theo thuật toán.

**Điều task này làm.**

- `VARIANT_PROTOCOL` có thêm mười một trường (`calibration_seed`, `scaling_rule`, `prefix_scaling`, `sampler`, `reinit_after_freeze`, `freeze_mode`, `log_signals`, `unit_override`, `params_override`, `tail_freeze_window`, `tail_from`). Hai trường cuối đáng chú ý: `freeze_after_window` trên một dòng là điểm dừng của riêng thủ tục đó (trống với mọi thủ tục không dừng), nên trước đây hai thư mục chạy với hai điểm dừng khác nhau vẫn ghép `ok` trên các dòng `default` và `confstream`.
- Hằng mới `VARIANT_NOT_COMPARED` ghi từng thiết lập không được so, kèm loại và lý do: `logging` (công tắc ghi log không đổi phép đọc nào), `derived` (suy ra từ một trường đã so), `not on rows` (không nằm trên dòng kết quả; được so giữa các config campaign bằng một test).
- Một test giữ ranh giới: mọi khoá giao thức của manifest, mọi trường của `EnsembleConfig` và mọi khoá của một job mà `run.plan_jobs` dựng cho mọi campaign phải nằm trong `VARIANT_KEY`, `VARIANT_PROTOCOL` hoặc `VARIANT_NOT_COMPARED`.
- Một test trên các config đã sinh: với mỗi bước `variant` của kế hoạch chạy, giao thức của campaign biến thể bằng giao thức của campaign gốc ở mọi khoá, trừ khoá mà bước đó nêu ở `--differs-in` và ba công tắc ghi log. Test tìm các cặp từ chính các bước của kế hoạch, nên campaign của Task 3 được kiểm mà không phải sửa test.
- Bảng `groups` lấy trung bình theo thuật toán trong khối nguồn trước, rồi các thuật toán, rồi các khối; biến thể cài đặt bị để ra ngoài bảng này (vẫn có trong `pairs` và `cells`), và lời ghi chú nói điều đó khi thư mục có một biến thể.

Trên các thư mục một thuật toán đang có, mọi bảng giữ nguyên từng byte (đã so trên bản thu nhỏ thật của `fidelity_v2_hpstream_init2000` đặt cạnh `full_v2`).

**Interfaces:**
- Consumes: không gì của Task 1.
- Produces: `readings_v2.VARIANT_PROTOCOL` (mở rộng), `readings_v2.VARIANT_NOT_COMPARED`; test `test_every_dir_the_plan_reads_beside_a_base_ran_its_protocol_but_for_the_key_it_differs_in_and_logging` mà Task 3 dựa vào.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_readings.py`

```python
def test_every_setting_a_run_is_run_under_is_keyed_on_compared_or_left_out_with_its_reason():
    """What a run is run under, from the code: the manifest's protocol keys, the ensemble fields an arm spec records,
    and every key of every job the plan's campaigns hand the child (the child reads nothing else). Each one keys
    the pairing, is compared, or is left out with its kind and reason (``VARIANT_NOT_COMPARED``)."""
    import contextlib
    import dataclasses
    import io
    from pathlib import Path

    from benchmark.tuning.confstream import EnsembleConfig
    from conf_pipeline import campaign as K
    from conf_pipeline import manifest as M
    from conf_pipeline import run as R
    from conf_pipeline.campaigns import build_v2 as B

    settings = {*M.PROTOCOL_KEYS, *M.OPTIONAL_PROTOCOL_KEYS, *(f.name for f in dataclasses.fields(EnsembleConfig))}
    for cfg in B.campaigns().values():
        for group in cfg["groups"]:
            args = R.build_parser().parse_args(K.run_argv(cfg, group, Path("x"), 1, dry_run=True))
            with contextlib.redirect_stdout(io.StringIO()):
                jobs, skipped, _, _ = R.plan_jobs(args)
            settings |= {k for job in [*jobs, *(job for job, _ in skipped)] for k in job}
    compared, left_out = {*RV.VARIANT_KEY, *RV.VARIANT_PROTOCOL}, set(RV.VARIANT_NOT_COMPARED)
    assert not compared & left_out
    assert sorted(settings - compared - left_out) == []
    assert {kind for kind, _ in RV.VARIANT_NOT_COMPARED.values()} == {"logging", "derived", "not on rows"}


def test_rows_written_before_a_setting_existed_pair_and_a_setting_on_one_side_alone_is_a_difference():
    # the rows of _vrun carry none of the settings below: rows written before those fields existed
    assert not {"calibration_seed", "scaling_rule", "prefix_scaling", "sampler", "unit_override"} & set(
        _vrun("default", None, 0.0))
    base = pd.DataFrame([_vrun("default", None, 0.30), _vrun("default", None, 0.30, fold="kdd99"),
                         {**_vrun("default", None, 0.30, fold="shuttle"), "calibration_seed": None, "sampler": None}])
    variant = pd.DataFrame([_vrun("default", None, 0.50, pins=PIN),          # absent on both sides (NaN, no column)
                            _vrun("default", None, 0.50, fold="kdd99", pins=PIN, prefix_scaling="standard"),
                            _vrun("default", None, 0.50, fold="shuttle", pins=PIN)])   # None beside absent
    t = RV.variant_tables(base, variant, "pins")
    assert t["pairs"].set_index("fold")["status"].to_dict() == {
        "covtype": "ok", "kdd99": "protocol differs: prefix_scaling", "shuttle": "ok"}
    assert sorted(t["cells"]["fold"]) == ["covtype", "shuttle"]
    oracle = {"unit_override": {"threshold": 0.5}, "params_override": None, "calibration_seed": 7}
    other = RV.variant_tables(pd.DataFrame([_vrun("oracle_static", None, 0.3, **oracle)]),
                              pd.DataFrame([_vrun("oracle_static", None, 0.5, pins=PIN, **{
                                  **oracle, "unit_override": {"threshold": 0.4}, "calibration_seed": 8})]), "pins")
    assert other["pairs"]["status"].tolist() == ["protocol differs: calibration_seed, unit_override"]
    # a fixed arm's own freeze_after_window is None: the region every arm is read on is in the tail fields
    tail = lambda k: {"freeze_after_window": None, "tail_freeze_window": k, "tail_from": k + 2}  # noqa: E731
    moved = RV.variant_tables(pd.DataFrame([_vrun("default", None, 0.3, **tail(20))]),
                              pd.DataFrame([_vrun("default", None, 0.5, pins=PIN, **tail(10))]), "pins")
    assert moved["pairs"]["status"].tolist() == ["protocol differs: tail_freeze_window, tail_from"]


def test_the_variant_groups_leave_the_implementation_variant_out_and_the_note_names_it(tmp_path):
    import json

    def write(name, rows):
        d = tmp_path / name
        d.mkdir()
        (d / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return d

    # DenStream moves by 0.1, its implementation variant by 0.9: read beside it, it would move every group
    moves = {"DenStream": 0.1, "DenStreamPatchedFast": 0.9}
    base = write("e8_factorial", [_vrun("default", None, 0.40, algo=a) for a in moves])
    variant = write("e8_lam", [_vrun("default", None, 0.40 + d, algo=a, lam=0.05) for a, d in moves.items()])
    RV.main(["variant", "--base", str(base), "--variant", str(variant), "--differs-in", "lam", "--strict"])
    rep = variant / "report" / "readings_v2" / "variant"
    for table in ("pairs", "cells"):                                    # paired and listed as any algorithm
        assert sorted(pd.read_csv(rep / f"{table}.csv")["algo"]) == sorted(moves), table
    groups = pd.read_csv(rep / "groups.csv").set_index("group")
    assert groups.loc["all", "delta"] == pytest.approx(0.1) and groups.loc["all", "n_cells"] == 1
    assert pd.read_csv(rep / "summary.csv").loc[0, "n_ok"] == 2
    md = (rep / "variant.md").read_text(encoding="utf-8")
    assert ("`groups` leaves out the implementation variants `DenStreamPatchedFast` (`_common.IMPL_VARIANTS`): each "
            "is read against the River class it re-implements, never beside the protocol algorithms" in md)
    # a dir whose only algorithm is not an implementation variant has no such sentence
    alone = write("fidelity", [_vrun("default", None, 0.50, algo="DenStream", pins=PIN)])
    RV.main(["variant", "--base", str(base), "--variant", str(alone), "--differs-in", "pins", "--strict"])
    assert "IMPL_VARIANTS" not in (alone / "report" / "readings_v2" / "variant" / "variant.md").read_text("utf-8")
```

Thêm vào cuối `tests/test_v2_campaign_files.py`

```python
def test_every_dir_the_plan_reads_beside_a_base_ran_its_protocol_but_for_the_key_it_differs_in_and_logging():
    """The variant reading compares what run rows carry (``readings_v2.VARIANT_PROTOCOL``); what no row carries is
    compared here, where it is stated. For each variant step of the plan, the protocol of the campaign config (the
    step's override merged in) whose out dir is its ``--variant`` equals the protocol of the one whose out dir is its
    ``--base`` in every key but the one the step names in ``--differs-in``, which differs, and the logging switches
    of ``readings_v2.VARIANT_NOT_COMPARED``."""
    plan = runall.load_plan(DIR / "v2_all.json")
    protocols: dict[str, set] = {}
    for s in plan["steps"]:
        if "campaign" in s:
            cfg = runall.merge(json.loads((C.REPO_ROOT / s["campaign"]).read_text(encoding="utf-8")),
                               s.get("override") or {})
            protocols.setdefault(cfg["out_dir"], set()).add(json.dumps(cfg["protocol"], sort_keys=True))
    kinds = {k: kind for k, (kind, _) in RV.VARIANT_NOT_COMPARED.items()}
    logging = {k for k, kind in kinds.items() if kind == "logging"}
    # the campaign keys the comparison leaves out: shadow members, snapshot readings and member logs, nothing else
    keys = {k for texts in protocols.values() for text in texts for k in json.loads(text)}
    assert logging & keys == {"shadow_size", "snapshot_eval", "log_members"}

    def differ(a: dict, b: dict) -> set:
        return {k for k in {*a, *b} - logging if a.get(k, "<absent>") != b.get(k, "<absent>")}

    def arg(step: dict, flag: str) -> str:
        return step["args"][step["args"].index(flag) + 1]

    steps = [s for s in plan["steps"] if s.get("module") == "conf_pipeline.readings_v2" and s["args"][0] == "variant"]
    assert steps
    for s in steps:
        for flag in ("--base", "--variant"):
            assert len(protocols[arg(s, flag)]) == 1, (s["name"], flag)     # the stages of one dir share a protocol
        base, variant = (json.loads(next(iter(protocols[arg(s, flag)]))) for flag in ("--base", "--variant"))
        assert differ(base, variant) == {arg(s, "--differs-in")}, s["name"]
        # a setting no run row carries is compared here alone: a change of it would show
        off_rows = {k for k, kind in kinds.items() if kind == "not on rows"} & set(base)
        assert off_rows, s["name"]
        for k in off_rows:
            assert differ(base, {**base, k: "changed"}) == {k}, (s["name"], k)
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_readings.py tests/test_v2_campaign_files.py tests/test_v2_release.py`
Expected: các test vừa thêm FAIL vì mã chưa có (test nào chỉ ghim một hành vi vốn đã đúng thì PASS ngay: ghi lại tên chúng trong báo cáo); các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/readings_v2.py`, thay

```python
#: ``--differs-in`` left out: what the run reads and how it is tuned and scored. Logging switches (shadow
#: members, the snapshot evaluation, member logs) are not in it: they change no reading.
```

bằng

```python
#: ``--differs-in`` left out: what the run reads and how it is tuned and scored. The settings it leaves out are
#: in ``VARIANT_NOT_COMPARED``.
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
                    "stream_sha256", "pins")
```

bằng

```python
                    "stream_sha256", "pins", "calibration_seed", "scaling_rule", "prefix_scaling", "sampler",
                    "reinit_after_freeze", "freeze_mode", "log_signals", "unit_override", "params_override",
                    "tail_freeze_window", "tail_from")
#: The settings of a run that the pairing neither keys on (``VARIANT_KEY``) nor compares (``VARIANT_PROTOCOL``),
#: each with its kind and reason. ``logging``: a switch, a log's path or its schema: it writes a log or a reading
#: beside the run's and changes no reading (shadow members, snapshot readings, member logs). ``derived``: a field
#: that follows from compared ones, or from the code alone. ``not on rows``: a setting no run row carries,
#: compared between the campaign configs of the plan's variant steps instead (tests/test_v2_campaign_files.py).
VARIANT_NOT_COMPARED: dict[str, tuple[str, str]] = {
    "shadow_size": ("logging", "shadow members: scored apart, in no selection, drawing nothing from the tuner"),
    "snapshot_eval": ("logging", "snapshot readings, made on copies of the members"),
    "log_members": ("logging", "member logs (a campaign key; a job holds the log's path, member_log)"),
    "member_log": ("logging", "the member log's path"),
    "shadow_log": ("logging", "the shadow log's path"),
    "lifecycle_log": ("logging", "the lifecycle log's path"),
    "lifecycle_schema": ("logging", "the lifecycle log's schema"),
    "prediction_log": ("logging", "every member's predictions (a path on a job, true on a row)"),
    "tuner_seed": ("derived", "seed, seed_policy and arm"),
    "online_model_seed": ("derived", "model_seed of the arms that tune"),
    "config_id": ("derived", "it names the point unit_override or params_override gives"),
    "data_seed_mode": ("derived", "data_seed, and realisation under per_run"),
    "realisation": ("derived", "data_seed"),
    "external_metrics": ("derived", "cmm"),
    "min_true_classes": ("derived", "the code: no job sets it"),
    "tie_break_rule": ("derived", "tie_break"),
    "ari_basis": ("derived", "score_partition"),
    "start_params": ("derived", "algo, h and the stream"),
    "constructor_params": ("derived", "start_params and pins"),
    "cmm": ("not on rows", "whether CMM is read"),
    "signal_noise": ("not on rows", "how the label-free signals read a sentinel label"),
}
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    number and the standard error of the mean difference over them), ``groups`` (per arm and stream group: a
    source block's cells averaged first, then the blocks; a Student interval over the blocks, descriptive) and
    ``summary`` (the settings on each side, the pairs by status, the runs only one dir holds). ``n_base_only``
```

bằng

```python
    number and the standard error of the mean difference over them), ``groups`` (per arm and stream group: in a
    source block, each algorithm's cells averaged first, then the algorithms, then the blocks, as
    ``analysis_support.aggregate_contrast`` averages, so that an algorithm that ran more streams of a block weighs
    no more; a Student interval over the blocks, descriptive; the implementation variants
    (``_common.IMPL_VARIANTS``) left out, each read against the River class it re-implements) and ``summary`` (the
    settings on each side, the pairs by status, the runs only one dir holds). ``n_base_only``
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    groups = []
    for arm, ca in cells.groupby("arm", sort=True):
        blocks = ca.groupby(["group", "block"], sort=True)[["base", "variant", "delta"]].mean().reset_index()
```

bằng

```python
    groups, values = [], ["base", "variant", "delta"]
    for arm, ca in cells[~cells["algo"].isin(list(C.IMPL_VARIANTS))].groupby("arm", sort=True):
        per_algo = ca.groupby(["group", "block", "algo"], sort=True)[values].mean()
        blocks = per_algo.groupby(["group", "block"], sort=True)[values].mean().reset_index()
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
        tables = variant_tables(base, variant, a.differs_in, a.metric, attempted=run_rows(a.variant))
```

bằng

```python
        tables = variant_tables(base, variant, a.differs_in, a.metric, attempted=run_rows(a.variant))
        left = sorted(set(tables["cells"]["algo"]) & set(C.IMPL_VARIANTS))
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
            "`cells`: per (algorithm, stream, arm), over the ok pairs; `groups`: a source block's cells averaged "
            "first, then the blocks, with a Student interval over the blocks. Descriptive: no test is declared on "
            "this reading.",
```

bằng

```python
            "`cells`: per (algorithm, stream, arm), over the ok pairs; `groups`: in a source block, each algorithm's "
            "cells averaged first, then the algorithms, then the blocks, with a Student interval over the blocks. "
            "Descriptive: no test is declared on this reading."
            + (f" `groups` leaves out the implementation variants {', '.join(f'`{v}`' for v in left)} "
               "(`_common.IMPL_VARIANTS`): each is read against the River class it re-implements, never beside the "
               "protocol algorithms; `pairs` and `cells` list them." if left else ""),
```

- [ ] **Step 4: Các phép kiểm cũ đổi theo**

Trong `tests/test_v2_readings.py`, thay

```python
def test_the_variant_groups_average_a_source_blocks_streams_before_the_blocks():
    from conf_pipeline import _common as C

    folds = {"covtype": 0.10, "insects_abrupt_balanced": 0.30, "insects_gradual_balanced": 0.10}
    base = pd.DataFrame([_vrun("default", None, 0.40, fold=f) for f in folds])
    variant = pd.DataFrame([_vrun("default", None, 0.40 + d, fold=f, pins=PIN) for f, d in folds.items()])
    assert C.source_block("insects_abrupt_balanced") == C.source_block("insects_gradual_balanced")
    g = RV.variant_tables(base, variant, "pins")["groups"].set_index("group")
    row = g.loc["real"]
    assert (row["n_blocks"], row["n_cells"], row["n_blocks_above_0"]) == (2, 3, 2)
    assert row["delta"] == pytest.approx(0.15)                                 # blocks 0.10 and 0.20
```

bằng

```python
def test_the_variant_groups_average_an_algorithms_streams_of_a_block_then_the_algorithms_then_the_blocks():
    from conf_pipeline import _common as C

    # BIRCH ran one stream of the INSECTS block, DBSTREAM two: pooled, the block would read (0.3 + 0.1 + 0.1) / 3
    deltas = {("BIRCH", "covtype"): 0.10, ("BIRCH", "insects_abrupt_balanced"): 0.30,
              ("DBSTREAM", "covtype"): 0.10, ("DBSTREAM", "insects_abrupt_balanced"): 0.10,
              ("DBSTREAM", "insects_gradual_balanced"): 0.10}
    base = pd.DataFrame([_vrun("default", None, 0.40, fold=f, algo=a) for a, f in deltas])
    variant = pd.DataFrame([_vrun("default", None, 0.40 + d, fold=f, algo=a, pins=PIN) for (a, f), d in deltas.items()])
    assert C.source_block("insects_abrupt_balanced") == C.source_block("insects_gradual_balanced")
    g = RV.variant_tables(base, variant, "pins")["groups"].set_index("group")
    row = g.loc["real"]
    assert (row["n_blocks"], row["n_cells"], row["n_blocks_above_0"]) == (2, 5, 2)
    assert row["delta"] == pytest.approx(0.15)                                 # blocks 0.10 and (0.30 + 0.10) / 2
    assert (row["base"], row["variant"]) == (pytest.approx(0.40), pytest.approx(0.55))
```

- [ ] **Step 5: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_readings.py tests/test_v2_campaign_files.py tests/test_v2_release.py`
Expected: mọi test PASS.

- [ ] **Step 6: Câu commit gợi ý (không chạy git)**

`fix(prelock): the variant reader compares every setting of a run row and averages per algorithm first`


---

### Task 3: Campaign `lam_v2`: tune liên tục và tune đoạn đầu dưới lịch lấy mẫu cố định

**Files:**
- Modify: `conf_pipeline/campaigns/build_v2.py`
- Sinh lại: các file JSON dưới `conf_pipeline/campaigns/` (không sửa tay)
- Test: `tests/test_v2_campaign_files.py`
- Test: `tests/test_conf_campaign.py`
- Test: `tests/test_conf_manifest.py`

**Vì sao.** Bộ tune lấy cấu hình con quanh cấu hình cha với một độ rộng co lại theo hệ số 2^(−λ) sau mỗi thế hệ. Giao thức không dùng một λ cố định: mọi campaign ghi `"lam": None`, và `run` đặt λ = 1 / round(0,1 × số cửa sổ), tức 0,1 trên luồng 100 cửa sổ. Quy tắc đó cần biết độ dài luồng, là thứ một phương pháp online không biết (điểm yếu III.2). Bài confStream công bố một lịch không cần độ dài: λ = 0,05 cố định. Task này thêm một campaign chạy tune liên tục và tune đoạn đầu dưới λ = 0,05 trên 24 luồng có thay đổi muộn của thiết kế nhân tố, là nơi một lịch đã co hẹp có ảnh hưởng nhiều nhất, và hai phép đọc của nó. Đây là một phép đọc độ nhạy, nằm ngoài các họ so sánh đã khai báo.

**Điều task này làm.**

- `build_v2.LAM_FIXED` (0,05), `LAM_RULE` (giá trị quy tắc của giao thức cho trên luồng sinh, tính từ `_common.lambda_for`), và `lam_folds()`: các luồng của nửa phân số có `timing` là `late`, lấy từ chính định nghĩa của thiết kế.
- Campaign `lam_v2`: 24 luồng đó, mười bản sinh và seed của `e8_factorial`, tám thuật toán (không có biến thể cài đặt), hai thủ tục `confstream` và `frozen_prefix`, `protocol.lam = 0.05`; 3 840 job, mỗi job có đúng một job sinh đôi trong `e8_factorial`.
- `VARIANT_CAMPAIGNS` thành bảng "campaign biến thể → (campaign gốc, thiết lập khác nhau)", và `variant_args(variant, root)` dựng đối số cho cả bước thật lẫn bước chạy thử. Ba bước `fidelity_v2_* beside full_v2` và ba bước chạy thử của chúng giữ nguyên từng byte trong kế hoạch chạy.
- Sáu bước mới. Pha `prelock`: `preflight lam_v2 runs`, `preflight lam_v2 beside e8_factorial`, `preflight lam_v2 factor effects`. Pha `run`, sau phép đọc cuối của các campaign `fidelity_v2_*` và trước ngân sách đầu tiên: `lam_v2 runs`, `lam_v2 beside e8_factorial` (`readings_v2 variant --differs-in lam --strict`), `lam_v2 factor effects` (`readings_v2 factors` trên thư mục của `lam_v2`: mức tăng của tune liên tục so với tune đoạn đầu theo từng mức của từng yếu tố dưới lịch cố định, để đặt cạnh bảng `factor effects` của `e8_factorial`).
- Bản thu nhỏ của `lam_v2` chạy đúng các luồng muộn mà bản thu nhỏ của `e8_factorial` chạy dưới cả hai thủ tục, với hai seed của bản đó, nên bước chạy thử có cặp để ghép (32 job).
- Ba test cho đường đi của một λ cố định qua campaign, lần chạy và manifest (đường đi này vốn đã đúng; trước đây không có test nào).
- Chú thích trên bước `precheck campaign files` không còn nói "under a second": khi số đo timeout đã được ghi, bước này mất khoảng một giây.

Kế hoạch chạy đi từ 83 lên 89 bước (34 `prelock`, 4 `probe`, 51 `run`); gói phát hành đọc 32 thư mục.

**Interfaces:**
- Consumes: bộ đọc biến thể của Task 2 (bảng theo nhóm, `VARIANT_PROTOCOL`), và test của Task 2 so giao thức của mỗi campaign biến thể với campaign gốc.
- Produces: `build_v2.LAM_FIXED`, `LAM_RULE`, `lam_folds()`, `VARIANT_CAMPAIGNS` (dict), `variant_args(variant, root=OUT)`, `lam_factors_step(root=OUT)`; file sinh mới `conf_pipeline/campaigns/lam_v2.json`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_campaign_files.py`

```python
# --- lam_v2: two arms of e8_factorial on its late streams under a fixed lam (plan 5, task 3) -------------------

def test_lam_v2_runs_two_arms_of_e8_on_its_late_streams_under_confstreams_fixed_lam():
    from collections import Counter

    from benchmark.tuning.confstream import EnsembleConfig

    cfg, e8 = (K.load_config(DIR / f"{n}.json") for n in ("lam_v2", "e8_factorial"))
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert (inv["n_runnable"], inv["n_skipped"]) == (3840, 0) == (24 * 8 * 10 * 2, 0)
    assert cfg["arms"] == ["confstream", "frozen_prefix"]
    assert inv["by_arm"] == {"confstream": 1920, "frozen_prefix": 1920}
    # the streams of e8's half fraction whose change comes late, and only those: eight of each drift type, six of
    # each mechanism and of each difficulty
    designs = {f: RV.design_of(f) for f in e8["folds"]}
    late = [f for f, d in designs.items() if d is not None and d["timing"] == "late"]
    assert cfg["folds"] == B.lam_folds() == late and {j["fold"] for j in inv["jobs"]} == set(late)
    assert len([d for d in designs.values() if d is not None]) == 48 and len(late) == 24
    count = lambda factor: Counter(designs[f][factor] for f in late)  # noqa: E731
    assert count("type") == {"abrupt": 8, "gradual": 8, "recurring": 8}
    assert set(count("mechanism").values()) == {6} and len(count("mechanism")) == 4
    assert set(count("difficulty").values()) == {6} and len(count("difficulty")) == 4
    # every algorithm but the implementation variants; e8's ten realisations as tuner seeds
    assert {j["algo"] for j in inv["jobs"]} == set(B.ALGOS) - set(C.IMPL_VARIANTS) and len(inv["by_algo"]) == 8
    assert {j["seed"] for j in inv["jobs"]} == set(B.SYNTH_SEEDS) and len(B.SYNTH_SEEDS) == 10
    assert [g["tuner_seeds"] for g in cfg["groups"]] == [B.SYNTH_SEEDS]
    # e8's protocol in every key but lam, which is fixed at confStream's published value (EnsembleConfig's default)
    assert cfg["protocol"]["lam"] == B.LAM_FIXED == EnsembleConfig().lam == 0.05 and e8["protocol"]["lam"] is None
    assert {k: v for k, v in cfg["protocol"].items() if k != "lam"} == {k: v for k, v in e8["protocol"].items()
                                                                       if k != "lam"}
    assert "reference" not in cfg
    argv = K.run_argv(cfg, cfg["groups"][0], Path(cfg["out_dir"]), 1)
    assert argv[argv.index("--lam") + 1] == "0.05" and "--lam" not in K.run_argv(e8, e8["groups"][0], Path("x"), 1)
    # what the rule gives on these streams, as run computes it: a generated stream is made at the cap
    n = len(C.load_fold(late[0], n_samples=cfg["protocol"]["n_samples"]))
    assert B.LAM_RULE == C.lambda_for(n // cfg["protocol"]["h"], cfg["protocol"]["half_life_frac"]) == 0.1
    windows = n // cfg["protocol"]["h"]
    assert f"a fixed lam of {B.LAM_FIXED} (confStream's published value" in cfg["description"]
    assert f"which gives {B.LAM_RULE} on these streams of {windows} windows" in cfg["description"]
    assert "the 24 streams of e8_factorial's half fraction whose change comes late" in cfg["description"]


def test_every_job_of_lam_v2_has_its_twin_in_e8_factorial_and_differs_from_it_in_lam_alone():
    from conf_pipeline import run as R

    cfg, e8 = (K.load_config(DIR / f"{n}.json") for n in ("lam_v2", "e8_factorial"))
    # the same algorithm, stream, arm, seed and model seed
    assert _inventory(cfg) <= _inventory(e8) and len(_inventory(cfg)) == 3840

    def planned(c):
        out = {}
        for g in c["groups"]:
            args = R.build_parser().parse_args(K.run_argv(c, g, Path(c["out_dir"]), 1, dry_run=True))
            with contextlib.redirect_stdout(io.StringIO()):
                jobs = R.plan_jobs(args)[0]
            out.update({K.job_key(j): j for j in jobs})
        return out

    mine, theirs = planned(cfg), planned(e8)
    # a job is what the child reads (run_one): its twin differs in lam and in the paths of its logs alone
    paths = {"member_log", "lifecycle_log", "shadow_log", "prediction_log"}
    differ = {k for key, job in mine.items() for k in {*job, *theirs[key]} - paths
              if job.get(k) != theirs[key].get(k)}
    assert differ == {"lam"}
    assert {j["lam"] for j in mine.values()} == {B.LAM_FIXED} and {theirs[k]["lam"] for k in mine} == {None}


def test_lam_v2_is_read_beside_e8_factorial_and_by_factors_after_the_fidelity_variants_and_before_the_budgets():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    e8, lam = f"{B.OUT}/e8_factorial", f"{B.OUT}/lam_v2"
    real = ["lam_v2 runs", "lam_v2 beside e8_factorial", "lam_v2 factor effects"]
    at = names.index(real[0])
    assert names[at - 1] == "fidelity_v2_hpstream_init2000 beside full_v2" and names[at:at + 3] == real
    assert names[at + 3] == f"budgets_v2 {B.RUN_BUDGETS[0]}"
    assert steps["lam_v2 runs"] == {"name": "lam_v2 runs", "campaign": "conf_pipeline/campaigns/lam_v2.json",
                                    "stage": "runs", "phase": "run"}
    assert steps["lam_v2 beside e8_factorial"] == {
        "name": "lam_v2 beside e8_factorial", "module": "conf_pipeline.readings_v2", "blocking": False,
        "args": ["variant", "--base", e8, "--variant", lam, "--differs-in", "lam", "--strict"], "reads": [e8, lam],
        "phase": "run"}
    assert steps["lam_v2 factor effects"] == {
        "name": "lam_v2 factor effects", "module": "conf_pipeline.readings_v2", "blocking": False,
        "args": ["factors", "--out-dir", lam], "reads": [lam], "phase": "run"}
    # e8's own reading of the factors, which this one is set beside, reads e8's dir under another name
    assert steps["factor effects"]["args"] == ["factors", "--out-dir", e8]
    # the trials, blocking, after e8's miniature: the real steps' arguments with the miniatures' dirs
    trials = ["preflight lam_v2 runs", "preflight lam_v2 beside e8_factorial", "preflight lam_v2 factor effects"]
    pre = names.index(trials[0])
    assert names[pre:pre + 3] == trials and names.index("preflight e8_factorial runs") < pre
    assert names[pre - 1] == "preflight fidelity_v2_hpstream_init2000 beside full_v2"
    assert steps[trials[0]]["require_ok"] is True and steps[trials[0]]["config_name"] == "preflight_lam_v2"
    mini = {e8: f"{B.OUT}/_preflight/e8_factorial", lam: f"{B.OUT}/_preflight/lam_v2"}
    for trial, name in zip(trials[1:], real[1:]):
        t, r = steps[trial], steps[name]
        assert "blocking" not in t and t["phase"] == "prelock" and t["module"] == r["module"]
        assert t["args"] == [mini.get(a, a) for a in r["args"]] and t["reads"] == [mini[d] for d in r["reads"]]
    assert B.VARIANT_CAMPAIGNS["lam_v2"] == ("e8_factorial", "lam")
    assert "lam_v2" not in (*B.NO_MINIATURE, *B.CONTRAST_CAMPAIGNS, *B.FAMILY_CAMPAIGNS)


def test_the_lam_v2_miniature_runs_the_late_streams_of_e8s_miniature_under_both_arms_on_its_tuner_seeds():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    cfg, e8 = (K.load_config(runall.step_config(plan, steps[f"preflight {n} runs"]))
               for n in ("lam_v2", "e8_factorial"))
    with contextlib.redirect_stdout(io.StringIO()):
        inv, e8_inv = (K.inventory(c, Path(c["out_dir"])) for c in (cfg, e8))
    # its streams are late ones that e8's miniature runs under both of its arms
    assert cfg["folds"] == ["fd_abrupt_location_imbalance_late"] and set(cfg["folds"]) <= set(B.lam_folds())
    for f in cfg["folds"]:
        assert {j["arm"] for j in e8_inv["jobs"] if j["fold"] == f} >= set(cfg["arms"]), f
    # on the tuner seeds of e8's miniature, so that every run of the trial pairs
    assert {j["tuner_seed"] for j in inv["jobs"]} == {j["tuner_seed"] for j in e8_inv["jobs"]} - {None} == {101, 102}
    assert _inventory(cfg) <= _inventory(e8)
    assert (inv["n_runnable"], inv["n_skipped"]) == (8 * 1 * 2 * 2, 0) == (32, 0)
    # the miniature keeps the fixed lam (its protocol merges into the campaign's), e8's runs under the rule
    assert cfg["protocol"]["lam"] == B.LAM_FIXED and e8["protocol"]["lam"] is None
    assert {k: v for k, v in cfg["protocol"].items() if k != "lam"} == {k: v for k, v in e8["protocol"].items()
                                                                       if k != "lam"}
    assert C.lambda_for(cfg["protocol"]["n_samples"] // cfg["protocol"]["h"]) == 1.0 != B.LAM_FIXED


def test_the_factors_reading_reads_every_stream_of_lam_v2_by_its_factors_and_writes_the_other_tables_empty(tmp_path):
    import pandas as pd

    cfg = K.load_config(DIR / "lam_v2.json")
    assert all(RV.design_of(f) is not None and not RV.is_stationary_control(f)
               and RV.same_identity_design(f) is None for f in cfg["folds"])
    # the reading through its command line, on a dir of late streams alone, two arms and no control
    rows = [{"kind": "run", "algo": a, "fold": f, "seed": seed, "arm": arm, "status": "ok", "model_seed": 201,
             "config_id": None, RV.METRIC: 0.6 if arm == "confstream" else 0.5, "n_switches": 2}
            for a in cfg["groups"][0]["algos"][:2] for f in cfg["folds"] for seed in (101, 102) for arm in cfg["arms"]]
    out = tmp_path / "lam_v2"
    out.mkdir()
    (out / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    RV.main(["factors", "--out-dir", str(out)])
    rep = out / "report" / "readings_v2" / "factors"
    effects = pd.read_csv(rep / "effects.csv")
    assert effects.groupby("factor")["n_streams"].sum().to_dict() == dict.fromkeys(RV.FACTORS, 24)
    assert effects[effects["factor"] == "timing"]["level"].tolist() == ["late"]
    assert effects["gain"].tolist() == pytest.approx([0.1] * len(effects))
    md = (rep / "factors.md").read_text(encoding="utf-8")
    assert md.count("(no rows)") == 2 and "## stationary\n\n(no rows)" in md and "## same_identity\n\n(no rows)" in md
    assert "IMPL_VARIANTS" not in md
```

Thêm vào cuối `tests/test_conf_campaign.py`

```python
def test_a_fixed_lam_reaches_the_command_the_jobs_and_the_rows_and_without_it_the_rows_carry_the_rule(
        cfg, tmp_path, monkeypatch):
    # a tiny campaign of the pilot's config: one algorithm, stream, arm and tuner seed, ten windows of 300. The fixed
    # value is neither EnsembleConfig's default (0.05) nor the rule's on ten windows (1), so each reading is told apart
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    tiny = {**cfg, "folds": ["scale_drift"], "arms": ["confstream"], "locked_to_repo_constants": [],
            "groups": [{"name": "one", "algos": ["STREAMKMeans"], "tuner_seeds": [101]}],
            "protocol": {**cfg["protocol"], "n_samples": 3000, "h": 300, "e_size": 2, "e_test": 1,
                         "freeze_after_window": 3, "log_members": False, "signals": [], "cmm": False},
            "operational": {**cfg["operational"], "timeout_s": 600, "workers": 1}}
    rows, paths = {}, {}
    for name, lam in (("fixed", 0.3), ("rule", None)):
        c = {**tiny, "name": name, "out_dir": str(tmp_path / name), "protocol": {**tiny["protocol"], "lam": lam}}
        K.check_config(c)
        argv = K.run_argv(c, c["groups"][0], Path(c["out_dir"]), 1)
        assert (argv[argv.index("--lam") + 1] == "0.3") if lam is not None else ("--lam" not in argv)
        args = R.build_parser().parse_args(K.run_argv(c, c["groups"][0], Path(c["out_dir"]), 1, dry_run=True))
        assert [j["lam"] for j in R.plan_jobs(args)[0]] == [lam]
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(c), encoding="utf-8")
        K.main(["--config", str(paths[name]), "--stage", "runs", "--execute", "--workers", "1"])
        (rows[name],) = [r for r in C.read_jsonl(tmp_path / name / "runs.jsonl") if r["kind"] == "run"]
        # the dir's manifest records the schedule its jobs ran under
        assert json.loads((tmp_path / name / "manifest.json").read_text())["protocol"]["lam"] == lam
    assert rows["fixed"]["status"] == rows["rule"]["status"] == "ok"
    # the fixed value as given; without it, the rule's from the stream's windows (1 / round(0.1 x 10))
    assert rows["fixed"]["lam"] == 0.3 and rows["rule"]["lam"] == C.lambda_for(10) == 1.0
    assert rows["fixed"]["n_windows"] == rows["rule"]["n_windows"] == 9
    # one dir, one schedule: the rule's campaign is refused in the dir of the fixed one
    with pytest.raises(SystemExit, match=r"protocol\.lam: 0\.3 -> null"):
        K.main(["--config", str(paths["rule"]), "--out-dir", str(tmp_path / "fixed"), "--stage", "runs", "--execute",
                "--workers", "1"])
    assert len([r for r in C.read_jsonl(tmp_path / "fixed" / "runs.jsonl") if r["kind"] == "run"]) == 1
```

Thêm vào cuối `tests/test_conf_manifest.py`

```python
def test_a_dir_records_the_schedule_of_its_jobs_and_refuses_jobs_under_another():
    # lam None is the rule (run sets lam per stream from its windows); a number is a fixed schedule
    rule, fixed = _built([_job()]), _built([_job(lam=0.05)])
    assert (rule["protocol"]["lam"], fixed["protocol"]["lam"]) == (None, 0.05)
    assert rule["protocol_fingerprint"] != fixed["protocol_fingerprint"]
    for other in (None, 0.1):
        with pytest.raises(ValueError, match="'lam'"):
            _built([_job(lam=0.05), _job(lam=other, seed=2)])
    conflicts, _, _ = M.compare(rule, fixed)
    assert [c for c in conflicts if c.startswith("protocol.lam:")] == ["protocol.lam: null -> 0.05"]
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_campaign_files.py tests/test_v2_readings.py tests/test_conf_campaign.py tests/test_conf_manifest.py tests/test_v2_runall.py tests/test_v2_release.py`
Expected: các test vừa thêm FAIL vì mã chưa có (test nào chỉ ghim một hành vi vốn đã đúng thì PASS ngay: ghi lại tên chúng trong báo cáo); các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    return [*drift, *(f"fd_stationary_{d}" for d in pair)]


def campaigns() -> dict[str, dict]:
```

bằng

```python
    return [*drift, *(f"fd_stationary_{d}" for d in pair)]


#: The lam lam_v2 runs under: confStream's published value, by which sigma shrinks by ``2 ** -lam`` per generation
#: whatever the stream's length. The protocol's rule (``lam`` None) needs that length, which an online method does
#: not know: run sets lam per stream from its windows (``_common.lambda_for``), which gives ``LAM_RULE`` on the
#: generated streams.
LAM_FIXED = 0.05
#: What the protocol's rule gives on a generated stream, which is made at the cap: n_samples / h windows.
LAM_RULE = C.lambda_for(PROTOCOL["n_samples"] // PROTOCOL["h"], PROTOCOL["half_life_frac"])


def lam_folds() -> list[str]:
    """The streams of lam_v2: those of e8_factorial's half fraction (``e8_folds``) whose change comes late, where
    a schedule that has narrowed matters most, in e8_folds' order."""
    from benchmark.datasets.synthetic.param_drift import factorial_scenarios

    late = factorial_scenarios(timings=("late",), controls=False)
    return [f for f in e8_folds() if f in late]


def campaigns() -> dict[str, dict]:
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            arms, protocol={"pins": [pin]}, algos=[algo])
    out["full_v2_repeat"] = _campaign(
```

bằng

```python
            arms, protocol={"pins": [pin]}, algos=[algo])
    lam = lam_folds()
    out["lam_v2"] = _campaign(
        "lam_v2", f"Sensitivity to the sampling schedule, outside the declared families: the online and "
        f"frozen-prefix arms under a fixed lam of {LAM_FIXED} (confStream's published value, which needs no stream "
        f"length) in place of the protocol's rule, which gives {LAM_RULE} on these streams of "
        f"{PROTOCOL['n_samples'] // PROTOCOL['h']} windows (_common.lambda_for). It runs the {len(lam)} streams of "
        "e8_factorial's half fraction whose change comes late (build_v2.lam_folds), on e8_factorial's realisations "
        "and tuner seeds, with every algorithm but the implementation variants (_common.IMPL_VARIANTS), so that every "
        "run has its twin in e8_factorial: readings_v2 variant --differs-in lam reads it beside e8_factorial, and "
        "readings_v2 factors reads online minus frozen-prefix by level of each factor, to be set beside "
        "e8_factorial's own (its step 'factor effects').", [], lam, ["confstream", "frozen_prefix"],
        protocol={"lam": LAM_FIXED},
        algos=[a for a in ALGOS if a not in C.IMPL_VARIANTS])
    out["full_v2_repeat"] = _campaign(
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
#: ``headroom.split``: with one seed there is nothing to read, so their miniatures run two.
```

bằng

```python
#: ``headroom.split``: with one seed there is nothing to read, so their miniatures run two. lam_v2's miniature runs
#: those of e8_factorial's, beside which it is read (``preflight_override``).
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                          {"name": "preflight_every_arm", **group, "folds": folds}]
    if "reference" in cfg:
```

bằng

```python
                          {"name": "preflight_every_arm", **group, "folds": folds}]
    if name == "lam_v2":
        # the twins of its runs in e8_factorial's miniature, so that the trial beside it has pairs: the streams of
        # this campaign that a group of that miniature runs under every arm of this one, on that group's tuner seeds
        e8 = campaigns()["e8_factorial"]
        e8_mini = preflight_override("e8_factorial", e8)
        twin = next(g for g in e8_mini["groups"] if set(cfg["arms"]) <= set(g.get("arms", e8["arms"]))
                    and set(g.get("folds", e8_mini["folds"])) & set(cfg["folds"]))
        over["folds"] = [f for f in twin.get("folds", e8_mini["folds"]) if f in cfg["folds"]]
        over["groups"][0]["tuner_seeds"] = list(twin["tuner_seeds"])
    if "reference" in cfg:
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
#: The campaigns that rerun part of full_v2 with one constructor value pinned (review point 9). The reader of a
#: variant dir is run on the miniature of each before the lock: two hold a fixed arm of a deterministic algorithm
#: (a run without a seed), one an online arm, and the pairing keys of the two kinds differ.
VARIANT_CAMPAIGNS = ("fidelity_v2_birch_global5", "fidelity_v2_birch_global20", "fidelity_v2_hpstream_init2000")


def variant_args(base: str, variant: str) -> list[str]:
    return ["variant", "--base", base, "--variant", variant, "--differs-in", "pins", "--strict"]
```

bằng

```python
#: The campaigns that rerun part of another one with one setting changed, read beside it by ``readings_v2 variant``:
#: variant -> (base, the setting the two differ in, ``--differs-in``). Three rerun part of full_v2 with one
#: constructor value pinned (review point 9); lam_v2 reruns two arms of e8_factorial on its late streams under a
#: fixed lam. The reader of a variant dir is run on the miniature of each, beside its base's, before the lock: two
#: of them hold only a fixed arm of a deterministic algorithm (a run without a seed), the other two online arms, and
#: the pairing keys of the two kinds differ.
VARIANT_CAMPAIGNS = {**dict.fromkeys(("fidelity_v2_birch_global5", "fidelity_v2_birch_global20",
                                      "fidelity_v2_hpstream_init2000"), ("full_v2", "pins")),
                     "lam_v2": ("e8_factorial", "lam")}


def variant_args(variant: str, root: str = OUT) -> list[str]:
    """The arguments of ``readings_v2 variant`` on the dir of ``variant`` beside its base's (``VARIANT_CAMPAIGNS``),
    both under ``root``: the campaigns' own dirs, or their miniatures' (``{OUT}/_preflight``). The run's step and
    its trial on the miniatures both take their arguments from here."""
    base, setting = VARIANT_CAMPAIGNS[variant]
    return ["variant", "--base", f"{root}/{base}", "--variant", f"{root}/{variant}", "--differs-in", setting,
            "--strict"]


def lam_factors_step(root: str = OUT) -> dict:
    """``readings_v2 factors`` on lam_v2's dir under ``root``: online minus frozen-prefix by level of each factor
    under the fixed lam, to be set beside e8_factorial's own (the step 'factor effects'). On the campaign's dir
    (``OUT``), a reading of the run phase, not blocking; on its miniature's (``{OUT}/_preflight``), the trial of that
    reading before the lock, blocking, with the same arguments but the dir."""
    d, trial = f"{root}/lam_v2", root != OUT
    return {"name": f"{'preflight ' if trial else ''}lam_v2 factor effects", "module": "conf_pipeline.readings_v2",
            **({} if trial else {"blocking": False}), "args": ["factors", "--out-dir", d], "reads": [d]}
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        # None (every campaign but the timeout probe would record timeout_measured as open). It takes under a second.
        # Not the data check: it reads about a million observations
```

bằng

```python
        # None (every campaign but the timeout probe would record timeout_measured as open). It takes about a second,
        # nearly all of it importing the framework (once TIMEOUT_MEASUREMENT is filled in, also the modules that plan
        # the timeout probe's jobs and read the measured dir): little beside any step it precedes, so it runs at every
        # execution. Not the data check: it reads about a million observations
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            # blocking: the reader of a variant dir runs once on each miniature beside full_v2's (made above)
            steps.append({"name": f"preflight {name} beside full_v2", "module": "conf_pipeline.readings_v2",
                          "args": variant_args(f"{OUT}/_preflight/full_v2", f"{OUT}/_preflight/{name}"),
                          "reads": [f"{OUT}/_preflight/full_v2", f"{OUT}/_preflight/{name}"]})
```

bằng

```python
            # blocking: the reader of a variant dir runs once on each miniature beside its base's (made above)
            pre, base = f"{OUT}/_preflight", VARIANT_CAMPAIGNS[name][0]
            steps.append({"name": f"preflight {name} beside {base}", "module": "conf_pipeline.readings_v2",
                          "args": variant_args(name, pre), "reads": [f"{pre}/{base}", f"{pre}/{name}"]})
        if name == "lam_v2":
            # blocking: the factors reading on a miniature of late streams alone, as the run phase reads lam_v2
            steps.append(lam_factors_step(f"{OUT}/_preflight"))
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    # factorial, the freeze points) and the budgets last. The readings of a campaign close with those the declared
    # analysis names on it (``declared_readings``). No reading but the timing audit blocks; each can be rerun
```

bằng

```python
    # factorial, the freeze points), then the campaigns read beside full_v2 or e8_factorial (the scalings, the
    # criteria, the fidelity variants, the fixed lam), and the budgets last. The readings of a campaign close with
    # those the declared analysis names on it (``declared_readings``). No reading but the timing audit blocks; each
    # can be rerun
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    # the campaigns read beside full_v2: the scalings and the criteria of review point 4, then each fidelity
    # variant beside the protocol's runs (the same algorithm, stream, arm and seeds)
    for name, reading, args in (
            ("full_v2_prefix", "three scalings", ["scaling", "--rolling", full, "--prefix", f"{OUT}/full_v2_prefix"]),
            ("signals_v2", "criterion choice", ["criterion", "--silhouette", full, "--signals", f"{OUT}/signals_v2"]),
            *((v, f"{v} beside full_v2", variant_args(full, f"{OUT}/{v}")) for v in VARIANT_CAMPAIGNS)):
        steps.append({"name": f"{name} runs", "campaign": cfg(name), "stage": "runs"})
        steps.append({"name": reading, "module": "conf_pipeline.readings_v2", "blocking": False, "args": args,
                      "reads": [full, f"{OUT}/{name}"]})
        steps += declared_readings(name)
```

bằng

```python
    # the campaigns read beside another one: the scalings and the criteria of review point 4 beside full_v2, then
    # each variant beside its base (VARIANT_CAMPAIGNS: the same algorithm, stream, arm and seeds), lam_v2's factor
    # effects after its reading beside e8_factorial
    for name, reading, base, args in (
            ("full_v2_prefix", "three scalings", full,
             ["scaling", "--rolling", full, "--prefix", f"{OUT}/full_v2_prefix"]),
            ("signals_v2", "criterion choice", full,
             ["criterion", "--silhouette", full, "--signals", f"{OUT}/signals_v2"]),
            *((v, f"{v} beside {b}", f"{OUT}/{b}", variant_args(v)) for v, (b, _) in VARIANT_CAMPAIGNS.items())):
        steps.append({"name": f"{name} runs", "campaign": cfg(name), "stage": "runs"})
        steps.append({"name": reading, "module": "conf_pipeline.readings_v2", "blocking": False, "args": args,
                      "reads": [base, f"{OUT}/{name}"]})
        steps += declared_readings(name)
        if name == "lam_v2":
            steps.append(lam_factors_step())
```

- [ ] **Step 4: Các phép kiểm cũ đổi theo**

Trong `tests/test_v2_campaign_files.py`, thay

```python
        "preflight fidelity_v2_hpstream_init2000 beside full_v2"]
```

bằng

```python
        "preflight fidelity_v2_hpstream_init2000 beside full_v2", "preflight lam_v2 beside e8_factorial",
        "preflight lam_v2 factor effects"]
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert names.index(post["name"]) > names.index("full_v2 runs")
    assert len(plan["steps"]) == 83
```

bằng

```python
    assert names.index(post["name"]) > names.index("full_v2 runs")
    assert len(plan["steps"]) == 89
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
def test_only_the_miniatures_the_contrast_report_reads_run_two_tuner_seeds_so_that_the_headroom_split_has_a_half():
    plan = runall.load_plan(DIR / "v2_all.json")
    assert len(plan["steps"]) == 83
```

bằng

```python
def test_only_the_miniatures_the_contrast_report_reads_and_e8s_twin_run_two_tuner_seeds_so_that_the_split_has_a_half():
    plan = runall.load_plan(DIR / "v2_all.json")
    assert len(plan["steps"]) == 89
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    two = {"preflight e3_mechanism_v2 runs", "preflight e8_factorial runs"}
```

bằng

```python
    # lam_v2's miniature runs the seeds of e8_factorial's, beside which it is read
    two = {"preflight e3_mechanism_v2 runs", "preflight e8_factorial runs", "preflight lam_v2 runs"}
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
def test_the_plan_reads_each_variant_dir_beside_full_v2():
```

bằng

```python
def test_the_plan_reads_each_variant_dir_beside_its_base():
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    for name in B.VARIANT_CAMPAIGNS:
        s = steps[f"{name} beside full_v2"]
        assert s["args"] == ["variant", "--base", f"{B.OUT}/full_v2", "--variant", f"{B.OUT}/{name}",
                             "--differs-in", "pins", "--strict"] and s["blocking"] is False
        assert names.index(f"{name} runs") < names.index(s["name"])
    for name in B.VARIANT_CAMPAIGNS:                    # the reader runs on the miniature of each, blocking
        pv = steps[f"preflight {name} beside full_v2"]
        assert pv.get("blocking", True) is True and pv["phase"] == "prelock"
        assert pv["args"][:5] == ["variant", "--base", f"{B.OUT}/_preflight/full_v2", "--variant",
                                  f"{B.OUT}/_preflight/{name}"]
        assert names.index(f"preflight {name} runs") < names.index(pv["name"]) < names.index("full_v2 runs")
        assert names.index("preflight full_v2 oracle") < names.index(pv["name"])
```

bằng

```python
    assert B.VARIANT_CAMPAIGNS == {**dict.fromkeys(("fidelity_v2_birch_global5", "fidelity_v2_birch_global20",
                                                    "fidelity_v2_hpstream_init2000"), ("full_v2", "pins")),
                                   "lam_v2": ("e8_factorial", "lam")}
    for name, (base, setting) in B.VARIANT_CAMPAIGNS.items():
        s = steps[f"{name} beside {base}"]
        assert s["args"] == ["variant", "--base", f"{B.OUT}/{base}", "--variant", f"{B.OUT}/{name}",
                             "--differs-in", setting, "--strict"] and s["blocking"] is False
        assert names.index(f"{name} runs") < names.index(s["name"])
    for name, (base, _) in B.VARIANT_CAMPAIGNS.items():  # the reader runs on the miniature of each, blocking
        pv = steps[f"preflight {name} beside {base}"]
        assert pv.get("blocking", True) is True and pv["phase"] == "prelock"
        assert pv["args"][:5] == ["variant", "--base", f"{B.OUT}/_preflight/{base}", "--variant",
                                  f"{B.OUT}/_preflight/{name}"]
        assert names.index(f"preflight {name} runs") < names.index(pv["name"]) < names.index("full_v2 runs")
        # after the last stage of its base's miniature (full_v2's oracle, e8_factorial's runs)
        last = max(i for i, t in enumerate(plan["steps"]) if t.get("config_name") == f"preflight_{base}")
        assert last < names.index(pv["name"])
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert [s["phase"] for s in plan["steps"]] == (["prelock"] * 31 + ["probe"] * 4  # counted here, not derived
                                                   + ["run"] * 48)
```

bằng

```python
    assert [s["phase"] for s in plan["steps"]] == (["prelock"] * 34 + ["probe"] * 4  # counted here, not derived
                                                   + ["run"] * 51)
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert (len(pre), len(run)) == (12, 16)
```

bằng

```python
    assert (len(pre), len(run)) == (13, 17)
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
        "budgets_v2 ec15_7", "budgets_v2 ec10_5", "budgets_v2 ec5_2", "budgets_v2 ec20_5", "budgets_v2 ec20_2"]
    assert len(plan["steps"]) == 83 and plan["steps"][-1]["name"] == "release"
    assert Counter(s["phase"] for s in plan["steps"]) == {"prelock": 31, "probe": 4, "run": 48}
```

bằng

```python
        "lam_v2 runs", "budgets_v2 ec15_7", "budgets_v2 ec10_5", "budgets_v2 ec5_2", "budgets_v2 ec20_5",
        "budgets_v2 ec20_2"]
    assert len(plan["steps"]) == 89 and plan["steps"][-1]["name"] == "release"
    assert Counter(s["phase"] for s in plan["steps"]) == {"prelock": 34, "probe": 4, "run": 51}
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    # run again; 30 dirs: 12 prelock (10 miniatures, the repeat sample's two), 2 probe, 16 run
```

bằng

```python
    # run again; 32 dirs: 13 prelock (11 miniatures, the repeat sample's two), 2 probe, 17 run
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
            for p in ("prelock", "probe", "run")} == {"prelock": 12, "probe": 2, "run": 16} and len(release) == 30
```

bằng

```python
            for p in ("prelock", "probe", "run")} == {"prelock": 13, "probe": 2, "run": 17} and len(release) == 32
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert set(camps) - set(unpinned) == set(B.VARIANT_CAMPAIGNS)
```

bằng

```python
    assert set(camps) - set(unpinned) == {v for v, (_, setting) in B.VARIANT_CAMPAIGNS.items() if setting == "pins"}
```

- [ ] **Step 5: Sinh lại các file campaign**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: file mới `lam_v2.json`; `v2_all.json` đổi (89 bước); 14 file còn lại không đổi.

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_campaign_files.py tests/test_v2_readings.py tests/test_conf_campaign.py tests/test_conf_manifest.py tests/test_v2_runall.py tests/test_v2_release.py`
Expected: mọi test PASS (284 test trên bản dựng thử).

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): lam_v2, the online and frozen-prefix arms under a fixed lam on the late streams of the factorial, read beside e8_factorial`


---

### Task 4: Bộ giữ lại nhỏ: hai thủ tục nữa ở hai ngân sách nhỏ, và bảng đặt chúng cạnh giao thức

**Files:**
- Modify: `conf_pipeline/campaigns/build_v2.py`
- Modify: `conf_pipeline/readings_v2.py`
- Sinh lại: các file JSON dưới `conf_pipeline/campaigns/` (không sửa tay)
- Test: `tests/test_v2_campaign_files.py`
- Test: `tests/test_v2_readings.py`

**Vì sao.** Bài muốn cho thấy một thủ tục đơn giản rút ra từ kết quả cơ chế: tune trong đoạn đầu, giữ lại một bộ NHỎ cấu hình, tiếp tục chọn giữa chúng, có hoặc không dựng lại mô hình, và không tìm cấu hình mới; rồi cho thấy nó đứng ở đâu so với tune liên tục ở ngân sách của giao thức, với chi phí bao nhiêu (mục 6.1 của tài liệu điểm yếu). Hai thủ tục đã có: `frozen_ensemble` (sau cửa sổ dừng mọi mô hình được giữ, mô hình dẫn đầu vẫn được chọn ở từng cửa sổ, không gì được tạo mới) và `portfolio_renewal` (mọi cấu hình được giữ và mô hình của chúng được dựng lại theo vòng). Các ngân sách cũng đã có: năm ngân sách của `budgets_v2` chạy ba thủ tục, và ngân sách của giao thức được đọc từ thư mục của `e3_mechanism_v2`. Ở 20 mô hình, bộ giữ lại chỉ rẻ hơn tune liên tục chút ít; nó chỉ đáng gọi là "đơn giản và rẻ" khi bộ nhỏ. Theo quyết định 1, bộ nhỏ ở đây là thứ tune đoạn đầu để lại ở một ngân sách nhỏ, nên chỉ cần đổi cấu hình.

**Điều task này làm.**

- `build_v2.KEPT_SET_ARMS` và `KEPT_SET_BUDGETS`: hai thủ tục trên chạy thêm ở `ec10_5` và `ec5_2`, và chỉ ở đó. Hai giai đoạn đó có 6 075 job (năm thủ tục, 1 215 job mỗi thủ tục); ba ngân sách còn lại vẫn 3 645 job. Tổng năm ngân sách: 23 085 job (trước là 18 225).
- `readings_v2.BUDGET_ARMS` có năm thủ tục. Quy tắc của bảng chất lượng theo chi phí không đổi: các ô chung của một thủ tục là các ô mà mọi ngân sách CÓ thủ tục đó đều đọc được, nên hai thủ tục mới được đọc trên ba ngân sách (5, 10 và 20 mô hình) và ba thủ tục cũ trên sáu.
- Phép đọc `budgets` nhận `--reference TÊN` (mặc định như cũ: ngân sách có E và C của giao thức), để bản thu nhỏ gọi được tên ngân sách gốc của nó, và `--margin M`.
- Bảng mới `against_protocol.csv`, cạnh `quality_cost.csv`: một dòng cho mỗi (ngân sách, thủ tục, nhóm luồng), trừ chính tune liên tục ở ngân sách gốc. Giá trị là hiệu ghép cặp "thủ tục này ở ngân sách này trừ tune liên tục ở ngân sách gốc" trên các lần chạy (thuật toán, luồng, seed) mà cả hai bên đều có, lấy trung bình như bộ đọc biến thể sau Task 2 (theo thuật toán trong khối nguồn, rồi các thuật toán, rồi các khối), kèm khoảng tin cậy 95% trên các khối, ngưỡng, cột `inside_margin` (khoảng tin cậy có nằm hẳn trong cộng trừ ngưỡng hay không), và `hours_ratio` (tỉ lệ số giờ mỗi lần chạy so với tune liên tục ở ngân sách gốc, chỉ ghi khi hai ngân sách chạy trên cùng máy và cùng số worker). Bảng không có nhóm `all`, như `quality_cost`.
- Bước `quality against cost` nhận `--reference ec20_10 --margin 0.05`; ngưỡng lấy từ ngưỡng tương đương tuyệt đối đã khai báo, cùng nguồn với bước `full_v2 equivalence`.
- Bản thu nhỏ của `budgets_v2` chạy năm thủ tục ở E2/C1 trên ba luồng của bản thu nhỏ `e3_mechanism_v2` (135 job), để bước chạy thử đọc hai ngân sách khác nhau, có ngân sách gốc, và có một nhóm luồng với hai khối nguồn.
- Bước chạy thử mới, có chặn: `preflight quality against cost`, đứng ngay sau `preflight budgets_v2 runs`, dựng bằng cùng một hàm với bước thật.
- Ghi chú đóng `timeout_measured` nêu thêm campaign ghim lịch lấy mẫu (`lam_v2`), đọc từ các campaign đã sinh như Task 1 làm với các thiết lập bị ghim.

Cả bốn tổ hợp của bộ giữ lại nhỏ (hai thủ tục, hai ngân sách) đều nằm trong bảng; lời ghi chú của phép đọc nói rõ không tổ hợp nào được chọn. Phép đọc này là phụ, nằm ngoài các họ so sánh đã khai báo.

Kế hoạch chạy đi từ 89 lên 90 bước (35 `prelock`, 4 `probe`, 51 `run`).

**Interfaces:**
- Consumes: cách lấy trung bình của `variant_tables` sau Task 2 (được tách thành hàm dùng chung `_block_means`); ghi chú của Task 1; campaign `lam_v2` của Task 3.
- Produces: `build_v2.KEPT_SET_ARMS`, `KEPT_SET_BUDGETS`; `readings_v2.KEPT_SET_ARMS`, `BUDGET_ARMS` (năm thủ tục), `against_protocol(...)`, `reference_budget(...)`, `_block_means`, `_budget_frames`, `BLOCK_LEVEL`; cờ `--reference`, `--margin` của `readings_v2 budgets`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_campaign_files.py`

```python
# --- small kept sets: two more arms at two small budgets, read against the protocol (plan 5, task 4) -------------

def test_the_two_small_budgets_run_the_kept_sets_beside_the_files_arms_and_the_other_budgets_those_alone():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    own = K.load_config(DIR / "budgets_v2.json")["arms"]
    assert own == ["confstream", "frozen_prefix", "frozen_prefix_matched"]
    assert B.KEPT_SET_ARMS == ["frozen_ensemble", "portfolio_renewal"] and B.KEPT_SET_BUDGETS == ["ec10_5", "ec5_2"]
    assert set(B.KEPT_SET_ARMS) <= set(C.BRANCH_ARMS) & set(B.E3_ARMS) and set(B.KEPT_SET_BUDGETS) < set(B.RUN_BUDGETS)
    # the reading reads every arm a budget runs
    assert set(RV.BUDGET_ARMS) == {*own, *B.KEPT_SET_ARMS} and set(RV.KEPT_SET_ARMS) == set(B.KEPT_SET_ARMS)
    for tag in B.RUN_BUDGETS:
        cfg = K.load_config(runall.step_config(plan, steps[f"budgets_v2 {tag}"]))
        with contextlib.redirect_stdout(io.StringIO()):
            inv = K.inventory(cfg, Path(cfg["out_dir"]))
        kept = tag in B.KEPT_SET_BUDGETS
        assert cfg["arms"] == ([*own, *B.KEPT_SET_ARMS] if kept else own), tag
        assert {k: cfg["protocol"][k] for k in ("e_size", "e_test")} == V.EC_GRID[tag], tag
        assert (inv["n_runnable"], inv["n_skipped"]) == ((6075, 0) if kept else (3645, 0)), tag
        assert inv["by_arm"] == dict.fromkeys(cfg["arms"], 1215), tag
    # what the campaign's description states
    desc = K.load_config(DIR / "budgets_v2.json")["description"]
    assert ("Every budget runs these 3 arms; at ec10_5 and ec5_2 (build_v2.KEPT_SET_BUDGETS) runall also overrides "
            "the arms, to run frozen_ensemble and portfolio_renewal beside them") in desc
    assert ("The protocol's own budget (ec20_10) is not run here: its jobs are e3_mechanism_v2's on all 5 arms, and "
            "the reading takes them from there on every arm a budget runs.") in desc
    assert "three" not in desc


def test_the_quality_cost_step_is_handed_the_reference_budget_and_the_declared_absolute_margin(monkeypatch):
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    real = steps["quality against cost"]
    arg = lambda flag: real["args"][real["args"].index(flag) + 1]  # noqa: E731
    assert arg("--reference") == B.BASE_BUDGET and f"{B.BASE_BUDGET}={B.OUT}/e3_mechanism_v2" in real["args"]
    # the declared absolute equivalence margin, the one the equivalence reading is handed
    eq = steps["full_v2 equivalence"]["args"]
    assert float(arg("--margin")) == B.DECLARED["equivalence"]["absolute"] == float(eq[eq.index("--margin") + 1])
    # one function builds the step and its trial
    assert real == {**B.quality_cost_step(), "phase": "run"} and real["blocking"] is False
    assert steps["preflight quality against cost"] == {**B.quality_cost_step(f"{B.OUT}/_preflight"), "phase": "prelock"}
    # read off the declared file, not typed
    monkeypatch.setitem(B.DECLARED["equivalence"], "absolute", 0.07)
    for root in (B.OUT, f"{B.OUT}/_preflight"):
        assert B.quality_cost_step(root)["args"][-2:] == ["--margin", "0.07"]


def test_the_quality_cost_reading_is_tried_on_the_budgets_miniature_beside_e3s_as_its_reference():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    trial, real = steps["preflight quality against cost"], steps["quality against cost"]
    # blocking (no "blocking" key, as every preflight command), right after the budgets' miniature and after e3's
    assert "blocking" not in trial and trial["phase"] == "prelock" and trial["module"] == real["module"]
    assert names.index("preflight budgets_v2 runs") + 1 == names.index(trial["name"]) == 19
    assert names.index("preflight e3_mechanism_v2 runs") < names.index(trial["name"]) < names.index("full_v2 runs")
    e3, bud = (K.load_config(runall.step_config(plan, steps[f"preflight {n} runs"]))
               for n in ("e3_mechanism_v2", "budgets_v2"))
    ref, other = (B.budget_name(c["protocol"]) for c in (e3, bud))
    assert (ref, other) == ("ec4_2", "ec2_1")
    assert trial["args"] == ["budgets", "--dirs", f"{ref}={e3['out_dir']}", f"{other}={bud['out_dir']}",
                             "--out", e3["out_dir"], "--reference", ref, *real["args"][-2:]]
    assert trial["reads"] == [e3["out_dir"], bud["out_dir"]]
    # the real step's arguments are laid out alike: the same flags in the same order, the same margin
    flags = lambda s: [a for a in s["args"] if a.startswith("--")]  # noqa: E731
    assert flags(trial) == flags(real) == ["--dirs", "--out", "--reference", "--margin"]
    assert real["args"][-2:] == ["--margin", str(B.DECLARED["equivalence"]["absolute"])]


def test_the_budgets_miniature_runs_every_arm_a_budget_runs_at_a_budget_below_e3s_miniature():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    e3, bud = (K.load_config(runall.step_config(plan, steps[f"preflight {n} runs"]))
               for n in ("e3_mechanism_v2", "budgets_v2"))
    with contextlib.redirect_stdout(io.StringIO()):
        inv, e3_inv = (K.inventory(c, Path(c["out_dir"])) for c in (bud, e3))
    assert bud["arms"] == [*K.load_config(DIR / "budgets_v2.json")["arms"], *B.KEPT_SET_ARMS]
    assert set(bud["arms"]) == set(RV.BUDGET_ARMS) <= set(e3["arms"])
    p, q = bud["protocol"], e3["protocol"]
    assert (p["e_size"], p["e_test"]) == (2, 1) and p["e_size"] < q["e_size"] and p["e_test"] < q["e_test"]
    assert (q["e_size"], q["e_test"]) == (B.PREFLIGHT_PROTOCOL["e_size"], B.PREFLIGHT_PROTOCOL["e_test"])
    assert {k: v for k, v in p.items() if k not in ("e_size", "e_test")} == {
        k: v for k, v in q.items() if k not in ("e_size", "e_test")}
    # every run of the miniature has its online twin in e3's miniature, so that the trial pairs every (budget, arm)
    cells = lambda i, arm=None: {(j["algo"], j["fold"], j["seed"]) for j in i["jobs"]  # noqa: E731
                                 if arm is None or j["arm"] == arm}
    assert cells(inv) <= cells(e3_inv, "confstream")
    # two source blocks of one stream group, so that the trial computes an interval over blocks
    assert bud["folds"] == e3["folds"] == ["covtype", "scale_drift", "k_drift"]
    assert {C.source_block(f) for f in bud["folds"] if C.stream_group(f) == "param_drift"} == {"scale_drift", "k_drift"}
    assert (inv["n_runnable"], inv["n_skipped"]) == (9 * 3 * 1 * 5, 0) == (135, 0)
```

Thêm vào cuối `tests/test_v2_readings.py`

```python
# --- the small kept sets against the protocol's continued tuning (plan 5, task 4) ---------------------------------

def _kept_runs(e, c, values, arms=None, fold="covtype", seeds=(101,), wall=600.0):
    """Runs of one budget: ``values`` maps (algo, arm) to the tail ARI of every seed (a dict seed -> value for
    values that differ by seed); ``arms`` restricts the arms the budget ran."""
    rows = []
    for (algo, arm), v in values.items():
        if arms is not None and arm not in arms:
            continue
        for s in seeds:
            x = v.get(s) if isinstance(v, dict) else v
            if x is not None:
                rows.append((algo, fold, s, arm, e, c, x, wall * e))
    return _budget_runs(rows)


def test_the_kept_set_arms_are_read_at_the_budgets_that_ran_them_and_set_against_the_reference_online_arm():
    every = {("A", arm): v for arm, v in (("confstream", 0.5), ("frozen_prefix", 0.3), ("frozen_prefix_matched", 0.4),
                                          ("frozen_ensemble", 0.45), ("portfolio_renewal", 0.40))}
    every[("B", "confstream")], every[("B", "frozen_ensemble")] = 0.6, 0.7
    small = {k: v - 0.1 for k, v in every.items()}
    small[("B", "frozen_ensemble")] = None                           # B has no kept-set run at the small budgets
    three = ("confstream", "frozen_prefix", "frozen_prefix_matched")
    budgets = {"ec20_10": _kept_runs(20, 10, every), "ec10_5": _kept_runs(10, 5, small),
               "ec5_2": _kept_runs(5, 2, small), "ec15_7": _kept_runs(15, 7, every, arms=three),
               "ec20_2": _kept_runs(20, 2, every, arms=three)}
    q = RV.budget_table(budgets)
    held = q.groupby("arm")["budget"].apply(sorted).to_dict()
    assert held["frozen_ensemble"] == held["portfolio_renewal"] == ["ec10_5", "ec20_10", "ec5_2"]
    assert held["confstream"] == sorted(budgets) and len(RV.BUDGET_ARMS) == 5
    q = q.set_index(["budget", "arm"])
    # an arm's common cells are those every budget that HAS the arm reads: A alone for frozen_ensemble, though the
    # two budgets without it hold B; A and B for confstream
    assert q.loc[("ec20_10", "frozen_ensemble"), "ari"] == pytest.approx(0.45)
    assert q.loc[("ec20_10", "frozen_ensemble"), "n_cells"] == 1 and q.loc[("ec15_7", "confstream"), "n_cells"] == 2
    t = RV.against_protocol(budgets, RV.budget_table(budgets), "ec20_10")
    assert list(t.columns) == RV.AGAINST_COLS
    pairs = set(zip(t["budget"], t["arm"]))
    # every (budget, arm) but the reference's online arm, the reference's other arms included
    assert pairs == {(b, a) for b, runs in budgets.items() for a in set(runs["arm"])} - {("ec20_10", "confstream")}
    d = t.set_index(["budget", "arm"])
    # paired on the runs both hold: B is not read at ec10_5, A and B are at the reference
    assert d.loc[("ec10_5", "frozen_ensemble"), "delta"] == pytest.approx(0.35 - 0.5)
    assert d.loc[("ec10_5", "frozen_ensemble"), "n_cells"] == 1
    assert d.loc[("ec20_10", "frozen_ensemble"), "delta"] == pytest.approx(((0.45 - 0.5) + (0.7 - 0.6)) / 2)
    assert d.loc[("ec20_10", "frozen_ensemble"), "n_cells"] == 2
    assert (d.loc[("ec5_2", "confstream"), "e_size"], d.loc[("ec5_2", "confstream"), "e_test"]) == (5, 2)
    assert set(t["group"]) == {"real"} and t["t_low"].isna().all()            # one source block: no interval
    assert RV.against_protocol(budgets, q.reset_index(), None).empty           # no reference, no row


def test_against_protocol_pairs_the_runs_of_two_dirs_on_algorithm_stream_and_seed():
    ref = _budget_runs([("A", "covtype", s, "confstream", 20, 10, v, 3600.0) for s, v in ((101, 0.5), (102, 0.7))]
                       + [("A", "covtype", 103, "confstream", 20, 10, 0.9, 3600.0)])
    # read back from another dir, its seeds are floats; seed 104 the reference never ran, seed 103 failed here
    other = pd.DataFrame([("A", "covtype", s, "frozen_ensemble", 5, 2, v, 600.0, st)
                          for s, v, st in ((101.0, 0.4, "ok"), (102.0, 0.4, "ok"), (103.0, None, "timeout"),
                                           (104.0, 0.1, "ok"))],
                         columns=["algo", "fold", "seed", "arm", "e_size", "e_test", RV.METRIC, "wall_s", "status"])
    budgets = {"ec20_10": ref, "ec5_2": other}
    (row,) = RV.against_protocol(budgets, RV.budget_table(budgets), "ec20_10").to_dict("records")
    assert (row["budget"], row["arm"], row["n_cells"]) == ("ec5_2", "frozen_ensemble", 1)
    assert row["delta"] == pytest.approx(((0.4 - 0.5) + (0.4 - 0.7)) / 2)      # seeds 101 and 102, within the cell


def test_against_protocol_averages_seeds_then_each_algorithm_in_a_block_then_algorithms_then_blocks():
    from conf_pipeline import _common as C
    from conf_pipeline import inference as I

    # BIRCH ran one stream of the INSECTS block, DBSTREAM two: pooled, the block would read (0.3 + 0.1 + 0.1) / 3;
    # BIRCH's covtype cell differs by seed (0.0 and 0.2)
    deltas = {("BIRCH", "covtype"): {101: 0.0, 102: 0.2}, ("BIRCH", "insects_abrupt_balanced"): 0.30,
              ("DBSTREAM", "covtype"): 0.10, ("DBSTREAM", "insects_abrupt_balanced"): 0.10,
              ("DBSTREAM", "insects_gradual_balanced"): 0.10, ("DBSTREAM", "scale_drift"): 0.05}
    rows_ref, rows_arm = [], []
    for (algo, fold), d in deltas.items():
        for s in (101, 102):
            rows_ref.append((algo, fold, s, "confstream", 20, 10, 0.4, 3600.0))
            rows_arm.append((algo, fold, s, "frozen_prefix", 5, 2, 0.4 + (d[s] if isinstance(d, dict) else d), 600.0))
    assert C.source_block("insects_abrupt_balanced") == C.source_block("insects_gradual_balanced")
    budgets = {"ec20_10": _budget_runs(rows_ref), "ec5_2": _budget_runs(rows_arm)}
    t = RV.against_protocol(budgets, RV.budget_table(budgets), "ec20_10")
    real = t[(t["budget"] == "ec5_2") & (t["group"] == "real")].iloc[0]
    assert (real["n_blocks"], real["n_cells"]) == (2, 5)
    assert real["delta"] == pytest.approx(0.15)                                # blocks 0.10 and (0.30 + 0.10) / 2
    _, low, high = I.t_interval([0.10, 0.20], RV.BLOCK_LEVEL)
    assert (real["t_low"], real["t_high"]) == (pytest.approx(low), pytest.approx(high)) and low < 0.15 < high
    drift = t[(t["budget"] == "ec5_2") & (t["group"] == "param_drift")].iloc[0]
    assert drift["delta"] == pytest.approx(0.05) and np.isnan(drift["t_low"]) and drift["n_blocks"] == 1
    # the variant reading averages the same way: one helper
    v = RV.variant_tables(pd.DataFrame([_vrun("default", None, 0.40, fold=f, algo=a) for a, f in deltas]),
                          pd.DataFrame([_vrun("default", None, 0.40 + (0.1 if isinstance(d, dict) else d), fold=f,
                                              algo=a, pins=PIN) for (a, f), d in deltas.items()]), "pins")["groups"]
    assert v.set_index("group").loc["real", "delta"] == pytest.approx(0.15)


def test_the_margin_columns_say_whether_the_interval_lies_within_the_margin_and_are_empty_without_one():
    rows_ref, rows_arm = [], []
    for fold, d in (("covtype", 0.10), ("kdd99", 0.20), ("scale_drift", 0.0)):
        rows_ref.append(("A", fold, 101, "confstream", 20, 10, 0.4, 3600.0))
        rows_arm.append(("A", fold, 101, "frozen_prefix", 5, 2, 0.4 + d, 600.0))
    budgets = {"ec20_10": _budget_runs(rows_ref), "ec5_2": _budget_runs(rows_arm)}
    q = RV.budget_table(budgets)

    def read(margin):
        t = RV.against_protocol(budgets, q, "ec20_10", margin).set_index("group")
        return t.loc["real"], t.loc["param_drift"]

    real, drift = read(None)
    assert np.isnan(real["margin"]) and real["inside_margin"] is None and drift["inside_margin"] is None
    # the interval of 0.10 and 0.20 over two blocks is about (-0.49, 0.79)
    assert -0.5 < real["t_low"] < -0.48 and 0.78 < real["t_high"] < 0.79
    real, drift = read(0.5)
    assert real["margin"] == 0.5 and real["inside_margin"] is False and drift["inside_margin"] is None   # one block
    assert read(0.8)[0]["inside_margin"] is True
    assert read(real["t_high"])[0]["inside_margin"] is False                   # strictly: reaching it is not inside


def test_the_hours_ratio_is_given_only_for_a_budget_comparable_with_the_reference():
    def runs(e, c, arm_walls):
        return _budget_runs([("A", "covtype", 101, arm, e, c, 0.5, w) for arm, w in arm_walls])

    budgets = {"ec20_10": runs(20, 10, [("confstream", 3600.0), ("frozen_ensemble", 1800.0)]),
               "ec5_2": runs(5, 2, [("confstream", 900.0), ("frozen_ensemble", 360.0)]),
               "ec15_7": runs(15, 7, [("confstream", 2700.0)]), "ec10_5": runs(10, 5, [("confstream", 1800.0)])}
    a16, b16 = {"workers": "16", "cpu_model": "CPU A"}, {"workers": "16", "cpu_model": "CPU B"}
    second = _budget_runs([("A", "covtype", 102, "confstream", 5, 2, 0.5, 900.0)])    # a seed the reference lacks
    budgets["ec5_2"] = pd.concat([budgets["ec5_2"], second], ignore_index=True)
    q = RV.budget_table(budgets, machines={"ec20_10": a16, "ec5_2": a16, "ec15_7": b16})   # ec10_5: not known
    ratio = RV.against_protocol(budgets, q, "ec20_10").set_index(["budget", "arm"])["hours_ratio"]
    assert ratio[("ec5_2", "confstream")] == pytest.approx(0.25)                 # per run: two of 0.25 h
    assert ratio[("ec5_2", "frozen_ensemble")] == pytest.approx(0.1)
    assert ratio[("ec20_10", "frozen_ensemble")] == pytest.approx(0.5)
    assert np.isnan(ratio[("ec15_7", "confstream")]) and np.isnan(ratio[("ec10_5", "confstream")])
    plain = RV.against_protocol(budgets, RV.budget_table(budgets), "ec20_10")
    assert plain["hours_ratio"].isna().all()                                  # without machines nothing is comparable


def test_the_reference_budget_is_the_protocols_own_by_default_or_the_one_named():
    def runs(e, c):
        return _budget_runs([("A", "covtype", 101, arm, e, c, 0.3 + 0.01 * e, 600.0 * e)
                             for arm in ("confstream", "frozen_ensemble")])

    budgets = {"ec20_10": runs(20, 10), "ec10_5": runs(10, 5), "ec4_2": runs(4, 2)}
    a16, b16 = {"workers": "16", "cpu_model": "CPU A"}, {"workers": "16", "cpu_model": "CPU B"}
    machines = {"ec20_10": b16, "ec10_5": a16, "ec4_2": a16}
    default = RV.budget_table(budgets, machines=machines)
    assert RV.reference_budget(default) == "ec20_10"
    assert default.drop_duplicates("budget").set_index("budget")["comparable"].to_dict() == {
        "ec10_5": False, "ec20_10": True, "ec4_2": False}
    named = RV.budget_table(budgets, machines=machines, reference="ec4_2")
    assert RV.reference_budget(named, "ec4_2") == "ec4_2"
    assert named.drop_duplicates("budget").set_index("budget")["comparable"].to_dict() == {
        "ec10_5": True, "ec20_10": False, "ec4_2": True}
    t = RV.against_protocol(budgets, named, "ec4_2")
    assert ("ec4_2", "confstream") not in set(zip(t["budget"], t["arm"])) and ("ec20_10", "confstream") in set(
        zip(t["budget"], t["arm"]))
    assert t.set_index(["budget", "arm"]).loc[("ec10_5", "confstream"), "delta"] == pytest.approx(0.06)
    note = RV.machine_note(named, "ec4_2")
    assert "Not comparable with the reference budget ec4_2 (4 members, 2 challengers): ec20_10." in note
    assert "protocol's own budget (" not in note
    assert "Not comparable with the protocol's own budget (20 members, 10 challengers): ec10_5, ec4_2." in (
        RV.machine_note(default))
    note = RV.against_note(named, "ec4_2")
    assert "continued tuning at the reference budget ec4_2 (4 members, 2 challengers)" in note
    with pytest.raises(ValueError, match="'ec3_1' is not one of the budgets"):
        RV.budget_table(budgets, reference="ec3_1")


def _budget_dirs(tmp_path, kept=("ec20_10", "ec10_5", "ec5_2")):
    """Budget dirs on disk: every arm of ``RV.BUDGET_ARMS`` at ``kept``, the three others elsewhere, two streams of
    two groups, one machine recorded for all."""
    import json

    from conf_pipeline import _common as C

    dirs = {}
    for name, e, c in (("ec20_10", 20, 10), ("ec15_7", 15, 7), ("ec10_5", 10, 5), ("ec5_2", 5, 2)):
        d = tmp_path / name
        d.mkdir()
        arms = RV.BUDGET_ARMS if name in kept else RV.BUDGET_ARMS[:3]
        rows = [{"kind": "run", "algo": "A", "fold": fold, "arm": arm, "seed": 101, "model_seed": 201,
                 "config_id": None, "status": "ok", "e_size": e, "e_test": c,
                 RV.METRIC: 0.2 + 0.01 * e + 0.02 * i, "wall_s": 60.0 * e * (i + 1)}
                for i, arm in enumerate(arms) for fold in ("covtype", "scale_drift")]
        (d / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        C.append_jsonl(d / C.ENVIRONMENT_JSONL.name, {"command": "conf_pipeline.run", "cpu_model": "CPU A",
                                                      "argv": ["--workers", "16"]})
        dirs[name] = d
    return dirs


def test_the_budgets_command_writes_the_table_against_the_protocol_beside_the_quality_cost_table(tmp_path):
    import matplotlib.pyplot as plt

    dirs = _budget_dirs(tmp_path)
    args = ["budgets", "--dirs", *[f"{k}={v}" for k, v in dirs.items()], "--out", str(dirs["ec20_10"])]
    RV.main([*args, "--reference", "ec20_10", "--margin", "0.05"])
    rep = dirs["ec20_10"] / "report" / "readings_v2" / "budgets"
    assert {p.name for p in rep.iterdir()} == {"quality_cost.csv", "against_protocol.csv", "budgets.md",
                                               "quality_cost_real.png", "quality_cost_param_drift.png"}
    t = pd.read_csv(rep / "against_protocol.csv")
    assert list(t.columns) == RV.AGAINST_COLS and len(t) == (5 + 3 + 5 + 5 - 1) * 2        # every (budget, arm) x group
    assert set(t["margin"]) == {0.05} and t["inside_margin"].isna().all()              # one block per group
    assert t["hours_ratio"].notna().all()                                              # one machine for all
    kept = t[t["arm"] == "frozen_ensemble"]
    assert sorted(set(kept["budget"])) == ["ec10_5", "ec20_10", "ec5_2"]
    md = (rep / "budgets.md").read_text()
    assert "## against_protocol" in md and "every (budget, arm) is listed and none is chosen" in md
    assert ("continued tuning at the reference budget ec20_10 (20 members, 10 challengers), its online arm "
            "(confstream)") in md
    assert ("are read at the budgets that ran them: frozen_ensemble at ec20_10, ec10_5, ec5_2; portfolio_renewal at "
            "ec20_10, ec10_5, ec5_2.") in md
    assert "strictly within (-`margin`, +`margin`)" in md
    assert "The margin, 0.05 in tail ARI, is the value of `--margin`" in md
    assert "the declared absolute equivalence margin" in md
    assert "given only where `comparable` is True: between budgets run on one kind of machine with one number" in md
    assert "Every budget ran on the machine of the reference budget ec20_10 (20 members, 10 challengers)" in md
    # the figure draws the five arms, each in a colour of its own, every point on its arm's line
    table = pd.read_csv(rep / "quality_cost.csv")
    fig = RV.quality_cost_figure(table[table["group"] == "real"], "real")
    legend = [x.get_text() for x in fig.axes[0].get_legend().get_texts()]
    colours = {line.get_color() for line in fig.axes[0].lines if len(line.get_xdata())}
    plt.close(fig)
    assert legend == sorted(RV.BUDGET_ARMS) and len(colours) == 5
    # without a margin the two columns are empty, and the note says so
    RV.main(args)
    t = pd.read_csv(rep / "against_protocol.csv")
    assert t["margin"].isna().all() and t["inside_margin"].isna().all()
    md = (rep / "budgets.md").read_text()
    assert "No margin was given (`--margin`): `margin` and `inside_margin` are empty." in md


def test_the_budgets_command_follows_the_reference_it_names_and_refuses_an_unknown_one_before_writing(tmp_path):
    dirs = _budget_dirs(tmp_path)
    args = ["budgets", "--dirs", *[f"{k}={v}" for k, v in dirs.items()], "--out", str(dirs["ec10_5"])]
    with pytest.raises(SystemExit, match=r"--reference ec4_2: not a budget of --dirs \(ec20_10, ec15_7, ec10_5, "
                                         r"ec5_2\)"):
        RV.main([*args, "--reference", "ec4_2"])
    assert not any((d / "report").exists() for d in dirs.values())             # nothing written
    RV.main([*args, "--reference", "ec10_5"])
    rep = dirs["ec10_5"] / "report" / "readings_v2" / "budgets"
    t = pd.read_csv(rep / "against_protocol.csv")
    assert ("ec10_5", "confstream") not in set(zip(t["budget"], t["arm"]))
    assert ("ec20_10", "confstream") in set(zip(t["budget"], t["arm"]))
    md = (rep / "budgets.md").read_text()
    assert "continued tuning at the reference budget ec10_5 (10 members, 5 challengers)" in md
    assert "a budget not comparable with the reference budget ec10_5, or not known to be" in md


def test_the_hollow_note_of_the_figure_names_the_reference_budget(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    def runs(e, c):
        return _budget_runs([("A", "covtype", 101, "confstream", e, c, 0.3, 600.0 * e)])

    assert "worker count of E20C10" in RV.HOLLOW_NOTE == RV.hollow_note() != RV.hollow_note("E4C2")
    drawn, figure = [], RV.quality_cost_figure

    def keep(g, group, note=RV.HOLLOW_NOTE):
        drawn.append(note)
        return figure(g, group, note)

    monkeypatch.setattr(RV, "quality_cost_figure", keep)
    a16 = {"workers": "16", "cpu_model": "CPU A"}
    mini = {"ec4_2": runs(4, 2), "ec2_1": runs(2, 1)}
    table = RV.budget_table(mini, machines={"ec4_2": a16}, reference="ec4_2")        # ec2_1: not known, hollow
    RV.budget_figure(table, tmp_path, "ec4_2")
    RV.budget_figure(RV.budget_table({"ec20_10": runs(20, 10), "ec5_2": runs(5, 2)}), tmp_path)
    assert drawn == [RV.hollow_note("E4C2"), RV.HOLLOW_NOTE]
    fig = figure(table, "real", RV.hollow_note("E4C2"))
    assert [x.get_text() for x in fig.texts] == ["hollow: not run on the machine and worker count of E4C2, or not "
                                                 "known; joined by no line"]
    plt.close(fig)


def test_the_budgets_command_runs_as_a_module(tmp_path):
    import subprocess
    import sys

    dirs = _budget_dirs(tmp_path)
    base = [sys.executable, "-m", "conf_pipeline.readings_v2", "budgets", "--dirs",
            *[f"{k}={v}" for k, v in dirs.items()], "--out", str(dirs["ec20_10"])]
    refused = subprocess.run([*base, "--reference", "nope"], capture_output=True, text=True)
    assert refused.returncode != 0 and "--reference nope: not a budget of --dirs" in refused.stderr
    assert not (dirs["ec20_10"] / "report").exists()
    done = subprocess.run([*base, "--reference", "ec20_10", "--margin", "0.05"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    t = pd.read_csv(dirs["ec20_10"] / "report" / "readings_v2" / "budgets" / "against_protocol.csv")
    assert set(t["margin"]) == {0.05} and "ec20_10" in set(t["budget"])
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_campaign_files.py tests/test_v2_readings.py tests/test_v2_runall.py tests/test_v2_release.py tests/test_budget_matched.py tests/test_mechanism_branches.py`
Expected: các test vừa thêm FAIL vì mã chưa có (test nào chỉ ghim một hành vi vốn đã đúng thì PASS ngay: ghi lại tên chúng trong báo cáo); các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
#: the longest job the probe measured, rounded up to an hour: the factor covers the arms, streams, tuner seeds and
#: pinned settings (a campaign's ``protocol.pins``) the probe does not run and the load of a full machine. The
#: author's to change.
```

bằng

```python
#: the longest job the probe measured, rounded up to an hour: the factor covers the arms, streams, tuner seeds,
#: pinned settings (a campaign's ``protocol.pins``) and fixed sampling schedules (a ``protocol.lam`` other than None)
#: the probe does not run and the load of a full machine. The author's to change.
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    jobs counted by ``campaign.inventory``), and names the settings the campaigns pin that it does not; otherwise it
    says only what the measurement states and names what the factor covers by kind. The timeout probe runs under
    a limit of its own (``TIMEOUT_PROBE_LIMIT_S``) and closes ``timeout_measured`` by decision, with a note of its
    own (``campaigns``). The dir the measurement names is read by ``--check`` alone (``measurement_problems``)."""
```

bằng

```python
    jobs counted by ``campaign.inventory``), and names the settings the campaigns pin and the sampling schedules
    (``lam``) they fix that it does not; otherwise it says only what the measurement states and names what the factor
    covers by kind. The timeout probe runs under a limit of its own (``TIMEOUT_PROBE_LIMIT_S``) and closes
    ``timeout_measured`` by decision, with a note of its own (``campaigns``). The dir the measurement names is read by
    ``--check`` alone (``measurement_problems``)."""
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        covered = "the streams, arms, tuner seeds and pinned settings it did not run"
```

bằng

```python
        covered = "the streams, arms, tuner seeds, pinned settings and fixed sampling schedules it did not run"
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            covered = (f"{covered} ({listed('the pin', pins)})" if pins
                       else "the streams, arms and tuner seeds it did not run")
```

bằng

```python
            # the campaigns whose protocol fixes the sampling schedule (lam) at a value the probe's does not
            lams = [f"{c['protocol']['lam']} of {n}" for n, c in built.items()
                    if c["protocol"].get("lam") is not None and c["protocol"]["lam"] != probe["protocol"].get("lam")]
            kinds = ["streams", "arms", "tuner seeds", *(["pinned settings"] if pins else []),
                     *(["fixed sampling schedules"] if lams else [])]
            which = [*([listed("the pin", pins)] if pins else []), *([listed("the fixed lam", lams)] if lams else [])]
            covered = (f"the {', '.join(kinds[:-1])} and {kinds[-1]} it did not run"
                       + (f" ({'; '.join(which)})" if which else ""))
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
#: The protocol's own budget (20 members, 10 challengers) is not run again as a budget: on the budget arms
#: (online, frozen prefix, budget-matched frozen prefix) its jobs are exactly e3_mechanism_v2's, under the same
#: protocol, seeds and streams, so the quality-cost reading takes that point from e3's dir. The cost axis is the
```

bằng

```python
#: The protocol's own budget (20 members, 10 challengers) is not run again as a budget: on every arm a budget runs
#: (online, frozen prefix, budget-matched frozen prefix, and the kept sets ``KEPT_SET_ARMS``) its jobs are exactly
#: e3_mechanism_v2's, under the same protocol, seeds and streams, so the quality-cost reading takes that point from
#: e3's dir, on each of those arms. The cost axis is the
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
RUN_BUDGETS = [t for t in V.EC_GRID if t != BASE_BUDGET]


def budget_dir(tag: str) -> str:
```

bằng

```python
RUN_BUDGETS = [t for t in V.EC_GRID if t != BASE_BUDGET]
#: A small kept set, what prefix tuning leaves at a small budget: the mechanism branches that keep every
#: configuration of the prefix after the freeze and go on choosing among them (frozen_ensemble) or renew their models
#: by fresh copies (portfolio_renewal), and search for nothing new. They run beside budgets_v2's own arms at
#: ``KEPT_SET_BUDGETS`` alone (the stage's override replaces the campaign's arms), and e3_mechanism_v2 runs them at
#: the protocol's own budget.
KEPT_SET_ARMS = ["frozen_ensemble", "portfolio_renewal"]
KEPT_SET_BUDGETS = ["ec10_5", "ec5_2"]


def budget_dir(tag: str) -> str:
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    out["budgets_v2"] = _campaign(
        "budgets_v2", "Review point 10: quality against cost under the ensemble sizes of variants.EC_GRID; runall "
        "overrides e_size, e_test and out_dir per budget. The protocol's own budget (ec20_10) is not run here: "
        "its jobs are e3_mechanism_v2's on these three arms, and the reading takes them from there.", REAL, SYNTH,
        ["confstream", "frozen_prefix", "frozen_prefix_matched"])
```

bằng

```python
    budget_arms = ["confstream", "frozen_prefix", "frozen_prefix_matched"]
    out["budgets_v2"] = _campaign(
        "budgets_v2", "Review point 10: quality against cost under the ensemble sizes of variants.EC_GRID; runall "
        f"overrides e_size, e_test and out_dir per budget. Every budget runs these {len(budget_arms)} arms; at "
        f"{' and '.join(KEPT_SET_BUDGETS)} (build_v2.KEPT_SET_BUDGETS) runall also overrides the arms, to run "
        f"{' and '.join(KEPT_SET_ARMS)} beside them, the small kept sets prefix tuning leaves at a small budget. The "
        f"protocol's own budget ({BASE_BUDGET}) is not run here: its jobs are e3_mechanism_v2's on all "
        f"{len(budget_arms) + len(KEPT_SET_ARMS)} arms, and the reading takes them from there on every arm a budget "
        "runs.", REAL, SYNTH, budget_arms)
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
#: blocks and needs three of them (analysis_support.crossfit_groups), where the two streams above give two.
PREFLIGHT_FOLDS_E3 = (*PREFLIGHT_FOLDS, "k_drift")
```

bằng

```python
#: blocks and needs three of them (analysis_support.crossfit_groups), where the two streams above give two. The
#: budgets' miniature reads the same streams, so that the trial of the quality-cost reading pairs it with the
#: mechanism miniature on all three and computes the interval over two blocks of one stream group.
PREFLIGHT_FOLDS_E3 = (*PREFLIGHT_FOLDS, "k_drift")
#: The ensemble budget of budgets_v2's miniature: smaller than the preflight protocol's, which e3_mechanism_v2's
#: miniature runs, so that the trial of the quality-cost reading reads a budget beside that miniature as its
#: reference.
PREFLIGHT_BUDGET = {"e_size": 2, "e_test": 1}
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        wanted = PREFLIGHT_FOLDS_E3 if name == "e3_mechanism_v2" else PREFLIGHT_FOLDS
```

bằng

```python
        wanted = PREFLIGHT_FOLDS_E3 if name in ("e3_mechanism_v2", "budgets_v2") else PREFLIGHT_FOLDS
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        over["groups"][0]["tuner_seeds"] = list(twin["tuner_seeds"])
    if "reference" in cfg:
```

bằng

```python
        over["groups"][0]["tuner_seeds"] = list(twin["tuner_seeds"])
    if name == "budgets_v2":
        # every arm a budget runs, the kept sets included, at a budget below the preflight protocol's
        over["arms"] = [*cfg["arms"], *KEPT_SET_ARMS]
        over["protocol"].update(PREFLIGHT_BUDGET)
    if "reference" in cfg:
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            **({} if trial else {"blocking": False}), "args": ["factors", "--out-dir", d], "reads": [d]}


#: The campaigns a declared family names, in the order of the declaration: each gets the declared reading once
```

bằng

```python
            **({} if trial else {"blocking": False}), "args": ["factors", "--out-dir", d], "reads": [d]}


def budget_name(protocol: dict) -> str:
    """The name of the ensemble budget a protocol runs, as variants.EC_GRID names its budgets: ec<E>_<C>."""
    return f"ec{protocol['e_size']}_{protocol['e_test']}"


def quality_cost_step(root: str = OUT) -> dict:
    """``readings_v2 budgets`` on the dirs under ``root``: tail ARI against hours under each budget, and every
    (budget, arm) against the online arm of the reference budget with the declared absolute equivalence margin (the
    one ``EQUIVALENCE_ARGS`` hands followup equivalence). On the campaigns' dirs (``OUT``) the budgets of
    variants.EC_GRID, the protocol's own (``BASE_BUDGET``, the reference) read from e3_mechanism_v2's dir, a reading of
    the run phase, not blocking; on the miniatures' (``{OUT}/_preflight``), the trial of that reading before the lock,
    blocking: e3_mechanism_v2's miniature, the reference, and budgets_v2's, each named after its budget
    (``budget_name``). The tables go to the reference's dir."""
    trial = root != OUT
    if trial:
        camps = campaigns()
        mini = {n: preflight_override(n, camps[n]) for n in ("e3_mechanism_v2", "budgets_v2")}
        named = lambda n: budget_name({**camps[n]["protocol"], **mini[n]["protocol"]})  # noqa: E731
        dirs, reference = {named(n): m["out_dir"] for n, m in mini.items()}, named("e3_mechanism_v2")
    else:
        dirs, reference = {tag: budget_dir(tag) for tag in V.EC_GRID}, BASE_BUDGET
    return {"name": f"{'preflight ' if trial else ''}quality against cost", "module": "conf_pipeline.readings_v2",
            **({} if trial else {"blocking": False}),
            "args": ["budgets", "--dirs", *[f"{k}={d}" for k, d in dirs.items()], "--out", dirs[reference],
                     "--reference", reference, "--margin", str(DECLARED["equivalence"]["absolute"])],
            "reads": list(dirs.values())}


#: The campaigns a declared family names, in the order of the declaration: each gets the declared reading once
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            steps.append(lam_factors_step(f"{OUT}/_preflight"))
        if name in FAMILY_CAMPAIGNS:
```

bằng

```python
            steps.append(lam_factors_step(f"{OUT}/_preflight"))
        if name == "budgets_v2":
            # blocking: the quality-cost reading on this miniature beside e3_mechanism_v2's (made above), the reference
            steps.append(quality_cost_step(f"{OUT}/_preflight"))
        if name in FAMILY_CAMPAIGNS:
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        steps.append({"name": f"budgets_v2 {tag}", "campaign": cfg("budgets_v2"), "stage": "runs",
                      "config_name": f"budgets_v2_{tag}",
                      "override": {"name": f"budgets_v2_{tag}", "out_dir": f"{OUT}/budgets_v2_{tag}",
                                   "protocol": dict(V.EC_GRID[tag])}})
    # the protocol's own budget is read from e3's dir (BASE_BUDGET)
    steps.append({"name": "quality against cost", "module": "conf_pipeline.readings_v2", "blocking": False,
                  "args": ["budgets", "--dirs", *[f"{tag}={budget_dir(tag)}" for tag in V.EC_GRID], "--out", e3],
                  "reads": [budget_dir(tag) for tag in V.EC_GRID]})
```

bằng

```python
        over = {"name": f"budgets_v2_{tag}", "out_dir": f"{OUT}/budgets_v2_{tag}", "protocol": dict(V.EC_GRID[tag])}
        if tag in KEPT_SET_BUDGETS:
            # the campaign's arms and the kept sets: runall.merge replaces a list
            over["arms"] = [*campaigns()["budgets_v2"]["arms"], *KEPT_SET_ARMS]
        steps.append({"name": f"budgets_v2 {tag}", "campaign": cfg("budgets_v2"), "stage": "runs",
                      "config_name": f"budgets_v2_{tag}", "override": over})
    # the protocol's own budget is read from e3's dir (BASE_BUDGET)
    steps.append(quality_cost_step())
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    python -m conf_pipeline.readings_v2 budgets   --dirs ec20_10=.../e3_mechanism_v2 ec15_7=... --out DIR
```

bằng

```python
    python -m conf_pipeline.readings_v2 budgets   --dirs ec20_10=.../e3_mechanism_v2 ec15_7=... --out DIR \
        [--reference ec20_10] [--margin M]
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
BUDGET_ARMS = (ONLINE, FROZEN, "frozen_prefix_matched")
```

bằng

```python
#: The two small kept sets (``_common.BRANCH_ARMS``): after the freeze every configuration of the prefix is kept,
#: chosen among every window (``frozen_ensemble``) or renewed by fresh copies (``portfolio_renewal``), and nothing
#: new is searched for. They are read at the budgets whose dirs ran them.
KEPT_SET_ARMS = ("frozen_ensemble", "portfolio_renewal")
BUDGET_ARMS = (ONLINE, FROZEN, "frozen_prefix_matched", *KEPT_SET_ARMS)
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
            "n_failed", "n_cells", "workers", "cpu_model", "comparable"]
    frames = {}
    for name, runs in budgets.items():
        if runs.empty or "arm" not in runs:
            continue
        r = runs[runs["arm"].isin(BUDGET_ARMS) & ~runs["fold"].isin(C.TWIN_FOLDS)
                 & ~runs["algo"].isin(list(C.IMPL_VARIANTS))].copy()
        if r.empty:
            continue
        r["ok"] = r["status"].eq("ok") if "status" in r else True
        r["ok"] &= r[metric].notna()
        r["group"] = r["fold"].map(C.stream_group)
        frames[name] = r
```

bằng

```python
            "n_failed", "n_cells", "workers", "cpu_model", "comparable"]
    frames = _budget_frames(budgets, metric)
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
def budget_table(budgets: dict[str, pd.DataFrame], metric: str = METRIC,
                 machines: dict[str, dict] | None = None) -> pd.DataFrame:
```

bằng

```python
def _budget_frames(budgets: dict[str, pd.DataFrame], metric: str = METRIC) -> dict[str, pd.DataFrame]:
    """Per budget of ``budgets`` (budget name -> its runs), the runs of the budget arms, the twins and the
    implementation variants left out, with ``ok`` (the run is ok and has ``metric``; rows without ``status`` read as
    ok) and the stream ``group``; a budget left with no run has no entry."""
    frames = {}
    for name, runs in budgets.items():
        if runs.empty or "arm" not in runs:
            continue
        r = runs[runs["arm"].isin(BUDGET_ARMS) & ~runs["fold"].isin(C.TWIN_FOLDS)
                 & ~runs["algo"].isin(list(C.IMPL_VARIANTS))].copy()
        if r.empty:
            continue
        r["ok"] = r["status"].eq("ok") if "status" in r else True
        r["ok"] &= r[metric].notna()
        r["group"] = r["fold"].map(C.stream_group)
        frames[name] = r
    return frames


def budget_table(budgets: dict[str, pd.DataFrame], metric: str = METRIC,
                 machines: dict[str, dict] | None = None, reference: str | None = None) -> pd.DataFrame:
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    ``cpu_model``, and ``comparable``: whether its hours can be set on one axis with those of the protocol's own
    budget (the one budget of the table with ``_common.E_SIZE`` members and ``E_TEST`` challengers), as
    ``_comparable`` reads the two machines; with no such budget or more than one, None on every row but those of a
    budget whose runs were made on more than one machine or worker count (False). Without ``machines`` the three
    are None."""
```

bằng

```python
    ``cpu_model``, and ``comparable``: whether its hours can be set on one axis with those of the reference budget
    (``reference_budget``: the budget ``reference`` names, which must be one of ``budgets``, or by default the
    protocol's own, the one budget of the table with ``_common.E_SIZE`` members and ``E_TEST`` challengers), as
    ``_comparable`` reads the two machines; with no such budget in the table or more than one, None on every row but
    those of a budget whose runs were made on more than one machine or worker count (False). Without ``machines``
    the three are None."""
    if reference is not None and reference not in budgets:
        raise ValueError(f"the reference budget {reference!r} is not one of the budgets {sorted(budgets)}")
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    protocol = {r["budget"] for r in rows if (r["e_size"], r["e_test"]) == (C.E_SIZE, C.E_TEST)}
    reference = machines.get(protocol.pop()) if len(protocol) == 1 else None
    for r in rows:
        m = machines.get(r["budget"]) or {}
        r.update(workers=m.get("workers"), cpu_model=m.get("cpu_model"), comparable=_comparable(m, reference))
```

bằng

```python
    ref = machines.get(reference_budget(pd.DataFrame(rows, columns=cols), reference))
    for r in rows:
        m = machines.get(r["budget"]) or {}
        r.update(workers=m.get("workers"), cpu_model=m.get("cpu_model"), comparable=_comparable(m, ref))
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    return pd.DataFrame(rows, columns=cols)


def machine_note(table: pd.DataFrame) -> str:
```

bằng

```python
    return pd.DataFrame(rows, columns=cols)


def _reference(table: pd.DataFrame, reference: str | None = None) -> tuple[str, list[str]]:
    """How the budgets reading names the budget the others are set against, and the budgets of ``table``
    (``budget_table``'s columns) that are it: the budget ``reference`` names, or by default the protocol's own, every
    budget with ``_common.E_SIZE`` members and ``E_TEST`` challengers. A budget without a row is not in the table."""
    if reference is None:
        return (f"the protocol's own budget ({C.E_SIZE} members, {C.E_TEST} challengers)",
                sorted(set(table.loc[(table["e_size"] == C.E_SIZE) & (table["e_test"] == C.E_TEST), "budget"])))
    rows = table[table["budget"] == reference]
    if rows.empty:
        return f"the reference budget {reference}", []
    e, c = rows["e_size"].iloc[0], rows["e_test"].iloc[0]
    return f"the reference budget {reference} ({e} members, {c} challengers)", [reference]


def reference_budget(table: pd.DataFrame, reference: str | None = None) -> str | None:
    """The budget of ``table`` the others are set against (``_reference``); None when the table holds none, or more
    than one budget with the protocol's sizes."""
    held = _reference(table, reference)[1]
    return held[0] if len(held) == 1 else None


#: The columns of ``against_protocol``.
AGAINST_COLS = ["budget", "e_size", "e_test", "arm", "group", "delta", "t_low", "t_high", "n_blocks", "n_cells",
                "margin", "inside_margin", "hours_ratio"]


def against_protocol(budgets: dict[str, pd.DataFrame], quality: pd.DataFrame, reference: str | None,
                     margin: float | None = None, metric: str = METRIC) -> pd.DataFrame:
    """Every (budget, arm) of ``budgets`` (``budget_table``'s input) set against the online arm of the budget
    ``reference``, continued tuning there; that arm itself has no row, the reference's other arms have one. Per
    stream group, ``delta``: this arm at this budget minus that online arm, paired on the (algo, fold, seed) runs both
    hold with an ok reading of ``metric``, averaged over the seeds of an (algo, fold) cell, then as ``variant_tables``
    averages (``_block_means``: in a source block each algorithm's cells, then the algorithms, then the blocks), with
    the Student interval over the blocks (``t_low``, ``t_high``: none with one block); the twins and the
    implementation variants left out. ``inside_margin``: whether that interval lies strictly within (-``margin``,
    +``margin``); None without an interval or without a margin. ``hours_ratio``: the hours per run of this budget and
    arm over those of the reference's online arm in the same group, both read off ``quality`` (``budget_table`` of
    the same budgets), given only where ``quality`` marks this budget ``comparable`` with the reference. No row
    without a reference."""
    frames = _budget_frames(budgets, metric)
    if reference is None or reference not in frames:
        return pd.DataFrame(columns=AGAINST_COLS)
    ref = frames[reference]
    on = ref.loc[ref["ok"] & (ref["arm"] == ONLINE), [*KEY, metric]].rename(columns={metric: "reference"})
    hours = quality.set_index(["budget", "arm", "group"]) if len(quality) else pd.DataFrame()
    rows = []
    for name, r in sorted(frames.items()):
        for arm, g in r[r["ok"]].groupby("arm", sort=True):
            if (name, arm) == (reference, ONLINE):
                continue
            pairs = g[[*KEY, metric]].rename(columns={metric: "value"}).merge(on, on=KEY)
            if pairs.empty:
                continue
            pairs["delta"] = pairs["value"] - pairs["reference"]
            cells = pairs.groupby(["algo", "fold"], sort=True)[["reference", "value", "delta"]].mean().reset_index()
            cells = cells.assign(group=cells["fold"].map(C.stream_group), block=cells["fold"].map(C.source_block))
            for b in _block_means(cells, ["reference", "value", "delta"], C.STREAM_GROUPS):
                inside = (None if margin is None or pd.isna(b["t_low"])
                          else bool(-margin < b["t_low"] and b["t_high"] < margin))
                ratio = np.nan
                if (name, arm, b["group"]) in hours.index and (reference, ONLINE, b["group"]) in hours.index:
                    mine, base = hours.loc[(name, arm, b["group"])], hours.loc[(reference, ONLINE, b["group"])]
                    if not pd.isna(mine["comparable"]) and bool(mine["comparable"]) and base["hours_per_run"] > 0:
                        ratio = float(mine["hours_per_run"] / base["hours_per_run"])
                rows.append({"budget": name, "e_size": int(g["e_size"].iloc[0]), "e_test": int(g["e_test"].iloc[0]),
                             "arm": arm, **b, "margin": np.nan if margin is None else float(margin),
                             "inside_margin": inside, "hours_ratio": ratio})
    return pd.DataFrame(rows, columns=AGAINST_COLS)


def machine_note(table: pd.DataFrame, reference: str | None = None) -> str:
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    budgets can be set on one axis, and which budgets of ``table`` (``budget_table``) are not comparable with the
    protocol's own or not known to be."""
    ref = f"the protocol's own budget ({C.E_SIZE} members, {C.E_TEST} challengers)"
    protocol = sorted(set(table.loc[(table["e_size"] == C.E_SIZE) & (table["e_test"] == C.E_TEST), "budget"]))
```

bằng

```python
    budgets can be set on one axis, and which budgets of ``table`` (``budget_table``) are not comparable with the
    reference budget (the one ``reference`` names, by default the protocol's own: ``_reference``) or not known to
    be."""
    ref, protocol = _reference(table, reference)
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    last = [*first, *([f"Not comparable with {ref}: {', '.join(off)}."] if off else []),
            *([f"Not known (no machine recorded for the budget or for the protocol's own): {', '.join(unknown)}."]
```

bằng

```python
    own = "the protocol's own" if reference is None else reference
    last = [*first, *([f"Not comparable with {ref}: {', '.join(off)}."] if off else []),
            *([f"Not known (no machine recorded for the budget or for {own}): {', '.join(unknown)}."]
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
            + " ".join(last))


def budget_marks(comparable: list) -> tuple[list[int], list[int]]:
```

bằng

```python
            + " ".join(last))


def against_note(table: pd.DataFrame, reference: str | None = None, margin: float | None = None) -> str:
    """The paragraph of the ``budgets`` reading on ``against_protocol``: what is set against what and how it is
    averaged, at which budgets of ``table`` (``budget_table``) each kept-set arm was read, what ``inside_margin``
    means and where its margin comes from, and when ``hours_ratio`` is given."""
    ref, held = _reference(table, reference)
    if len(held) != 1:
        why = "not in this table" if not held else f"held by more than one budget ({', '.join(held)})"
        return f"`against_protocol` has no rows: {ref} is {why}."
    if not ((table["budget"] == held[0]) & (table["arm"] == ONLINE)).any():
        return f"`against_protocol` has no rows: {ref} has no run of its online arm ({ONLINE})."
    order = table.sort_values(["e_size", "e_test"], ascending=False)
    at = {arm: list(dict.fromkeys(order.loc[order["arm"] == arm, "budget"])) for arm in KEPT_SET_ARMS}
    kept = "; ".join(f"{arm} at {', '.join(bs) if bs else 'no budget'}" for arm, bs in at.items())
    given = ("No margin was given (`--margin`): `margin` and `inside_margin` are empty." if margin is None else
             f"The margin, {margin} in tail ARI, is the value of `--margin`; the run plan's steps hand it the declared "
             "absolute equivalence margin (`equivalence.absolute` of the declared analysis), the one followup "
             "equivalence reads.")
    return (f"`against_protocol` sets every (budget, arm) of `quality_cost` against continued tuning at {ref}, its "
            f"online arm ({ONLINE}), which has no row of its own: every (budget, arm) is listed and none is chosen. "
            "`delta` is this arm at this budget minus that online arm, on the (algorithm, stream, seed) runs both "
            "hold with an ok reading, averaged over the seeds of an (algorithm, stream) cell, then in a source block "
            "over each algorithm's cells, then over the algorithms, then over the blocks of the stream group, with a "
            f"{BLOCK_LEVEL:.0%} Student interval over the blocks (`t_low`, `t_high`; none with one block). The "
            "kept-set arms (every configuration of the prefix kept after the freeze and chosen among, or renewed by "
            f"fresh copies; nothing new searched for) are read at the budgets that ran them: {kept}. `inside_margin` "
            "is true when the whole interval lies strictly within (-`margin`, +`margin`), a difference shown smaller "
            "than the margin in either direction; a descriptive reading, not a declared test, and empty without an "
            f"interval or without a margin. {given} `hours_ratio` is the hours per run of this budget and arm over "
            "those of the reference's online arm in the same stream group, given only where `comparable` is True: "
            "between budgets run on one kind of machine with one number of workers.")


def budget_marks(comparable: list) -> tuple[list[int], list[int]]:
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    the arm's line (the budgets comparable with the protocol's own) and those drawn with a hollow marker and joined
```

bằng

```python
    the arm's line (the budgets comparable with the reference budget) and those drawn with a hollow marker and joined
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
#: What a hollow marker of the quality-cost figure says.
HOLLOW_NOTE = (f"hollow: not run on the machine and worker count of E{C.E_SIZE}C{C.E_TEST}, or not known; "
               "joined by no line")


def quality_cost_figure(g: pd.DataFrame, group: str):
    """The quality-cost figure of one stream group (``g``: its rows of ``budget_table``): tail ARI against elapsed
    hours; per arm, a line through the budgets comparable with the protocol's own (``budget_marks``) and a hollow
    marker, on no line, for each other budget, with ``HOLLOW_NOTE`` under the axes when there is one. Every budget
    is drawn. A table made without ``machines`` knows no machine, so all its budgets are hollow and no cost curve is
    drawn: the points are there to read, but none is set on one hours axis with another."""
```

bằng

```python
def hollow_note(reference: str = f"E{C.E_SIZE}C{C.E_TEST}") -> str:
    """What a hollow marker of the quality-cost figure says, ``reference`` the label of the reference budget."""
    return f"hollow: not run on the machine and worker count of {reference}, or not known; joined by no line"


#: What a hollow marker of the quality-cost figure says when the reference is the protocol's own budget.
HOLLOW_NOTE = hollow_note()


def quality_cost_figure(g: pd.DataFrame, group: str, note: str = HOLLOW_NOTE):
    """The quality-cost figure of one stream group (``g``: its rows of ``budget_table``): tail ARI against elapsed
    hours; per arm, a line through the budgets comparable with the reference budget (``budget_marks``) and a hollow
    marker, on no line, for each other budget, with ``note`` (``hollow_note`` of the reference) under the axes when
    there is one. Every budget is drawn. A table made without ``machines`` knows no machine, so all its budgets are
    hollow and no cost curve is drawn: the points are there to read, but none is set on one hours axis with
    another."""
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
        fig.text(0.5, 0.01, HOLLOW_NOTE, ha="center", va="bottom", fontsize=6)
```

bằng

```python
        fig.text(0.5, 0.01, note, ha="center", va="bottom", fontsize=6)
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
def budget_figure(table: pd.DataFrame, out: Path) -> list[Path]:
    """One figure per stream group (``quality_cost_figure``): tail ARI against elapsed hours, a line per arm through
    the budgets comparable with the protocol's own, a hollow marker for each other budget."""
```

bằng

```python
def budget_figure(table: pd.DataFrame, out: Path, reference: str | None = None) -> list[Path]:
    """One figure per stream group (``quality_cost_figure``): tail ARI against elapsed hours, a line per arm through
    the budgets comparable with the reference budget (``reference_budget``), a hollow marker for each other
    budget."""
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    paths = []
    for group, g in table.dropna(subset=["ari"]).groupby("group", sort=True):
        fig = quality_cost_figure(g, group)
```

bằng

```python
    ref = table[table["budget"] == reference_budget(table, reference)]
    note = (hollow_note(f"E{ref['e_size'].iloc[0]}C{ref['e_test'].iloc[0]}") if len(ref)
            else HOLLOW_NOTE if reference is None else hollow_note(reference))
    paths = []
    for group, g in table.dropna(subset=["ari"]).groupby("group", sort=True):
        fig = quality_cost_figure(g, group, note)
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    return pd.DataFrame(rows, columns=VARIANT_PAIR_COLS)


def variant_tables(base: pd.DataFrame, variant: pd.DataFrame, differs_in: str, metric: str = METRIC,
```

bằng

```python
    return pd.DataFrame(rows, columns=VARIANT_PAIR_COLS)


#: The level of the Student interval over the source blocks (``_block_means``).
BLOCK_LEVEL = 0.95


def _block_means(cells: pd.DataFrame, values: list[str], groups) -> list[dict]:
    """Per stream group of ``groups`` (``all``: every block) that has a cell: ``cells`` holds one row per (algo,
    fold) cell with its ``group``, its source ``block`` and ``values``, ``delta`` among them. In a source block each
    algorithm's cells are averaged first, then the algorithms, then the blocks, so that an algorithm that ran more
    streams of a block weighs no more; ``n_blocks``, ``n_cells``, the means of ``values``, the Student interval of
    ``delta`` over the blocks at ``BLOCK_LEVEL`` (``t_low``, ``t_high``; NaN with one block) and the blocks above
    and below 0."""
    per_algo = cells.groupby(["group", "block", "algo"], sort=True)[values].mean()
    blocks = per_algo.groupby(["group", "block"], sort=True)[values].mean().reset_index()
    out = []
    for group in groups:
        bs = blocks if group == "all" else blocks[blocks["group"] == group]
        if bs.empty:
            continue
        _, low, high = I.t_interval(bs["delta"].tolist(), BLOCK_LEVEL)
        out.append({"group": group, "n_blocks": int(len(bs)),
                    "n_cells": int(len(cells if group == "all" else cells[cells["group"] == group])),
                    **{v: float(bs[v].mean()) for v in values}, "t_low": low, "t_high": high,
                    "n_blocks_above_0": int((bs["delta"] > 0).sum()), "n_blocks_below_0": int((bs["delta"] < 0).sum())})
    return out


def variant_tables(base: pd.DataFrame, variant: pd.DataFrame, differs_in: str, metric: str = METRIC,
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
        per_algo = ca.groupby(["group", "block", "algo"], sort=True)[values].mean()
        blocks = per_algo.groupby(["group", "block"], sort=True)[values].mean().reset_index()
        for group in [*C.STREAM_GROUPS, "all"]:
            bs = blocks if group == "all" else blocks[blocks["group"] == group]
            if bs.empty:
                continue
            _, low, high = I.t_interval(bs["delta"].tolist())
            groups.append({"arm": arm, "group": group, "n_blocks": int(len(bs)),
                           "n_cells": int(len(ca if group == "all" else ca[ca["group"] == group])),
                           "base": float(bs["base"].mean()), "variant": float(bs["variant"].mean()),
                           "delta": float(bs["delta"].mean()), "t_low": low, "t_high": high,
                           "n_blocks_above_0": int((bs["delta"] > 0).sum()), "n_blocks_below_0": int((bs["delta"] < 0).sum())})
```

bằng

```python
        groups += [{"arm": arm, **g} for g in _block_means(ca, values, [*C.STREAM_GROUPS, "all"])]
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    sp.add_argument("--out", type=Path, required=True, help="where the table and figures go")
    sp = sub.add_parser("freeze")
```

bằng

```python
    sp.add_argument("--out", type=Path, required=True, help="where the table and figures go")
    sp.add_argument("--reference", metavar="NAME",
                    help="the budget of --dirs the others are set against (default: the one with the protocol's "
                         "E and C)")
    sp.add_argument("--margin", type=float, help="the margin of against_protocol, in tail ARI (without it the two "
                                                 "margin columns are empty)")
    sp = sub.add_parser("freeze")
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
        table = budget_table({name: latest_runs(Path(d)) for name, d in dirs.items()},
                             machines={name: machine_of(Path(d)) for name, d in dirs.items()})
        rep = a.out / C.REPORT_DIR.name / "readings_v2" / "budgets"
        rep.mkdir(parents=True, exist_ok=True)
        _save(a.out, "budgets", {"quality_cost": table}, [
            "Tail ARI against elapsed hours under each ensemble budget (E members, C challengers), per arm and "
            "stream group; the figures are `quality_cost_<group>.png` beside this file and draw every budget: a "
            "budget not comparable with the protocol's own, or not known to be, with a hollow marker and on no "
            "line.", "", machine_note(table)])
        budget_figure(table, rep)
```

bằng

```python
        if a.reference is not None and a.reference not in dirs:        # before anything is written
            raise SystemExit(f"--reference {a.reference}: not a budget of --dirs ({', '.join(dirs)})")
        runs = {name: latest_runs(Path(d)) for name, d in dirs.items()}
        table = budget_table(runs, machines={name: machine_of(Path(d)) for name, d in dirs.items()},
                             reference=a.reference)
        against = against_protocol(runs, table, reference_budget(table, a.reference), a.margin)
        rep = a.out / C.REPORT_DIR.name / "readings_v2" / "budgets"
        rep.mkdir(parents=True, exist_ok=True)
        own = "the protocol's own" if a.reference is None else f"the reference budget {a.reference}"
        _save(a.out, "budgets", {"quality_cost": table, "against_protocol": against}, [
            "Tail ARI against elapsed hours under each ensemble budget (E members, C challengers), per arm and "
            "stream group; the figures are `quality_cost_<group>.png` beside this file and draw every budget: a "
            f"budget not comparable with {own}, or not known to be, with a hollow marker and on no line.", "",
            machine_note(table, a.reference), "", against_note(table, a.reference, a.margin)])
        budget_figure(table, rep, a.reference)
```

- [ ] **Step 4: Các phép kiểm cũ đổi theo**

Trong `tests/test_v2_campaign_files.py`, thay

```python
    """The (20, 10) budget is not run: its jobs are e3_mechanism_v2's on the three budget arms, under the same
    protocol. Should either campaign change, this fails before the reading pairs runs that differ."""
    e3 = K.load_config(DIR / "e3_mechanism_v2.json")
    base = runall.merge(K.load_config(DIR / "budgets_v2.json"),
                        {"protocol": dict(V.EC_GRID[B.BASE_BUDGET])})
    assert {k: v for k, v in base["protocol"].items()} == e3["protocol"]
    assert set(base["arms"]) == set(RV.BUDGET_ARMS) <= set(e3["arms"])
    sub = {**e3, "arms": [a for a in e3["arms"] if a in RV.BUDGET_ARMS]}
    assert _inventory(base) == _inventory(sub)
```

bằng

```python
    """The (20, 10) budget is not run: its jobs are e3_mechanism_v2's on every arm a budget runs (the file's three
    everywhere, the two kept sets at the budgets that run them), under the same protocol. Should either campaign
    change, this fails before the reading pairs runs that differ."""
    e3 = K.load_config(DIR / "e3_mechanism_v2.json")
    steps = {s["name"]: s for s in runall.load_plan(DIR / "v2_all.json")["steps"]}
    for tag in (B.RUN_BUDGETS[0], *B.KEPT_SET_BUDGETS):
        stage = runall.merge(K.load_config(DIR / "budgets_v2.json"), steps[f"budgets_v2 {tag}"]["override"])
        base = runall.merge(stage, {"protocol": dict(V.EC_GRID[B.BASE_BUDGET])})
        assert base["protocol"] == e3["protocol"], tag
        assert set(base["arms"]) <= set(RV.BUDGET_ARMS) <= set(e3["arms"]), tag
        sub = {**e3, "arms": [a for a in e3["arms"] if a in base["arms"]]}
        assert _inventory(base) == _inventory(sub), tag
    assert len(base["arms"]) == len(RV.BUDGET_ARMS) == 5                    # the last one: a budget of five arms
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
        "preflight e8 contrasts", "preflight fidelity_v2_birch_global5 beside full_v2",
```

bằng

```python
        "preflight e8 contrasts", "preflight quality against cost",
        "preflight fidelity_v2_birch_global5 beside full_v2",
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert names.index(post["name"]) > names.index("full_v2 runs")
    assert len(plan["steps"]) == 89
```

bằng

```python
    assert names.index(post["name"]) > names.index("full_v2 runs")
    assert len(plan["steps"]) == 90
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    plan = runall.load_plan(DIR / "v2_all.json")
    assert len(plan["steps"]) == 89
```

bằng

```python
    plan = runall.load_plan(DIR / "v2_all.json")
    assert len(plan["steps"]) == 90
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert [s["phase"] for s in plan["steps"]] == (["prelock"] * 34 + ["probe"] * 4  # counted here, not derived
```

bằng

```python
    assert [s["phase"] for s in plan["steps"]] == (["prelock"] * 35 + ["probe"] * 4  # counted here, not derived
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert len(plan["steps"]) == 89 and plan["steps"][-1]["name"] == "release"
    assert Counter(s["phase"] for s in plan["steps"]) == {"prelock": 34, "probe": 4, "run": 51}
```

bằng

```python
    assert len(plan["steps"]) == 90 and plan["steps"][-1]["name"] == "release"
    assert Counter(s["phase"] for s in plan["steps"]) == {"prelock": 35, "probe": 4, "run": 51}
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    covers = ("the factor covers what the measurement does not hold: the streams, arms, tuner seeds and pinned "
              "settings it did not run, and the load of a full machine")
```

bằng

```python
    covers = ("the factor covers what the measurement does not hold: the streams, arms, tuner seeds, pinned settings "
              "and fixed sampling schedules it did not run, and the load of a full machine")
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    long_covers = covers.replace("did not run,", f"did not run (the pins {names(pinned)}),")
```

bằng

```python
    # the campaigns that fix the sampling schedule, the probe running the protocol's rule
    fixed = [f"{c['protocol']['lam']} of {n}" for n, c in camps.items() if c["protocol"].get("lam") is not None]
    assert fixed == ["0.05 of lam_v2"] and probe["protocol"]["lam"] is None
    long_covers = covers.replace("did not run,",
                                 f"did not run (the pins {names(pinned)}; the fixed lam {names(fixed)}),")
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    # the campaigns that pin a setting are the fidelity variants; without them the note names no pinned setting
    unpinned = {n: c for n, c in camps.items() if not c["protocol"].get("pins")}
    assert set(camps) - set(unpinned) == {v for v, (_, setting) in B.VARIANT_CAMPAIGNS.items() if setting == "pins"}
    assert "the streams, arms and tuner seeds it did not run, and the load of a full machine, since" in note(unpinned)
    assert "pin" not in note(unpinned)
    # a pin the probe's own protocol carries is one it ran
    pinning = {**camps, "timeout_probe_v2": {**probe, "protocol": {**probe["protocol"],
                                                                   "pins": ["BIRCH.n_macro_clusters=20"]}}}
    assert ("the streams, arms, tuner seeds and pinned settings it did not run (the pins BIRCH.n_macro_clusters=5 of "
            "fidelity_v2_birch_global5 and HPStreamStableLabels.n_samples_init=2000 of fidelity_v2_hpstream_init2000), "
            "and the load of a full machine, since") in note(pinning)
```

bằng

```python
    # the campaigns that pin a setting are the fidelity variants; without them the note names no pinned setting,
    # and without lam_v2 too no fixed sampling schedule
    unpinned = {n: c for n, c in camps.items() if not c["protocol"].get("pins")}
    assert set(camps) - set(unpinned) == {v for v, (_, setting) in B.VARIANT_CAMPAIGNS.items() if setting == "pins"}
    assert ("the streams, arms, tuner seeds and fixed sampling schedules it did not run (the fixed lam 0.05 of "
            "lam_v2), and the load of a full machine, since") in note(unpinned)
    assert "pin" not in note(unpinned)
    bare = {n: c for n, c in unpinned.items() if c["protocol"].get("lam") is None}
    assert set(unpinned) - set(bare) == {"lam_v2"}
    assert "the streams, arms and tuner seeds it did not run, and the load of a full machine, since" in note(bare)
    assert "fixed lam" not in note(bare) and "pin" not in note(bare)
    # a pin the probe's own protocol carries is one it ran, and so is a lam it runs under
    pinning = {**camps, "timeout_probe_v2": {**probe, "protocol": {**probe["protocol"],
                                                                   "pins": ["BIRCH.n_macro_clusters=20"]}}}
    assert ("the streams, arms, tuner seeds, pinned settings and fixed sampling schedules it did not run (the pins "
            "BIRCH.n_macro_clusters=5 of fidelity_v2_birch_global5 and HPStreamStableLabels.n_samples_init=2000 of "
            "fidelity_v2_hpstream_init2000; the fixed lam 0.05 of lam_v2), and the load of a full machine, "
            "since") in note(pinning)
    lam_run = {**camps, "timeout_probe_v2": {**probe, "protocol": {**probe["protocol"], "lam": B.LAM_FIXED}}}
    assert "fixed" not in note(lam_run) and "tuner seeds and pinned settings it did not run (the pins" in note(lam_run)
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
        f"measurement does not hold: the streams, arms, tuner seeds and pinned settings it did not run ({pins}), and "
```

bằng

```python
        f"measurement does not hold: the streams, arms, tuner seeds, pinned settings and fixed sampling schedules it "
        f"did not run ({pins}; the fixed lam 0.05 of lam_v2), and "
```

Trong `tests/test_v2_readings.py`, thay

```python
                             ("frozen_ensemble", 0.9), ("portfolio_renewal", 0.9), ("random_after_prefix", 0.9))]
    t = RV.budget_table({"ec20_10": _budget_runs(rows)})
    assert sorted(t["arm"]) == sorted(RV.BUDGET_ARMS) and t["hours_total"].tolist() == [1.0, 1.0, 1.0]
```

bằng

```python
                             ("frozen_ensemble", 0.45), ("portfolio_renewal", 0.35), ("frozen_reinit", 0.9),
                             ("random_after_prefix", 0.9))]
    t = RV.budget_table({"ec20_10": _budget_runs(rows)})
    # the two kept sets are read; the renewal of the one frozen model and the random draws after the prefix are not
    assert sorted(t["arm"]) == sorted(RV.BUDGET_ARMS) and t["hours_total"].tolist() == [1.0] * 5
    assert not {"frozen_reinit", "random_after_prefix"} & set(t["arm"]) and len(RV.BUDGET_ARMS) == 5
    assert t.set_index("arm").loc["portfolio_renewal", "ari"] == pytest.approx(0.35)
```

- [ ] **Step 5: Sinh lại các file campaign**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: `budgets_v2.json` đổi ở lời mô tả; `v2_all.json` đổi (90 bước); các file khác không đổi.

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_campaign_files.py tests/test_v2_readings.py tests/test_v2_runall.py tests/test_v2_release.py tests/test_budget_matched.py tests/test_mechanism_branches.py`
Expected: mọi test PASS (262 test trên bản dựng thử).

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): the two kept-set arms at two small budgets, and each budget and arm set against the protocol's continued tuning`


---

### Task 5: Hai biến thể cùng danh tính được đọc cạnh thiết kế gốc của chúng

**Files:**
- Modify: `conf_pipeline/campaigns/build_v2.py`
- Modify: `conf_pipeline/readings_v2.py`
- Sinh lại: các file JSON dưới `conf_pipeline/campaigns/` (không sửa tay)
- Test: `tests/test_v2_campaign_files.py`
- Test: `tests/test_v2_readings.py`

**Vì sao.** `e8_factorial` chạy hai luồng `k_drift_same_ids` và `mixed_drift_same_ids`: cùng các điểm với `k_drift` và `mixed_drift`, nhưng một cụm giữ nguyên nhãn qua thay đổi. Docstring của bộ sinh dữ liệu nói chúng có để làm gì: đọc một kết quả trên cả hai bản thì biết bao nhiêu phần của nó phụ thuộc vào cách gán nhãn. Tới nay không phép đọc nào đọc cả hai bản: `readings_v2 factors` đọc riêng từng biến thể, còn thiết kế gốc chạy trong một campaign khác, `e3_mechanism_v2`. Hai campaign chạy cùng các thuật toán, cùng seed 101 đến 110 (tức cùng các bản sinh), dưới hai giao thức bằng nhau ở mọi khoá, và cùng có hai thủ tục `confstream` và `frozen_prefix`. Vậy mỗi lần chạy của biến thể có một lần chạy của thiết kế gốc chỉ khác ở nhãn của luồng. Lượt rà lại của kế hoạch 4b chỉ ra điều này và tác giả đã được báo; task này thêm phép đọc đó, như một phép đọc độ nhạy nằm ngoài các họ so sánh đã khai báo.

**Điều task này làm.**

- Lệnh con mới `readings_v2 same-identity --variants THƯ_MỤC --designs THƯ_MỤC [--metric M] [--strict]`, ghi vào `<thư mục biến thể>/report/readings_v2/same_identity/`:
  - `pairs`: từng lần chạy của biến thể cạnh lần chạy của thiết kế gốc có cùng thuật toán, thủ tục, seed và seed mô hình. Việc ghép dùng lại cách ghép của bộ đọc biến thể (`variant_pairs`), với trường được phép khác nhau là mã băm của luồng. Mỗi cặp có thêm cột `same_predictions`: hai lần chạy có cho cùng dự đoán ở từng cửa sổ hay không, đọc từ mã băm dự đoán trong `windows.jsonl`.
  - `by_arm`: theo từng biến thể và thủ tục, hiệu trung bình (biến thể trừ thiết kế gốc) kèm khoảng tin cậy trên các bản sinh, số cặp, và số cặp cho cùng dự đoán.
  - `gains`: theo từng biến thể, mức tăng của tune liên tục so với tune đoạn đầu trên biến thể, trên thiết kế gốc, và hiệu ghép cặp của hai mức tăng.
  - Biến thể cài đặt được ghép và liệt kê, nhưng để ra ngoài các trung bình. Các lần chạy `default` của biến thể không được đọc, vì `e3_mechanism_v2` không chạy thủ tục đó; lời ghi chú nêu tên thủ tục này.
  - `--strict`: thoát với mã 1 khi không cặp nào đọc được hoặc có cặp khác nhau ở một trường giao thức khác; các bảng được ghi trước.
- Bước mới của pha `run`: `same-identity variants beside e3_mechanism_v2`, sau `factor effects` và trước `e8 contrasts`, không chặn, đọc cả hai thư mục.
- Bản thu nhỏ của `e8_factorial` có thêm `k_drift_same_ids` trong nhóm ba thủ tục (432 job, trước là 378), vì bản thu nhỏ của `e3_mechanism_v2` có `k_drift`. Bước chạy thử mới, có chặn, đứng sau `preflight e8 contrasts`: `preflight same-identity variants beside e3_mechanism_v2`.
- Câu của phép đọc `factors` về các biến thể cùng danh tính nói đúng nơi chúng được đọc cạnh thiết kế gốc.
- Ba bảng của phép đọc `factors` được ghi kèm dòng tiêu đề cả khi rỗng. Trước đây một bảng rỗng được ghi thành một dòng trống mà `pandas.read_csv` không mở được; thư mục của `lam_v2` là một thư mục như vậy.

Trên hai bản thu nhỏ thật, cả 36 cặp đều đọc được, và cả 36 cặp cho cùng dự đoán ở mọi cửa sổ: các thuật toán và tiêu chí chọn của giao thức không nhìn nhãn, nên hiệu giữa hai bản là của riêng cách gán nhãn. Điều này chưa được kiểm ở độ dài đầy đủ và chưa được kiểm trên `mixed_drift`; phép đọc thật sẽ đếm lại trên từng cặp.

Kế hoạch chạy đi từ 90 lên 92 bước (36 `prelock`, 4 `probe`, 52 `run`).

**Interfaces:**
- Consumes: `readings_v2.variant_pairs`, `VARIANT_PROTOCOL` (Task 2); `same_identity_design` (kế hoạch 4b).
- Produces: lệnh con `same-identity` của `readings_v2`; hai bước mới; bản thu nhỏ của `e8_factorial` có năm luồng.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_campaign_files.py`

```python
# --- the same-identity variants of e8_factorial beside their designs in e3_mechanism_v2 (plan 5, task 5) ------------

def test_every_same_identity_run_of_e8_under_an_arm_e3_runs_has_its_design_twin_in_e3_under_the_same_protocol():
    from conf_pipeline import run as R

    e8, e3 = (K.load_config(DIR / f"{n}.json") for n in ("e8_factorial", "e3_mechanism_v2"))
    assert e8["protocol"] == e3["protocol"]

    def planned(c):
        out = {}
        for g in c["groups"]:
            args = R.build_parser().parse_args(K.run_argv(c, g, Path(c["out_dir"]), 1, dry_run=True))
            with contextlib.redirect_stdout(io.StringIO()):
                out.update({K.job_key(j): j for j in R.plan_jobs(args)[0]})
        return out

    mine, theirs = planned(e8), planned(e3)
    variants = {k: j for k, j in mine.items() if RV.same_identity_design(j["fold"]) is not None}
    read = {k: j for k, j in variants.items() if j["arm"] in e3["arms"]}
    # both variants under the arms both campaigns run, every algorithm and realisation; e3 runs no default arm
    assert {j["fold"] for j in read.values()} == {"k_drift_same_ids", "mixed_drift_same_ids"}
    assert sorted({j["arm"] for j in read.values()}) == ["confstream", "frozen_prefix"]
    assert {j["arm"] for j in variants.values()} - {j["arm"] for j in read.values()} == {"default"}
    assert len(read) == 2 * 2 * len(B.ALGOS) * len(B.SYNTH_SEEDS) == 360
    # a job is what the child reads (run_one): its design's twin differs in the stream and the paths of its logs alone
    paths = {"member_log", "lifecycle_log", "shadow_log", "prediction_log"}
    for key, job in read.items():
        twin = theirs[K.job_key({**job, "fold": RV.same_identity_design(job["fold"])})]
        assert {k for k in {*job, *twin} - paths if job.get(k) != twin.get(k)} == {"fold"}, key
    # what the description says of it
    assert ("readings_v2 same-identity reads each variant beside its design (k_drift and mixed_drift), which "
            "e3_mechanism_v2 runs on the same realisations under the same protocol: run by run, on the arms a variant "
            "and its design both run (confstream and frozen_prefix).") in e8["description"]


def test_the_same_identity_reading_follows_e8s_runs_and_is_tried_on_the_two_miniatures_with_the_real_steps_arguments():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    e3, e8 = f"{B.OUT}/e3_mechanism_v2", f"{B.OUT}/e8_factorial"
    real = steps["same-identity variants beside e3_mechanism_v2"]
    assert real == {"name": "same-identity variants beside e3_mechanism_v2", "module": "conf_pipeline.readings_v2",
                    "blocking": False, "args": ["same-identity", "--variants", e8, "--designs", e3, "--strict"],
                    "reads": [e3, e8], "phase": "run"}
    # after the last campaign it reads, among the readings of the factorial, before the declared one
    at = names.index("e8_factorial runs")
    assert names[at + 1:at + 4] == ["factor effects", real["name"], "e8 contrasts"]
    assert names.index("e3_mechanism_v2 runs") < at
    # its trial, blocking, after e8's miniature (and e3's): the real step's arguments with the miniatures' dirs
    trial = steps["preflight same-identity variants beside e3_mechanism_v2"]
    mini = {e3: f"{B.OUT}/_preflight/e3_mechanism_v2", e8: f"{B.OUT}/_preflight/e8_factorial"}
    assert "blocking" not in trial and trial["phase"] == "prelock" and trial["module"] == real["module"]
    assert trial["args"] == [mini.get(a, a) for a in real["args"]]
    assert trial["reads"] == [mini[d] for d in real["reads"]]
    assert names.index("preflight e8 contrasts") + 1 == names.index(trial["name"])
    assert names.index("preflight e3_mechanism_v2 runs") < names.index("preflight e8_factorial runs") \
        < names.index(trial["name"]) < names.index("full_v2 runs")
    # one function builds both
    assert real == {**B.same_identity_step(), "phase": "run"}
    assert trial == {**B.same_identity_step(f"{B.OUT}/_preflight"), "phase": "prelock"}


def test_the_e8_miniature_runs_a_same_identity_variant_whose_design_e3s_miniature_runs_under_the_three_arms():
    from benchmark.datasets.synthetic.param_drift import E8_SAME_ID_SCENARIOS

    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    e8, e3 = (K.load_config(runall.step_config(plan, steps[f"preflight {n} runs"]))
              for n in ("e8_factorial", "e3_mechanism_v2"))
    with contextlib.redirect_stdout(io.StringIO()):
        inv, e3_inv = (K.inventory(c, Path(c["out_dir"])) for c in (e8, e3))
    assert (inv["n_runnable"], inv["n_skipped"]) == (378 + 9 * 2 * 3, 0) == (432, 0)
    held = [f for f in e8["folds"] if RV.same_identity_design(f) is not None]
    assert held == ["k_drift_same_ids"] and RV.same_identity_design(held[0]) in e3["folds"]
    # the first variant of the campaign's group with arms of its own whose design e3's miniature runs
    own = next(g for g in K.load_config(DIR / "e8_factorial.json")["groups"] if "arms" in g)
    assert held[0] == next(f for f in own["folds"]
                           if f in E8_SAME_ID_SCENARIOS and RV.same_identity_design(f) in e3["folds"])
    (group,) = [g for g in e8["groups"] if held[0] in g["folds"]]
    assert group["name"] == "preflight_own_arms" and group["arms"] == B.E8_BASE_ARMS
    # every run of it under an arm e3's miniature runs has its design's twin there, under one protocol
    assert e8["protocol"] == e3["protocol"]
    runs = [j for j in inv["jobs"] if j["fold"] == held[0] and j["arm"] in e3["arms"]]
    assert len(runs) == 9 * 2 * 2
    assert {K.job_key({**j, "fold": RV.same_identity_design(j["fold"])}) for j in runs} <= {
        K.job_key(j) for j in e3_inv["jobs"]}
```

Thêm vào cuối `tests/test_v2_readings.py`

```python
# --- the same-identity variants beside their designs (plan 5, task 5) ----------------------------------------------

def _pwin(fold, arm, seed, hashes, algo="BIRCH", model_seed=None):
    """The window rows of one run: ``hashes`` holds (pred_sha, lag_pred_sha) of windows 1, 2, ..."""
    return [{"kind": "window", "algo": algo, "fold": fold, "arm": arm, "seed": seed, "model_seed": model_seed,
             "window": w, "pred_sha": p, "lag_pred_sha": q} for w, (p, q) in enumerate(hashes, start=1)]


def _same_id_dirs(tmp_path, variant_rows, design_rows, variant_windows=(), design_windows=(), name="e8_factorial"):
    """A dir of same-identity variants (``name``) and a dir of their designs, with these run and window rows."""
    import json

    dirs = []
    for d, rows, windows in ((tmp_path / name, variant_rows, variant_windows),
                             (tmp_path / "e3_mechanism_v2", design_rows, design_windows)):
        d.mkdir(exist_ok=True)
        (d / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        (d / "windows.jsonl").write_text("".join(json.dumps(w) + "\n" for w in windows), encoding="utf-8")
        dirs.append(d)
    return dirs


def test_a_same_identity_variant_run_pairs_with_its_designs_run_and_is_meant_to_differ_in_the_streams_digest():
    v, d, nan = "k_drift_same_ids", "k_drift", float("nan")
    designs = pd.DataFrame([*(_vrun(arm, s, x, fold=d) for arm, x in (("confstream", 0.50), ("frozen_prefix", 0.40))
                              for s in (101, 102, 104)),
                            _vrun("confstream", 101, 0.90, fold="scale_drift"),     # another stream
                            _vrun("frozen_reinit", 101, 0.30, fold=d)])            # an arm no variant run has
    variants = pd.DataFrame([_vrun("confstream", 101, 0.70, fold=v), _vrun("confstream", 102, 0.65, fold=v),
                             _vrun("frozen_prefix", 101, 0.45, fold=v, h=500),       # another window length
                             _vrun("frozen_prefix", 102, 0.40, fold=v, stream_sha256=f"sha-{d}"),  # the design's
                             _vrun("confstream", 104, nan, fold=v),                   # no reading
                             _vrun("confstream", 103, 0.10, fold=v),                  # no design run on seed 103
                             _vrun("default", None, 0.20, fold=v),                    # no design run of the arm
                             _vrun("confstream", 101, 0.80, fold="stationary_k4")])   # not a same-identity variant
    p = RV.same_identity_pairs(designs, variants)
    assert list(p.columns) == RV.SAME_ID_PAIR_COLS
    assert p[["fold", "variant_of"]].drop_duplicates().values.tolist() == [[v, d]]
    # the digests differ on an ok pair: the field the variant reader is told the two runs differ in
    assert p.set_index(["arm", "seed"])["status"].to_dict() == {
        ("confstream", 101): "ok", ("confstream", 102): "ok", ("frozen_prefix", 101): "protocol differs: h",
        ("frozen_prefix", 102): "same setting", ("confstream", 104): "no reading", ("confstream", 103): RV.NO_DESIGN}
    ok = p[p["status"] == "ok"]
    assert ok["delta"].tolist() == pytest.approx([0.20, 0.15]) and ok["design"].tolist() == pytest.approx([0.50, 0.50])
    alone = p[p["status"] == RV.NO_DESIGN].iloc[0]
    assert alone["variant"] == pytest.approx(0.10) and pd.isna(alone["design"]) and pd.isna(alone["delta"])
    # the arms read are named: the default arm's run then has no design run beside it
    named = RV.same_identity_pairs(designs, variants, arms=["confstream", "default"])
    assert set(named["arm"]) == {"confstream", "default"}
    assert named.loc[named["arm"] == "default", "status"].tolist() == [RV.NO_DESIGN]
    # no design run at all, no variant at all: every column, no row of the second
    assert set(RV.same_identity_pairs(designs.iloc[0:0], variants, arms=["confstream"])["status"]) == {RV.NO_DESIGN}
    assert RV.same_identity_pairs(designs.iloc[0:0], variants).empty         # by default the arms the designs hold
    none = RV.same_identity_pairs(designs, variants[variants["fold"] != v])
    assert none.empty and list(none.columns) == RV.SAME_ID_PAIR_COLS


def test_two_runs_made_the_same_predictions_when_they_have_the_same_windows_and_the_same_hashes_on_each():
    v, d = "k_drift_same_ids", "k_drift"
    designs = pd.DataFrame([_vrun("confstream", s, 0.5, fold=d) for s in (101, 102, 103, 104)])
    variants = pd.DataFrame([_vrun("confstream", s, 0.6, fold=v) for s in (101, 102, 103, 104, 105)])
    pairs = RV.same_identity_pairs(designs, variants)
    same = [("a1", None), ("a2", "a1"), ("a3", "a2")]
    vw = pd.DataFrame([*(w for s in (101, 102, 103) for w in _pwin(v, "confstream", s, same)),
                       *_pwin(v, "confstream", 104, same[:2])])
    dw = pd.DataFrame([*_pwin(d, "confstream", 101, same),
                       *_pwin(d, "confstream", 102, [*same[:2], ("a3", "b2")]),   # the lagged member parts on window 3
                       *_pwin(d, "confstream", 103, [(None, None)] * 3),         # a log without the hash
                       *_pwin(d, "confstream", 104, same)])                       # a window the variant run lacks
    t = RV.same_predictions(pairs, vw, dw)
    assert list(t.columns) == [*RV.SAME_ID_PAIR_COLS, *RV.PREDICTION_COLS]
    t = t.set_index("seed")
    assert t["same_predictions"].to_dict() == {101: True, 102: False, 103: None, 104: False, 105: None}
    first = {k: None if pd.isna(x) else int(x) for k, x in t["first_differing_window"].items()}
    assert first == {101: None, 102: 3, 103: None, 104: 3, 105: None}
    assert t["n_windows"].to_dict() == {101: 3, 102: 3, 103: 3, 104: 2, 105: 0}
    # the latest row of a window counts, and a run's rows are told apart by its model seed
    again = pd.concat([vw, pd.DataFrame(_pwin(v, "confstream", 102, [*same[:2], ("a3", "b2")]))], ignore_index=True)
    assert RV.same_predictions(pairs, again, dw).set_index("seed").loc[102, "same_predictions"] is True
    other = pd.DataFrame(_pwin(v, "confstream", 101, same, model_seed=201))
    assert RV.same_predictions(pairs, other, dw).set_index("seed").loc[101, "same_predictions"] is None


def test_the_same_identity_tables_average_each_algorithm_then_the_algorithms_within_a_realisation():
    v, d = "k_drift_same_ids", "k_drift"
    design, variant = [], []
    # (algo, arm, seed, model seed): variant reading; every design reading is 0.50 online and 0.40 frozen
    values = {("BIRCH", "confstream", 101, None): 0.60, ("BIRCH", "confstream", 102, None): 0.70,
              ("DBSTREAM", "confstream", 101, None): 0.50, ("DBSTREAM", "confstream", 102, None): 0.60,
              ("BIRCH", "frozen_prefix", 101, 201): 0.40, ("BIRCH", "frozen_prefix", 101, 202): 0.20,
              ("BIRCH", "frozen_prefix", 102, None): 0.30, ("DBSTREAM", "frozen_prefix", 101, None): 0.40,
              ("DBSTREAM", "frozen_prefix", 102, None): 0.40,
              **{("DenStreamPatchedFast", arm, s, None): 0.95 for arm in ("confstream", "frozen_prefix")
                 for s in (101, 102)}}
    for (algo, arm, seed, ms), x in values.items():
        design.append(_vrun(arm, seed, 0.50 if arm == "confstream" else 0.40, fold=d, algo=algo, model_seed=ms))
        variant.append(_vrun(arm, seed, x, fold=v, algo=algo, model_seed=ms))
    # a third realisation whose pair differs in another field: in no mean
    design.append(_vrun("confstream", 103, 0.50, fold=d, algo="DBSTREAM"))
    variant.append(_vrun("confstream", 103, 0.90, fold=v, algo="DBSTREAM", h=500))
    pairs = RV.same_identity_pairs(pd.DataFrame(design), pd.DataFrame(variant))
    same = [("a1", None), ("a2", "a1")]
    vw = pd.DataFrame([*_pwin(v, "confstream", 101, same), *_pwin(v, "confstream", 102, same)])
    dw = pd.DataFrame([*_pwin(d, "confstream", 101, same), *_pwin(d, "confstream", 102, [same[0], ("b2", "a1")])])
    t = RV.same_identity_tables(RV.same_predictions(pairs, vw, dw), n_boot=500)
    assert list(t) == ["pairs", "by_arm", "gains"]
    assert list(t["by_arm"].columns) == RV.SAME_ID_ARM_COLS and list(t["gains"].columns) == RV.SAME_ID_GAIN_COLS
    assert set(t["pairs"]["algo"]) == {"BIRCH", "DBSTREAM", "DenStreamPatchedFast"}     # listed, in no mean
    arm = t["by_arm"].set_index("arm")
    assert set(arm["fold"]) == {v} and set(arm["variant_of"]) == {d}
    on = arm.loc["confstream"]
    # per realisation over the two algorithms: 101 (0.10 + 0.00) / 2, 102 (0.20 + 0.10) / 2
    assert (on["delta"], on["variant"], on["design"], on["se"]) == pytest.approx((0.10, 0.60, 0.50, 0.05))
    assert 0.05 - 1e-9 <= on["low"] < on["high"] <= 0.15 + 1e-9
    assert (on["n_realisations"], on["n_pairs"]) == (2, 4)
    assert (on["n_same_predictions"], on["n_other_predictions"], on["n_not_logged"]) == (1, 1, 2)
    # BIRCH's two model seeds on 101 are one cell (-0.10), not two beside DBSTREAM's: pooled, 101 would read -0.0667
    fr = arm.loc["frozen_prefix"]
    assert (fr["delta"], fr["se"]) == pytest.approx((-0.05, 0.0)) and (fr["n_realisations"], fr["n_pairs"]) == (2, 5)
    (g,) = t["gains"].to_dict("records")
    # online minus frozen per (algorithm, realisation): variant 0.30 0.40 0.10 0.20, design 0.10 everywhere
    assert (g["fold"], g["variant_of"], g["n_realisations"], g["n_cells"]) == (v, d, 2, 4)
    assert (g["gain_variant"], g["gain_design"], g["delta"], g["se"]) == pytest.approx((0.25, 0.10, 0.15, 0.05))
    assert 0.10 - 1e-9 <= g["low"] < g["high"] <= 0.20 + 1e-9
    # a cell with an ok pair under one arm alone is in no gain: realisation 102 has no frozen-prefix pair
    one = RV.same_identity_pairs(
        pd.DataFrame([_vrun(arm, s, 0.5, fold=d) for arm in ("confstream", "frozen_prefix") for s in (101, 102)]),
        pd.DataFrame([_vrun("confstream", 101, 0.7, fold=v), _vrun("frozen_prefix", 101, 0.5, fold=v),
                      _vrun("confstream", 102, 0.9, fold=v)]))
    (g,) = RV.same_identity_tables(RV.same_predictions(one, vw.iloc[0:0], dw.iloc[0:0]), n_boot=100)["gains"].to_dict(
        "records")
    assert (g["n_cells"], g["n_realisations"]) == (1, 1) and g["gain_variant"] == pytest.approx(0.2)
    # with no ok pair: the columns, no row
    empty = RV.same_identity_tables(RV.same_predictions(pairs.iloc[0:0], vw, dw))
    assert empty["by_arm"].empty and list(empty["by_arm"].columns) == RV.SAME_ID_ARM_COLS
    assert empty["gains"].empty and list(empty["gains"].columns) == RV.SAME_ID_GAIN_COLS


def test_the_same_identity_command_writes_three_tables_beside_the_variants_and_strict_refuses_an_unreadable_pairing(
        tmp_path):
    v, d = "k_drift_same_ids", "k_drift"
    same = [("a1", None), ("a2", "a1")]
    rows_v, rows_d, win_v, win_d = [], [], [], []
    for algo in ("BIRCH", "DenStreamPatchedFast"):
        for arm in ("confstream", "frozen_prefix"):
            rows_v.append(_vrun(arm, 101, 0.6, fold=v, algo=algo))
            rows_d.append(_vrun(arm, 101, 0.5, fold=d, algo=algo))
            win_v += _pwin(v, arm, 101, same, algo=algo)
            win_d += _pwin(d, arm, 101, same if arm == "confstream" else [same[0], ("b2", "a1")], algo=algo)
    rows_v.append(_vrun("default", 101, 0.3, fold=v))                       # e3 runs no default arm
    rows_d.append(_vrun("frozen_reinit", 101, 0.3, fold=d))
    variants, designs = _same_id_dirs(tmp_path, rows_v, rows_d, win_v, win_d)
    RV.main(["same-identity", "--variants", str(variants), "--designs", str(designs), "--strict"])
    rep = variants / "report" / "readings_v2" / "same_identity"
    assert {p.name for p in rep.iterdir()} == {"pairs.csv", "by_arm.csv", "gains.csv", "same_identity.md"}
    assert not (designs / "report").exists()
    pairs = pd.read_csv(rep / "pairs.csv")
    assert list(pairs.columns) == [*RV.SAME_ID_PAIR_COLS, *RV.PREDICTION_COLS] and len(pairs) == 4
    assert pairs["same_predictions"].tolist() == [True, False, True, False]
    assert pd.read_csv(rep / "by_arm.csv")["delta"].tolist() == pytest.approx([0.1, 0.1])
    md = (rep / "same_identity.md").read_text(encoding="utf-8")
    for words in ("a sensitivity reading, outside the declared families",
                  "what differs is whether a cluster keeps its label across a change",
                  "the design run of the same algorithm, arm, seed and model seed",
                  "every field of `VARIANT_PROTOCOL` but the stream's digest (`stream_sha256`",
                  "The variant runs under default, which", "`same_predictions`: whether the two runs made the same "
                  "predictions window by window",
                  "Of the 4 pairs with both runs, 2 made the same predictions, 2 did not",
                  "The two tables leave out the implementation variants `DenStreamPatchedFast`"):
        assert words in md, words
    # a pair that differs in another protocol field beside an ok one: written first, then refused
    other = tmp_path / "other"
    _same_id_dirs(tmp_path, [_vrun("confstream", 101, 0.6, fold=v), _vrun("frozen_prefix", 101, 0.6, fold=v, h=500)],
                  rows_d, name="other")
    with pytest.raises(SystemExit, match="1 ok pairs, 1 pairs that differ in another protocol field"):
        RV.main(["same-identity", "--variants", str(other), "--designs", str(designs), "--strict"])
    assert (other / "report" / "readings_v2" / "same_identity" / "pairs.csv").exists()
    RV.main(["same-identity", "--variants", str(other), "--designs", str(designs)])      # not strict: it reads
    # a dir without a same-identity variant: under --strict no pair is ok; without, tables that read back empty
    bare = tmp_path / "bare"
    _same_id_dirs(tmp_path, [_vrun("confstream", 101, 0.6, fold="stationary_k4")], rows_d, name="bare")
    with pytest.raises(SystemExit, match="0 ok pairs"):
        RV.main(["same-identity", "--variants", str(bare), "--designs", str(designs), "--strict"])
    for table, cols in (("pairs", [*RV.SAME_ID_PAIR_COLS, *RV.PREDICTION_COLS]), ("by_arm", RV.SAME_ID_ARM_COLS),
                        ("gains", RV.SAME_ID_GAIN_COLS)):
        back = pd.read_csv(bare / "report" / "readings_v2" / "same_identity" / f"{table}.csv")
        assert back.empty and list(back.columns) == cols, table
    with pytest.raises(SystemExit, match="has no runs.jsonl"):
        RV.main(["same-identity", "--variants", str(tmp_path / "typo"), "--designs", str(designs)])
    assert not (tmp_path / "typo").exists()


def test_the_same_identity_command_runs_as_a_module(tmp_path):
    import subprocess
    import sys

    variants, designs = _same_id_dirs(tmp_path, [_vrun("confstream", 101, 0.6, fold="k_drift_same_ids")],
                                      [_vrun("confstream", 101, 0.5, fold="k_drift")])
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_v2", "same-identity", "--variants",
                           str(variants), "--designs", str(designs), "--strict"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert pd.read_csv(variants / "report" / "readings_v2" / "same_identity" / "pairs.csv")["status"].tolist() == ["ok"]


def test_every_table_of_the_factors_reading_reads_back_with_its_columns_on_a_dir_without_one_kind_of_stream(tmp_path):
    import json

    def factors(name, folds):
        rows = [{"kind": "run", "algo": "DenStream", "fold": f, "seed": seed, "arm": arm, "status": "ok",
                 "model_seed": None, "config_id": None, RV.METRIC: 0.6 if arm == "confstream" else 0.5,
                 "n_switches": 1} for f in folds for seed in (101, 102) for arm in ("confstream", "frozen_prefix")]
        out = tmp_path / name
        out.mkdir()
        (out / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        RV.main(["factors", "--out-dir", str(out)])
        return {t: pd.read_csv(out / "report" / "readings_v2" / "factors" / f"{t}.csv")
                for t in ("effects", "stationary", "same_identity")}

    every = factors("every", ["fd_abrupt_scale_noise_late", "stationary_k4", "k_drift_same_ids"])
    assert all(len(t) for t in every.values())
    # a dir of factorial streams alone (as lam_v2's), and one of a control alone: each table its columns, no row
    for name, folds, empty in (("late", ["fd_abrupt_scale_noise_late"], {"stationary", "same_identity"}),
                               ("control", ["stationary_k4"], {"effects", "same_identity"})):
        read = factors(name, folds)
        for t, df in read.items():
            assert list(df.columns) == list(every[t].columns), (name, t)
            assert df.empty == (t in empty), (name, t)
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_readings.py tests/test_v2_campaign_files.py tests/test_v2_runall.py tests/test_v2_release.py tests/test_conf_followup.py`
Expected: các test vừa thêm FAIL vì mã chưa có (test nào chỉ ghim một hành vi vốn đã đúng thì PASS ngay: ghi lại tên chúng trong báo cáo); các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    # variants (readings_v2 factors)
```

bằng

```python
    # variants (readings_v2 factors), each variant also beside its design, which e3_mechanism_v2 runs (readings_v2
    # same-identity)
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    mechanism = e8_mechanism_folds()
    out["e8_factorial"] = _campaign(
```

bằng

```python
    mechanism = e8_mechanism_folds()
    from benchmark.datasets.synthetic.param_drift import E8_SAME_ID_SCENARIOS

    # the designs of e8_factorial's same-identity variants, which e3_mechanism_v2 runs, and the arms a variant (a
    # stream of the group that runs the base arms alone) and its design both run
    designs = [C._VARIANT_OF[f] for f in e8_folds() if f in E8_SAME_ID_SCENARIOS]
    both = [a for a in E8_BASE_ARMS if a in E3_ARMS]
    out["e8_factorial"] = _campaign(
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        "stream by stream on the six stationary controls and the two same-identity variants, a variant without its "
        "design (k_drift or mixed_drift, which this campaign does not run).",
```

bằng

```python
        "stream by stream on the six stationary controls and the two same-identity variants, each variant on its own. "
        f"readings_v2 same-identity reads each variant beside its design ({' and '.join(designs)}), which "
        "e3_mechanism_v2 runs on the same realisations under the same protocol: run by run, on the arms a variant and "
        f"its design both run ({' and '.join(both)}).",
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
#: mechanism miniature on all three and computes the interval over two blocks of one stream group.
```

bằng

```python
#: mechanism miniature on all three and computes the interval over two blocks of one stream group. e8_factorial's
#: miniature runs a same-identity variant whose design is one of them (``preflight_override``), so that the trial of
#: the reading of the variants beside their designs has pairs.
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        # order: the first stream of the group that runs arms of its own, with those arms, then the streams above with
        # every arm, a group that adds arms to the run manifest the first one wrote
        own = next(g for g in cfg["groups"] if "arms" in g)
        group = {k: v for k, v in over["groups"][0].items() if k != "name"}
        over["folds"] = [*folds, own["folds"][0]]
        over["groups"] = [{"name": "preflight_own_arms", **group, "folds": own["folds"][:1], "arms": list(own["arms"])},
```

bằng

```python
        # order: the first stream of the group that runs arms of its own and the first same-identity variant of that
        # group whose design e3_mechanism_v2's miniature runs (so that the trial of the reading beside the designs
        # has pairs), with those arms, then the streams above with every arm, a group that adds arms to the run
        # manifest the first one wrote
        from benchmark.datasets.synthetic.param_drift import E8_SAME_ID_SCENARIOS

        own = next(g for g in cfg["groups"] if "arms" in g)
        designs = preflight_override("e3_mechanism_v2", campaigns()["e3_mechanism_v2"])["folds"]
        variant = next(f for f in own["folds"] if f in E8_SAME_ID_SCENARIOS and C._VARIANT_OF[f] in designs)
        group = {k: v for k, v in over["groups"][0].items() if k != "name"}
        over["folds"] = [*folds, own["folds"][0], variant]
        over["groups"] = [{"name": "preflight_own_arms", **group, "folds": [own["folds"][0], variant],
                           "arms": list(own["arms"])},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            **({} if trial else {"blocking": False}), "args": ["factors", "--out-dir", d], "reads": [d]}


def budget_name(protocol: dict) -> str:
```

bằng

```python
            **({} if trial else {"blocking": False}), "args": ["factors", "--out-dir", d], "reads": [d]}


def same_identity_step(root: str = OUT) -> dict:
    """``readings_v2 same-identity`` on the dirs under ``root``: each same-identity variant of e8_factorial beside its
    design in e3_mechanism_v2, paired on algorithm, arm, seed and model seed, a sensitivity reading outside the
    declared families. On the campaigns' dirs (``OUT``), a reading of the run phase, not blocking; on their
    miniatures' (``{OUT}/_preflight``), the trial of that reading before the lock, blocking, with the same arguments
    but the dirs."""
    variants, designs, trial = f"{root}/e8_factorial", f"{root}/e3_mechanism_v2", root != OUT
    return {"name": f"{'preflight ' if trial else ''}same-identity variants beside e3_mechanism_v2",
            "module": "conf_pipeline.readings_v2", **({} if trial else {"blocking": False}),
            "args": ["same-identity", "--variants", variants, "--designs", designs, "--strict"],
            "reads": [designs, variants]}


def budget_name(protocol: dict) -> str:
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                          "reads": [f"{OUT}/_preflight/{name}"]})
    # blocking, before the lock: the k-means reference of every real stream under the protocol's h, cap and
```

bằng

```python
                          "reads": [f"{OUT}/_preflight/{name}"]})
        if name == "e8_factorial":
            # blocking: the same-identity variant of this miniature beside its design in e3_mechanism_v2's (made above)
            steps.append(same_identity_step(f"{OUT}/_preflight"))
    # blocking, before the lock: the k-means reference of every real stream under the protocol's h, cap and
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                  "args": ["factors", "--out-dir", e8], "reads": [e8]})
    steps += declared_readings("e8_factorial")
```

bằng

```python
                  "args": ["factors", "--out-dir", e8], "reads": [e8]})
    # each same-identity variant beside its design, which e3_mechanism_v2 ran above on the same realisations
    steps.append(same_identity_step())
    steps += declared_readings("e8_factorial")
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
        --differs-in pins

Each writes CSV tables and a short markdown under ``<out-dir>/report/readings_v2/<name>/`` and reads only
```

bằng

```python
        --differs-in pins
    python -m conf_pipeline.readings_v2 same-identity --variants .../e8_factorial --designs .../e3_mechanism_v2

Each writes CSV tables and a short markdown under ``<out-dir>/report/readings_v2/<name>/`` and reads only
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
  other dir with the same algorithm, stream, arm and seeds.
"""
```

bằng

```python
  other dir with the same algorithm, stream, arm and seeds.
- ``same-identity``: each same-identity variant of one dir beside its design's runs in another, with the same
  algorithm, arm and seeds, and whether the two runs made the same predictions; a sensitivity reading of the
  labelling, outside the declared families.
"""
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def factor_effects(gain: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
```

bằng

```python
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


#: The columns of ``factor_effects`` and of ``_stream_gains``, which a table without a row keeps.
EFFECT_COLS = ["factor", "level", "gain", "low", "high", "se", "n_realisations", "n_streams"]
STREAM_GAIN_COLS = ["fold", "gain", "low", "high", "se", "n_realisations", "online_switches_mean"]


def factor_effects(gain: pd.DataFrame, n_boot: int = 2000) -> pd.DataFrame:
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
                         "se": I.paired_se(per_seed.tolist()), "n_realisations": int(len(per_seed)), "n_streams": int(sub["fold"].nunique())})
    return pd.DataFrame(rows)
```

bằng

```python
                         "se": I.paired_se(per_seed.tolist()), "n_realisations": int(len(per_seed)), "n_streams": int(sub["fold"].nunique())})
    return pd.DataFrame(rows, columns=EFFECT_COLS)
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
                     "online_switches_mean": float(on["n_switches"].mean()) if "n_switches" in on else np.nan})
    return pd.DataFrame(rows)
```

bằng

```python
                     "online_switches_mean": float(on["n_switches"].mean()) if "n_switches" in on else np.nan})
    return pd.DataFrame(rows, columns=STREAM_GAIN_COLS)
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    a variant is read on its own."""
    t = _stream_gains(runs[runs["fold"].map(same_identity_design).notna()], n_boot)
    if len(t):
        t.insert(1, "variant_of", t["fold"].map(same_identity_design))
```

bằng

```python
    a variant is read on its own (``same_identity_tables`` reads it beside its design's runs in another dir)."""
    t = _stream_gains(runs[runs["fold"].map(same_identity_design).notna()], n_boot)
    t.insert(1, "variant_of", t["fold"].map(same_identity_design))
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    return {"groups": pd.DataFrame(groups, columns=VARIANT_GROUP_COLS), "cells": cells, "pairs": pairs, "summary": summary}


def _markdown(df: pd.DataFrame) -> str:
```

bằng

```python
    return {"groups": pd.DataFrame(groups, columns=VARIANT_GROUP_COLS), "cells": cells, "pairs": pairs, "summary": summary}


# --- the same-identity variants beside their designs (sensitivity) ------------------------------------------------

#: The prediction hashes of a window row on which a variant's run and its design's are compared: the incumbent's
#: (``pred_sha``) and the lagged member's (``lag_pred_sha``), whose predictions the lagged reading scores.
PREDICTION_FIELDS = ("pred_sha", "lag_pred_sha")
#: The status of a variant run that no ok design run pairs with.
NO_DESIGN = "no design run"
SAME_ID_PAIR_COLS = ["algo", "fold", "variant_of", "arm", "seed", "model_seed", "variant", "design", "delta", "status"]
PREDICTION_COLS = ["same_predictions", "n_windows", "first_differing_window"]
SAME_ID_ARM_COLS = ["fold", "variant_of", "arm", "variant", "design", "delta", "low", "high", "se", "n_realisations",
                    "n_pairs", "n_same_predictions", "n_other_predictions", "n_not_logged"]
SAME_ID_GAIN_COLS = ["fold", "variant_of", "gain_variant", "gain_design", "delta", "low", "high", "se",
                     "n_realisations", "n_cells"]


def same_identity_pairs(designs: pd.DataFrame, variants: pd.DataFrame, metric: str = METRIC,
                        arms=None) -> pd.DataFrame:
    """Every run of a same-identity variant (``same_identity_design``) among ``variants`` under ``arms`` (by default
    the arms ``designs`` holds), beside the run of its design among ``designs`` with the same algorithm, arm, seed and
    model seed (both ok runs): ``variant_pairs`` on the variant's stream mapped to its design (``variant_of``), with
    ``stream_sha256``, the stream's digest, as the field the two runs differ in (it covers the labels; the points
    are the same). ``status`` is ``variant_pairs``', or ``NO_DESIGN`` for a variant run no design run pairs with;
    ``variant`` and ``design`` are the two readings of ``metric``, ``delta`` = variant - design."""
    if arms is None:
        arms = set(designs["arm"]) if len(designs) else set()
    v = (variants[variants["fold"].map(same_identity_design).notna() & variants["arm"].isin(list(arms))]
         if len(variants) else variants)
    if v.empty:
        return pd.DataFrame(columns=SAME_ID_PAIR_COLS)
    mapped = v.assign(fold=v["fold"].map(same_identity_design))
    key = lambda r: tuple(_setting(r.get(k)) for k in VARIANT_KEY)  # noqa: E731
    found = {key(p): p for p in variant_pairs(designs, mapped, "stream_sha256", metric).to_dict("records")}
    rows = []
    for fold, r in zip(v["fold"], mapped.to_dict("records")):
        p = found.get(key(r))
        read = ({"variant": pd.to_numeric(r.get(metric), errors="coerce"), "design": np.nan, "delta": np.nan,
                 "status": NO_DESIGN} if p is None else
                {"variant": p["variant"], "design": p["base"], "delta": p["delta"], "status": p["status"]})
        rows.append({"algo": r["algo"], "fold": fold, "variant_of": r["fold"], "arm": r["arm"], "seed": r.get("seed"),
                     "model_seed": r.get("model_seed"), **read})
    return pd.DataFrame(rows, columns=SAME_ID_PAIR_COLS)


def prediction_windows(out_dir: Path, folds, arms) -> pd.DataFrame:
    """``VARIANT_KEY``, the window and ``PREDICTION_FIELDS`` of every window row of ``out_dir`` on the streams
    ``folds`` under ``arms``, read line by line (the file is large); a field a row lacks is None."""
    cols = [*VARIANT_KEY, "window", *PREDICTION_FIELDS]
    folds, arms = set(folds), set(arms)
    rows = [{c: r.get(c) for c in cols} for r in C.read_jsonl(Path(out_dir) / "windows.jsonl")
            if r.get("kind") == "window" and r.get("fold") in folds and r.get("arm") in arms]
    return pd.DataFrame(rows, columns=cols)


def same_predictions(pairs: pd.DataFrame, variant_windows: pd.DataFrame, design_windows: pd.DataFrame) -> pd.DataFrame:
    """``pairs`` (``same_identity_pairs``) with ``PREDICTION_COLS``, read on the window rows of the two dirs
    (``prediction_windows``; the latest row of a window counts): ``same_predictions`` True when the variant run and
    its design run have the same windows and, on each, the same ``PREDICTION_FIELDS``, False when they do not, None
    when there is no design run or a run's rows carry no ``pred_sha`` (none logged, or no window row); ``n_windows``,
    the windows both runs have; ``first_differing_window``, the first window only one of them has or on which a hash
    differs."""
    def by_run(w: pd.DataFrame) -> dict:
        out: dict = {}
        for r in w.to_dict("records"):
            out.setdefault(tuple(_setting(r.get(k)) for k in VARIANT_KEY), {})[int(r["window"])] = tuple(
                _setting(r.get(f)) for f in PREDICTION_FIELDS)
        return out

    var, des = by_run(variant_windows), by_run(design_windows)
    logged = lambda run: any(h[0] != "None" for h in run.values())  # noqa: E731
    same, n, first = [], [], []
    for r in pairs.to_dict("records"):
        a = var.get(tuple(_setting(r[k]) for k in ("algo", "fold", "arm", "seed", "model_seed")), {})
        b = des.get(tuple(_setting(r[k]) for k in ("algo", "variant_of", "arm", "seed", "model_seed")), {})
        parted = sorted(w for w in {*a, *b} if a.get(w) != b.get(w))
        known = r["status"] != NO_DESIGN and logged(a) and logged(b)
        same.append(not parted if known else None)
        n.append(len(set(a) & set(b)))
        first.append(parted[0] if known and parted else None)
    # object columns, so that True, False and a window number stay what they are beside None
    return pairs.assign(same_predictions=pd.Series(same, index=pairs.index, dtype=object), n_windows=n,
                        first_differing_window=pd.Series(first, index=pairs.index, dtype=object))


def _prediction_counts(values) -> tuple[int, int, int]:
    """How many of ``values`` (``same_predictions``) are True, how many False and how many neither."""
    values = list(values)
    same, other = sum(v is True for v in values), sum(v is False for v in values)
    return same, other, len(values) - same - other


def same_identity_tables(pairs: pd.DataFrame, n_boot: int = 2000) -> dict[str, pd.DataFrame]:
    """``pairs`` (``same_predictions`` of ``same_identity_pairs``) and its two readings, over the ok pairs with a
    difference, the implementation variants (``_common.IMPL_VARIANTS``) left out. ``by_arm``, per variant and arm: in
    each realisation (seed) each algorithm's pairs averaged, then the algorithms; the means of ``variant``,
    ``design`` and ``delta`` over the realisations, the percentile interval of ``delta`` that redraws them
    (``interval``, as ``same_identity_variants`` reads a stream) and the standard error of that mean (``se``; NaN with
    one); the realisations, the pairs, and the pairs by ``same_predictions``. ``gains``, per variant: online minus
    frozen-prefix on the variant (``gain_variant``) and on the design (``gain_design``) in each (algorithm,
    realisation) cell with an ok pair under both arms, averaged over the algorithms within a realisation, then over
    the realisations; ``delta``, the paired difference of the two gains, with its interval and standard error."""
    ok = pairs[pairs["status"].eq("ok") & pairs["delta"].notna() & ~pairs["algo"].isin(list(C.IMPL_VARIANTS))]
    values = ["variant", "design", "delta"]
    by_arm = []
    for (fold, arm), g in ok.groupby(["fold", "arm"], sort=True):
        per = g.groupby(["seed", "algo"])[values].mean().groupby(level="seed")[values].mean()
        lo, hi = interval(per["delta"], n_boot)
        same, other, unknown = _prediction_counts(g["same_predictions"])
        by_arm.append({"fold": fold, "variant_of": same_identity_design(fold), "arm": arm,
                       **{v: float(per[v].mean()) for v in values}, "low": lo, "high": hi,
                       "se": I.paired_se(per["delta"].tolist()), "n_realisations": int(len(per)),
                       "n_pairs": int(len(g)), "n_same_predictions": same, "n_other_predictions": other,
                       "n_not_logged": unknown})
    gains, both = [], [(v, a) for v in ("variant", "design") for a in (ONLINE, FROZEN)]
    for fold, g in ok[ok["arm"].isin([ONLINE, FROZEN])].groupby("fold", sort=True):
        w = g.groupby(["seed", "algo", "arm"])[["variant", "design"]].mean().unstack("arm")
        w = w[both].dropna() if all(c in w for c in both) else w.iloc[0:0]
        if w.empty:
            continue
        cells = pd.DataFrame({"gain_variant": w[("variant", ONLINE)] - w[("variant", FROZEN)],
                              "gain_design": w[("design", ONLINE)] - w[("design", FROZEN)]})
        cells["delta"] = cells["gain_variant"] - cells["gain_design"]
        per = cells.groupby(level="seed").mean()
        lo, hi = interval(per["delta"], n_boot)
        gains.append({"fold": fold, "variant_of": same_identity_design(fold),
                      **{c: float(per[c].mean()) for c in ("gain_variant", "gain_design", "delta")}, "low": lo,
                      "high": hi, "se": I.paired_se(per["delta"].tolist()), "n_realisations": int(len(per)),
                      "n_cells": int(len(cells))})
    return {"pairs": pairs, "by_arm": pd.DataFrame(by_arm, columns=SAME_ID_ARM_COLS),
            "gains": pd.DataFrame(gains, columns=SAME_ID_GAIN_COLS)}


def same_identity_note(pairs: pd.DataFrame, designs: Path, metric: str, unread: list[str]) -> list[str]:
    """The paragraphs of the ``same-identity`` reading on ``pairs`` (``same_predictions``): what it reads, how the
    pairs are formed, what ``same_predictions`` checks and how many pairs made the same predictions, how the two
    tables average. ``unread``: the arms of the variant runs that the designs dir ``designs`` did not run."""
    known = pairs[pairs["status"] != NO_DESIGN]
    same, other, unknown = _prediction_counts(known["same_predictions"])
    left = sorted(set(pairs["algo"]) & set(C.IMPL_VARIANTS))
    return [
        f"Each same-identity variant of this dir (`param_drift.E8_SAME_ID_SCENARIOS`) beside its design (`variant_of`) "
        f"in `{designs}`, on `{metric}`; `delta` = the variant minus the design. A variant is its design's points, "
        "realisation by realisation; what differs is whether a cluster keeps its label across a change (a component "
        "that persists keeps its class id in the variant and is given a new one in the design). The reading says how "
        "much of a result hangs on that labelling: a sensitivity reading, outside the declared families.",
        "Pairs: each variant run with the design run of the same algorithm, arm, seed and model seed "
        "(`variant_pairs`, the variant's stream mapped to its design). The two runs must agree on every field of "
        "`VARIANT_PROTOCOL` but the stream's digest (`stream_sha256`, which covers the labels): a pair that differs in "
        "another field, whose two digests are the same (`same setting`) or that lacks a reading is listed in `pairs` "
        "with its status and is in no mean, as is a variant run with no ok design run beside it (`no design run`)."
        + (f" The variant runs under {', '.join(unread)}, which `{designs}` did not run, are not read." if unread
           else ""),
        "`same_predictions`: whether the two runs made the same predictions window by window: the same windows and, "
        "on each, the same hash of the incumbent's predictions (`pred_sha`) and of the lagged member's "
        "(`lag_pred_sha`, the predictions the lagged reading scores); empty when a run's window rows carry no hash. "
        "The algorithms never see a label and the selection signal is label-free, so the two runs are expected to make "
        "the same predictions; where they do, `delta` is the labelling's alone. "
        f"Of the {len(known)} pairs with both runs, {same} made the same predictions, {other} did not "
        f"(`first_differing_window`: the first window where the two part) and {unknown} are not logged.",
        "`by_arm`: per variant and arm, over the ok pairs: in each realisation (seed) each algorithm's pairs averaged, "
        "then the algorithms; then the mean over the realisations, with the percentile interval that redraws them (as "
        "`factors` reads its `same_identity` table) and the standard error of that mean (`se`). `gains`: per variant, "
        f"online minus frozen-prefix (`{ONLINE}` - `{FROZEN}`) on the variant and on the design, in the (algorithm, "
        "realisation) cells with an ok pair under both arms, averaged as above, and the paired difference of the two "
        "gains (`delta`), with its interval and standard error. Descriptive: no test is declared on this reading."
        + (f" The two tables leave out the implementation variants {', '.join(f'`{v}`' for v in left)} "
           "(`_common.IMPL_VARIANTS`): each is read against the River class it re-implements, never beside the "
           "protocol algorithms; `pairs` lists them." if left else "")]


def _markdown(df: pd.DataFrame) -> str:
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
                    help="exit 1 when no pair is ok or a pair differs in another protocol field")
    a = ap.parse_args(argv)
```

bằng

```python
                    help="exit 1 when no pair is ok or a pair differs in another protocol field")
    sp = sub.add_parser("same-identity")
    sp.add_argument("--variants", type=Path, required=True, help="the out dir that ran the same-identity variants")
    sp.add_argument("--designs", type=Path, required=True, help="the out dir that ran their designs")
    sp.add_argument("--metric", default=METRIC, help="the run-row reading that is compared")
    sp.add_argument("--strict", action="store_true",
                    help="exit 1 when no pair is ok or a pair differs in another protocol field")
    a = ap.parse_args(argv)
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
                             f"another protocol field, {int(s['n_no_reading'])} without a reading (see pairs.csv)")
    else:
```

bằng

```python
                             f"another protocol field, {int(s['n_no_reading'])} without a reading (see pairs.csv)")
    elif a.command == "same-identity":
        for d in (a.variants, a.designs):           # before anything is written: a mistyped dir makes no report
            if not (Path(d) / "runs.jsonl").exists():
                raise SystemExit(f"{d} has no runs.jsonl: there is nothing to pair")
        designs, variants = ok_runs(a.designs), ok_runs(a.variants)
        for d, runs in ((a.designs, designs), (a.variants, variants)):
            if a.metric not in runs:
                raise SystemExit(f"--metric {a.metric}: no ok run of {d} carries it")
        attempted = run_rows(a.designs)
        arms = set(attempted["arm"]) if "arm" in attempted else set()
        pairs = same_identity_pairs(designs, variants, a.metric, arms)
        windows = [prediction_windows(d, pairs[c], pairs["arm"]) for d, c in ((a.variants, "fold"),
                                                                              (a.designs, "variant_of"))]
        tables = same_identity_tables(same_predictions(pairs, *windows))
        unread = sorted({arm for f, arm in zip(variants["fold"], variants["arm"])
                         if same_identity_design(f) is not None} - arms)
        rep = _save(a.variants, "same_identity" if a.metric == METRIC else f"same_identity_{a.metric}", tables,
                    same_identity_note(tables["pairs"], a.designs, a.metric, unread))
        status = pairs["status"].astype(str)
        n_ok, n_differ = int((status == "ok").sum()), int(status.str.startswith("protocol differs").sum())
        if a.strict and (n_ok == 0 or n_differ > 0):
            C.relabel_reports([rep], a.variants, a.designs)
            raise SystemExit(f"{rep}: {n_ok} ok pairs, {n_differ} pairs that differ in another protocol field, "
                             f"{int((status == 'no reading').sum())} without a reading, "
                             f"{int((status == NO_DESIGN).sum())} variant runs without a design run (see pairs.csv)")
    else:
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
            "same-identity variant is read on its own, never beside its design, which e8_factorial does not run. "
```

bằng

```python
            "same-identity variant is read here on its own, not beside its design: `readings_v2 same-identity` reads "
            "it beside its design's runs in another dir (in the run plan, e3_mechanism_v2's). "
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
            "budgets": lambda: [d.split("=", 1)[1] for d in a.dirs], "variant": lambda: [a.base, a.variant],
            "freeze": lambda: [a.online, *[d.split("=", 1)[1] for d in a.dirs]]}[a.command]()
```

bằng

```python
            "budgets": lambda: [d.split("=", 1)[1] for d in a.dirs], "variant": lambda: [a.base, a.variant],
            "same-identity": lambda: [a.variants, a.designs],
            "freeze": lambda: [a.online, *[d.split("=", 1)[1] for d in a.dirs]]}[a.command]()
```

- [ ] **Step 4: Các phép kiểm cũ đổi theo**

Trong `tests/test_v2_campaign_files.py`, thay

```python
        "preflight e8 contrasts", "preflight quality against cost",
```

bằng

```python
        "preflight e8 contrasts", "preflight same-identity variants beside e3_mechanism_v2",
        "preflight quality against cost",
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert names.index(post["name"]) > names.index("full_v2 runs")
    assert len(plan["steps"]) == 90
```

bằng

```python
    assert names.index(post["name"]) > names.index("full_v2 runs")
    assert len(plan["steps"]) == 92
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    plan = runall.load_plan(DIR / "v2_all.json")
    assert len(plan["steps"]) == 90
```

bằng

```python
    plan = runall.load_plan(DIR / "v2_all.json")
    assert len(plan["steps"]) == 92
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert [s["phase"] for s in plan["steps"]] == (["prelock"] * 35 + ["probe"] * 4  # counted here, not derived
                                                   + ["run"] * 51)
```

bằng

```python
    assert [s["phase"] for s in plan["steps"]] == (["prelock"] * 36 + ["probe"] * 4  # counted here, not derived
                                                   + ["run"] * 52)
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert names[at + 1:at + 3] == ["factor effects", "e8 contrasts"]            # the two readings of the factorial
```

bằng

```python
    assert names[at + 1:at + 4] == ["factor effects", "same-identity variants beside e3_mechanism_v2",
                                    "e8 contrasts"]                             # the readings of the factorial
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    # the interval over blocks is computed; and one stream of the group that runs the base arms alone
```

bằng

```python
    # the interval over blocks is computed; and two streams of the group that runs the base arms alone (its first,
    # and a same-identity variant)
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert cfg["folds"][3:] == own["folds"][:1] and cfg["folds"][3] not in mech
```

bằng

```python
    assert cfg["folds"][3:4] == own["folds"][:1] and cfg["folds"][3] not in mech
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
        {(f, a) for f in held for a in cfg["arms"]} | {(cfg["folds"][3], a) for a in B.E8_BASE_ARMS})
    assert len(cfg["arms"]) == 6 and inv["n_runnable"] == 9 * 2 * (3 * 6 + 1 * 3) == 378
```

bằng

```python
        {(f, a) for f in held for a in cfg["arms"]} | {(f, a) for f in cfg["folds"][3:] for a in B.E8_BASE_ARMS})
    assert len(cfg["arms"]) == 6 and inv["n_runnable"] == 9 * 2 * (3 * 6 + 2 * 3) == 432
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert len(plan["steps"]) == 90 and plan["steps"][-1]["name"] == "release"
    assert Counter(s["phase"] for s in plan["steps"]) == {"prelock": 35, "probe": 4, "run": 51}
```

bằng

```python
    assert len(plan["steps"]) == 92 and plan["steps"][-1]["name"] == "release"
    assert Counter(s["phase"] for s in plan["steps"]) == {"prelock": 36, "probe": 4, "run": 52}
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert names.index("preflight budgets_v2 runs") + 1 == names.index(trial["name"]) == 19
```

bằng

```python
    assert names.index("preflight budgets_v2 runs") + 1 == names.index(trial["name"]) == 20
```

Trong `tests/test_v2_readings.py`, thay

```python
    assert "## same_identity" in md and "never beside its design" in md
```

bằng

```python
    assert "## same_identity" in md and "`readings_v2 same-identity` reads it beside its design's runs" in md
```

- [ ] **Step 5: Sinh lại các file campaign**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: `e8_factorial.json` đổi ở lời mô tả; `v2_all.json` đổi (92 bước); các file khác không đổi.

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_readings.py tests/test_v2_campaign_files.py tests/test_v2_runall.py tests/test_v2_release.py tests/test_conf_followup.py`
Expected: mọi test PASS (283 test trên bản dựng thử).

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): the same-identity variants of e8 read against their designs in e3, pair by pair`


---

### Task 6: Phép kiểm chung đoạn đầu thành một phép kiểm thật, chạy cả trên `e8_factorial`; bước chạy thử cho các phép đọc chưa có

**Files:**
- Modify: `conf_pipeline/followup.py`
- Modify: `conf_pipeline/report.py`
- Modify: `conf_pipeline/campaigns/build_v2.py`
- Sinh lại: các file JSON dưới `conf_pipeline/campaigns/` (không sửa tay)
- Test: `tests/test_conf_followup.py`
- Test: `tests/test_v2_campaign_files.py`

**Vì sao.** Các thủ tục cơ chế không rẽ nhánh từ một trạng thái đã lưu: mỗi thủ tục chạy lại đoạn đầu, và các so sánh tách "online trừ frozen prefix" qua chúng chỉ đúng khi các thủ tục thật sự là cùng một lần chạy tới hết cửa sổ dừng. `followup prefix-identity` kiểm điều đó trên log, và kế hoạch chạy gọi nó trên `e3_mechanism_v2`. Có bốn chỗ thiếu. Một: từ kế hoạch 4b, `e8_factorial` chạy các thủ tục nhánh trên mười luồng và đọc các so sánh nhánh ở đó, mà không gì kiểm đoạn đầu trên `e8_factorial`. Hai: phép đọc không có tiêu chí đạt hay không đạt; nó thoát với mã 0 dù bảng của nó nói gì, kể cả bảng rỗng. Ba: phép đọc này, `readings_v2 factors` của `e8_factorial`, và phép đọc ngân sách (trước Task 4) chưa từng được thử trên bản thu nhỏ trước khi khoá. Bốn, tìm ra trong lúc dựng thử: phép đọc nạp mọi dòng log thành viên của cả thư mục (suy từ lần chạy cũ: khoảng 37 GB trên `e3_mechanism_v2` và 78 GB trên `e8_factorial`), và một mô hình bị lỗi ở bất kỳ đâu trong một lần chạy, kể cả sau cửa sổ dừng, làm cặp của nó thành "not logged".

**Điều task này làm.**

- `followup prefix-identity --strict`: sau khi ghi các bảng, lệnh thoát với mã 1 và in một dòng nói lý do khi không cặp nào được so, khi một cặp không trùng nhau tới hết cửa sổ dừng, khi một cặp không có log thành viên, hoặc khi một cặp chỉ so được theo cách yếu hơn vì một dòng có dự đoán mà không mang mã băm. Không có `--strict` thì không gì đổi.
- Một cặp được xét trên các cửa sổ tới hết cửa sổ dừng. Một mô hình bị lỗi (dòng log có trường `error`) không có dự đoán và không có mã băm; nó khớp khi chính mô hình đó cũng lỗi ở cùng cửa sổ bên kia, và là một chỗ lệch khi chỉ một bên lỗi. "not logged" chỉ còn nghĩa là một dòng có dự đoán mà thiếu mã băm.
- Phép đọc chỉ mở log của các thủ tục được ghép, mỗi log một lần, và chỉ tới cửa sổ dừng muộn nhất của nhánh. Trên lần chạy cũ đủ độ dài của `e3_mechanism` (1 440 job, 5,9 GB log), đỉnh bộ nhớ giảm từ 6,3 GB xuống 0,3 GB và các bảng giữ nguyên từng byte; ước cho hai thư mục đủ cỡ của v2 là khoảng 1,1 GB và 2,3 GB.
- `e3 prefix identity` nhận `--strict` (vẫn không chặn). Bước mới `e8 prefix identity` đứng ngay sau `e8_factorial runs` (không chặn).
- Ba bước chạy thử mới, có chặn, dựng bằng cùng hàm với bước thật: `preflight e3 prefix identity`, `preflight factor effects`, `preflight e8 prefix identity`.
- Một test làm lộ những phép đọc chưa có bước chạy thử: mọi bước lệnh của pha `run` thuộc một module đọc (`release.READER_MODULES`) hoặc có bước chạy thử ở pha `prelock`, hoặc có tên trong MỘT danh sách kèm lý do. Danh sách hôm nay có mười ba tên (các phép đọc và báo cáo của `full_v2` trừ những phép đã có bước chạy thử, `three scalings`, `criterion choice`, `freeze points`); chúng là việc của kế hoạch 7.

Trên hai bản thu nhỏ thật: 810 trên 810 cặp của `e3_mechanism_v2` và 576 trên 576 cặp của `e8_factorial` trùng nhau tới hết cửa sổ dừng, mọi cặp đều có mã băm.

Kế hoạch chạy đi từ 92 lên 96 bước (39 `prelock`, 4 `probe`, 53 `run`).

**Interfaces:**
- Consumes: bản thu nhỏ của `e8_factorial` sau Task 5 (có `k_drift_same_ids`); `lam_factors_step` của Task 3 làm mẫu cho hàm dựng bước.
- Produces: cờ `--strict` của `followup prefix-identity`; bốn bước mới; danh sách các phép đọc chưa có bước chạy thử trong `tests/test_v2_campaign_files.py`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_conf_followup.py`

```python
def _arms_dir(root: Path, layout=None, part=None, unlogged=None, missing=None, errored=()) -> Path:
    """DenStream on each stream of ``layout`` (default: k_drift under three arms, scale_drift under six, as
    e8_factorial's two groups run them) with two tuner seeds; every arm but default and confstream frozen after window
    3, every member log the same two members with the same predictions through window 3 (other ones after it in a
    frozen arm). ``part``, ``unlogged``, ``missing``: the (fold, seed, arm) of a run whose member 1 predicts otherwise
    on window 2, whose member log carries no ``pred_sha``, or which has no member log; ``errored``: (fold, seed, arm,
    window) on which member 1 of that run raised (no prediction, so no ``pred_sha``), as run.py logs it."""
    three = ("default", "confstream", "frozen_prefix")
    layout = layout or {"k_drift": three, "scale_drift": (*three, "frozen_ensemble", "portfolio_renewal",
                                                          "random_after_prefix")}
    runs, wins = [], []
    for fold, arms in layout.items():
        for seed in (1, 2):
            for arm in arms:
                frozen, run = arm not in ("default", "confstream"), (fold, seed, arm)
                runs.append(_run("DenStream", fold, arm, seed, freeze_after_window=3 if frozen else None,
                                 frozen_at_window=3 if frozen else None, tail_from=5))
                wins += [_win("DenStream", fold, arm, seed, w, 0.5) for w in range(1, 7)]
                if arm == "default" or run == missing:
                    continue
                other = lambda w, mid: (run == part and (w, mid) == (2, 1)) or (frozen and w > 3)  # noqa: E731
                raised = lambda w, mid: mid == 1 and (*run, w) in errored  # noqa: E731
                sha = lambda w, mid: (None if run == unlogged or raised(w, mid)  # noqa: E731
                                      else f"s{w}{mid}{'x' if other(w, mid) else ''}")
                error = {"error": "ValueError: boom", "feasible": False, "feasible_reason": "error", "score": -1.0}
                _write(root / "members" / f"DenStream__{fold}__seed{seed}__{arm}.jsonl",
                       [_mem("DenStream", fold, arm, seed, w, mid, pred_sha=sha(w, mid),
                             **(error if raised(w, mid) else {}))
                        for w in range(1, 7) for mid in (0, 1)])
    _write(root / "runs.jsonl", runs)
    _write(root / "windows.jsonl", wins)
    return root


def _strict(out: Path, capsys, strict: bool = True):
    """``prefix-identity`` through its command line: the exit code (0 when it returns) and the last line printed."""
    capsys.readouterr()
    try:
        F.main(["prefix-identity", "--out-dir", str(out), "--workers", "1", *(["--strict"] if strict else [])])
        code = 0
    except SystemExit as e:
        code = e.code
    lines = capsys.readouterr().out.splitlines()
    return code, lines[-1] if lines else ""


def test_prefix_identity_pairs_each_branch_from_the_arms_it_ran_and_strict_passes_when_every_pair_is_certified(
        tmp_path, capsys):
    from itertools import combinations

    out = _arms_dir(tmp_path)
    assert _strict(out, capsys) == (0, "prefix identity: 22 of 22 pairs identical through the freeze by pred_sha")
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    pairs = lambda fold: sorted(zip(t.loc[t["fold"] == fold, "arm_a"], t.loc[t["fold"] == fold, "arm_b"]))  # noqa: E731
    # per branch, the online arm against every arm of that branch that froze, and those with each other; the
    # default arm in neither: one pair on the stream of three arms, 4 + 6 on the stream of six, per tuner seed
    assert pairs("k_drift") == [("confstream", "frozen_prefix")] * 2
    frozen = ["frozen_ensemble", "frozen_prefix", "portfolio_renewal", "random_after_prefix"]
    assert pairs("scale_drift") == sorted([*[("confstream", a) for a in frozen], *combinations(frozen, 2)] * 2)
    assert set(t["sha_status"]) == {"logged"} and t["identical_through_freeze"].all() and set(t["freeze"]) == {3}


def test_prefix_identity_strict_fails_after_writing_its_tables_when_a_pair_parts_before_the_freeze(tmp_path, capsys):
    out = _arms_dir(tmp_path, part=("scale_drift", 2, "portfolio_renewal"))
    rep = out / "report" / "followup" / "prefix-identity"
    assert _strict(out, capsys) == (1, "prefix identity: 18 of 22 pairs identical through the freeze by pred_sha; "
                                       "4 logged and not identical")
    t = pd.read_csv(rep / "prefix.csv")
    bad = t[t["identical_through_freeze"] != True]  # noqa: E712
    assert sorted(zip(bad["arm_a"], bad["arm_b"])) == [
        ("confstream", "portfolio_renewal"), ("frozen_ensemble", "portfolio_renewal"),
        ("frozen_prefix", "portfolio_renewal"), ("portfolio_renewal", "random_after_prefix")]
    assert set(bad["seed_key"]) == {2} and set(bad["sha_first_divergent"]) == {2}
    assert {p.name for p in rep.iterdir()} == {"prefix.csv", "summary.csv", "lag_pred_sha.csv", "prefix-identity.md"}
    # without --strict the same dir is read as it always was: exit 0
    assert _strict(out, capsys, strict=False)[0] == 0


def test_prefix_identity_strict_fails_on_a_pair_compared_by_its_readings_only_or_not_compared(tmp_path, capsys):
    out = _arms_dir(tmp_path / "a", unlogged=("k_drift", 1, "frozen_prefix"))
    assert _strict(out, capsys) == (1, "prefix identity: 21 of 22 pairs identical through the freeze by pred_sha; "
                                       "1 not logged (compared by the logged readings only)")
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    assert t["readings_first_divergent"].isna().all()       # the readings agree: the weaker test alone would pass
    out = _arms_dir(tmp_path / "b", missing=("scale_drift", 1, "confstream"))
    assert _strict(out, capsys) == (1, "prefix identity: 18 of 22 pairs identical through the freeze by pred_sha; "
                                       "4 no member log (not compared)")
    assert _strict(out, capsys, strict=False)[0] == 0


def test_prefix_identity_strict_fails_when_nothing_was_compared(tmp_path, capsys):
    out = _arms_dir(tmp_path, layout={"k_drift": ("default", "confstream")})        # no arm that froze
    assert _strict(out, capsys) == (1, "prefix identity: nothing was compared: no pair of branches")
    rep = out / "report" / "followup" / "prefix-identity"
    assert pd.read_csv(rep / "prefix.csv").empty and (rep / "prefix-identity.md").is_file()
    assert _strict(out, capsys, strict=False)[0] == 0
    out = _arms_dir(tmp_path / "b")
    (out / "members").rename(out / "members.aside")                         # arms that froze, and no member log
    assert _strict(out, capsys) == (1, "prefix identity: nothing was compared: no pair of branches")


def test_prefix_identity_strict_exits_1_through_its_command_line(tmp_path):
    import os
    import subprocess
    import sys

    out = _arms_dir(tmp_path, part=("k_drift", 1, "frozen_prefix"))
    proc = subprocess.run([sys.executable, "-m", "conf_pipeline.followup", "prefix-identity", "--out-dir", str(out),
                           "--workers", "1", "--strict"], cwd=Path(F.__file__).resolve().parent.parent,
                          capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "0"})
    assert proc.returncode == 1, proc.stderr
    lines = proc.stdout.splitlines()
    assert lines[-1] == ("prefix identity: 21 of 22 pairs identical through the freeze by pred_sha; "
                         "1 logged and not identical")
    assert str(out / "report" / "followup" / "prefix-identity" / "prefix.csv") in lines[:-1]   # written before


def test_a_member_that_raised_matches_the_same_member_raising_in_the_other_branch_and_no_row_after_the_freeze_counts(
        tmp_path, capsys):
    # member 1 raised on window 2 in every tuned arm of one branch (before the freeze, on both sides of each pair),
    # and after the freeze in one frozen arm only
    every = ("confstream", "frozen_prefix", "frozen_ensemble", "portfolio_renewal", "random_after_prefix")
    out = _arms_dir(tmp_path, errored=[*(("scale_drift", 1, arm, 2) for arm in every),
                                       ("k_drift", 2, "frozen_prefix", 5)])
    # and a member that predicted after the freeze without its hash
    path = out / "members" / "DenStream__scale_drift__seed2__frozen_ensemble.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    _write(path, [{**r, "pred_sha": None} if r["window"] == 6 else r for r in rows])
    assert _strict(out, capsys) == (0, "prefix identity: 22 of 22 pairs identical through the freeze by pred_sha")
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    assert set(t["sha_status"]) == {"logged"} and t["identical_through_freeze"].all()
    assert t["readings_first_divergent"].isna().all() and set(t["sha_identical_windows"]) == {3}
    # the same table from the dir's whole member frame, the rows after the freeze in it, as post-freeze reads it
    whole = F.prefix_table(F.load_members(out, workers=1), F._window_rows(out), F._ok_runs(out, protocol=False))
    assert whole.to_csv(index=False) == (out / "report" / "followup" / "prefix-identity" / "prefix.csv").read_text()


def test_a_member_that_raised_before_the_freeze_in_one_branch_only_parts_the_pair(tmp_path, capsys):
    out = _arms_dir(tmp_path, errored=[("k_drift", 2, "frozen_prefix", 2)])
    assert _strict(out, capsys) == (1, "prefix identity: 21 of 22 pairs identical through the freeze by pred_sha; "
                                       "1 logged and not identical")
    t = pd.read_csv(out / "report" / "followup" / "prefix-identity" / "prefix.csv")
    bad = t[t["identical_through_freeze"] != True]  # noqa: E712
    assert list(zip(bad["fold"], bad["seed_key"], bad["arm_a"], bad["arm_b"])) == [
        ("k_drift", 2, "confstream", "frozen_prefix")]
    assert bad["sha_status"].tolist() == ["logged"] and bad["sha_first_divergent"].tolist() == [2]
    assert bad["readings_first_divergent"].tolist() == [2]


def test_prefix_identity_reads_the_member_rows_through_the_freeze_of_the_arms_it_pairs_and_no_other(
        tmp_path, capsys, monkeypatch):
    six = ("default", "confstream", "frozen_prefix", "frozen_ensemble", "portfolio_renewal", "random_after_prefix")
    out = _arms_dir(tmp_path, layout={"k_drift": ("default", "confstream", "frozen_prefix", "frozen_prefix_matched"),
                                      "scale_drift": six}, part=("scale_drift", 2, "frozen_prefix"),
                    unlogged=("k_drift", 1, "frozen_prefix"), errored=[("scale_drift", 1, "frozen_ensemble", 2)])
    _write(out / "members" / "DenStream__k_drift__seed1__default.jsonl",
           [_mem("DenStream", "k_drift", "default", 1, w, 0, pred_sha=f"d{w}") for w in range(1, 7)])
    # one arm frozen a window later than the others of its branch: its pair with the online arm reads window 4
    later = lambda r: (r["fold"], r["seed"], r["arm"]) == ("scale_drift", 1, "random_after_prefix")  # noqa: E731
    runs = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    _write(out / "runs.jsonl",
           [{**r, "freeze_after_window": 4, "frozen_at_window": 4} if later(r) else r for r in runs])
    read, reader = [], F._read_member_file

    def spy(path, upto=None):
        read.append((Path(path).stem, upto))
        return reader(path, upto)

    monkeypatch.setattr(F, "_read_member_file", spy)
    F.main(["prefix-identity", "--out-dir", str(out), "--workers", "1"])
    # the logs of the arms it pairs alone (neither default nor the budget-matched arm), once each, through the last
    # freeze window of their branch
    assert sorted({stem.split("__")[3] for stem, _ in read}) == sorted(six[1:]) and len(read) == len(set(read)) == 14
    assert {upto for stem, upto in read if "__scale_drift__seed1__" in stem} == {4}
    assert {upto for stem, upto in read if "__scale_drift__seed1__" not in stem} == {3}
    monkeypatch.setattr(F, "_read_member_file", reader)
    # and the table is the one the dir's whole member frame gives
    whole = F.prefix_table(F.load_members(out, workers=1), F._window_rows(out), F._ok_runs(out, protocol=False))
    assert (out / "report" / "followup" / "prefix-identity" / "prefix.csv").read_text() == whole.to_csv(index=False)
    assert set(whole["sha_status"]) == {"logged", "not logged"} and (whole["n_windows"] == 4).sum() == 1


def test_the_window_rows_read_with_their_keys_alone_are_those_of_the_whole_rows(tmp_path):
    from conf_pipeline import report

    rows = [_win("DenStream", "covtype", "confstream", 1, w, 0.5, pred_sha=f"p{w}",
                 lag_pred_sha=f"l{w}" if w > 1 else None) for w in (1, 2)]
    rows += [_win("DenStream", "covtype_raw", "frozen_prefix", 1, 1, 0.5),                   # a twin, no hash logged
             {**_win("DenStream", "covtype", "confstream_ari_oracle", 1, 1, 0.5), "pred_sha": "o"},  # diagnostic
             {k: v for k, v in _win("BIRCH", "covtype", "sweep", 1, 1, 0.5, config_id=7).items()
              if k != "incumbent_id"}]                                                  # a configuration, no incumbent
    _write(tmp_path / "windows.jsonl", rows)
    whole = report.load_windows(tmp_path, twins=True)
    keys = ("algo", "fold", "seed", "arm", "config_id", "window", "incumbent_id", "pred_sha", "never_logged")
    got = report.load_windows(tmp_path, twins=True, keys=keys)
    # the diagnostic arm left out, the twin kept; a key no row has is no column, as in the whole rows
    assert list(got.columns) == list(keys[:-1]) and len(got) == 4 and "never_logged" not in whole
    pd.testing.assert_frame_equal(got, whole[list(keys[:-1])])
    # what the follow-up readings join on: the frame of the whole rows, reduced
    cols = ["incumbent_id", "lag_member_id", "pred_sha", "lag_pred_sha"]
    old = whole[["algo", "fold", "seed", "arm", "window", *cols]].copy()
    old.insert(0, "job", F._jobkeys(whole))
    old["window"] = old["window"].astype(int)
    pd.testing.assert_frame_equal(F._window_rows(tmp_path), old)
```

Thêm vào cuối `tests/test_v2_campaign_files.py`

```python
def test_prefix_identity_is_read_strictly_after_e3s_and_e8s_runs_and_tried_on_their_miniatures():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    for camp, short in (("e3_mechanism_v2", "e3"), ("e8_factorial", "e8")):
        d, mini = f"{B.OUT}/{camp}", f"{B.OUT}/_preflight/{camp}"
        real, trial = steps[f"{short} prefix identity"], steps[f"preflight {short} prefix identity"]
        # not blocking: a failure is recorded and holds the release back; right after the campaign's runs
        assert real == {"name": f"{short} prefix identity", "module": "conf_pipeline.followup", "blocking": False,
                        "args": ["prefix-identity", "--out-dir", d, "--strict"], "reads": [d], "phase": "run"}
        assert names.index(f"{camp} runs") + 1 == names.index(real["name"])
        # the trial, blocking (no "blocking" key, as every preflight command), after the miniature it reads: the real
        # step's arguments with the miniature's dir
        assert "blocking" not in trial and trial["phase"] == "prelock" and trial["module"] == real["module"]
        assert trial["args"] == [mini if a == d else a for a in real["args"]] and trial["reads"] == [mini]
        assert names.index(f"preflight {camp} runs") < names.index(trial["name"]) < names.index("full_v2 runs")
        # one function builds both
        assert real == {**B.prefix_identity_step(camp), "phase": "run"}
        assert trial == {**B.prefix_identity_step(camp, f"{B.OUT}/_preflight"), "phase": "prelock"}


def test_e8s_factor_effects_are_tried_on_e8s_miniature_with_the_real_steps_arguments():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    e8, mini = f"{B.OUT}/e8_factorial", f"{B.OUT}/_preflight/e8_factorial"
    assert steps["factor effects"] == {"name": "factor effects", "module": "conf_pipeline.readings_v2",
                                       "blocking": False, "args": ["factors", "--out-dir", e8], "reads": [e8],
                                       "phase": "run"}
    assert steps["preflight factor effects"] == {
        "name": "preflight factor effects", "module": "conf_pipeline.readings_v2",
        "args": ["factors", "--out-dir", mini], "reads": [mini], "phase": "prelock"}
    assert steps["factor effects"] == {**B.factor_effects_step(), "phase": "run"}
    assert steps["preflight factor effects"] == {**B.factor_effects_step(f"{B.OUT}/_preflight"), "phase": "prelock"}


def test_the_trials_of_e3_and_e8_follow_their_miniatures_readings_and_the_factorials_readings_follow_its_runs():
    names = [s["name"] for s in runall.load_plan(DIR / "v2_all.json")["steps"]]
    at = names.index("preflight e3_mechanism_v2 runs")
    assert names[at:at + 5] == ["preflight e3_mechanism_v2 runs", "preflight primary contrasts",
                                "preflight e3 contrasts", "preflight e3 prefix identity",
                                "preflight full_v2_prefix runs"]
    at = names.index("preflight e8_factorial runs")
    assert names[at:at + 6] == ["preflight e8_factorial runs", "preflight e8 contrasts",
                                "preflight same-identity variants beside e3_mechanism_v2",
                                "preflight factor effects", "preflight e8 prefix identity", "preflight budgets_v2 runs"]
    at = names.index("e8_factorial runs")
    assert names[at:at + 6] == ["e8_factorial runs", "e8 prefix identity", "factor effects",
                                "same-identity variants beside e3_mechanism_v2", "e8 contrasts", "freeze_v2 k10"]


def test_every_reading_of_the_run_phase_is_tried_before_the_lock_or_listed_with_the_reason_it_is_not():
    """A reading that crashes on the real dirs after the lock cannot be fixed without changing the code fingerprint.
    Each command of the run phase whose module only reads results (release.READER_MODULES) has a trial, a prelock
    command of the same module and the same sub-command (for a module without sub-commands, the same first flag but
    --out-dir), or is listed here with the reason it has none: a reading added later gets a trial or its name here."""
    from conf_pipeline import release

    untried = {
        "full_v2 survivors": "not tried: would read full_v2's miniature (member logs)",
        "full_v2 lagged-validity": "not tried: would read full_v2's miniature (member logs)",
        "full_v2 recovery": "not tried: would read full_v2's miniature (drift points, sweep)",
        "full_v2 figure data": "not tried: full_v2's miniature has no k_drift, one of its two streams",
        "replay on common windows": "not tried: would read full_v2's miniature (window rows)",
        "full_v2 report": "not tried: would read full_v2's miniature",
        "full_v2 scaling sensitivity": "not tried: would read full_v2's miniature (its twins)",
        "full_v2 analysis": "not tried: would read full_v2's miniature",
        "full_v2 robustness": "not tried: would read full_v2's miniature",
        "full_v2 selection": "not tried: would read full_v2's miniature",
        "three scalings": "not tried: would read the miniatures of full_v2 and full_v2_prefix",
        "criterion choice": "not tried: would read the miniatures of full_v2 and signals_v2",
        "freeze points": "needs the three freeze-point dirs: the preflight runs freeze_v2 at one point",
    }

    def reading(s):
        args = s["args"]
        if args and not args[0].startswith("--"):
            return s["module"], args[0]
        return s["module"], next((a for a in args if a.startswith("--") and a != "--out-dir"), None)

    steps = [s for s in runall.load_plan(DIR / "v2_all.json")["steps"] if s.get("module") in release.READER_MODULES]
    tried = {reading(s) for s in steps if s["phase"] == "prelock"}
    assert {s["name"] for s in steps if s["phase"] == "run" and reading(s) not in tried} == set(untried)
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_conf_followup.py tests/test_budget_matched.py tests/test_v2_campaign_files.py tests/test_v2_readings.py tests/test_v2_runall.py tests/test_v2_release.py`
Expected: các test vừa thêm FAIL vì mã chưa có (test nào chỉ ghim một hành vi vốn đã đúng thì PASS ngay: ghi lại tên chúng trong báo cáo); các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/followup.py`, thay

```python
  ``pred_sha`` where logged, else the weaker comparison of the logged readings.
```

bằng

```python
  ``pred_sha`` where logged, else the weaker comparison of the logged readings; with ``--strict`` it exits 1
  unless it compared a pair and every pair is certified by ``pred_sha`` through the freeze.
```

Trong `conf_pipeline/followup.py`, thay

```python
    return bad == 0, f"{n} checks made, {bad} violations"
```

bằng

```python
    return bad == 0, f"{n} checks made, {bad} violations"


def prefix_verdict(paths) -> tuple[bool, str]:
    """Whether the prefix table among ``paths`` (``prefix.csv``) certifies every pair it holds: at least one pair, and
    each logged and identical through the freeze window, incumbents included (``sha_status`` "logged" and
    ``identical_through_freeze``, as ``prefix_table`` reads them: a member that raised matches the same member raising
    in the other branch). A pair compared by the logged readings alone (``sha_status`` "not logged") or not compared
    (no member log) is not certified. ``prefix-identity --strict`` exits on it: the contrasts that decompose
    online minus frozen-prefix through the branch arms hold only where the branches ran one run up to the freeze."""
    path = next((p for p in paths if Path(p).name == "prefix.csv"), None)
    t = pd.read_csv(path) if path is not None else pd.DataFrame(columns=PREFIX_COLS)
    if t.empty:
        return False, "nothing was compared: no pair of branches"
    logged = t["sha_status"] == "logged"
    same = logged & (t["identical_through_freeze"] == True)  # noqa: E712   the column reads back as objects
    parts = [f"{int(same.sum())} of {len(t)} pairs identical through the freeze by pred_sha"]
    if (logged & ~same).any():
        parts.append(f"{int((logged & ~same).sum())} logged and not identical")
    for status, n in t.loc[~logged, "sha_status"].value_counts().sort_index().items():
        how = "compared by the logged readings only" if status == NOT_LOGGED else "not compared"
        parts.append(f"{n} {status} ({how})")
    return bool(same.all()), "; ".join(parts)
```

Trong `conf_pipeline/followup.py`, thay

```python
    workers(sub("prefix-identity", "E3: do the frozen branches share the online arm's prefix?"))
```

bằng

```python
    sp = sub("prefix-identity", "E3: do the frozen branches share the online arm's prefix?")
    sp.add_argument("--strict", action="store_true",
                    help="exit 1, after writing the tables, when no pair was compared or a pair is not certified "
                         "identical through the freeze by pred_sha")
    workers(sp)
```

Trong `conf_pipeline/followup.py`, thay

```python
    for p in paths:
        print(p)
```

bằng

```python
    for p in paths:
        print(p)
    if a.command == "prefix-identity" and a.strict:
        # read once the files are final, so that a refused dir keeps the report a passing one gets
        ok, note = prefix_verdict(paths)
        print(f"prefix identity: {note}")
        if not ok:
            raise SystemExit(1)
```

Trong `conf_pipeline/followup.py`, thay

```python
from contextlib import contextmanager
```

bằng

```python
from contextlib import contextmanager, nullcontext
from functools import partial
```

Trong `conf_pipeline/followup.py`, thay

```python
def _read_member_file(path: str) -> pd.DataFrame:
    """One member log as a frame: the fields above, plus
```

bằng

```python
def _read_member_file(path: str, upto: int | None = None) -> pd.DataFrame:
    """One member log as a frame (with ``upto``, its rows through that window alone): the fields above, plus
```

Trong `conf_pipeline/followup.py`, thay

```python
    for r in C.read_jsonl(Path(path)):
        err = r.get("error") is not None
```

bằng

```python
    for r in C.read_jsonl(Path(path)):
        if upto is not None and r.get("window") is not None and r["window"] > upto:
            continue
        err = r.get("error") is not None
```

Trong `conf_pipeline/followup.py`, thay

```python
def _window_rows(out_dir: Path, cols=("incumbent_id", "lag_member_id", "pred_sha", "lag_pred_sha")) -> pd.DataFrame:
    """``windows.jsonl`` (``report.load_windows``) reduced to the job, the window and ``cols`` it has."""
    # the twins too: these rows are joined with the member and lifecycle logs, which hold every run of the dir
    win = report.load_windows(out_dir, twins=True)
```

bằng

```python
def member_logs(out_dir: Path) -> dict:
    """jobkey -> its member log under ``<out_dir>/members/``, read off the file's first row (run.py writes one file per
    job); a file with no row is left out."""
    out = {}
    for path in report._member_files(out_dir):
        r = next(C.read_jsonl(path), None)
        if r is not None:
            out[_jobkey(r.get("algo"), r.get("fold"), r.get("seed"), r.get("arm"), r.get("config_id"))] = str(path)
    return out


def _window_rows(out_dir: Path, cols=("incumbent_id", "lag_member_id", "pred_sha", "lag_pred_sha")) -> pd.DataFrame:
    """``windows.jsonl`` (``report.load_windows``) reduced to the job, the window and ``cols`` it has, each row read
    with those keys alone."""
    # the twins too: these rows are joined with the member and lifecycle logs, which hold every run of the dir
    win = report.load_windows(out_dir, twins=True, keys=("algo", "fold", "seed", "arm", "config_id", "window", *cols))
```

Trong `conf_pipeline/followup.py`, thay

```python
    return "model or scoring readings"


def prefix_table(members: pd.DataFrame, wrows: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
```

bằng

```python
    return "model or scoring readings"


def _hashed_through(m: pd.DataFrame, upto: int) -> bool:
    """Whether every member row of ``m`` through window ``upto`` that holds a prediction carries its ``pred_sha``. A
    member that raised (``has_error``) holds no prediction and so no hash; a log written before ``pred_sha`` was
    carries none on any row."""
    return not (m["pred_sha"].isna() & ~m["has_error"] & (m["window"] <= upto)).any()


def prefix_table(members, wrows: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
```

Trong `conf_pipeline/followup.py`, thay

```python
    ran as one tuner):

    - ``sha_*``: the windows on which every member's ``pred_sha`` is the same in both (same members), and the
      first that is not; ``sha_status`` "not logged" when either side has no ``pred_sha``;
```

bằng

```python
    ran as one tuner); no member row after F enters any column:

    - ``sha_*``: the windows on which both hold the same members, each with the same ``pred_sha``, and the first
      that is not. ``sha_status`` "not logged" when a member row through F of either side holds a prediction without
      its ``pred_sha`` (``_hashed_through``: a log written before it was). Otherwise the only rows through F without
      a hash are those of a member that raised, which has no prediction: such a row matches only the same member
      raising on the same window in the other branch;
```

Trong `conf_pipeline/followup.py`, thay

```python
    incumbent named on each (None when ``pred_sha`` is not logged)."""
    keys = _branch_keys(runs)
    freeze = frozen_windows(runs)
    by_job = {k: g for k, g in members.groupby("job")} if not members.empty else {}
```

bằng

```python
    incumbent named on each (None when ``pred_sha`` is not logged).

    ``members``: the member rows (``load_members``), or a function of a branch's jobs and the last freeze window of
    its pairs that returns those jobs' rows through that window, job -> frame; it is called once per branch, so that a
    dir is read one branch at a time (``cmd_prefix_identity``)."""
    keys = _branch_keys(runs)
    freeze = frozen_windows(runs)
    if callable(members):
        rows_of = members
    else:
        every = {k: g for k, g in members.groupby("job")} if not members.empty else {}
        rows_of = lambda jobs, upto: every  # noqa: E731
```

Trong `conf_pipeline/followup.py`, thay

```python
        pairs += [(a, b) for i, a in enumerate(frozen) for b in frozen[i + 1:]]
        for a, b in pairs:
```

bằng

```python
        pairs += [(a, b) for i, a in enumerate(frozen) for b in frozen[i + 1:]]
        by_job = rows_of({arms[a] for p in pairs for a in p}, max(freeze[arms[a]] for a in frozen)) if pairs else {}
        for a, b in pairs:
```

Trong `conf_pipeline/followup.py`, thay

```python
            logged = ma["pred_sha"].notna().all() and mb["pred_sha"].notna().all()
```

bằng

```python
            logged = _hashed_through(ma, F) and _hashed_through(mb, F)
```

Trong `conf_pipeline/followup.py`, thay

```python
def cmd_prefix_identity(out_dir: Path, workers: int | None = None) -> list[Path]:
    runs = _ok_runs(out_dir, protocol=False)
    members = load_members(out_dir, workers=workers)
    wrows = _window_rows(out_dir)
    table = prefix_table(members, wrows, runs) if not members.empty else pd.DataFrame(columns=PREFIX_COLS)
```

bằng

```python
def cmd_prefix_identity(out_dir: Path, workers: int | None = None) -> list[Path]:
    runs = _ok_runs(out_dir, protocol=False)
    logs = member_logs(out_dir)
    wrows = _window_rows(out_dir)
    n = workers if workers is not None else min(8, os.cpu_count() or 1)
    with Pool(n) if n > 1 else nullcontext() as pool:

        def rows_of(jobs, upto):
            """The member rows of ``jobs`` through window ``upto``, their logs read in ``n`` processes: the table
            reads a dir one branch at a time, and nothing after the freeze."""
            read = partial(_read_member_file, upto=upto)
            paths = [logs[j] for j in sorted(jobs) if j in logs]
            parts = pool.map(read, paths) if pool is not None else [read(p) for p in paths]
            return {k: g.assign(window=g["window"].astype(int)) for p in parts if not p.empty
                    for k, g in p.groupby("job")}

        table = prefix_table(rows_of, wrows, runs) if logs else pd.DataFrame(columns=PREFIX_COLS)
```

Trong `conf_pipeline/followup.py`, thay

```python
        "- `pred_sha` (a hash of a member's predictions on the window): identical on a window when both branches "
        "hold the same members with the same hash. A pair identical on every window <= F is certified to share "
        "its prefix.",
```

bằng

```python
        "- `pred_sha` (a hash of a member's predictions on the window): identical on a window when both branches "
        "hold the same members with the same hash; a member that raised has no prediction and no hash, and matches "
        "only the same member raising on the same window in the other branch. A pair identical on every window <= F "
        "is certified to share its prefix. No member row after F enters this reading.",
```

Trong `conf_pipeline/followup.py`, thay

```python
        lines += [f"**{NOT_LOGGED}**: the member rows of this dir carry no `pred_sha` (runs made before it was "
                  "logged), so no pair can be certified to share its prefix. The readings comparison below is what "
                  "the logs allow.", ""]
```

bằng

```python
        lines += [f"**{NOT_LOGGED}**: no pair has a `pred_sha` on every member row through F that holds a prediction "
                  "(runs made before it was logged, or no member log), so no pair can be certified to share its "
                  "prefix. The readings comparison below is what the logs allow.", ""]
```

Trong `conf_pipeline/report.py`, thay

```python
def load_windows(out_dir: Path, diagnostic: bool = False, twins: bool = False) -> pd.DataFrame:
    """``windows.jsonl``; the diagnostic arms' rows only with ``diagnostic``, the scaling-sensitivity
    twins only with ``twins`` (see ``current_runs``)."""
    rows = [r for r in C.read_jsonl(Path(out_dir) / "windows.jsonl")
            if (diagnostic or r.get("arm") not in C.DIAGNOSTIC_ARMS)
```

bằng

```python
def load_windows(out_dir: Path, diagnostic: bool = False, twins: bool = False,
                 keys: tuple[str, ...] | None = None) -> pd.DataFrame:
    """``windows.jsonl``; the diagnostic arms' rows only with ``diagnostic``, the scaling-sensitivity
    twins only with ``twins`` (see ``current_runs``). ``keys`` keeps only those keys of each row as it is
    read (the file is large); a row without one of them lacks that key, as it does in the whole row."""
    rows = [r if keys is None else {k: r[k] for k in keys if k in r}
            for r in C.read_jsonl(Path(out_dir) / "windows.jsonl")
            if (diagnostic or r.get("arm") not in C.DIAGNOSTIC_ARMS)
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
#: The campaigns that run the mechanism branches, by the short name their steps carry: the plan reads their paired
#: contrasts (``report --contrasts``) once on the miniature before the lock (``preflight <name> contrasts``) and
#: once on the runs (``<name> contrasts``). full_v2's contrasts are read on its runs only.
```

bằng

```python
#: The campaigns that run the mechanism branches, by the short name their steps carry: the plan reads their paired
#: contrasts (``report --contrasts``) and checks the prefix their branches share (``prefix_identity_step``), each once
#: on the miniature before the lock (``preflight <name> contrasts``, ``preflight <name> prefix identity``) and once on
#: the runs (``<name> contrasts``, ``<name> prefix identity``). full_v2's contrasts are read on its runs only.
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            "reads": [designs, variants]}
```

bằng

```python
            "reads": [designs, variants]}


def prefix_identity_step(name: str, root: str = OUT) -> dict:
    """``followup prefix-identity --strict`` on the dir under ``root`` of campaign ``name``, one of
    ``CONTRAST_CAMPAIGNS`` (those that run the mechanism branches): whether every branch ran the online arm's run up
    to the freeze window, which the contrasts through the branch arms rest on, and exit 1 unless every pair of branches
    is certified so by the prediction hashes. On the campaign's dir (``OUT``), a reading of the run phase, not blocking;
    on its miniature's (``{OUT}/_preflight``), the trial of that reading before the lock, blocking, with the same
    arguments but the dir."""
    d, trial = f"{root}/{name}", root != OUT
    return {"name": f"{'preflight ' if trial else ''}{CONTRAST_CAMPAIGNS[name]} prefix identity",
            "module": "conf_pipeline.followup", **({} if trial else {"blocking": False}),
            "args": ["prefix-identity", "--out-dir", d, "--strict"], "reads": [d]}


def factor_effects_step(root: str = OUT) -> dict:
    """``readings_v2 factors`` on e8_factorial's dir under ``root``: online minus frozen-prefix by level of each factor
    over the factorial streams, and stream by stream on the stationary controls and the same-identity variants. On the
    campaign's dir (``OUT``), a reading of the run phase, not blocking; on its miniature's (``{OUT}/_preflight``), the
    trial of that reading before the lock, blocking, with the same arguments but the dir."""
    d, trial = f"{root}/e8_factorial", root != OUT
    return {"name": f"{'preflight ' if trial else ''}factor effects", "module": "conf_pipeline.readings_v2",
            **({} if trial else {"blocking": False}), "args": ["factors", "--out-dir", d], "reads": [d]}
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            steps.append(same_identity_step(f"{OUT}/_preflight"))
```

bằng

```python
            steps.append(same_identity_step(f"{OUT}/_preflight"))
            # blocking: the factors reading of the run phase on this miniature
            steps.append(factor_effects_step(f"{OUT}/_preflight"))
        if name in CONTRAST_CAMPAIGNS:
            # blocking: the check of the prefix the branches share, under --strict, as the run phase reads the dir
            steps.append(prefix_identity_step(name, f"{OUT}/_preflight"))
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    full, e3, e8 = f"{OUT}/full_v2", f"{OUT}/e3_mechanism_v2", f"{OUT}/e8_factorial"
```

bằng

```python
    full, e3 = f"{OUT}/full_v2", f"{OUT}/e3_mechanism_v2"
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    # E3's check that the branches share the online arm's prefix
    steps.append({"name": "e3 prefix identity", "module": "conf_pipeline.followup", "blocking": False,
                  "args": ["prefix-identity", "--out-dir", e3], "reads": [e3]})
```

bằng

```python
    # E3's check that the branches share the online arm's prefix, here and after e8_factorial's runs: under --strict a
    # pair not certified by the prediction hashes, or a dir with no pair, exits 1. Not blocking: the failure is printed
    # [fail] and named in the last line of the execution, and the release, which waits for every step before it,
    # waits for it
    steps.append(prefix_identity_step("e3_mechanism_v2"))
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    steps.append({"name": "factor effects", "module": "conf_pipeline.readings_v2", "blocking": False,
                  "args": ["factors", "--out-dir", e8], "reads": [e8]})
```

bằng

```python
    steps.append(prefix_identity_step("e8_factorial"))
    steps.append(factor_effects_step())
```

- [ ] **Step 4: Các phép kiểm cũ đổi theo**

Trong `tests/test_v2_campaign_files.py`, thay

```python
        "preflight e8 contrasts", "preflight same-identity variants beside e3_mechanism_v2",
        "preflight quality against cost",
```

bằng

```python
        "preflight e3 prefix identity", "preflight e8 contrasts",
        "preflight same-identity variants beside e3_mechanism_v2", "preflight factor effects",
        "preflight e8 prefix identity", "preflight quality against cost",
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert steps["e3 prefix identity"]["args"] == ["prefix-identity", "--out-dir", "conf_pipeline/out/e3_mechanism_v2"]
```

bằng

```python
    assert steps["e3 prefix identity"]["args"] == ["prefix-identity", "--out-dir", "conf_pipeline/out/e3_mechanism_v2",
                                                   "--strict"]
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert len(plan["steps"]) == 92 and plan["steps"][-1]["name"] == "release"
    assert Counter(s["phase"] for s in plan["steps"]) == {"prelock": 36, "probe": 4, "run": 52}
```

bằng

```python
    assert len(plan["steps"]) == 96 and plan["steps"][-1]["name"] == "release"
    assert Counter(s["phase"] for s in plan["steps"]) == {"prelock": 39, "probe": 4, "run": 53}
```

Trong `tests/test_v2_campaign_files.py`, thay (đoạn này có 2 lần trong file: thay cả 2 lần)

```python
    assert len(plan["steps"]) == 92
```

bằng

```python
    assert len(plan["steps"]) == 96
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert [s["phase"] for s in plan["steps"]] == (["prelock"] * 36 + ["probe"] * 4  # counted here, not derived
                                                   + ["run"] * 52)
```

bằng

```python
    assert [s["phase"] for s in plan["steps"]] == (["prelock"] * 39 + ["probe"] * 4  # counted here, not derived
                                                   + ["run"] * 53)
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert names[at + 1:at + 4] == ["factor effects", "same-identity variants beside e3_mechanism_v2",
                                    "e8 contrasts"]                             # the readings of the factorial
```

bằng

```python
    assert names[at + 1:at + 5] == ["e8 prefix identity", "factor effects",   # the readings of the factorial
                                    "same-identity variants beside e3_mechanism_v2", "e8 contrasts"]
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert names.index("preflight budgets_v2 runs") + 1 == names.index(trial["name"]) == 20
```

bằng

```python
    assert names.index("preflight budgets_v2 runs") + 1 == names.index(trial["name"]) == 23
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert names[at + 1:at + 4] == ["factor effects", real["name"], "e8 contrasts"]
```

bằng

```python
    assert names[at + 1:at + 5] == ["e8 prefix identity", "factor effects", real["name"], "e8 contrasts"]
```

- [ ] **Step 5: Sinh lại các file campaign**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: chỉ `v2_all.json` đổi (96 bước).

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_conf_followup.py tests/test_budget_matched.py tests/test_v2_campaign_files.py tests/test_v2_readings.py tests/test_v2_runall.py tests/test_v2_release.py`
Expected: mọi test PASS (306 test trên bản dựng thử).

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): prefix identity as a check that can fail, on e3 and e8, reading only what it uses; trials for the readings that had none`


---

### Task 7: Runbook theo kế hoạch chạy mới

**Files:**
- Modify: `docs/FULL_RUN_V2.md`

**Vì sao.** `docs/FULL_RUN_V2.md` là thứ tác giả làm theo từng chữ vào ngày khoá và trong những tuần chạy. Sáu task trên đổi số bước, số job, các bản thu nhỏ, thứ tự chạy và thêm bốn phép đọc; mọi câu của runbook nói về những thứ đó phải đúng với mã.

**Điều task này làm.** Mười một chỗ sửa trong runbook, không sửa mã:

- Mục 2: 96 bước (39, 4, 53); mười chín bước chạy thử và chúng chạy trên bản thu nhỏ nào; mười ba phép đọc chưa có bước chạy thử; số job của `lam_v2` và của từng ngân sách; ngân sách của giao thức được đọc từ `e3_mechanism_v2` trên mọi thủ tục mà một ngân sách chạy.
- Mục 3: các bản thu nhỏ của `e8_factorial` (năm luồng, 432 job), `budgets_v2` (năm thủ tục ở 2 mô hình và 1 challenger, 135 job) và `lam_v2` (32 job); hệ số của timeout còn phải gánh lịch lấy mẫu cố định của `lam_v2`; `lam_v2` trong thứ tự chạy.
- Mục 5: câu "chưa có giá trị `lam` được chốt" được thay bằng điều còn nằm ngoài kế hoạch chạy (lịch cố định không chạy trên luồng thật).
- Mục 6: phép kiểm chung đoạn đầu với `--strict` trên hai campaign; phép đọc theo yếu tố trên `lam_v2`; phép đọc mới `readings_v2 same-identity`; bộ đọc biến thể cho cả `lam_v2`.
- Mục 7: bảng `against_protocol` của phép đọc chất lượng theo chi phí, và việc bài phải báo cả bốn tổ hợp của bộ giữ lại nhỏ.

**Interfaces:**
- Consumes: mọi tên bước, số đếm và tên bảng của Task 1 đến Task 6.
- Produces: không gì cho mã.

- [ ] **Step 1: Sửa runbook**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `docs/FULL_RUN_V2.md`, thay

```text
In 83 bước, mỗi bước thuộc một trong ba pha:

- Pha `prelock` có 31 bước: hai phép kiểm đầu (file campaign và dữ liệu của các luồng thật), 12 giai đoạn của các campaign thu nhỏ (preflight), 12 phép đọc chạy thử trên các bản thu nhỏ đó, hai bước đọc mốc k-means của các luồng thật, và mẫu lặp lại (hai lần chạy và một phép so).
- Pha `probe` có bốn bước: hai campaign đo phục vụ hai quyết định của tác giả (timeout và hai ngưỡng dư địa) và phép đọc của từng campaign.
- Pha `run` có 48 bước: 18 giai đoạn campaign, hai phép kiểm trên chính lần chạy của `full_v2`, 27 phép đọc và báo cáo, và gói phát hành.
```

bằng

```text
In 96 bước, mỗi bước thuộc một trong ba pha:

- Pha `prelock` có 39 bước: hai phép kiểm đầu (file campaign và dữ liệu của các luồng thật), 13 giai đoạn của các campaign thu nhỏ (preflight), 19 phép đọc chạy thử trên các bản thu nhỏ đó, hai bước đọc mốc k-means của các luồng thật, và mẫu lặp lại (hai lần chạy và một phép so).
- Pha `probe` có bốn bước: hai campaign đo phục vụ hai quyết định của tác giả (timeout và hai ngưỡng dư địa) và phép đọc của từng campaign.
- Pha `run` có 53 bước: 19 giai đoạn campaign, hai phép kiểm trên chính lần chạy của `full_v2`, 31 phép đọc và báo cáo, và gói phát hành.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
Mười hai phép đọc chạy thử đều chặn, để phép đọc hỏng hay bị từ chối thì lộ ra trước khi khoá. Trên bản thu nhỏ của `full_v2`: phép đọc tương đương, phép chọn trên khối nguồn giữ riêng, phép đọc static reference theo khối hai lần (một lần với khối một cửa sổ để phần chọn thật sự chạy, một lần đúng như bước thật để đi qua phép kiểm với file khai báo), và hai phép kiểm của lần chạy chính (thứ tự challenger, danh tính cụm). Trên bản thu nhỏ của `e3_mechanism_v2`: các so sánh chính đã khai báo và báo cáo so sánh. Trên bản thu nhỏ của `e8_factorial`: báo cáo so sánh. Trên bản thu nhỏ của cả ba campaign `fidelity_v2_*`: bộ đọc thư mục biến thể. Các bước kiểm giá trị với file khai báo nhận đúng danh sách đối số của bước thật, kể cả `--require-declared`: một thư mục không mang file khai báo bị từ chối, không được đọc mà không kiểm gì.
```

bằng

```text
Mười chín phép đọc chạy thử đều chặn, để phép đọc hỏng hay bị từ chối thì lộ ra trước khi khoá; mỗi bước chạy thử được dựng bằng cùng một hàm với bước thật của nó. Trên bản thu nhỏ của `full_v2`: phép đọc tương đương, phép chọn trên khối nguồn giữ riêng, phép đọc static reference theo khối hai lần (một lần với khối một cửa sổ để phần chọn thật sự chạy, một lần đúng như bước thật để đi qua phép kiểm với file khai báo), và hai phép kiểm của lần chạy chính (thứ tự challenger, danh tính cụm). Trên bản thu nhỏ của `e3_mechanism_v2`: các so sánh chính đã khai báo, báo cáo so sánh, và phép kiểm chung đoạn đầu. Trên bản thu nhỏ của `e8_factorial`: báo cáo so sánh, phép đọc đặt biến thể cùng danh tính cạnh thiết kế gốc của nó (thiết kế gốc nằm trong bản thu nhỏ của `e3_mechanism_v2`), phép đọc theo yếu tố, và phép kiểm chung đoạn đầu. Trên bản thu nhỏ của `budgets_v2`, đặt cạnh bản của `e3_mechanism_v2` làm ngân sách gốc: phép đọc chất lượng theo chi phí. Trên bản thu nhỏ của cả ba campaign `fidelity_v2_*`, đặt cạnh bản của `full_v2`: bộ đọc thư mục biến thể. Trên bản thu nhỏ của `lam_v2`: bộ đọc thư mục biến thể đặt cạnh bản của `e8_factorial`, và phép đọc theo yếu tố. Các bước kiểm giá trị với file khai báo nhận đúng danh sách đối số của bước thật, kể cả `--require-declared`: một thư mục không mang file khai báo bị từ chối, không được đọc mà không kiểm gì. Mười ba phép đọc của pha `run` chưa có bước chạy thử; `tests/test_v2_campaign_files.py` liệt kê chúng kèm lý do.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
Số job (21/11/2026): `full_v2` 5 860, cộng sweep 9 207 điểm thiết kế và tối đa khoảng 7 560 incumbent, cộng
1 170 lần chạy lại reference; `e3_mechanism_v2` 8 505 (có `frozen_reinit`); `full_v2_prefix` 1 378; `fidelity_v2_birch_global5/20`
13 mỗi cái (chỉ arm default); `fidelity_v2_hpstream_init2000` 78; `signals_v2` 2 925; năm ngân sách
`budgets_v2_*` 3 645 mỗi cái; ba điểm dừng `freeze_v2_k10/k40/k60` 1 215, 1 080 và 990; `e8_factorial` 17 820
(46 luồng với ba thủ tục, mười luồng cơ chế với sáu thủ tục); hai campaign đo của pha `probe`: `timeout_probe_v2` 18 và `headroom_probe_v2` 544 (hai seed của bộ tune).

Ngân sách thứ sáu, đúng ngân sách của giao thức (20 thành viên, 10 challenger), không được chạy lại: trên ba arm
của campaign ngân sách (online, frozen prefix, frozen prefix khớp ngân sách), các job của nó trùng hoàn toàn với
job của `e3_mechanism_v2`, cùng giao thức, seed và luồng. Phép đọc chất lượng theo chi phí lấy điểm đó từ thư
mục `e3_mechanism_v2`; `tests/test_v2_campaign_files.py` kiểm hai danh sách job vẫn trùng. Trục chi phí là thời gian
```

bằng

```text
Số job (21/11/2026): `full_v2` 5 860, cộng sweep 9 207 điểm thiết kế và tối đa khoảng 7 560 incumbent, cộng
1 170 lần chạy lại reference; `e3_mechanism_v2` 8 505 (có `frozen_reinit`); `full_v2_prefix` 1 378; `fidelity_v2_birch_global5/20`
13 mỗi cái (chỉ arm default); `fidelity_v2_hpstream_init2000` 78; `signals_v2` 2 925; `lam_v2` 3 840 (hai thủ tục,
1 920 job mỗi thủ tục); năm ngân sách `budgets_v2_*`: 6 075 ở `ec10_5` và ở `ec5_2` (năm thủ tục), 3 645 ở ba ngân sách
còn lại (ba thủ tục); ba điểm dừng `freeze_v2_k10/k40/k60` 1 215, 1 080 và 990; `e8_factorial` 17 820
(46 luồng với ba thủ tục, mười luồng cơ chế với sáu thủ tục); hai campaign đo của pha `probe`: `timeout_probe_v2` 18 và `headroom_probe_v2` 544 (hai seed của bộ tune).

Ngân sách thứ sáu, đúng ngân sách của giao thức (20 thành viên, 10 challenger), không được chạy lại: trên mọi thủ tục
mà một ngân sách chạy (online, frozen prefix và frozen prefix khớp ngân sách ở mọi ngân sách; thêm hai thủ tục giữ lại
`frozen_ensemble` và `portfolio_renewal` ở `ec10_5` và `ec5_2`), các job của nó trùng hoàn toàn với
job của `e3_mechanism_v2`, cùng giao thức, seed và luồng. Phép đọc chất lượng theo chi phí lấy điểm đó từ thư
mục `e3_mechanism_v2`; `tests/test_v2_campaign_files.py` kiểm hai danh sách job vẫn trùng. Trục chi phí là thời gian
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
- Preflight chạy mọi campaign ở dạng thu nhỏ (3 000 điểm, cửa sổ 300, một seed) và đòi mọi job thành công. Bản thu nhỏ của `e3_mechanism_v2` và của `e8_factorial` chạy hai seed (101 và 102): báo cáo so sánh của mỗi bản lọc các ô trên một nửa số seed rồi đọc trên nửa còn lại, và khoảng tin cậy của báo cáo đó cần ba khối nguồn. Bản của `e3_mechanism_v2` chạy trên ba luồng. Bản của `e8_factorial` chạy bốn luồng trong hai nhóm, theo thứ tự hai nhóm của chính campaign: trước là một luồng ngoài nhóm cơ chế với ba thủ tục `default`, `confstream` và `frozen_prefix`, sau là ba luồng cơ chế với cả sáu thủ tục (378 job); phép đọc thử của nó chỉ đọc ba luồng cơ chế, như bước thật chỉ đọc mười luồng cơ chế. Timeout của một job thu nhỏ là 3 600 giây. Một bản thu nhỏ đã đủ dòng kết quả mà có job không thành công làm lệnh dừng ở mọi lần chạy sau. Nếu nguyên nhân nằm ở mã thì sửa mã, và thư mục cũ tự được dời đi vì nó đã cũ; nếu không (hết bộ nhớ, tiến trình bị tắt) thì tự đổi tên thư mục đó rồi chạy lại, như lời dừng của lần chạy kế tiếp chỉ dẫn.
```

bằng

```text
- Preflight chạy mọi campaign ở dạng thu nhỏ (3 000 điểm, cửa sổ 300, một seed) và đòi mọi job thành công. Bản thu nhỏ của `e3_mechanism_v2`, của `e8_factorial` và của `lam_v2` chạy hai seed (101 và 102): báo cáo so sánh của hai bản đầu lọc các ô trên một nửa số seed rồi đọc trên nửa còn lại, khoảng tin cậy của báo cáo đó cần ba khối nguồn, và bản của `lam_v2` phải có đúng các seed của bản `e8_factorial` để ghép cặp. Bản của `e3_mechanism_v2` chạy trên ba luồng. Bản của `e8_factorial` chạy năm luồng trong hai nhóm, theo thứ tự hai nhóm của chính campaign: trước là hai luồng với ba thủ tục `default`, `confstream` và `frozen_prefix` (một luồng ngoài nhóm cơ chế, và biến thể cùng danh tính `k_drift_same_ids`, có thiết kế gốc `k_drift` nằm trong bản của `e3_mechanism_v2`), sau là ba luồng cơ chế với cả sáu thủ tục (432 job); báo cáo so sánh thử của nó chỉ đọc ba luồng cơ chế, như bước thật chỉ đọc mười luồng cơ chế. Bản của `budgets_v2` chạy năm thủ tục ở ngân sách 2 mô hình và 1 challenger trên ba luồng của bản `e3_mechanism_v2` (135 job), để phép đọc chất lượng theo chi phí thử có hai ngân sách khác nhau, với bản của `e3_mechanism_v2` làm ngân sách gốc. Bản của `lam_v2` chạy luồng có thay đổi muộn mà bản của `e8_factorial` chạy dưới cả hai thủ tục (32 job). Timeout của một job thu nhỏ là 3 600 giây. Một bản thu nhỏ đã đủ dòng kết quả mà có job không thành công làm lệnh dừng ở mọi lần chạy sau. Nếu nguyên nhân nằm ở mã thì sửa mã, và thư mục cũ tự được dời đi vì nó đã cũ; nếu không (hết bộ nhớ, tiến trình bị tắt) thì tự đổi tên thư mục đó rồi chạy lại, như lời dừng của lần chạy kế tiếp chỉ dẫn.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
- Lịch lấy mẫu không phụ thuộc horizon (`lam` cố định): chưa có giá trị `lam` được chốt.
```

bằng

```text
- Lịch lấy mẫu cố định (λ = 0,05, không cần biết độ dài luồng) chỉ được chạy trên 24 luồng có thay đổi muộn của thiết kế nhân tố (`lam_v2`), không trên luồng thật và không dưới các thủ tục cơ chế.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
- `followup prefix-identity` trên `e3_mechanism_v2`: các nhánh có thật sự chung prefix với arm online không;
```

bằng

```text
- `followup prefix-identity --strict` trên `e3_mechanism_v2` (bước `e3 prefix identity`) và trên `e8_factorial` (bước `e8 prefix identity`): các nhánh có thật sự chung đoạn đầu với thủ tục online không. Một cặp được xét trên các cửa sổ tới hết cửa sổ dừng. Một mô hình bị lỗi thì không có dự đoán; nó chỉ khớp khi chính mô hình đó cũng lỗi ở cùng cửa sổ trong nhánh kia. Với `--strict`, bước báo lỗi khi không cặp nào được so, khi một cặp không trùng nhau tới hết cửa sổ dừng, khi một cặp không có log thành viên, hoặc khi một cặp chỉ so được theo cách yếu hơn vì log không mang mã băm dự đoán. Hai bước này không chặn: khi không đạt, bước được in `[fail]`, được nêu ở dòng cuối, và gói phát hành chờ nó. Phép đọc chỉ nạp log của các nhánh được ghép và chỉ tới hết cửa sổ dừng, nên trên thư mục đủ cỡ nó cần khoảng 1 đến 2,5 GB bộ nhớ (ước từ một lần chạy cũ);
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
- `readings_v2 factors`, trên cả 56 luồng của `e8_factorial`, trong ba bảng: mức tăng online so với frozen ở từng mức của từng yếu tố thiết kế (48 luồng của thiết kế), trên sáu đối chứng tĩnh, và trên hai biến thể cùng danh tính, mỗi biến thể một dòng kèm tên thiết kế gốc của nó (thiết kế gốc, `k_drift` hay `mixed_drift`, chạy trong `e3_mechanism_v2` và không được đọc ở đây); biến thể cài đặt `DenStreamPatchedFast` được để ra ngoài cả ba bảng;
```

bằng

```text
- `readings_v2 factors` (bước `factor effects`), trên cả 56 luồng của `e8_factorial`, trong ba bảng: mức tăng online so với frozen ở từng mức của từng yếu tố thiết kế (48 luồng của thiết kế), trên sáu đối chứng tĩnh, và trên hai biến thể cùng danh tính, mỗi biến thể một dòng kèm tên thiết kế gốc của nó (phép đọc đặt biến thể cạnh thiết kế gốc là `readings_v2 same-identity`, ở dòng dưới); biến thể cài đặt `DenStreamPatchedFast` được để ra ngoài cả ba bảng. Cùng phép đọc này chạy trên thư mục của `lam_v2` (bước `lam_v2 factor effects`): mức tăng của tune liên tục so với tune đoạn đầu dưới lịch cố định trên 24 luồng có thay đổi muộn, để đặt cạnh dòng `timing` = `late` của `e8_factorial`; hai bảng còn lại rỗng ở đó;
- `readings_v2 same-identity` (bước `same-identity variants beside e3_mechanism_v2`): từng lần chạy của hai biến thể cùng danh tính trong `e8_factorial` đặt cạnh lần chạy của thiết kế gốc trong `e3_mechanism_v2` có cùng thuật toán, thủ tục và seed. Hai bên là cùng các điểm; chỗ khác nhau là một cụm có giữ nguyên nhãn qua thay đổi hay không. Bảng `pairs` ghi từng cặp và cột `same_predictions` (hai lần chạy có cho cùng dự đoán ở từng cửa sổ hay không); `by_arm` ghi hiệu trung bình theo biến thể và thủ tục, kèm khoảng tin cậy trên các bản sinh; `gains` ghi mức tăng của tune liên tục so với tune đoạn đầu trên biến thể, trên thiết kế gốc, và hiệu của hai mức tăng. Các lần chạy `default` của biến thể không được đọc, vì `e3_mechanism_v2` không chạy thủ tục đó. Đây là phép đọc độ nhạy, nằm ngoài các họ so sánh đã khai báo. Bảng ở `conf_pipeline/out/e8_factorial/report/readings_v2/same_identity/`;
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
- `readings_v2 variant` cho từng thư mục `fidelity_v2_*` đặt cạnh `full_v2`: mỗi lần chạy của thư mục biến thể được ghép với lần chạy cùng thuật toán, luồng, chế độ và seed của `full_v2`, và hiệu là thư mục biến thể trừ thư mục gốc. Cặp nào không khác nhau ở giá trị bị ghim, hoặc khác nhau ở một trường giao thức khác, được liệt kê trong `pairs.csv` kèm lý do và không vào trung bình nào; với `--strict`, bước báo lỗi khi không có cặp nào đọc được hoặc có cặp khác nhau ở trường khác. Bảng ở `conf_pipeline/out/fidelity_v2_*/report/readings_v2/variant/`. Trước khi khoá, ba bước chặn `preflight <campaign> beside full_v2` chạy phép đọc này trên bản thu nhỏ của từng campaign `fidelity_v2_*`, đặt cạnh bản thu nhỏ của `full_v2`.
```

bằng

```text
- `readings_v2 variant` cho từng thư mục biến thể đặt cạnh thư mục gốc của nó: ba thư mục `fidelity_v2_*` cạnh `full_v2` (khác nhau ở giá trị bị ghim), và `lam_v2` cạnh `e8_factorial` (khác nhau ở λ: 0,05 cố định so với 0,1 mà quy tắc của giao thức cho trên các luồng này). Mỗi lần chạy của thư mục biến thể được ghép với lần chạy cùng thuật toán, luồng, chế độ và seed của thư mục gốc, và hiệu là thư mục biến thể trừ thư mục gốc. Cặp nào không khác nhau ở thiết lập đó, hoặc khác nhau ở một trường giao thức khác, được liệt kê trong `pairs.csv` kèm lý do và không vào trung bình nào; với `--strict`, bước báo lỗi khi không có cặp nào đọc được hoặc có cặp khác nhau ở trường khác. Bảng theo nhóm lấy trung bình theo từng thuật toán trong một khối nguồn trước, rồi các thuật toán, rồi các khối, và để biến thể cài đặt ra ngoài. Bảng ở `conf_pipeline/out/<thư mục biến thể>/report/readings_v2/variant/`. Trước khi khoá, bốn bước chặn `preflight <campaign> beside <campaign gốc>` chạy phép đọc này trên bản thu nhỏ của từng campaign biến thể, đặt cạnh bản thu nhỏ của campaign gốc.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
`conf_pipeline/out/e3_mechanism_v2/report/readings_v2/budgets/`). Như các phép đọc, mỗi báo cáo đứng ngay sau campaign cuối cùng mà nó đọc.
```

bằng

```text
`conf_pipeline/out/e3_mechanism_v2/report/readings_v2/budgets/`). Như các phép đọc, mỗi báo cáo đứng ngay sau campaign cuối cùng mà nó đọc.

Phép đọc chất lượng theo chi phí ghi hai bảng. `quality_cost` ghi điểm và số giờ của từng thủ tục ở từng ngân sách. `against_protocol` đặt từng tổ hợp (ngân sách, thủ tục) cạnh tune liên tục ở ngân sách của giao thức (`--reference ec20_10`): hiệu ghép cặp trên các lần chạy mà cả hai bên đều có, khoảng tin cậy 95% trên các khối nguồn, cột `inside_margin` cho biết khoảng đó có nằm hẳn trong cộng trừ ngưỡng tương đương tuyệt đối đã khai báo hay không (`--margin 0.05`), và `hours_ratio` là tỉ lệ số giờ mỗi lần chạy, chỉ ghi giữa các ngân sách chạy trên cùng một máy với cùng số worker. Hai thủ tục giữ lại (`frozen_ensemble` và `portfolio_renewal`) có ở ba ngân sách: 5, 10 và 20 mô hình. Cả bốn tổ hợp của bộ giữ lại nhỏ (hai thủ tục, hai ngân sách nhỏ) đều nằm trong bảng, và bài phải báo cả bốn chứ không chọn một tổ hợp sau khi thấy số. Phép đọc này là phụ, nằm ngoài các họ so sánh đã khai báo.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
và các thiết lập bị ghim của ba campaign `fidelity_v2_*` (pha toàn cục của BIRCH, `n_samples_init` của HPStream).
```

bằng

```text
các thiết lập bị ghim của ba campaign `fidelity_v2_*` (pha toàn cục của BIRCH, `n_samples_init` của HPStream), và lịch lấy mẫu cố định của `lam_v2`.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
ba campaign `fidelity_v2_*` và năm ngân sách, mỗi campaign được theo ngay bởi các phép đọc và báo cáo của nó;
```

bằng

```text
ba campaign `fidelity_v2_*`, `lam_v2` và năm ngân sách, mỗi campaign được theo ngay bởi các phép đọc và báo cáo của nó;
```

- [ ] **Step 2: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_campaign_files.py`
Expected: mọi test PASS (task này không sửa mã).

- [ ] **Step 3: Cả bộ test và kế hoạch chạy**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2 --check`
Expected: một dòng nói 16 file đúng là thứ bộ sinh viết ra; mã thoát 0.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q -p no:cacheprovider` (khoảng mười một phút; nếu công cụ chạy lệnh giới hạn mười phút cho lệnh tiền cảnh thì chạy một lần ở chế độ nền của công cụ với `timeout 2400`, ghi đầu ra vào một file rồi đọc ba dòng cuối)
Expected: không test nào FAIL. Trên bản dựng thử sau Task 6: 2 740 qua, 3 bỏ qua, 19 lỗi đã biết trước; trong repo, nơi hai test bị bỏ qua ở bản sao được chạy, con số chờ đợi là 2 742 qua, 1 bỏ qua (trước kế hoạch này: 2 691 qua, 1 bỏ qua).

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | tail -4`
Expected: bước 96 là `release`; một dòng nói các giá trị tạm chưa chốt; không có gì được chạy.

- [ ] **Step 4: Câu commit gợi ý (không chạy git)**

`docs(prelock): the runbook for 96 steps, lam_v2, the kept sets and the new readings`


---

## Sửa sau các lượt rà (22/11/2026)

Kế hoạch đã được thực hiện ngày 22/11/2026. Mỗi task do một tác tử áp vào repo bằng công cụ đọc chính các khối sửa của văn bản này (test mới trước, thấy hỏng, rồi phần còn lại, bộ sinh, rồi chạy lại), và do một tác tử khác rà trên cây kỳ vọng dựng từ chính văn bản. Task 1 và 2 được duyệt ngay; Task 3, 4, 5, 6 và 7 cần sửa. Sau đó là một lượt sửa chung trực tiếp trong repo (ba tác tử sửa, mỗi tác tử một nhóm file, rồi tôi tự sửa runbook), một lượt rà toàn bộ bằng `fable` kết luận sẵn sàng để commit, bốn chỗ chữ nhỏ tôi tự sửa sau lượt rà đó, và một chỗ sửa cột tỉ lệ giờ. Cả bộ test trên trạng thái cuối: 2 755 qua, 1 bỏ qua, 19 lỗi đã biết trước (trước kế hoạch này: 2 691 qua; sau chỗ sửa cuối chỉ chạy lại các file của bộ đọc). Kế hoạch chạy vẫn có 96 bước: 39 bước thuộc pha `prelock`, 4 bước thuộc pha `probe` và 53 bước thuộc pha `run`. Sổ ghi đầy đủ mọi lượt rà, mọi phán quyết và cái giá của chúng ở `.superpowers/sdd/2026-11-21-prelock-plan-5-kept-sets-fixed-schedule-readings/progress.md`.

Người rà toàn bộ đã chạy thật ba phép đọc có `--strict` đúng như kế hoạch chạy dựng chúng, trên các bản thu nhỏ đã chạy dưới mã của kế hoạch này, và cả ba thoát với mã 0: biến thể cùng danh tính (36 trên 36 cặp cho cùng dự đoán), phép kiểm chung đoạn đầu (810 trên 810 cặp ở `e3_mechanism_v2`, 576 trên 576 ở `e8_factorial`) và phép đọc ngân sách (18 dòng trong `against_protocol`). Người đó cũng cho thấy `followup post-freeze --strict` trên bản thu nhỏ của `e3_mechanism_v2` cho `timing_audit.csv` và `contrasts.csv` giống từng byte dưới mã cũ và mã mới, nên thay đổi ở tập con "chung đoạn đầu" không làm giảm hay đổi phép kiểm thứ tự challenger, là bước chặn của pha `run`.

Những chỗ code đi khác với câu chữ ở trên:

- **Task 1.** Hai chú thích của bộ sinh nói đúng hơn: một thủ tục cố định trên luồng sinh chạy mỗi bản sinh một lần (không phải mỗi seed mô hình), và "phép đo 18 job không giữ đủ worker bận" chỉ đúng khi số worker lớn hơn 18. Bước (1) của lời chỉ cách đi tiếp nói rõ mục ghi lại vào `placeholders` phải là tên một khoá của `DECLARED`.
- **Task 2.** Một test hành vi trên MỌI tên trong `VARIANT_PROTOCOL` (hai dòng khác nhau ở đúng trường đó thì không ghép `ok`), thay cho một test chỉ đối chiếu tên đầu vào; hai câu của bộ đọc không còn nói biến thể cài đặt "được đọc cạnh lớp River nó cài lại".
- **Task 3.** Lời mô tả của `lam_v2` và các chú thích nói thẳng: trên 24 luồng sinh (mỗi luồng 100 cửa sổ) quy tắc của giao thức là hằng số 0,1, nên campaign này đo độ nhạy theo GIÁ TRỊ của λ trên các luồng cùng độ dài; nó không tự trả lời câu hỏi lịch có cần biết độ dài luồng hay không, vì quy tắc chỉ đổi theo độ dài trên các luồng thật (0,1 đến 0,5). Ba câu so bảng theo yếu tố của `lam_v2` với toàn bộ bảng của `e8_factorial` giờ nêu đúng dòng `timing` = `late`, là dòng duy nhất phủ đúng 24 luồng đó. `campaign.check_config` từ chối một campaign có khối `reference` mà `protocol.lam` cố định, vì lượt quét cứng `lam: None`.
- **Task 4.** Các dòng của một job lỗi (`run._failed_row`) không mang `wall_s`, `e_size`, `e_test` hay số đọc; bảng chi phí tính chúng là 0 giờ và có thể sập khi một dòng lỗi đứng đầu một lát. Nay số giờ là của các lần chạy ok, một job lỗi không có thời lượng được ghi, được đếm ở `n_failed` và không nằm trong số giờ (nên số giờ của một thủ tục có job lỗi bị đánh thấp), và `hours_ratio` lấy trên đúng các lần chạy mà `delta` ghép cặp. `readings_v2 budgets` có `--strict` (thoát với mã 1 sau khi ghi khi một bảng rỗng; bước thật và bước chạy thử đều dùng nó) và từ chối `--margin` không dương. Các câu về bộ giữ lại nhỏ nói đúng: nhánh giữ E mô hình của bộ tại cửa sổ dừng (E là của ngân sách, 10 hoặc 5), không phải "mọi cấu hình của đoạn đầu". Lời ghi chú của phép đọc nói `delta` khác khoảng cách giữa hai điểm của `quality_cost` theo cách dựng, `inside_margin` là khoảng 95% nằm trong ngưỡng chứ không phải kết luận của `followup equivalence`, và bảng chỉ mô tả, không điều chỉnh theo số tổ hợp. `against_protocol` thêm bốn cột (`reference`, `value`, `n_blocks_above_0`, `n_blocks_below_0`).
- **Task 5.** Câu nói mã băm `lag_pred_sha` là của dự đoán mà số đọc có độ trễ chấm điểm là sai dưới `score_partition: snapshot`: `pred_sha` và `lag_pred_sha` là mã băm của các dự đoán đưa ra lần lượt, còn ảnh chụp đầu cửa sổ có mã băm riêng (`pre_pred_sha`) chỉ nằm trong log thành viên. `readings_v2 same-identity --strict` còn thoát với mã 1 khi một cặp có dự đoán khác nhau, và chỉ đếm các cặp của thuật toán giao thức. Lời ghi chú nói giới hạn: ARI từng cửa sổ không phụ thuộc cách đặt tên các lớp trong một cửa sổ, nên hai bản chỉ khác nhau ở các cửa sổ chứa thay đổi và hiệu nhỏ theo cách dựng. Phép đọc theo yếu tố không còn sập khi một tập con chỉ có một thủ tục, và ghi bảng rỗng kèm dòng tiêu đề.
- **Task 6.** `--strict` còn đòi các số đọc được ghi (cấu hình, điểm, ARI, nhãn, khả thi) khớp nhau tới hết cửa sổ dừng, không chỉ mã băm; một thư mục có nhánh đã dừng mà không có log thành viên nay ghi `prefix.csv` với một dòng "no member log" cho mỗi cặp và nói đúng điều đó ở dòng kết luận. Tập con "chung đoạn đầu với `confstream`" của `followup post-freeze` đọc cùng bảng nên cũng loại một cặp có số đọc lệch. `prefix.csv` có thêm cột `sha_hashed_windows`. Test "phép đọc chưa có bước chạy thử" nay xét cả campaign mà bước đọc: danh sách thành mười bốn tên (`full_v2 contrasts` được thêm), không phải mười ba.
- **Ngoài kế hoạch.** Chuỗi mô tả của bộ sinh dữ liệu `benchmark/datasets/synthetic/param_drift.py` (dưới khoá) không còn nói đọc cả hai bản "cho biết bao nhiêu phần của một kết quả phụ thuộc cách gán nhãn".
- **Về cách thực hiện.** Hai test của Task 3 (đường đi của một λ cố định qua campaign, lần chạy và manifest) đã đúng ngay khi chưa có mã vì chúng chỉ ghim một hành vi vốn đã đúng, như phần đầu của task đó nói trước; mọi test mới của sáu task còn lại hỏng đúng vì thiếu mã ở lượt chạy đầu.

Còn treo, cần tác giả quyết định trước khi khoá (đã ghi cho kế hoạch 6 và 7):

- **`lam_v2` chưa trả lời có cần biết độ dài luồng hay không.** Quy tắc của giao thức khác 0,05 nhiều nhất trên luồng thật (0,2 trên `insects_abrupt_balanced` và `shuttle`, 0,25 trên `electricity`, 0,5 trên `insects_gradual_balanced`). Một bản sinh đôi của `e3_mechanism_v2` trên bốn luồng ngắn đó (320 job, hai thủ tục) qua đường `VARIANT_CAMPAIGNS` đã có là cách duy nhất để nhìn vào câu hỏi đó, và người phản biện nhiều khả năng sẽ hỏi; nó chỉ chạy một giá trị cố định, nên một khác biệt có thể chỉ do giá trị của λ và chỉ "không khác biệt" mới cho thấy một lịch không biết độ dài làm tốt bằng quy tắc. Đã làm ngày 22/11/2026, sau khi kế hoạch này được commit (`2591d2b`) và tác giả bảo thêm: campaign `lam_real_v2` chạy hai thủ tục dưới λ = 0,05 trên tám luồng thật kết thúc trước mức giới hạn, là mọi luồng mà độ dài của chính luồng đã đẩy quy tắc ra khỏi 0,1 (640 job, bốn khối nguồn; lúc đầu là bốn luồng mà quy tắc cho ít nhất 0,2, rồi tác giả chọn mở rộng), được đọc cạnh `e3_mechanism_v2`; kế hoạch chạy nhờ đó thành 100 bước (41 `prelock`, 4 `probe`, 55 `run`).
- **Thời lượng của job lỗi không được ghi.** Dòng của một job quá thời gian không có `wall_s`, nên trục chi phí của các ngân sách có job quá thời gian bị đánh thấp (một job quá thời gian đã chạy ít nhất bằng giới hạn của nó). Ghi thời gian đã trôi vào dòng lỗi (`run._failed_row`) là một thay đổi nhỏ trong mã, chỉ làm được trước khi khoá.
- **Phép đọc biến thể cùng danh tính không chứng minh được rằng cách gán nhãn không quan trọng.** Không số đọc nào đã lưu phụ thuộc nhãn qua các cửa sổ và dự đoán không được lưu, nên sau khi khoá không còn gì đọc thêm được từ 540 job của hai biến thể: `mixed_drift_same_ids` đọc đúng 0 theo cách dựng, `k_drift_same_ids` đọc hai trong 79 cửa sổ. Điều bài nói được là dạng khẳng định: số đọc của giao thức bất biến với cách đặt tên ngoài các cửa sổ có thay đổi, và các lần chạy cho cùng dự đoán.
- **Bộ giữ lại nhỏ chưa có so sánh ở cùng ngân sách.** Bảng so một bộ 5 mô hình với tune liên tục ở 20 mô hình, nên lẫn ngân sách với thủ tục. So sánh ở cùng ngân sách không cần mã mới: chạy tay `readings_v2 budgets --reference ec5_2` (hoặc `ec10_5`) với `--out` khác sau khi các lần chạy xong; hoặc thêm hai bước vào kế hoạch chạy.
- **Chi phí.** Bộ giữ lại nhỏ thêm khoảng 1 600 giờ máy, `lam_v2` khoảng 2 500 giờ máy: cộng lại khoảng 4 100 giờ, cỡ 11 ngày với 16 worker; đây là ước từ một máy khác và một giao thức cũ hơn.
- **Kế hoạch 7.** Mười bốn phép đọc của pha `run` còn chưa có bước chạy thử trên bản thu nhỏ của campaign mà chúng đọc (danh sách kèm lý do trong `tests/test_v2_campaign_files.py`); mười test khẳng định một giá trị còn nằm trong `placeholders` vẫn chờ viết lại.

---

## Quyết định của tác giả mà kế hoạch này để ngỏ

Kế hoạch này không thêm giá trị tạm nào vào file khai báo. Mười quyết định ở đầu kế hoạch đều là của người viết kế hoạch và chờ tác giả duyệt; ba quyết định có chi phí hoặc có hệ quả cho bài là:

| Quyết định | Kế hoạch làm | Đổi thì sửa ở đâu |
|---|---|---|
| Bộ giữ lại nhỏ chạy ở ngân sách nào, với thủ tục nào | `ec10_5` và `ec5_2`; `frozen_ensemble` và `portfolio_renewal` (thêm 4 860 job) | `build_v2.KEPT_SET_BUDGETS`, `KEPT_SET_ARMS` (Task 4) |
| Nhóm chạy với λ cố định | 24 luồng có thay đổi muộn, mười bản sinh, hai thủ tục (3 840 job) | `build_v2.lam_folds()`, danh sách thủ tục và seed của campaign `lam_v2` (Task 3) |
| Phép đọc ghép cặp của biến thể cùng danh tính và bảng `against_protocol` | Phép đọc phụ, ngoài các họ so sánh đã khai báo | `build_v2.DECLARED` nếu tác giả muốn khai báo chúng |

Hai quyết định của kế hoạch 4b vẫn chờ: hệ số của timeout (`build_v2.TIMEOUT_FACTOR`, phải đặt trước khi chạy pha `probe`; từ kế hoạch này nó còn phải gánh lịch cố định của `lam_v2`) và thứ tự hai nhóm của `e8_factorial`.

## Chỗ kế hoạch này đi khác bản thiết kế

- Việc L ghi "`run.py` (ghi `lam_rule`)". Kế hoạch không thêm trường đó (quyết định 6): manifest của campaign ghi `protocol.lam`, và mọi dòng kết quả đã ghi giá trị λ được dùng.
- Việc L ghi "+2 160 job" (chỉ tune liên tục, chín thuật toán). Kế hoạch chạy hai thủ tục trên tám thuật toán: 3 840 job, trong đó 1 920 job là tune đoạn đầu (quyết định 4 và 5).
- Việc K ghi "`readings_v2.BUDGET_ARMS`". Kế hoạch còn thêm bảng `against_protocol` và hai cờ `--reference`, `--margin` (quyết định 2), vì chỉ bảng điểm theo ngân sách thì chưa nói được bộ giữ lại nhỏ đứng ở đâu so với giao thức.
- Hàng 5 ghi "bổ sung các trường còn thiếu vào `VARIANT_PROTOCOL`". Kế hoạch còn thêm hằng `VARIANT_NOT_COMPARED` và hai test giữ ranh giới, và để biến thể cài đặt ra ngoài bảng theo nhóm.
- Hàng 5 ghi "các bước chạy thử trước khi khoá cho `readings_v2 factors`, `readings_v2 budgets` và `followup prefix-identity`". Kế hoạch còn cho phép kiểm chung đoạn đầu một tiêu chí đạt (`--strict`), sửa cách nó xét một mô hình bị lỗi, và giới hạn bộ nhớ của nó; hai điểm sau được tìm ra trong lúc dựng thử.

## Ngoài kế hoạch này

- Mười bốn phép đọc của pha `run` chưa có bước chạy thử trước khi khoá (danh sách kèm lý do nằm trong `tests/test_v2_campaign_files.py` sau Task 6; kế hoạch viết mười ba, một tên được thêm khi test xét cả campaign mà bước đọc, xem mục "Sửa sau các lượt rà"): các phép đọc và báo cáo của `full_v2` chưa được thử (`survivors`, `lagged-validity`, `recovery`, `figure data`, `replay`, `report`, `scaling sensitivity`, `analysis`, `robustness`, `selection`), `full_v2 contrasts`, `three scalings`, `criterion choice` và `freeze points`. Đây là việc của kế hoạch 7.
- Mười test khẳng định một giá trị còn nằm trong `placeholders` vẫn chờ kế hoạch 7 viết lại.
- Bảng `against_protocol` không có nhóm `all`, như bảng `quality_cost`. Trong hình chất lượng theo chi phí của nhóm luồng thật, khung chú thích che một phần đường của tune liên tục; chưa sửa vị trí.
- Lịch cố định không chạy trên luồng thật, và không chạy dưới các thủ tục cơ chế khác ngoài tune đoạn đầu.
- Phép đọc ghép cặp của biến thể cùng danh tính không đọc các lần chạy `default` của biến thể, vì `e3_mechanism_v2` không chạy thủ tục đó.
- Kế hoạch 6 (thừa kế trạng thái) và 7 (tích hợp) chưa viết.
