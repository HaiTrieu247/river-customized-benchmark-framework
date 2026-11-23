# Trước khi khoá, kế hoạch 6/7: mô hình con thừa kế trạng thái của mô hình cha (thử trước, rồi quyết định)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Làm việc M của bản thiết kế: cho bộ tune một cách sinh con thứ hai, như confStream gốc làm, là chép mô hình đang chạy của cha rồi đặt tham số của con ngay trên bản chép (gọi là *thừa kế*), thay cho cách hiện nay là dựng mô hình mới rồi cho học lại một cửa sổ (gọi là *dựng mới*); đo trên một lượt thử nhỏ xem thuật toán nào làm được sạch; rồi, nếu tác giả quyết định làm, thêm một campaign chạy tune liên tục và tune đoạn đầu dưới cách thừa kế, đọc ghép cặp cạnh `e3_mechanism_v2`, kèm phép đọc mức tăng của tune liên tục đổi bao nhiêu khi con thừa kế.

**Architecture:** Phần A (Task 1–4) thêm một module `benchmark/tuning/inherit.py` chứa quy tắc đặt tham số tại chỗ cho từng lớp River, một trường `EnsembleConfig.child_init` (`"fresh"` mặc định, `"inherit"`), cờ `run --child-init`, các bộ đếm trên dòng tóm tắt, và lệnh đọc `readings_v2 inheritance`; rồi chạy lượt thử. Task 5 là cổng quyết định của tác giả. Phần B (Task 6–8) chỉ làm khi tác giả quyết định làm: campaign `inherit_v2` sinh từ `build_v2`, đọc bằng bộ đọc biến thể (`--differs-in child_init`) có thêm bảng mức tăng (`--gains`), và runbook. Thừa kế là một thiết lập của giao thức, không phải một thủ tục mới, theo đúng lối `lam_v2`: hai thủ tục `confstream` và `frozen_prefix` giữ tên, thư mục kết quả riêng, mỗi lần chạy ghép với lần chạy sinh đôi của nó trong `e3_mechanism_v2`.

**Tech Stack:** Python 3 (venv của repo), pytest, numpy, pandas; River ở cây `river/` bên cạnh (chỉ đọc).

**Spec:** `docs/superpowers/specs/2026-11-19-prelock-design.md` (việc M, hàng 6 của bảng kế hoạch, bảng mức khả thi của việc M), mục 2.4 và điểm yếu III.1 của `docs/ECML2027_WEAKNESSES_AND_PLAN.md`, ghi chú độ lệch so với confStream của MOA (ngày 07/10, mục 1: con mới chép mô hình cha rồi đổi tham số tại chỗ). Kế hoạch 1–5 đã vào repo; kế hoạch này viết trên commit `4213a04`.

## Cách kế hoạch này được viết

Theo lời tác giả ngày 21/11/2026, kế hoạch này chỉ đọc mã để viết đúng tên hàm và chỗ sửa; không có đoạn nào được dựng thử, không test nào được chạy lúc viết. Mã trong các task là mã phác thảo: tên, chữ ký, quy tắc và test là phần đã cân nhắc; chi tiết như vị trí chèn chính xác trong một hàm dài được nêu bằng lời kèm chỗ neo, người thực hiện đọc chỗ đó rồi chèn. Mọi bước "chạy, thấy hỏng" và "chạy lại" làm lúc thực hiện, trong repo.

## Các quyết định chờ tác giả duyệt

Mười hai quyết định dưới đây là đề xuất của tôi. Bốn quyết định đầu ảnh hưởng tới mã của phần A nên cần duyệt trước khi thực hiện; các quyết định còn lại có thể chốt ở cổng (Task 5), khi đã có số của lượt thử.

| # | Quyết định | Đề xuất | Phương án khác và cái giá |
|---|---|---|---|
| 1 | Thuật toán của lượt thử | SOStream, DBSTREAM, DenStream (quy tắc cũng phủ `DenStreamPatched`, `DenStreamPatchedFast`), CluStream | Bỏ SOStream (bản kế hoạch gói việc 2 chỉ nêu DBSTREAM, DenStream, CluStream): đỡ một quy tắc, nhưng SOStream là thuật toán duy nhất cùng với DBSTREAM được đánh giá là làm được chính xác, và rẻ |
| 2 | Thuật toán không làm | HPStream (và `HPStreamStableLabels`), BIRCH, STREAMKMeans, RepStream. HPStream: mỗi cụm giữ tập chiều chọn lúc sinh, và đổi `max_clusters`, `n_projected_dimensions`, `decaying_factor` cần quy tắc mới cho cụm đang có; BIRCH: đổi `threshold`, `branching_factor` phải chèn lại các lá, và các lần gộp không hoàn tác được; STREAMKMeans (`n_clusters`) và RepStream (`k`) gắn tham số vào cấu trúc lúc dựng | Viết quy tắc cho HPStream: thêm khoảng một ngày và ba quy tắc tự đặt mà bài phải mô tả |
| 3 | Khi không đặt tại chỗ được | Con được dựng mới như hiện nay (mô hình mới, học lại cửa sổ vừa qua); mỗi lần sinh ghi đường đi (`in_place` hay `fresh`) và lý do. Tỉ lệ con thừa kế được báo theo thuật toán | Như confStream của MOA: dựng mô hình mới rồi cho học các tâm micro-cluster của cha. River không có cách nạp một tâm kèm trọng số dùng chung cho mọi thuật toán (DenStream đếm mỗi lần học là một điểm, CluStream nhận `w`), nên mỗi thuật toán lại cần một quy tắc, và đó là thêm một chỗ lệch phải mô tả |
| 4 | Phần suy giảm còn treo khi đổi hệ số quên (DBSTREAM `fading_factor`, DenStream `decaying_factor`) | Không xả. Trạng thái được chép nguyên, chỉ các trường River suy ra từ tham số lúc dựng được tính lại (DenStream `_time_period` và hệ số quên trên từng micro-cluster), và các bộ nhớ đệm bị bỏ. Hệ quả cần ghi trong bài: khoảng thời gian từ lần cập nhật cuối của một micro-cluster tới lúc sinh con được tính suy giảm theo hệ số của con | Xả trước khi đổi (nhân trọng số với phần suy giảm theo hệ số cũ rồi đặt mốc cập nhật là hiện tại). Với DBSTREAM, bước gom cụm so trọng số đã lưu (chưa suy giảm tới hiện tại) với `minimum_weight`, nên xả làm con thấy trọng số khác với cha ngay cả khi tham số không đổi gì ở phần gom cụm; với DenStream, River không cho suy giảm vào `N` khi chèn điểm, nên xả cũng đổi hành vi về sau. Cả hai đều là quy tắc tự đặt |
| 5 | CluStream đổi `n_macro_clusters` hoặc `sigma` | Dựng lại bước k-means trên các tâm micro-cluster ngay lúc sinh con, đúng như River làm sau mỗi `time_gap` | Để tới lần dựng lại kế tiếp: tới 100 điểm đầu của cửa sổ kế (10% cửa sổ) con dự đoán bằng phân cụm của cha |
| 6 | CluStream đổi `max_micro_clusters` | Không đặt tại chỗ được: con dựng mới, lý do được ghi. Tỉ lệ con thừa kế của CluStream vì thế thấp ở đầu luồng và tăng dần khi độ rộng lấy mẫu co lại; lượt thử đo con số này | Gộp hoặc tách micro-cluster cho khớp số mới: một quy tắc tự đặt không có trong River hay MOA (MOA cũng không đổi `m` tại chỗ) |
| 7 | Tham số vô tác dụng sau khởi tạo (DenStream `n_samples_init` khi mô hình đã khởi tạo) | Giữ nguyên không gian tìm kiếm như `e3_mechanism_v2`, để hai thư mục chỉ khác nhau ở `child_init`; mỗi lần sinh ghi tham số đổi mà không tác dụng (`inert`) | Ghim tham số đó: không gian khác `e3_mechanism_v2`, bộ đọc biến thể sẽ báo khác giao thức |
| 8 | Thế hệ đầu (con của cấu hình xuất phát ở cửa sổ 0) | Dựng mới như hiện nay: cha chỉ mới học một cửa sổ, và giữ được bước hiệu chuẩn giống `e3_mechanism_v2` | Thừa kế cả thế hệ đầu |
| 9 | Đặt tên trong mã | Thiết lập `child_init` của giao thức (cờ `--child-init`, khoá `protocol.child_init` của campaign), không phải thủ tục mới `confstream_inherit` như bản thiết kế viết. Lý do: bộ đọc biến thể ghép theo tên thủ tục; giữ tên thì mỗi lần chạy có sinh đôi trong `e3_mechanism_v2`, như `lam_v2` | Hai thủ tục mới `confstream_inherit`, `frozen_prefix_inherit`: cần bộ đọc ghép theo cặp tên |
| 10 | Thủ tục trong campaign | `confstream` và `frozen_prefix`, cả hai dưới cách thừa kế. Có cả hai thì đọc được mức tăng của tune liên tục so với tune đoạn đầu khi con thừa kế, đặt cạnh mức tăng ấy trong `e3_mechanism_v2`: đây là câu trả lời cho điểm yếu III.1. Tune đoạn đầu rẻ hơn nhiều (chỉ tune 20 cửa sổ) | Chỉ `confstream`: nửa số job nhưng chỉ biết điểm của tune liên tục đổi bao nhiêu, không biết mức tăng đổi bao nhiêu |
| 11 | Luồng và seed của campaign | Bảy luồng thật, mỗi khối nguồn một luồng (luồng đầu của khối trong `REAL_FOLDS_V2`: covtype, kdd99, insects_abrupt_balanced, electricity, shuttle, rialto, sensor), năm seed của bộ tune; bốn luồng drift tham số, mười bản sinh; đúng seed và bản sinh của `e3_mechanism_v2`. Mỗi thuật toán × thủ tục là 75 job, tức 150 job cho mỗi thuật toán | Cả 13 luồng thật: thêm 30 job mỗi thuật toán × thủ tục, và INSECTS chiếm bảy trong 13 luồng mà vẫn chỉ là một khối |
| 12 | Tiêu chí "làm được sạch" ở cổng | Ba điều, không điều nào đọc ARI (để không chọn thuật toán theo kết quả): (a) mọi test của quy tắc qua; (b) trên lượt thử, ít nhất 80% số con có cha được đặt tại chỗ (giá trị tạm của tôi); (c) tỉ lệ đánh giá thành viên báo lỗi không cao hơn bên dựng mới quá 1 điểm phần trăm (giá trị tạm). Thời gian chạy được báo để lập ngân sách, không phải điều kiện | Không có ngưỡng, tác giả nhìn bảng rồi quyết |

Về chi phí. Lượt thử (Task 4): 4 thuật toán × 3 luồng × 1 seed × 2 cách sinh con, dưới thủ tục `confstream`, đủ độ dài: 24 job. Ước thô vài giờ tới nửa ngày trên máy tám nhân, CluStream chiếm phần lớn; con số thật có sau khi chạy. Campaign `inherit_v2` (phần B): 150 job cho mỗi thuật toán được giữ, tức 600 job với cả bốn. Bản kế hoạch gói việc 2 ước 580 giờ máy cho 225 job một thủ tục với ba thuật toán (55 giờ nếu bỏ CluStream); thêm thủ tục tune đoạn đầu, theo tỉ lệ đo ở kế hoạch 5 (0,30 so với 1,04 giờ), là khoảng 750 giờ, hoặc khoảng 75 giờ nếu bỏ CluStream. Cách thừa kế bỏ bước học lại cửa sổ nhưng thêm một lần chép mô hình và mang trạng thái lớn hơn, nên thời gian có thể lệch theo cả hai hướng; lượt thử đo tỉ lệ này.

## Global Constraints

- Không sửa cây `river/` (`AGENTS.md`). Quy tắc đặt tham số đọc và ghi thuộc tính của đối tượng River từ phía framework; chỗ nào phải chép một công thức của River (DenStream `_time_period`, bước k-means của CluStream) thì ghi dòng nguồn trong chú thích và có test so với mô hình River dựng mới.
- Mặc định không đổi: `child_init="fresh"` cho mọi job, mọi campaign hiện có. Một job, một dòng kết quả hay một sự kiện vòng đời dưới `fresh` không có trường mới nào ngoài `child_init` trên dòng tóm tắt; file campaign hiện có không đổi một byte ở phần A.
- Thuật toán không có quy tắc: dưới `--child-init inherit`, `run` từ chối ngay lúc lập job; trong bộ tune, con của nó đi đường dựng mới kèm lý do (lớp phòng vệ thứ hai).
- Một quy tắc chỉ áp cho đúng lớp có tên trong bảng của nó (`type(model).__name__`), không theo cây kế thừa: một lớp con mới phải được thêm vào bảng một cách tường minh.
- File campaign là file sinh: sửa `conf_pipeline/campaigns/build_v2.py` rồi chạy `.venv/bin/python -m conf_pipeline.campaigns.build_v2`; không sửa tay file JSON (phần B).
- Kế hoạch này không thêm giá trị tạm nào vào file khai báo (`declared_v2.json`) và không thêm test nào hỏng vào ngày tác giả làm rỗng `placeholders`. Phép đọc của `inherit_v2` nằm ngoài các họ so sánh đã khai báo, như `lam_v2`.
- Lượt thử ghi vào `conf_pipeline/out/_inherit_pilot/`, một thư mục mới không bước nào của kế hoạch chạy đọc. KHÔNG chạy `python -m conf_pipeline.runall --execute` trên `conf_pipeline/campaigns/v2_all.json`, và không chạy `label_reach` vào `conf_pipeline/out/`.
- Mọi chỉ dẫn sửa nằm trong một hàm hoặc một danh sách; giữ nguyên mọi thứ kế hoạch không nhắc tới, nhất là dòng `if __name__ == "__main__":` ở cuối module.
- Lệnh con mới của `readings_v2` có ít nhất một test đi qua `main([...])` và một test chạy qua `subprocess`.
- Chạy test bằng `PYTHONHASHSEED=0 .venv/bin/python -m pytest` từ gốc repo. Không chạy vòng chờ nền kiểu `while pgrep -f pytest`.
- Docstring và chú thích trong code viết bằng tiếng Anh; đoạn của `docs/FULL_RUN_V2.md` viết bằng tiếng Việt, văn xuôi.
- Không commit, không stage, không stash: tác giả tự commit. Bước cuối của mỗi task ghi câu commit gợi ý vào báo cáo.

## Review Focus

Năm loại đầu vào mà bản thiết kế ngầm đòi nhưng dễ hỏng nhất, mỗi loại đã có test ở task sở hữu nó:

1. **Cha không có mô hình** (cấu hình River không chạy được, `member.error`): con phải đi đường dựng mới với lý do "the parent has no model", không ném lỗi (Task 2).
2. **Cha DenStream còn đang gom đoạn khởi tạo** và con có `n_samples_init` không lớn hơn số điểm cha đã gom: River so bằng `==` nên mô hình sẽ không bao giờ khởi tạo; con phải đi đường dựng mới (Task 1).
3. **Con trùng tham số với cha** (độ rộng lấy mẫu đã co nhỏ): con là bản chép đúng của cha, dự đoán trùng từng điểm (Task 1).
4. **Bản chép dùng chung đối tượng với cha:** con học thêm mà cha đổi theo là lỗi chép nông; sau khi con học một cửa sổ, dự đoán của cha phải giữ nguyên (Task 1).
5. **Thuật toán không có quy tắc dưới `--child-init inherit`:** `run` từ chối và nêu tên thuật toán; trong bộ tune, con đi đường dựng mới kèm lý do (Task 2, Task 3).

## Định nghĩa dùng trong kế hoạch này

- **Dựng mới** (`fresh`): con là một mô hình River dựng bằng tham số của con rồi học lại cửa sổ vừa qua (`window.warm_start`): cách duy nhất của bộ tune cho tới nay.
- **Thừa kế** (`inherit`): con là bản chép sâu (`copy.deepcopy`) của adapter của cha, lấy sau khi cha đã học cửa sổ vừa qua, rồi tham số của con được đặt lên bản chép bằng quy tắc của lớp River đó; không học lại cửa sổ.
- **Đường đi của một lần sinh:** `in_place` (thừa kế thành công) hoặc `fresh` (dựng mới, vì cấu hình là `fresh`, vì con không có cha thừa kế được, hoặc vì quy tắc từ chối). Chỉ con của bộ lấy mẫu tiến hoá (`origin == "evolutionary"`) được thử thừa kế.
- **Tham số vô tác dụng** (`inert`): tham số con đổi so với cha mà, trên trạng thái đã chép, không còn tác dụng gì (DenStream `n_samples_init` sau khởi tạo).

## Bản đồ file

| File | Việc | Task |
|---|---|---|
| `benchmark/tuning/inherit.py` (mới) | Quy tắc đặt tham số tại chỗ theo lớp River; `inherit_model`, `supports`, `CHILD_INITS` | 1 |
| `tests/test_tuning_inherit.py` (mới) | Test của từng quy tắc và năm loại đầu vào ở trên | 1 |
| `benchmark/tuning/confstream.py` | `EnsembleConfig.child_init`; `_new_member` thử thừa kế cho con tiến hoá; sự kiện sinh ghi đường đi | 2 |
| `tests/test_child_init.py` (mới) | Bộ tune dưới hai cách sinh con | 2, 3 |
| `conf_pipeline/run.py` | `--child-init`, trường của job, từ chối thuật toán không có quy tắc, bộ đếm trên dòng tóm tắt | 3 |
| `conf_pipeline/manifest.py` | `_LATER_ARM_FIELDS["child_init"] = "fresh"` | 3 |
| `conf_pipeline/readings_v2.py` | `child_init` vào `VARIANT_PROTOCOL` (Task 3); lệnh `inheritance` (Task 4); `variant --gains` (Task 7) | 3, 4, 7 |
| `tests/test_v2_readings.py` | Danh sách `PROTOCOL_FIELDS` viết tay thêm `child_init`; test của hai lệnh đọc | 3, 4, 7 |
| `docs/INHERIT_PILOT.md` (mới) | Bảng của lượt thử và quyết định ở cổng | 4, 5 |
| `conf_pipeline/campaign.py` | Khoá tuỳ chọn `protocol.child_init`: kiểm giá trị, truyền `--child-init` | 6 |
| `conf_pipeline/campaigns/build_v2.py` và các file sinh | Campaign `inherit_v2`, `INHERIT_ALGOS`, `inherit_folds()`, `VARIANT_CAMPAIGNS`, bản thu nhỏ, ghi chú của timeout, các bước | 6 |
| `tests/test_v2_campaign_files.py`, `tests/test_conf_campaign.py` | Campaign mới, danh sách bước, câu ghi chú của timeout | 6 |
| `docs/FULL_RUN_V2.md`, `docs/superpowers/specs/2026-11-19-prelock-design.md` | Runbook và hàng 6 của bản thiết kế | 8 |

---

# Phần A: cách sinh con thừa kế và lượt thử

### Task 1: Quy tắc đặt tham số tại chỗ (`benchmark/tuning/inherit.py`)

**Files:**
- Create: `benchmark/tuning/inherit.py`
- Test: `tests/test_tuning_inherit.py`

**Interfaces:**
- Consumes: `benchmark.algorithms.adapter.ClustererAdapter` (trường `model`, `params`); `benchmark.algorithms.registry.get_algorithm(name, scaler="none", **params) -> ClustererAdapter`; `benchmark.tuning.cluster_identity.snapshot_labels(adapter, xs) -> list` (dùng trong test).
- Produces:
  - `CHILD_INITS: tuple[str, ...] = ("fresh", "inherit")`
  - `INIT_PATHS: tuple[str, ...] = ("in_place", "fresh")`
  - `class CannotInherit(Exception)`
  - `@dataclass(frozen=True) class Inheritance: path: str; reason: str | None = None; changed: tuple[str, ...] = (); inert: tuple[str, ...] = ()`
  - `RULES: dict[str, Callable[[object, dict, tuple[str, ...]], tuple[str, ...]]]` (tên lớp River → quy tắc nhận `(model, new_params, changed)`, trả các tham số vô tác dụng)
  - `NOT_SUPPORTED: dict[str, str]` (tên lớp → lý do, để thông báo lỗi)
  - `rule_for(model) -> Callable | None`
  - `supports(algo: str) -> bool` (tên trong registry)
  - `inherit_model(parent: ClustererAdapter, parent_params: dict, child_params: dict) -> tuple[ClustererAdapter | None, Inheritance]`

Dữ kiện đọc từ River (cây `river/river/cluster/`, chỉ đọc), làm căn cứ cho từng quy tắc:

- `sostream.py`: `alpha`, `min_pts`, `merge_threshold` được đọc lúc dùng (dòng 181, 214, 241, 266); không trường nào được suy ra từ chúng lúc dựng. Ba tham số còn lại của không gian là giá trị ghim.
- `dbstream.py`: cả năm tham số được đọc lúc dùng (`_update`, `_cleanup`, `_generate_weighted_adjacency_matrix`, `learn_one`); trọng số của micro-cluster lưu dưới dạng (trọng số ở lần cập nhật cuối, mốc cập nhật cuối) và suy giảm được tính lúc đọc (dòng 198, 249); `_recluster` dùng lại kết quả khi `clustering_is_up_to_date` (dòng 379), nên cờ này phải được hạ khi `minimum_weight` hay `intersection_factor` đổi.
- `denstream.py`: `epsilon`, `mu` đọc lúc dùng; `_time_period` được tính một lần lúc dựng từ `decaying_factor`, `mu`, `beta` (dòng 171–173); mỗi micro-cluster giữ `decaying_factor` của riêng nó, đặt lúc sinh (dòng 229, 237, 306, 410); `insert` không cho suy giảm vào `N` (dòng 490–500), suy giảm chỉ tính lúc đọc trọng số (dòng 433); khởi tạo xảy ra khi `len(_init_buffer) == n_samples_init` (dòng 322), sau đó `_init_buffer` bị xoá. `DenStreamPatchedFast` (framework) giữ `_offline_cache` trong `__dict__`.
- `clustream.py`: `n_macro_clusters`, `micro_cluster_r_factor` đọc lúc dùng; `sigma` không phải tham số của CluStream mà nằm trong `kwargs` và chuyển cho `KMeans` ở mỗi lần dựng lại bước k-means (dòng 252–263); `max_micro_clusters` quyết định số micro-cluster lúc khởi tạo, mốc thời gian ở khởi tạo và `relevance_stamp` (dòng 156, 219–223).

- [ ] **Step 1: Viết test trước**

Tạo `tests/test_tuning_inherit.py`:

```python
"""State inheritance (benchmark.tuning.inherit): a child set in place on a copy of its parent's model."""

from __future__ import annotations

import copy
import random

import pytest

from benchmark.algorithms.registry import get_algorithm
from benchmark.tuning import inherit as IH
from benchmark.tuning.cluster_identity import snapshot_labels

#: Two parameter sets per algorithm, both inside the protocol's space (conf_pipeline/spaces.py), the fixed values
#: included. B differs from A in every tuned parameter but CluStream's max_micro_clusters (task 1, rule of CluStream).
PARAMS = {
    "SOStream": (
        {"alpha": 0.1, "min_pts": 2, "merge_threshold": 1.0, "fading_factor": 0.1, "fade_threshold": 0.1,
         "fading_interval": 100, "stream_speed": 1},
        {"alpha": 0.3, "min_pts": 4, "merge_threshold": 0.5}),
    "DBSTREAM": (
        {"clustering_threshold": 1.0, "fading_factor": 0.01, "cleanup_interval": 2, "intersection_factor": 0.3,
         "minimum_weight": 1.0},
        {"clustering_threshold": 0.5, "fading_factor": 0.05, "cleanup_interval": 10, "intersection_factor": 0.2,
         "minimum_weight": 2.0}),
    "DenStream": (
        {"epsilon": 0.5, "mu": 2.5, "decaying_factor": 0.25, "n_samples_init": 200, "beta": 0.75, "stream_speed": 100},
        {"epsilon": 1.0, "mu": 4.0, "decaying_factor": 0.1, "n_samples_init": 500}),
    "DenStreamPatchedFast": (
        {"epsilon": 0.5, "mu": 2.5, "decaying_factor": 0.25, "n_samples_init": 200, "beta": 0.75, "stream_speed": 100},
        {"epsilon": 1.0, "mu": 4.0, "decaying_factor": 0.1, "n_samples_init": 500}),
    "CluStream": (
        {"n_macro_clusters": 3, "max_micro_clusters": 50, "micro_cluster_r_factor": 2, "sigma": 1.0, "time_gap": 100},
        {"n_macro_clusters": 5, "max_micro_clusters": 50, "micro_cluster_r_factor": 4, "sigma": 0.5}),
}
ALGOS = tuple(PARAMS)


def _points(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        c = i % 3
        out.append({"a": 4.0 * c + rng.gauss(0, 0.3), "b": (2.0 if c == 1 else 0.0) + rng.gauss(0, 0.3)})
    return out


def _adapter(algo: str, params: dict):
    return get_algorithm(algo, scaler="none", **params)


def _learn(adapter, xs) -> None:
    for x in xs:
        adapter.learn_only(dict(x))


def _ab(algo: str) -> tuple[dict, dict]:
    a, b = PARAMS[algo]
    return dict(a), {**a, **b}


@pytest.mark.parametrize("algo", ALGOS)
def test_every_algorithm_of_the_pilot_has_a_rule_and_its_registry_name_is_supported(algo):
    assert IH.rule_for(_adapter(algo, _ab(algo)[0]).model) is not None
    assert IH.supports(algo)


@pytest.mark.parametrize("algo", ["STREAMKMeans", "RepStream", "BIRCH", "HPStream", "HPStreamStableLabels", "KMeans"])
def test_an_algorithm_without_a_rule_falls_back_to_a_fresh_child_with_the_reason(algo):
    parent = get_algorithm(algo, scaler="none")
    child, how = IH.inherit_model(parent, dict(parent.params), dict(parent.params))
    assert child is None and how.path == "fresh" and type(parent.model).__name__ in how.reason
    assert not IH.supports(algo)


@pytest.mark.parametrize("algo", ALGOS)
def test_a_child_set_on_an_unlearned_copy_runs_as_a_model_built_with_its_parameters(algo):
    """Every tuned parameter is handled: on a model that has learned nothing, setting B in place equals building B."""
    a, b = _ab(algo)
    child, how = IH.inherit_model(_adapter(algo, a), a, b)
    assert how.path == "in_place", how.reason
    fresh = _adapter(algo, b)
    xs = _points(900, 1)
    _learn(child, xs)
    _learn(fresh, xs)
    probe = _points(120, 2)
    assert snapshot_labels(child, probe) == snapshot_labels(fresh, probe)


@pytest.mark.parametrize("algo", ALGOS)
def test_a_child_with_its_parents_parameters_is_an_exact_copy_of_the_parent(algo):
    a, _ = _ab(algo)
    parent = _adapter(algo, a)
    _learn(parent, _points(600, 3))
    child, how = IH.inherit_model(parent, a, dict(a))
    assert how.path == "in_place" and how.changed == ()
    probe = _points(120, 4)
    assert snapshot_labels(child, probe) == snapshot_labels(parent, probe)


@pytest.mark.parametrize("algo", ALGOS)
def test_setting_b_then_a_again_gives_back_the_parent(algo):
    """The rule touches only what the parameters reach: there and back leaves the parent's model (600 points end on
    CluStream's k-means rebuild, time_gap 100, so its macro step is the one the parent built last)."""
    a, b = _ab(algo)
    parent = _adapter(algo, a)
    _learn(parent, _points(600, 5))
    there, _ = IH.inherit_model(parent, a, b)
    back, how = IH.inherit_model(there, b, a)
    assert how.path == "in_place"
    probe = _points(120, 6)
    assert snapshot_labels(back, probe) == snapshot_labels(parent, probe)


@pytest.mark.parametrize("algo", ALGOS)
def test_the_child_shares_no_state_with_its_parent(algo):
    a, b = _ab(algo)
    parent = _adapter(algo, a)
    _learn(parent, _points(600, 7))
    probe = _points(120, 8)
    before = snapshot_labels(parent, probe)
    child, _ = IH.inherit_model(parent, a, b)
    _learn(child, _points(600, 9))
    assert snapshot_labels(parent, probe) == before
    assert child.model is not parent.model and child.params == {**parent.params, **b}


def test_dbstream_keeps_its_micro_clusters_as_they_are_and_reclusters():
    a, b = _ab("DBSTREAM")
    parent = _adapter("DBSTREAM", a)
    _learn(parent, _points(600, 10))
    parent.model.predict_one({"a": 0.0, "b": 0.0})            # the parent's clustering is up to date
    child, _ = IH.inherit_model(parent, a, b)
    m, p = child.model, parent.model
    assert {i: (mc.weight, mc.last_update) for i, mc in m._micro_clusters.items()} == \
           {i: (mc.weight, mc.last_update) for i, mc in p._micro_clusters.items()}
    assert m.s == p.s and m.s_t == p.s_t
    assert m.fading_factor == b["fading_factor"] and m.clustering_is_up_to_date is False


@pytest.mark.parametrize("algo", ["DenStream", "DenStreamPatchedFast"])
def test_denstream_recomputes_what_river_derives_at_construction(algo):
    a, b = _ab(algo)
    parent = _adapter(algo, a)
    _learn(parent, _points(900, 11))
    assert parent.model.initialized
    child, how = IH.inherit_model(parent, a, b)
    m = child.model
    assert m._time_period == _adapter(algo, b).model._time_period
    assert all(mc.decaying_factor == b["decaying_factor"]
               for mc in (*m.p_micro_clusters.values(), *m.o_micro_clusters.values()))
    assert "_offline_cache" not in m.__dict__
    assert how.inert == ("n_samples_init",)


def test_denstream_patched_fast_still_predicts_what_denstream_patched_predicts_after_inheriting():
    a, b = _ab("DenStreamPatchedFast")
    fast, slow = _adapter("DenStreamPatchedFast", a), _adapter("DenStreamPatched", a)
    xs = _points(900, 12)
    _learn(fast, xs)
    _learn(slow, xs)
    probe = _points(120, 13)
    snapshot_labels(fast, probe)                               # fill the fast variant's cache under A
    cf, _ = IH.inherit_model(fast, a, b)
    cs, _ = IH.inherit_model(slow, a, b)
    more = _points(300, 14)
    _learn(cf, more)
    _learn(cs, more)
    assert snapshot_labels(cf, probe) == snapshot_labels(cs, probe)


def test_denstream_still_buffering_inherits_only_while_the_new_buffer_size_is_ahead():
    a, _ = _ab("DenStream")
    parent = _adapter("DenStream", {**a, "n_samples_init": 500})
    _learn(parent, _points(300, 15))
    assert not parent.model.initialized
    ahead, how = IH.inherit_model(parent, {**a, "n_samples_init": 500}, {**a, "n_samples_init": 400})
    assert how.path == "in_place" and how.inert == ()
    behind, how = IH.inherit_model(parent, {**a, "n_samples_init": 500}, {**a, "n_samples_init": 200})
    assert behind is None and how.path == "fresh" and "n_samples_init" in how.reason


def test_clustream_rebuilds_its_macro_step_and_refuses_a_new_micro_cluster_count():
    a, b = _ab("CluStream")
    parent = _adapter("CluStream", a)
    _learn(parent, _points(600, 16))
    child, how = IH.inherit_model(parent, a, b)
    assert how.path == "in_place"
    assert child.model._kmeans_mc.n_clusters == b["n_macro_clusters"]
    assert child.model.kwargs["sigma"] == b["sigma"] and child.model._kmeans_mc.sigma == b["sigma"]
    gone, how = IH.inherit_model(parent, a, {**b, "max_micro_clusters": 80})
    assert gone is None and how.path == "fresh" and "max_micro_clusters" in how.reason


def test_a_parameter_the_model_does_not_know_falls_back_to_a_fresh_child():
    a, _ = _ab("DBSTREAM")
    parent = _adapter("DBSTREAM", a)
    child, how = IH.inherit_model(parent, a, {**a, "not_a_parameter": 1})
    assert child is None and how.path == "fresh" and "not_a_parameter" in how.reason
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_tuning_inherit.py -q`
Expected: hỏng khi thu test với `ModuleNotFoundError: No module named 'benchmark.tuning.inherit'`.

- [ ] **Step 3: Viết module**

Tạo `benchmark/tuning/inherit.py`:

```python
"""State inheritance: a child configuration set in place on a copy of its parent's model.

confStream (Carnein et al., 2020, Sec. 3; MOA's ``moa.clusterers.meta.ConfStream``) gives a new configuration the
running model of its parent with the child's parameters set on it, and builds a model anew only where a parameter
cannot be changed on a running model. The tuner's other way (``EnsembleConfig.child_init="fresh"``, the default) builds
every child anew and replays the last window into it.

A rule here is written per River class, from River's own code (river/river/cluster/, read only): it sets the child's
parameters on a deep copy of the parent's model, recomputes what River derives from them at construction, drops what a
framework subclass caches, and raises ``CannotInherit`` where a parameter is fixed at construction. The stored state is
copied as it is: where River decays a weight lazily from a micro-cluster's last update, the time since that update is
decayed under the child's factor (no pending decay is flushed under the parent's). A rule applies to the exact class
it is listed under (``type(model).__name__``), never to a subclass by inheritance: a new subclass is added explicitly.
"""

from __future__ import annotations

import copy
import inspect
import math
from dataclasses import dataclass
from typing import Callable

#: ``EnsembleConfig.child_init``: build every child anew (the tuner's rule until now), or try inheritance first.
CHILD_INITS: tuple[str, ...] = ("fresh", "inherit")
#: How one child came about (``Inheritance.path``).
INIT_PATHS: tuple[str, ...] = ("in_place", "fresh")


class CannotInherit(Exception):
    """The child's parameters cannot be set on a copy of its parent's model; the message says why."""


@dataclass(frozen=True)
class Inheritance:
    """One child's way into the ensemble: ``path`` (``INIT_PATHS``), why it fell back to a fresh model, the
    parameters it changed against its parent, and those of them that act on nothing in the copied state."""

    path: str
    reason: str | None = None
    changed: tuple[str, ...] = ()
    inert: tuple[str, ...] = ()


def _constructor_names(model) -> set[str]:
    return {n for n, p in inspect.signature(type(model).__init__).parameters.items()
            if n != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}


def _set(model, name: str, value) -> None:
    """Set one constructor parameter on ``model``: an attribute of that name, or an entry of the ``kwargs`` River
    keeps for a model that passes extra keywords on (CluStream's ``sigma`` goes to its k-means)."""
    if name in _constructor_names(model):
        setattr(model, name, value)
    elif isinstance(getattr(model, "kwargs", None), dict):
        model.kwargs[name] = value
    else:
        raise CannotInherit(f"{type(model).__name__} has no parameter {name!r}")


def _read_at_use(model, new: dict, changed: tuple[str, ...]) -> tuple[str, ...]:
    """SOStream: every tuned parameter is read where it is used and nothing is derived from it."""
    for k in changed:
        _set(model, k, new[k])
    return ()


def _dbstream(model, new: dict, changed: tuple[str, ...]) -> tuple[str, ...]:
    """DBSTREAM: every parameter is read where it is used; the macro clustering is rebuilt on the next prediction."""
    for k in changed:
        _set(model, k, new[k])
    model.clustering_is_up_to_date = False
    return ()


def _denstream(model, new: dict, changed: tuple[str, ...]) -> tuple[str, ...]:
    """DenStream and the framework's DenStreamPatched, DenStreamPatchedFast. ``n_samples_init`` acts only while the
    model buffers its initialisation; River initialises when the buffer reaches it exactly (``==``), so a child whose
    value is not ahead of the points already buffered cannot inherit. ``_time_period`` is recomputed as River computes
    it at construction (denstream.py, ``__init__``), every micro-cluster takes the child's ``decaying_factor`` (River
    stamps each one with the model's at its creation), and DenStreamPatchedFast's offline cache is dropped."""
    inert = []
    if "n_samples_init" in changed:
        if model.initialized:
            inert.append("n_samples_init")
        elif len(model._init_buffer) >= new["n_samples_init"]:
            raise CannotInherit(f"n_samples_init {new['n_samples_init']} is not ahead of the "
                                f"{len(model._init_buffer)} points the parent has already buffered")
    for k in changed:
        _set(model, k, new[k])
    mb = model.mu * model.beta
    if not mb > 1:
        raise CannotInherit(f"mu * beta = {mb} must exceed 1")
    model._time_period = math.ceil((1 / model.decaying_factor) * math.log(mb / (mb - 1)))
    if "decaying_factor" in changed:
        for mc in (*model.p_micro_clusters.values(), *model.o_micro_clusters.values()):
            mc.decaying_factor = model.decaying_factor
    model.__dict__.pop("_offline_cache", None)
    return tuple(inert)


def _clustream_offline(model) -> None:
    """CluStream's macro step as River runs it after every ``time_gap`` (clustream.py, ``learn_one``): a k-means over
    the micro-cluster centres, built with the model's ``n_macro_clusters``, ``seed`` and ``kwargs``."""
    from river import cluster

    model._mc_centers = {i: mc.center for i, mc in model.micro_clusters.items()}
    model._kmeans_mc = cluster.KMeans(n_clusters=model.n_macro_clusters, seed=model.seed, **model.kwargs)
    for center in model._mc_centers.values():
        model._kmeans_mc.learn_one(center)
    model.centers = model._kmeans_mc.centers


def _clustream(model, new: dict, changed: tuple[str, ...]) -> tuple[str, ...]:
    """CluStream: ``max_micro_clusters`` sets the micro-cluster count, the initialisation's time stamps and the
    relevance stamps, so it cannot change on a running model (MOA's confStream does not change it either). A new
    ``n_macro_clusters`` or k-means keyword rebuilds the macro step at once, when the parent has built one."""
    if "max_micro_clusters" in changed:
        raise CannotInherit("max_micro_clusters is fixed at construction (the micro-cluster count, the "
                            "initialisation's time stamps and the relevance stamps)")
    for k in changed:
        _set(model, k, new[k])
    macro = {"n_macro_clusters", *model.kwargs}
    if model._kmeans_mc is not None and macro & set(changed):
        _clustream_offline(model)
    return ()


#: River class name -> rule ``(model, child_params, changed) -> inert parameters``.
RULES: dict[str, Callable[[object, dict, tuple[str, ...]], tuple[str, ...]]] = {
    "SOStream": _read_at_use,
    "DBSTREAM": _dbstream,
    "DenStream": _denstream,
    "DenStreamPatched": _denstream,
    "DenStreamPatchedFast": _denstream,
    "CluStream": _clustream,
}
#: Why the protocol's other algorithms have no rule (docs/superpowers/plans/2026-11-23-prelock-plan-6-state-inheritance.md,
#: decision 2). Their children are built anew under either setting.
NOT_SUPPORTED: dict[str, str] = {
    "HPStream": "every cluster keeps the dimensions chosen at its birth: max_clusters, n_projected_dimensions and "
                "decaying_factor would need rules of their own for the clusters it holds",
    "HPStreamStableLabels": "as HPStream",
    "BIRCH": "a new threshold or branching factor would reinsert every leaf, and the merges cannot be undone",
    "STREAMKMeans": "n_clusters is built into the structure at construction",
    "RepStream": "k is built into the structure at construction",
}


def rule_for(model):
    """The rule of ``model``'s exact class, None without one."""
    return RULES.get(type(model).__name__)


def supports(algo: str) -> bool:
    """Whether the registry's ``algo`` builds a model a rule covers."""
    from ..algorithms.registry import get_algorithm

    return rule_for(get_algorithm(algo, scaler="none").model) is not None


def inherit_model(parent, parent_params: dict, child_params: dict):
    """A child of ``parent`` (an adapter that has learned the last window) with ``child_params``: a deep copy of the
    parent's adapter with the changed parameters set by its class's rule, and the ``Inheritance`` that says so; or
    ``(None, Inheritance("fresh", reason, ...))`` where no rule covers the class or the rule refuses."""
    changed = tuple(sorted(k for k in {*parent_params, *child_params}
                           if parent_params.get(k) != child_params.get(k)))
    name = type(parent.model).__name__
    rule = rule_for(parent.model)
    if rule is None:
        why = NOT_SUPPORTED.get(name)
        return None, Inheritance("fresh", f"no inheritance rule for {name}" + (f": {why}" if why else ""), changed)
    child = copy.deepcopy(parent)
    try:
        inert = rule(child.model, child_params, changed)
    except CannotInherit as exc:
        return None, Inheritance("fresh", str(exc), changed)
    child.params = {**parent.params, **child_params}
    return child, Inheritance("in_place", None, changed, tuple(inert))
```

Lưu ý khi thực hiện:
- `get_algorithm` của registry có dựng được `"KMeans"`, `"BIRCH"`, `"RepStream"` không cần tham số (có mặc định trong registry). Nếu `get_algorithm(name, scaler="none")` không nhận `scaler` theo tên, đọc chữ ký ở `registry.py:666` và sửa cả test lẫn `supports` cho khớp.
- Test `test_a_child_set_on_an_unlearned_copy_...` cho CluStream dựa vào việc `seed` giống nhau ở cả hai mô hình: `get_algorithm` đặt `seed=42` mặc định cho CluStream (`_clustream`), và quy tắc không đụng `seed`.
- Nếu test của `KMeans` hỏng vì `KMeans` có `n_clusters` mà không có quy tắc thì đó là đúng ý (đi đường dựng mới); nếu hỏng vì `get_algorithm("KMeans")` cần tham số, truyền `n_clusters=2`.

- [ ] **Step 4: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_tuning_inherit.py -q`
Expected: mọi test qua. Nếu test "set B rồi set A" hỏng ở CluStream, kiểm 600 điểm có kết thúc đúng ở một lần dựng lại k-means không (`_timestamp % time_gap == time_gap - 1` ở điểm cuối, tức điểm thứ 600 có `_timestamp` 599); đừng nới test.

- [ ] **Step 5: Câu commit gợi ý**

`feat(tuning): state inheritance rules for SOStream, DBSTREAM, DenStream and CluStream`

---

### Task 2: Bộ tune sinh con theo cách thừa kế (`EnsembleConfig.child_init`)

**Files:**
- Modify: `benchmark/tuning/confstream.py` (`EnsembleConfig`, `__post_init__`, `ConfStreamEnsemble._new_member`, vòng sinh con ở cuối `process_window`, docstring đầu module)
- Test: `tests/test_child_init.py` (mới)

**Interfaces:**
- Consumes: `inherit.CHILD_INITS`, `inherit.Inheritance`, `inherit.inherit_model` (Task 1).
- Produces:
  - `EnsembleConfig.child_init: str = "fresh"`
  - `confstream.INHERITING_ORIGINS: tuple[str, ...] = ("evolutionary",)`
  - Sự kiện `birth` dưới `child_init="inherit"` có thêm `init` (`"in_place"`/`"fresh"`), `init_reason` (str hoặc None), `inert` (list); dưới `"fresh"` sự kiện không đổi.
  - `ConfStreamEnsemble._new_member(..., parent: Member | None = None)`

- [ ] **Step 1: Viết test trước**

Tạo `tests/test_child_init.py`:

```python
"""The tuner under its two ways of making a child (``EnsembleConfig.child_init``)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from benchmark.algorithms.registry import get_algorithm
from benchmark.tuning.confstream import ConfStreamEnsemble, EnsembleConfig
from benchmark.tuning.space import Param, ParamSpace, SpaceContext
from benchmark.tuning.window import WindowBuffer

SPACE = ParamSpace("DBSTREAM", (Param("clustering_threshold", "lin", 0.3, 2.0),
                                Param("fading_factor", "log", 0.001, 0.1)))
KMEANS = ParamSpace("KMeans", (Param("n_clusters", "log_int", 2, 8), Param("halflife", "log", 0.01, 0.9)))
CTX = SpaceContext(s=1.0, d=2)


def _window(h: int, seed: int) -> WindowBuffer:
    rng = random.Random(seed)
    buf = WindowBuffer(h)
    for i in range(h):
        c = i % 2
        buf.push({"a": 5.0 * c + rng.gauss(0, 0.2), "b": rng.gauss(0, 0.2)}, c)
    return buf


def _ensemble(child_init="fresh", space=SPACE, start=None, seed=0, make=None):
    algo = space.algo if hasattr(space, "algo") else space.name
    cfg = EnsembleConfig(e_size=4, e_test=2, lam=0.05, p_reset=0.0, runtime_factor=None, child_init=child_init)
    return ConfStreamEnsemble(
        space=space, ctx=CTX, make_adapter=make or (lambda p, s: get_algorithm(algo, scaler="none", **p)),
        start_params=[start or {"clustering_threshold": 1.0, "fading_factor": 0.01}], config=cfg,
        rng=np.random.default_rng(seed), seed=seed)


def _run(ens, n=5, h=80):
    ens.initialise(_window(h, 100), window_index=0)
    births = [e for e in ens.drain_events() if e["event"] == "birth"]
    for t in range(1, n + 1):
        ens.process_window(_window(h, 100 + t), t)
        births += [e for e in ens.drain_events() if e["event"] == "birth"]
    return births


def test_child_init_is_validated_and_fresh_by_default():
    assert EnsembleConfig().child_init == "fresh"
    with pytest.raises(ValueError, match="child_init"):
        EnsembleConfig(child_init="copy")


def test_fresh_births_carry_no_new_field():
    births = _run(_ensemble("fresh"))
    assert births and not any("init" in e for e in births)


def test_evolutionary_children_inherit_in_place_and_the_first_generation_is_built_anew():
    births = _run(_ensemble("inherit"))
    first = [e for e in births if e["origin"] in ("start", "initial_offspring")]
    later = [e for e in births if e["origin"] == "evolutionary"]
    assert first and not any("init" in e for e in first)
    assert later and all(e["init"] == "in_place" and e["init_reason"] is None for e in later)
    assert all(e["warm_start_samples"] == 0 for e in later)


def test_an_inherited_child_starts_from_its_parents_model_not_from_an_empty_one():
    ens = _ensemble("inherit")
    ens.initialise(_window(80, 100), window_index=0)
    ens.process_window(_window(80, 101), 1)
    for child in ens.test:
        parent = next(m for m in ens.active if m.id == child.parent_id)
        assert child.adapter.model is not parent.adapter.model
        assert len(child.adapter.model._micro_clusters) == len(parent.adapter.model._micro_clusters)


def test_an_algorithm_without_a_rule_builds_its_children_anew_with_the_reason():
    ens = _ensemble("inherit", space=KMEANS, start={"n_clusters": 2, "halflife": 0.5},
                    make=lambda p, s: get_algorithm("KMeans", scaler="none", seed=s, **p))
    later = [e for e in _run(ens) if e["origin"] == "evolutionary"]
    assert later and all(e["init"] == "fresh" and "no inheritance rule for KMeans" in e["init_reason"] for e in later)
    assert all(e["warm_start_samples"] > 0 for e in later)


def test_a_parent_without_a_model_gives_a_fresh_child():
    ens = _ensemble("inherit")
    ens.initialise(_window(80, 100), window_index=0)
    for m in ens.active:
        m.error, m.adapter = "ValueError: broken on purpose", None
    ens.process_window(_window(80, 101), 1)
    later = [e for e in ens.drain_events() if e["event"] == "birth" and e["origin"] == "evolutionary"]
    assert later and all(e["init"] == "fresh" and e["init_reason"] == "the parent has no model" for e in later)
```

Lưu ý khi thực hiện: `ParamSpace` lưu tên thuật toán ở trường nào (`algo` hay `name`) thì đọc `benchmark/tuning/space.py` và sửa dòng `algo = ...` cho đúng; dòng đó chỉ để test dựng adapter.

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_child_init.py -q`
Expected: hỏng với `TypeError: ... unexpected keyword argument 'child_init'`.

- [ ] **Step 3: Sửa `confstream.py`**

(a) Import, cạnh các import của `.space`, `.window`:

```python
from .inherit import CHILD_INITS, Inheritance, inherit_model
```

(b) Hằng số, ngay sau `FREEZE_MODES`:

```python
#: The births ``EnsembleConfig.child_init="inherit"`` tries to make by inheritance: the evolutionary sampler's children,
#: drawn around a parent that has run. The first generation (``initial_offspring``, around a start that has learned one
#: window) and the renewals after a freeze (``reinit_copy``, ``portfolio_copy``, fresh models by definition) are built
#: anew under either setting; a uniform child has no parent.
INHERITING_ORIGINS: tuple[str, ...] = ("evolutionary",)
```

(c) Trường của `EnsembleConfig`, sau `shadow_size`:

```python
    #: How a child of the evolutionary sampler gets its model (``inherit.CHILD_INITS``): ``"fresh"``, a new model of
    #: its parameters replayed on the last window (the rule of every run so far), or ``"inherit"``, a copy of its
    #: parent's model with the child's parameters set on it (confStream's rule), falling back to a fresh model where
    #: the algorithm has no rule or the rule refuses (``benchmark.tuning.inherit``). Every birth under ``"inherit"``
    #: records its path.
    child_init: str = "fresh"
```

và trong `__post_init__`, cuối hàm:

```python
        if self.child_init not in CHILD_INITS:
            raise ValueError(f"child_init must be one of {CHILD_INITS}, got {self.child_init!r}")
```

(d) Thay `_new_member` (dòng 773–791 ở commit `4213a04`) bằng:

```python
    def _new_member(self, u, params, state, parent_id, born_window, buffer, origin: str = "start",
                    reset: bool | None = None, parent: Member | None = None) -> Member:
        member = Member(
            id=self._next_id, u=dict(u), params=dict(params), adapter=None,  # type: ignore[arg-type]
            state=state, parent_id=parent_id, born_window=born_window,
        )
        self._next_id += 1
        n_warm = 0
        how: Inheritance | None = None
        try:
            if self.cfg.child_init == "inherit" and origin in INHERITING_ORIGINS:
                if parent is None or parent.error is not None or parent.adapter is None:
                    how = Inheritance("fresh", "the parent has no model")
                else:
                    member.adapter, how = inherit_model(parent.adapter, parent.params, dict(params))
            if member.adapter is None:
                member.adapter = self.make_adapter(dict(params), self.seed)
                n_warm = warm_start(member.adapter, buffer)
        except Exception as exc:  # a configuration River cannot run is a fact to record
            member.error = f"{type(exc).__name__}: {exc}"
        event = {
            "event": "birth", "window": born_window, "member_id": member.id, "parent_id": parent_id,
            "origin": origin, "reset": reset, "params": dict(params), "warm_start_samples": n_warm,
            "error": member.error,
        }
        if how is not None:
            event.update(init=how.path, init_reason=how.reason, inert=list(how.inert))
        self.events.append(event)
        return member
```

(e) Trong vòng sinh con ở cuối `process_window`, lời gọi `_new_member` của nhánh lấy mẫu (dòng 1242–1245 ở commit `4213a04`) thêm cha. Biến `parent` chỉ có ở nhánh tiến hoá, nên đặt `parent = None` ở nhánh `uniform`:

```python
            if sampler == "uniform":
                parent_id = None
                parent = None
```

và:

```python
            self.test.append(self._new_member(
                child_u, params, child_state, parent_id, window_index, buffer,
                origin=sampler, reset=reset, parent=parent,
            ))
```

(f) Docstring đầu module: đoạn "Two departures from the paper, both deliberate. A child is always a fresh instance replayed on the last window ..." sửa câu đầu thành: "Two departures from the paper, both deliberate. By default (``child_init="fresh"``) a child is a fresh instance replayed on the last window, whatever its parameters: ...", và thêm vào cuối đoạn đó: "``child_init="inherit"`` gives an evolutionary child a copy of its parent's model with its parameters set in place where the algorithm allows it (``benchmark.tuning.inherit``), as the paper does, and records each child's path."

- [ ] **Step 4: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_child_init.py tests/test_confstream.py tests/test_mechanism_branches.py tests/test_budget_matched.py -q`
Expected: mọi test qua; ba file cũ chứng tỏ dưới `"fresh"` không có gì đổi.

- [ ] **Step 5: Câu commit gợi ý**

`feat(tuning): child_init, children of the evolutionary sampler set in place on a copy of their parent`

---

### Task 3: Cờ `--child-init`, trường của job, dòng tóm tắt, manifest, bộ đọc biến thể

**Files:**
- Modify: `conf_pipeline/run.py` (`job_config`, `run_ensemble` phần `log_lifecycle` và `summary`, `build_parser`, `plan_jobs`)
- Modify: `conf_pipeline/manifest.py` (`_LATER_ARM_FIELDS`)
- Modify: `conf_pipeline/readings_v2.py` (`VARIANT_PROTOCOL`)
- Test: `tests/test_child_init.py` (thêm vào cuối), `tests/test_v2_readings.py` (danh sách `PROTOCOL_FIELDS`)

**Interfaces:**
- Consumes: `EnsembleConfig.child_init`, sự kiện `birth` có `init` (Task 2); `inherit.supports`, `inherit.CHILD_INITS` (Task 1).
- Produces:
  - `run --child-init {fresh,inherit}` (mặc định `fresh`); job có khoá `"child_init"` chỉ khi khác `"fresh"`.
  - Dòng tóm tắt (`kind == "run"`) luôn có `"child_init"`; dưới `inherit` có thêm `"births_by_init": {"in_place": int, "fresh": int}`, `"inherit_reasons": {reason: int}`, `"inert_params": {name: int}`.
  - `manifest.arm_spec(job)` có `child_init` chỉ khi khác `"fresh"`.
  - `readings_v2.VARIANT_PROTOCOL` có `"child_init"`.

- [ ] **Step 1: Viết test trước**

Thêm vào cuối `tests/test_child_init.py`:

```python
# --- the driver: the flag, the job, the run's row and the manifest (task 3) ---------------------------------------

import contextlib
import io

from benchmark.datasets.base import IterableDataset
from conf_pipeline import manifest as M
from conf_pipeline import run as R
from conf_pipeline.spaces import SPACES, start_params


def _plan(tmp_path, *extra):
    args = R.build_parser().parse_args(["--algos", "DBSTREAM", "--folds", "covtype", "--arms", "confstream",
                                        "--tuner-seeds", "101", "--out-dir", str(tmp_path), "--dry-run", *extra])
    with contextlib.redirect_stdout(io.StringIO()):
        return R.plan_jobs(args)[0]


def test_child_init_reaches_the_job_and_the_arm_spec_only_when_it_is_not_fresh(tmp_path):
    fresh = _plan(tmp_path / "a")
    assert fresh and "child_init" not in fresh[0] and "child_init" not in M.arm_spec(fresh[0])
    inherit = _plan(tmp_path / "b", "--child-init", "inherit")
    assert inherit and all(j["child_init"] == "inherit" for j in inherit)
    assert M.arm_spec(inherit[0])["child_init"] == "inherit"
    assert R.job_config(inherit[0]).child_init == "inherit"


def test_the_driver_refuses_inheritance_for_an_algorithm_without_a_rule(tmp_path):
    with pytest.raises(SystemExit, match="STREAMKMeans"):
        _plan(tmp_path, "--child-init", "inherit", "--algos", "DBSTREAM,STREAMKMeans")


def _stream(n: int, seed: int) -> IterableDataset:
    rng = random.Random(seed)
    pts = [({"a": 5.0 * (i % 2) + rng.gauss(0, 0.2), "b": rng.gauss(0, 0.2)}, i % 2) for i in range(n)]
    return IterableDataset(lambda: ((dict(x), y) for x, y in pts), name="blobs", n_features=2, has_labels=True,
                           length=n)


@pytest.mark.parametrize("child_init", ["fresh", "inherit"])
def test_the_runs_row_names_its_child_init_and_counts_the_paths_under_inheritance(child_init):
    cfg = EnsembleConfig(e_size=4, e_test=2, p_reset=0.0, runtime_factor=None, child_init=child_init)
    rows = R.run_ensemble(algo="DBSTREAM", space=SPACES["DBSTREAM"], start=[start_params("DBSTREAM", 100, d=2)],
                          dataset=_stream(800, 3), fold="covtype", seed=101, arm="confstream", cfg=cfg, h=100,
                          n_samples=800, lam=0.1)
    summary = rows[-1]
    assert summary["kind"] == "run" and summary["child_init"] == child_init
    if child_init == "fresh":
        assert "births_by_init" not in summary
    else:
        assert set(summary["births_by_init"]) <= {"in_place", "fresh"}
        assert sum(summary["births_by_init"].values()) == summary["births_by_origin"]["evolutionary"]
```

Trong `tests/test_v2_readings.py`, danh sách viết tay `PROTOCOL_FIELDS` (ngay trên test ở dòng 765 lúc viết) thêm `"child_init"`, để test so danh sách đó với `RV.VARIANT_PROTOCOL` bắt được chỗ thiếu.

Lưu ý khi thực hiện: `run --dry-run` có hay không, và `plan_jobs` trả bộ mấy phần tử, đọc ở `run.py` (`build_parser`, `plan_jobs`) rồi sửa `_plan` cho khớp. Nếu `C.drift_points("covtype", 800)` hay một bước khác của `run_ensemble` đòi dữ liệu thật của covtype thì đổi `fold` sang một tên luồng sinh và kiểm lại; test chỉ cần một tên luồng có nhóm.

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_child_init.py -q -k "driver or job or row" && PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings.py -q -k "protocol or setting"`
Expected: hỏng vì `--child-init` chưa có và `VARIANT_PROTOCOL` chưa có `child_init`; test "every setting ... keyed on, compared or left out" cũng hỏng vì `EnsembleConfig` đã có trường mới từ Task 2.

- [ ] **Step 3: Sửa mã**

(a) `run.py`, import cạnh các import của `benchmark.tuning`:

```python
from benchmark.tuning import inherit as IH
```

(b) `job_config`: thêm dòng cuối vào lời gọi `EnsembleConfig(...)`:

```python
        # absent: a job planned before 2026-11-23, every child of which was built anew
        child_init=job.get("child_init") or "fresh",
```

(c) `run_ensemble`: cạnh `births: dict[str, int] = {}` (dòng 450):

```python
    #: Under child_init inherit: the evolutionary children by path, why a child fell back to a fresh model, and the
    #: parameters a child changed without effect on the copied state (``inherit.Inheritance``).
    births_init: dict[str, int] = {}
    inherit_reasons: dict[str, int] = {}
    inert_params: dict[str, int] = {}
```

trong `log_lifecycle`, ngay sau dòng `births[event["origin"]] = ...`:

```python
                if "init" in event:
                    births_init[event["init"]] = births_init.get(event["init"], 0) + 1
                    if event["init_reason"] is not None:
                        inherit_reasons[event["init_reason"]] = inherit_reasons.get(event["init_reason"], 0) + 1
                    for p in event["inert"]:
                        inert_params[p] = inert_params.get(p, 0) + 1
```

và `log_lifecycle` phải khai báo ba dict đó là biến của hàm ngoài thì không cần `nonlocal` (chỉ sửa phần tử). Trong `summary`, cạnh `"reinit_after_freeze": cfg.reinit_after_freeze,`:

```python
        "child_init": cfg.child_init,
        **({"births_by_init": births_init, "inherit_reasons": inherit_reasons, "inert_params": inert_params}
           if cfg.child_init == "inherit" else {}),
```

(d) `build_parser`, cạnh `--lam`:

```python
    parser.add_argument("--child-init", default="fresh", choices=IH.CHILD_INITS,
                        help="how a child of the evolutionary sampler gets its model: fresh (the default, a new model "
                             "replayed on the last window) or inherit (a copy of its parent's model with its parameters "
                             "set in place, benchmark.tuning.inherit; refused for an algorithm without a rule)")
```

(e) `plan_jobs`: trước vòng `for algo, fold, arm, seeds_of in planned:` (dòng 1376 lúc viết), sau khi danh sách thuật toán đã được đọc:

```python
    if args.child_init != "fresh":
        without = [a for a in algos if not IH.supports(a)]
        if without:
            raise SystemExit(f"--child-init {args.child_init}: no inheritance rule for {', '.join(without)} "
                             f"(benchmark.tuning.inherit.RULES covers {', '.join(sorted(IH.RULES))})")
```

và trong vòng, cạnh `if shadow_size: job["shadow_size"] = shadow_size`:

```python
        if args.child_init != "fresh":
            job["child_init"] = args.child_init
```

Tên biến danh sách thuật toán trong `plan_jobs` (`algos` hay khác) đọc ở chỗ dựng `planned`.

(f) `manifest.py`, `_LATER_ARM_FIELDS`:

```python
_LATER_ARM_FIELDS = {"freeze_mode": "single", "shadow_size": 0, "score_partition": "sequential",
                     "child_init": "fresh"}
```

(g) `readings_v2.py`, `VARIANT_PROTOCOL`: thêm `"child_init"` sau `"freeze_mode"`.

- [ ] **Step 4: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_child_init.py tests/test_v2_readings.py tests/test_conf_manifest.py tests/test_mechanism_branches.py tests/test_conf_pipeline.py -q`
Expected: mọi test qua. `test_arm_specs_of_existing_arms_do_not_name_the_new_fields` (trong `test_mechanism_branches.py`) phải vẫn qua nhờ `_LATER_ARM_FIELDS`.

- [ ] **Step 5: Chạy cả bộ test**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q -x --ignore=tests/test_v2_campaign_files.py && PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_campaign_files.py -q`
Expected: như trước kế hoạch (2 763 qua ở lần đếm sau bản sinh đôi `lam_real_v2`, cộng các test mới, 1 bỏ qua, 19 lỗi đã biết trước). Phần A không đổi file campaign nào, nên `test_v2_campaign_files.py` phải qua mà không cần sinh lại.

- [ ] **Step 6: Câu commit gợi ý**

`feat(run): --child-init, the run's row names it and counts each child's path; the variant reading compares it`

---

### Task 4: Phép đọc `readings_v2 inheritance` và lượt thử

**Files:**
- Modify: `conf_pipeline/readings_v2.py` (hàm `inheritance_table`, lệnh con `inheritance`)
- Test: `tests/test_v2_readings.py` (thêm vào cuối)
- Create: `docs/INHERIT_PILOT.md` (sau khi chạy)

**Interfaces:**
- Consumes: dòng tóm tắt có `child_init`, `births_by_init`, `inherit_reasons`, `inert_params`, `births_by_origin`, `member_status`, `wall_s` (Task 3); `readings_v2.ok_runs(dir) -> pd.DataFrame`, `readings_v2._save(dir, name, tables, notes)`.
- Produces:
  - `INHERIT_COLS: list[str]`
  - `inheritance_table(runs: pd.DataFrame, base: pd.DataFrame | None = None) -> pd.DataFrame`
  - `python -m conf_pipeline.readings_v2 inheritance --dir D [--base B] [--strict]`, ghi `inheritance.csv` và `.md` qua `_save` vào báo cáo của `D`.

- [ ] **Step 1: Viết test trước**

Thêm vào cuối `tests/test_v2_readings.py`:

```python
# --- inheritance: how the children of a run under child_init inherit came about (plan 6, task 4) --------------------

def _inherit_row(algo, fold, seed, in_place, fresh, wall, errors=0, reasons=None, inert=None, child_init="inherit"):
    row = {"kind": "run", "status": "ok", "algo": algo, "fold": fold, "arm": "confstream", "seed": seed,
           "model_seed": 201, "child_init": child_init, "wall_s": wall,
           "births_by_origin": {"start": 1, "initial_offspring": 3, "evolutionary": in_place + fresh},
           "member_status": {"valid": 100 - errors, "member_error": errors}}
    if child_init == "inherit":
        row.update(births_by_init={"in_place": in_place, "fresh": fresh}, inherit_reasons=reasons or {},
                   inert_params=inert or {})
    return row


def test_inheritance_table_counts_paths_reasons_errors_and_time_against_fresh_children():
    import pandas as pd

    runs = pd.DataFrame([
        _inherit_row("CluStream", "covtype", 101, 6, 4, 30.0, errors=2,
                     reasons={"max_micro_clusters is fixed at construction": 4}),
        _inherit_row("CluStream", "scale_drift", 101, 9, 1, 50.0,
                     reasons={"max_micro_clusters is fixed at construction": 1}),
        _inherit_row("DBSTREAM", "covtype", 101, 10, 0, 10.0)])
    base = pd.DataFrame([
        _inherit_row("CluStream", "covtype", 101, 0, 10, 20.0, child_init="fresh"),
        _inherit_row("CluStream", "scale_drift", 101, 0, 10, 30.0, child_init="fresh"),
        _inherit_row("DBSTREAM", "covtype", 101, 0, 10, 20.0, child_init="fresh")])
    t = RV.inheritance_table(runs, base)
    assert list(t.columns) == RV.INHERIT_COLS
    clu = t[(t["algo"] == "CluStream") & (t["group"] == "all")].iloc[0]
    assert (clu["n_runs"], clu["n_children"], clu["n_in_place"], clu["n_fresh"]) == (2, 20, 15, 5)
    assert clu["share_in_place"] == pytest.approx(0.75)
    assert "max_micro_clusters is fixed at construction (5)" in clu["reasons"]
    assert clu["error_share"] == pytest.approx(2 / 200) and clu["base_error_share"] == 0.0
    assert clu["wall_ratio"] == pytest.approx(80.0 / 50.0)
    db = t[(t["algo"] == "DBSTREAM") & (t["group"] == "all")].iloc[0]
    assert db["share_in_place"] == 1.0 and db["reasons"] == ""


def test_inheritance_table_reads_only_runs_made_under_inheritance():
    import pandas as pd

    t = RV.inheritance_table(pd.DataFrame([_inherit_row("DBSTREAM", "covtype", 101, 0, 10, 1.0, child_init="fresh")]))
    assert t.empty and list(t.columns) == RV.INHERIT_COLS


def test_inheritance_command_writes_its_table_and_is_strict_on_a_dir_without_inheritance(tmp_path):
    import json
    import subprocess
    import sys

    d = tmp_path / "inherit"
    d.mkdir()
    (d / "runs.jsonl").write_text(json.dumps(_inherit_row("DBSTREAM", "covtype", 101, 8, 2, 5.0)) + "\n")
    RV.main(["inheritance", "--dir", str(d), "--strict"])
    assert any(p.name == "inheritance.csv" for p in d.rglob("*.csv"))
    empty = tmp_path / "fresh"
    empty.mkdir()
    (empty / "runs.jsonl").write_text(
        json.dumps(_inherit_row("DBSTREAM", "covtype", 101, 0, 10, 5.0, child_init="fresh")) + "\n")
    out = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_v2", "inheritance", "--dir", str(empty),
                          "--strict"], capture_output=True, text=True)
    assert out.returncode == 1 and "no run under child_init inherit" in (out.stderr + out.stdout)
```

Lưu ý khi thực hiện: `ok_runs` có thể đòi manifest hay các trường khác trên dòng chạy; đọc nó trước và, nếu cần, ghi thêm trường vào `_inherit_row` hoặc dùng hàm đọc dòng chạy nhẹ hơn mà các test khác của file này dùng cho thư mục tự dựng.

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings.py -q -k inheritance`
Expected: hỏng với `AttributeError: module 'conf_pipeline.readings_v2' has no attribute 'inheritance_table'`.

- [ ] **Step 3: Viết phép đọc**

Trong `readings_v2.py`, một mục mới ngay trước mục "the same-identity variants beside their designs":

```python
# --- inheritance: how the children of runs under child_init inherit came about -------------------------------------

INHERIT_COLS = ["algo", "group", "n_runs", "n_children", "n_in_place", "n_fresh", "share_in_place", "reasons",
                "inert", "error_share", "base_error_share", "wall_s", "base_wall_s", "wall_ratio"]
#: The run a base run is matched with, for the error share and the time.
INHERIT_KEY = ["algo", "fold", "arm", "seed", "model_seed"]


def _count_into(total: dict, d) -> None:
    for k, v in (d or {}).items():
        total[k] = total.get(k, 0) + int(v)


def _counts_text(d: dict) -> str:
    return "; ".join(f"{k} ({v})" for k, v in sorted(d.items(), key=lambda kv: (-kv[1], kv[0])))


def inheritance_table(runs: pd.DataFrame, base: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per algorithm, per stream group and over ``all``, of the ok runs made under ``child_init`` inherit: the children
    of the evolutionary sampler (``n_children``), how many were set in place on a copy of the parent's model and how
    many fell back to a fresh model, the share in place, each fallback reason and each parameter changed without effect
    on the copied state (``inert``) with its count, the share of member evaluations that raised (``member_status``),
    and the summed ``wall_s``. With ``base`` (the same runs with fresh children), the same error share and time over
    the runs (``INHERIT_KEY``) both hold, and the ratio of the times; NaN without a matched run. Reads no score."""
    if runs.empty or "child_init" not in runs:
        return pd.DataFrame(columns=INHERIT_COLS)
    runs = runs[runs["child_init"] == "inherit"]
    if runs.empty:
        return pd.DataFrame(columns=INHERIT_COLS)
    key = lambda r: tuple(_setting(r.get(k)) for k in INHERIT_KEY)  # noqa: E731
    matched = {key(r): r for r in base.to_dict("records")} if base is not None and len(base) else {}
    rows = []
    records = runs.to_dict("records")
    for algo in sorted({r["algo"] for r in records}):
        mine = [r for r in records if r["algo"] == algo]
        for group in [*C.STREAM_GROUPS, "all"]:
            rs = mine if group == "all" else [r for r in mine if C.stream_group(r["fold"]) == group]
            if not rs:
                continue
            paths, reasons, inert = {}, {}, {}
            evals = errors = 0
            wall = base_wall = 0.0
            base_evals = base_errors = 0
            n_matched = 0
            for r in rs:
                _count_into(paths, r.get("births_by_init"))
                _count_into(reasons, r.get("inherit_reasons"))
                _count_into(inert, r.get("inert_params"))
                status = r.get("member_status") or {}
                evals += sum(status.values())
                errors += int(status.get("member_error", 0))
                b = matched.get(key(r))
                if b is not None:
                    n_matched += 1
                    wall += float(r["wall_s"])
                    base_wall += float(b["wall_s"])
                    bs = b.get("member_status") or {}
                    base_evals += sum(bs.values())
                    base_errors += int(bs.get("member_error", 0))
            n_in, n_fresh = paths.get("in_place", 0), paths.get("fresh", 0)
            n = n_in + n_fresh
            own_wall = float(sum(float(r["wall_s"]) for r in rs))
            rows.append({
                "algo": algo, "group": group, "n_runs": len(rs), "n_children": n, "n_in_place": n_in,
                "n_fresh": n_fresh, "share_in_place": n_in / n if n else np.nan, "reasons": _counts_text(reasons),
                "inert": _counts_text(inert), "error_share": errors / evals if evals else np.nan,
                "base_error_share": base_errors / base_evals if base_evals else np.nan,
                "wall_s": own_wall, "base_wall_s": base_wall if n_matched else np.nan,
                "wall_ratio": wall / base_wall if n_matched and base_wall > 0 else np.nan})
    return pd.DataFrame(rows, columns=INHERIT_COLS)
```

Ghi chú về `wall_ratio`: chỉ tính trên các lần chạy có cặp, còn `wall_s` là tổng trên mọi lần chạy của ô; test ở Step 1 có cả hai lần chạy CluStream có cặp nên `wall_ratio` = (30 + 50)/(20 + 30).

Lệnh con, trong `main`, cạnh `sp = sub.add_parser("same-identity")`:

```python
    sp = sub.add_parser("inheritance")
    sp.add_argument("--dir", type=Path, required=True, help="the out dir of runs made under child_init inherit")
    sp.add_argument("--base", type=Path, default=None,
                    help="the out dir of the same runs with fresh children (error share and time beside them)")
    sp.add_argument("--strict", action="store_true",
                    help="exit 1, after writing, when the dir holds no ok run under child_init inherit")
```

và nhánh xử lý, cùng chỗ với các nhánh `elif a.command == ...`:

```python
    elif a.command == "inheritance":
        table = inheritance_table(ok_runs(a.dir), ok_runs(a.base) if a.base is not None else None)
        rep = _save(a.dir, "inheritance", {"inheritance": table}, [
            "How the children of the evolutionary sampler came about under child_init inherit, per algorithm and "
            "stream group: set in place on a copy of the parent's model (`n_in_place`) or built anew "
            "(`n_fresh`, with each `reasons` entry and its count); `inert` names the parameters a child changed "
            "without effect on the copied state. `error_share` is the share of member evaluations that raised; "
            "with --base, `base_error_share` and `wall_ratio` (time under inheritance over time with fresh children) "
            "read the runs both dirs hold. No score is read."])
        if a.strict and table.empty:
            raise SystemExit(f"{a.dir}: no run under child_init inherit (--strict)")
```

Cách các nhánh khác gọi `C.relabel_reports` và trả `rep` thì nhánh mới làm y như vậy (đọc nhánh `same-identity` ngay trước khi viết).

- [ ] **Step 4: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings.py -q`
Expected: mọi test qua.

- [ ] **Step 5: Chạy lượt thử**

Hai thư mục riêng, vì manifest của một thư mục chỉ nhận một đặc tả cho mỗi thủ tục. Bốn thuật toán, ba luồng (một luồng thật dài, một luồng thật có drift, một luồng drift tham số đổi thang đo nên ngưỡng khoảng cách phải đổi theo), một seed, thủ tục `confstream`, đủ độ dài, giao thức v2:

```bash
for init in fresh inherit; do
  PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.run \
    --algos SOStream,DBSTREAM,DenStream,CluStream \
    --folds covtype,insects_abrupt_balanced,scale_drift \
    --arms confstream --seed-policy split --tuner-seeds 101 --model-seed 201 \
    --data-seed per_run --log-members --child-init $init \
    --out-dir conf_pipeline/out/_inherit_pilot/$init --workers 8
done
PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.readings_v2 inheritance \
  --dir conf_pipeline/out/_inherit_pilot/inherit --base conf_pipeline/out/_inherit_pilot/fresh --strict
```

Các cờ của giao thức không nêu ở trên (`--stream-scaling protocol`, `--score-partition snapshot`, không `--runtime-gate`, `--h`, `--e-size`, `--e-test`, `--freeze-after-window`, `--n-samples`) lấy mặc định của `run.py`, trùng `build_v2.PROTOCOL`; trước khi chạy, so mặc định của `build_parser` với `PROTOCOL` một lần và thêm cờ nào lệch. Chạy nền và theo dõi bằng file `runs.jsonl`; một job quá thời gian hay lỗi được ghi là kết quả của lượt thử, không chạy lại.

- [ ] **Step 6: Ghi `docs/INHERIT_PILOT.md`**

Tiếng Việt, văn xuôi: lệnh đã chạy, máy, ngày, số job ok; bảng `inheritance` (dòng `all` và theo nhóm) chép từ file `.md` của phép đọc; với mỗi thuật toán, ba điều của tiêu chí ở quyết định 12 đạt hay không; thời gian theo thuật toán để lập ngân sách. Không ghi ARI. Nếu một thuật toán không đạt, ghi lý do đọc được từ cột `reasons`.

- [ ] **Step 7: Câu commit gợi ý**

`feat(readings_v2): inheritance, how the children of runs under child_init inherit came about; the pilot's table`

---

# Cổng quyết định

### Task 5: Tác giả quyết định (không có mã)

Đưa tác giả `docs/INHERIT_PILOT.md` và hỏi bốn điều; ghi câu trả lời vào cuối file đó, kèm ngày:

1. Có chạy campaign `inherit_v2` không. Nếu không: phần A ở lại trong repo làm một thiết lập có sẵn (mặc định không đổi gì), phần B bỏ; hàng 6 của bản thiết kế và mục III.1 của bài ghi rằng thừa kế đã được thử và vì sao không chạy.
2. Thuật toán nào (`INHERIT_ALGOS`): những thuật toán đạt cả ba điều của quyết định 12, hoặc danh sách tác giả chọn.
3. Có giữ thủ tục `frozen_prefix` dưới cách thừa kế không (quyết định 10).
4. Các quyết định 3–8, 11 có đổi gì sau khi thấy bảng không. Một thay đổi ở quyết định 3–8 làm sửa lại Task 1 hoặc Task 2 trước khi đi tiếp.

Phần B dưới đây viết với `INHERIT_ALGOS = ["SOStream", "DBSTREAM", "DenStream", "CluStream"]` và hai thủ tục; thay bằng câu trả lời của tác giả.

---

# Phần B: campaign `inherit_v2` (chỉ khi tác giả quyết định chạy)

### Task 6: Khoá `protocol.child_init`, campaign `inherit_v2` và các bước của nó

**Files:**
- Modify: `conf_pipeline/campaign.py` (`check_config`, `run_argv`)
- Modify: `conf_pipeline/campaigns/build_v2.py` (`INHERIT_ALGOS`, `INHERIT_CHILD_INIT`, `inherit_folds()`, `campaigns()`, `VARIANT_CAMPAIGNS`, `VARIANT_GAINS`, `variant_args`, `preflight_override`, `inheritance_step`, `plan()`, `closed_conditions`, chú thích của `TIMEOUT_FACTOR`)
- Regenerate: các file trong `conf_pipeline/campaigns/` (`.venv/bin/python -m conf_pipeline.campaigns.build_v2`)
- Test: `tests/test_conf_campaign.py`, `tests/test_v2_campaign_files.py`

**Interfaces:**
- Consumes: `run --child-init` (Task 3), `readings_v2 inheritance` (Task 4), `readings_v2 variant --gains` (Task 7; Task 6 chỉ đặt cờ vào danh sách đối số, Task 7 làm cờ chạy được, nên thực hiện Task 7 trước khi chạy bước chạy thử của Task 6, hoặc gộp hai task cho một người).
- Produces:
  - Khoá tuỳ chọn `protocol.child_init` của config campaign (`"fresh"` khi vắng); `campaign.run_argv` thêm `["--child-init", value]` khi khác `"fresh"`.
  - `build_v2.INHERIT_ALGOS: list[str]`, `build_v2.INHERIT_CHILD_INIT = "inherit"`, `build_v2.inherit_folds() -> list[str]`, `build_v2.VARIANT_GAINS: tuple[str, ...] = ("inherit_v2",)`, `build_v2.inheritance_step(root: str = OUT) -> dict`.
  - Campaign `inherit_v2` (file `conf_pipeline/campaigns/inherit_v2.json`), `VARIANT_CAMPAIGNS["inherit_v2"] = ("e3_mechanism_v2", "child_init")`.
  - Kế hoạch chạy thêm sáu bước: `preflight inherit_v2 runs`, `preflight inherit_v2 beside e3_mechanism_v2`, `preflight inherit_v2 inheritance` (pha `prelock`); `inherit_v2 runs`, `inherit_v2 beside e3_mechanism_v2`, `inherit_v2 inheritance` (pha `run`). Từ 100 thành khoảng 106 bước (44 `prelock`, 4 `probe`, 58 `run`); con số đúng đọc lại sau khi sinh.

- [ ] **Step 1: Viết test trước**

Trong `tests/test_conf_campaign.py`, thêm vào cuối:

```python
def test_a_campaigns_child_init_is_optional_checked_and_passed_to_the_driver(tmp_path):
    from conf_pipeline import campaign as K
    from conf_pipeline.campaigns import build_v2 as B

    cfg = B.campaigns()["e3_mechanism_v2"]
    group = cfg["groups"][0]
    assert "--child-init" not in K.run_argv(cfg, group, tmp_path, 1)
    inherit = {**cfg, "protocol": {**cfg["protocol"], "child_init": "inherit"}}
    argv = K.run_argv(inherit, group, tmp_path, 1)
    assert argv[argv.index("--child-init") + 1] == "inherit"
    with pytest.raises(SystemExit, match="child_init"):
        K.check_config({**cfg, "protocol": {**cfg["protocol"], "child_init": "copy"}})
```

Trong `tests/test_v2_campaign_files.py`, thêm vào cuối:

```python
# --- inherit_v2: the online and frozen-prefix arms with children that inherit, beside e3_mechanism_v2 (plan 6) ------

def test_inherit_v2_runs_two_arms_of_e3_on_one_stream_per_real_block_and_the_parameter_drift_streams():
    cfg, e3 = (K.load_config(DIR / f"{n}.json") for n in ("inherit_v2", "e3_mechanism_v2"))
    assert cfg["arms"] == ["confstream", "frozen_prefix"] and set(cfg["arms"]) <= set(e3["arms"])
    assert cfg["protocol"] == {**e3["protocol"], "child_init": "inherit"}
    real = [f for f in cfg["folds"] if C.stream_group(f) == "real"]
    assert real == list(C._first_of_each_block(C.REAL_FOLDS_V2))
    assert [f for f in cfg["folds"] if f not in real] == list(C.PARAM_DRIFT_FOLDS)
    assert {a for g in cfg["groups"] for a in g["algos"]} == set(B.INHERIT_ALGOS)
    seeds = {g["name"]: g["tuner_seeds"] for g in cfg["groups"]}
    assert seeds == {g["name"]: g["tuner_seeds"] for g in e3["groups"]}
    assert all(IH.supports(a) for a in B.INHERIT_ALGOS)
    assert B.VARIANT_CAMPAIGNS["inherit_v2"] == ("e3_mechanism_v2", "child_init")
    assert "--gains" in B.variant_args("inherit_v2") and "--gains" not in B.variant_args("lam_v2")


def test_every_inherit_v2_job_has_its_twin_in_e3_mechanism_v2():
    import contextlib
    import io

    def jobs(name):
        cfg = K.load_config(DIR / f"{name}.json")
        out = set()
        for g in cfg["groups"]:
            args = R.build_parser().parse_args(K.run_argv(cfg, g, Path("x"), 1, dry_run=True))
            with contextlib.redirect_stdout(io.StringIO()):
                planned = R.plan_jobs(args)[0]
            out |= {(j["algo"], j["fold"], j["arm"], j["seed"], j.get("online_model_seed")) for j in planned}
        return out

    mine, e3 = jobs("inherit_v2"), jobs("e3_mechanism_v2")
    assert mine and mine <= e3


def test_the_plan_runs_and_reads_inherit_v2_after_lam_real_v2_with_a_trial_of_each_reading():
    names = [s["name"] for s in B.plan()["steps"]]
    for name in ("preflight inherit_v2 runs", "preflight inherit_v2 beside e3_mechanism_v2",
                 "preflight inherit_v2 inheritance", "inherit_v2 runs", "inherit_v2 beside e3_mechanism_v2",
                 "inherit_v2 inheritance"):
        assert name in names, name
    assert names.index("lam_real_v2 runs") < names.index("inherit_v2 runs") < names.index("budgets_v2 ec15_7")
    step = next(s for s in B.plan()["steps"] if s["name"] == "inherit_v2 inheritance")
    assert step["args"][:3] == ["inheritance", "--dir", f"{B.OUT}/inherit_v2"] and "--strict" in step["args"]
```

Ba chỗ sửa trong các test sẵn có của `tests/test_v2_campaign_files.py`, đọc lúc thực hiện:
- danh sách tên bước của pha `prelock` có các bước `preflight lam_real_v2 ...` (khoảng dòng 160) thêm ba bước `preflight inherit_v2 ...`; tập `two` các bản thu nhỏ chạy hai seed (khoảng dòng 400) thêm `"preflight inherit_v2 runs"`; danh sách campaign của pha `run` (khoảng dòng 993) thêm `"inherit_v2 runs"` sau `"lam_real_v2 runs"`;
- các test của câu ghi chú timeout (khoảng dòng 1461–1561) hiện khẳng định đúng câu "the fixed lams 0.05 of lam_v2 and 0.05 of lam_real_v2"; với Step 3 (f) câu đó có thêm "; the child initialisation inherit of inherit_v2" và loại "child initialisations" trong danh sách loại; sửa các khẳng định cho khớp câu mới, và tập `set(unpinned) - set(bare)` thêm `"inherit_v2"`;
- test liệt kê các phép đọc của pha `run` chưa có bước chạy thử (kế hoạch 5, Task 6) không đổi: hai phép đọc mới của `inherit_v2` đều có bước chạy thử.

Đầu file `tests/test_v2_campaign_files.py` thêm `from benchmark.tuning import inherit as IH` nếu chưa có import tương tự; `R`, `K`, `B`, `C`, `DIR`, `Path` đọc ở đầu file và thêm cái nào còn thiếu.

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_campaign.py tests/test_v2_campaign_files.py -q -k "child_init or inherit"`
Expected: hỏng vì `run_argv` chưa truyền `--child-init` và `inherit_v2.json` chưa có.

- [ ] **Step 3: Sửa mã**

(a) `campaign.py`, `check_config`, ngay sau phép kiểm `gap` của `PROTOCOL_KEYS`:

```python
    if proto.get("child_init", "fresh") not in IH.CHILD_INITS:
        raise SystemExit(f"protocol.child_init must be one of {', '.join(IH.CHILD_INITS)}, "
                         f"got {proto['child_init']!r}")
```

với `from benchmark.tuning import inherit as IH` ở đầu module. Khoá này tuỳ chọn, không vào `PROTOCOL_KEYS`, để các file campaign đang có không phải đổi.

(b) `campaign.py`, `run_argv`, ngay sau khối `--lam`:

```python
    if p.get("child_init", "fresh") != "fresh":
        argv += ["--child-init", p["child_init"]]
```

(c) `build_v2.py`, ngay sau `lam_real_folds()`:

```python
#: inherit_v2 (plan 6, work item M): the algorithms whose children inherit their parent's model, as the author chose
#: them after the pilot (docs/INHERIT_PILOT.md); every one has a rule (benchmark.tuning.inherit.RULES).
INHERIT_ALGOS = ["SOStream", "DBSTREAM", "DenStream", "CluStream"]
INHERIT_CHILD_INIT = "inherit"


def inherit_folds() -> list[str]:
    """The streams of inherit_v2: one real stream per source block, the block's first in the protocol's order
    (``_common._first_of_each_block``), so that INSECTS weighs as the one block it is; then the parameter-drift
    streams, the group where the parameters must change."""
    return [*C._first_of_each_block(REAL), *C.PARAM_DRIFT_FOLDS]
```

(d) Trong `campaigns()`, ngay sau `out["lam_real_v2"] = ...`:

```python
    inherit = inherit_folds()
    out["inherit_v2"] = _campaign(
        "inherit_v2", "Children that inherit their parent's model, as confStream makes them, beside children built "
        "anew, outside the declared families: the online and frozen-prefix arms with child_init inherit, under which "
        "a child of the evolutionary sampler is a copy of its parent's model, taken once the parent has learned the "
        "last window, with the child's parameters set on it by its algorithm's rule (benchmark.tuning.inherit), and "
        "is built anew and replayed on the last window, as under the protocol, where the rule refuses (a CluStream "
        "child with another max_micro_clusters, a DenStream child whose n_samples_init is not ahead of the points "
        "its parent has buffered); the first generation and every renewal are built anew. Each run counts its "
        "children by path, with every fallback reason (births_by_init, inherit_reasons), and readings_v2 inheritance "
        "reports the share set in place per algorithm. The stored state is copied as it is: where River decays a "
        "weight lazily from a micro-cluster's last update, the time since that update is decayed under the child's "
        f"factor. inherit_v2 runs {', '.join(INHERIT_ALGOS)}, the algorithms the pilot found clean "
        "(docs/INHERIT_PILOT.md); the others have no rule. It runs one real stream per source block "
        f"({', '.join(f for f in inherit if f in REAL)}) on e3_mechanism_v2's tuner seeds and the "
        f"{len(C.PARAM_DRIFT_FOLDS)} parameter-drift streams on its realisations, under e3_mechanism_v2's protocol "
        "but child_init, so that every run has its twin in e3_mechanism_v2. readings_v2 variant --differs-in "
        "child_init --gains --strict reads it beside e3_mechanism_v2: each arm beside its twin, and the online minus "
        "frozen-prefix gain under inheritance beside the same gain there, paired by algorithm, stream and seed. No "
        "prefix-identity check is made on inherit_v2.",
        [f for f in inherit if f in REAL], [f for f in inherit if f not in REAL], ["confstream", "frozen_prefix"],
        protocol={"child_init": INHERIT_CHILD_INIT}, algos=list(INHERIT_ALGOS))
```

(e) `VARIANT_CAMPAIGNS` thêm `"inherit_v2": ("e3_mechanism_v2", "child_init")` sau `lam_real_v2`; ngay dưới:

```python
#: The variant readings that also read the online minus frozen-prefix gain on each side (readings_v2 variant --gains).
VARIANT_GAINS: tuple[str, ...] = ("inherit_v2",)
```

`variant_args` thêm `"--gains"` trước `"--strict"` khi `variant in VARIANT_GAINS`, và câu chú thích trên `VARIANT_CAMPAIGNS` thêm một câu về `inherit_v2`.

(f) `closed_conditions`: cạnh `lams = [...]`:

```python
            # the campaigns whose children inherit their parent's model, which the probe's do not
            inits = [f"{c['protocol']['child_init']} of {n}" for n, c in built.items()
                     if c["protocol"].get("child_init", "fresh") != probe["protocol"].get("child_init", "fresh")]
```

`kinds` thêm `*(["child initialisations"] if inits else [])` sau loại "fixed sampling schedules"; `which` thêm `*([listed("the child initialisation", inits)] if inits else [])`; câu `covered` mặc định (khi không đọc được thư mục của phép đo) thêm "child initialisations" vào danh sách. Chú thích của `TIMEOUT_FACTOR` thêm "and child initialisations (a ``protocol.child_init`` other than fresh)".

(g) `preflight_override`, ngay sau nhánh `lam_real_v2`:

```python
    if name == "inherit_v2":
        # the twins of its runs in e3_mechanism_v2's miniature, so that the trial beside it has pairs: the streams of
        # this campaign that miniature runs, on its tuner seeds (both arms run there)
        e3_mini = preflight_override("e3_mechanism_v2", campaigns()["e3_mechanism_v2"])
        over["folds"] = [f for f in e3_mini["folds"] if f in cfg["folds"]]
        over["groups"][0]["tuner_seeds"] = list(e3_mini["groups"][0]["tuner_seeds"])
```

Với `PREFLIGHT_FOLDS_E3` lúc viết, ba luồng chung là covtype, scale_drift, k_drift: bản thu nhỏ chạy 4 thuật toán × 3 luồng × 2 seed × 2 thủ tục = 48 job.

(h) `inheritance_step`, ngay sau `lam_factors_step`:

```python
def inheritance_step(root: str = OUT) -> dict:
    """``readings_v2 inheritance`` on inherit_v2's dir under ``root``, beside e3_mechanism_v2's: the share of children
    set in place per algorithm, the fallback reasons, the error share and the time against fresh children. On the
    campaign's dir (``OUT``) a reading of the run phase, not blocking; on its miniature's the trial before the lock."""
    pre = root != OUT
    return {"name": f"{'preflight ' if pre else ''}inherit_v2 inheritance", "module": "conf_pipeline.readings_v2",
            "blocking": pre, "args": ["inheritance", "--dir", f"{root}/inherit_v2", "--base",
                                      f"{root}/e3_mechanism_v2", "--strict"],
            "reads": [f"{root}/e3_mechanism_v2", f"{root}/inherit_v2"]}
```

Cách `lam_factors_step` đặt `blocking` và tên cho bản thu nhỏ đọc lúc thực hiện và làm theo đúng như vậy; đoạn trên là phác thảo của cùng lối đó.

(i) `plan()`: trong vòng các campaign đọc cạnh campaign khác (dòng 1083–1094 lúc viết), cạnh `if name == "lam_v2": steps.append(lam_factors_step())`:

```python
        if name == "inherit_v2":
            steps.append(inheritance_step())
```

và ở chỗ sinh bước chạy thử `preflight lam_v2 factor effects` (tìm chuỗi đó trong `plan()`), thêm `steps.append(inheritance_step(f"{OUT}/_preflight"))` ngay sau bước chạy thử `preflight inherit_v2 beside e3_mechanism_v2`.

- [ ] **Step 4: Sinh lại các file và chạy lại**

Run: `.venv/bin/python -m conf_pipeline.campaigns.build_v2 && .venv/bin/python -m conf_pipeline.campaigns.build_v2 --check`
Expected: sinh `inherit_v2.json`, `v2_all.json` đổi; `--check` không báo gì ngoài các mục còn treo đã biết (số đo timeout).

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_campaign.py tests/test_v2_campaign_files.py tests/test_v2_readings.py tests/test_v2_runall.py -q`
Expected: mọi test qua.

- [ ] **Step 5: Xem trước kế hoạch chạy**

Run: `.venv/bin/python -m conf_pipeline.runall conf_pipeline/campaigns/v2_all.json` (không `--execute`)
Expected: danh sách bước có sáu bước mới ở đúng pha và đúng chỗ; ghi số bước theo pha vào báo cáo.

- [ ] **Step 6: Câu commit gợi ý**

`feat(prelock): inherit_v2, the online and frozen-prefix arms with children that inherit, read beside e3_mechanism_v2`

---

### Task 7: `readings_v2 variant --gains`: mức tăng của tune liên tục ở hai bên

**Files:**
- Modify: `conf_pipeline/readings_v2.py` (`variant_gains`, cờ `--gains` của lệnh `variant`)
- Test: `tests/test_v2_readings.py` (thêm vào cuối)

**Interfaces:**
- Consumes: `variant_pairs(base, variant, differs_in, metric) -> pd.DataFrame` (cột `VARIANT_PAIR_COLS`), `_block_means(cells, values, groups)`, `I.paired_se`, `ONLINE`, `FROZEN` (hằng sẵn có của `readings_v2`).
- Produces:
  - `VARIANT_GAIN_CELL_COLS = ["algo", "fold", "group", "block", "gain_base", "gain_variant", "delta", "n_pairs", "se"]`
  - `VARIANT_GAIN_GROUP_COLS = ["group", "n_blocks", "n_cells", "gain_base", "gain_variant", "delta", "t_low", "t_high", "n_blocks_above_0", "n_blocks_below_0"]`
  - `variant_gains(pairs: pd.DataFrame, online: str = ONLINE, frozen: str = FROZEN) -> dict[str, pd.DataFrame]` (khoá `gain_cells`, `gains`)
  - `readings_v2 variant ... --gains`: ghi thêm hai bảng; với `--strict`, thoát 1 khi `gains` rỗng.

- [ ] **Step 1: Viết test trước**

Thêm vào cuối `tests/test_v2_readings.py`:

```python
# --- variant --gains: the online minus frozen-prefix gain on each side of a variant reading (plan 6, task 7) --------

def _gain_pairs():
    import pandas as pd

    rows = []
    for fold in ("covtype", "scale_drift"):
        for seed in (101, 102):
            for arm, base, var in (("confstream", 0.5, 0.6), ("frozen_prefix", 0.4, 0.45)):
                rows.append({"algo": "DBSTREAM", "fold": fold, "arm": arm, "seed": seed, "model_seed": 201,
                             "base": base, "variant": var, "delta": var - base, "base_setting": "fresh",
                             "variant_setting": "inherit", "status": "ok"})
    rows.append({**rows[0], "status": "no reading"})
    return pd.DataFrame(rows, columns=RV.VARIANT_PAIR_COLS)


def test_variant_gains_pairs_the_two_gains_by_algorithm_stream_and_seed():
    t = RV.variant_gains(_gain_pairs())
    cells = t["gain_cells"]
    assert list(cells.columns) == RV.VARIANT_GAIN_CELL_COLS and len(cells) == 2
    assert cells["gain_base"].tolist() == pytest.approx([0.1, 0.1])
    assert cells["gain_variant"].tolist() == pytest.approx([0.15, 0.15])
    assert cells["delta"].tolist() == pytest.approx([0.05, 0.05]) and cells["n_pairs"].tolist() == [2, 2]
    groups = t["gains"]
    assert list(groups.columns) == RV.VARIANT_GAIN_GROUP_COLS
    assert groups.set_index("group").loc["all", "delta"] == pytest.approx(0.05)


def test_variant_gains_is_empty_without_both_arms():
    pairs = _gain_pairs()
    t = RV.variant_gains(pairs[pairs["arm"] == "confstream"])
    assert t["gain_cells"].empty and t["gains"].empty
```

và một test qua dòng lệnh: dựng hai thư mục nhỏ (mỗi thư mục một `runs.jsonl` có hai thủ tục, cùng khoá, khác `child_init`) theo cách các test sẵn có của lệnh `variant` trong file này dựng thư mục, gọi `RV.main(["variant", "--base", b, "--variant", v, "--differs-in", "child_init", "--gains", "--strict"])`, rồi khẳng định có `gains.csv` trong báo cáo; và một lần gọi qua `subprocess` với thư mục chỉ có một thủ tục phải thoát 1 với "gains" trong thông báo. Chép khung dựng thư mục từ test `variant` gần nhất trong file (tìm `"variant", "--base"`).

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings.py -q -k gains`
Expected: hỏng với `AttributeError: ... 'variant_gains'`.

- [ ] **Step 3: Viết phép đọc**

Ngay sau `variant_tables` trong `readings_v2.py`:

```python
VARIANT_GAIN_CELL_COLS = ["algo", "fold", "group", "block", "gain_base", "gain_variant", "delta", "n_pairs", "se"]
VARIANT_GAIN_GROUP_COLS = ["group", "n_blocks", "n_cells", "gain_base", "gain_variant", "delta", "t_low", "t_high",
                           "n_blocks_above_0", "n_blocks_below_0"]


def variant_gains(pairs: pd.DataFrame, online: str = ONLINE, frozen: str = FROZEN) -> dict[str, pd.DataFrame]:
    """The online minus frozen-prefix gain on each side of a variant reading: in every (algo, fold, seed) where both
    arms have an ok pair (``variant_pairs``), ``gain_base`` = base online - base frozen and ``gain_variant`` the same on
    the variant's side, ``delta`` their difference. ``gain_cells`` per (algo, fold): the means over the seeds, their
    number and the standard error of ``delta``; ``gains`` per stream group and over ``all``, as ``variant_tables``
    averages (``_block_means``: an algorithm's cells within a block, then the algorithms, then the blocks), with a
    Student interval over the blocks. The implementation variants (``_common.IMPL_VARIANTS``) are left out."""
    empty = {"gain_cells": pd.DataFrame(columns=VARIANT_GAIN_CELL_COLS),
             "gains": pd.DataFrame(columns=VARIANT_GAIN_GROUP_COLS)}
    ok = pairs[(pairs["status"] == "ok") & pairs["delta"].notna() & pairs["arm"].isin([online, frozen])
               & ~pairs["algo"].isin(list(C.IMPL_VARIANTS))]
    if ok.empty:
        return empty
    # string keys: a None in a groupby key drops the row (the seed of an online arm is an int, kept as text here)
    ok = ok.assign(seed=ok["seed"].map(lambda s: str(_setting(s))))
    w = ok.groupby(["algo", "fold", "seed", "arm"])[["base", "variant"]].mean().unstack("arm")
    both = [(v, a) for v in ("base", "variant") for a in (online, frozen)]
    if not all(c in w.columns for c in both):
        return empty
    w = w[both].dropna()
    if w.empty:
        return empty
    g = pd.DataFrame({"gain_base": w[("base", online)] - w[("base", frozen)],
                      "gain_variant": w[("variant", online)] - w[("variant", frozen)]})
    g["delta"] = g["gain_variant"] - g["gain_base"]
    cells = []
    for (algo, fold), c in g.groupby(level=["algo", "fold"], sort=True):
        cells.append({"algo": algo, "fold": fold, "group": C.stream_group(fold), "block": C.source_block(fold),
                      "gain_base": float(c["gain_base"].mean()), "gain_variant": float(c["gain_variant"].mean()),
                      "delta": float(c["delta"].mean()), "n_pairs": int(len(c)),
                      "se": I.paired_se(c["delta"].tolist())})
    cells = pd.DataFrame(cells, columns=VARIANT_GAIN_CELL_COLS)
    groups = _block_means(cells, ["gain_base", "gain_variant", "delta"], [*C.STREAM_GROUPS, "all"])
    return {"gain_cells": cells, "gains": pd.DataFrame(groups, columns=VARIANT_GAIN_GROUP_COLS)}
```

Lệnh `variant`: thêm cờ

```python
    sp.add_argument("--gains", action="store_true",
                    help="also read the online minus frozen-prefix gain on each side, paired by algorithm, stream and "
                         "seed (gain_cells, gains); with --strict, exit 1 when no cell has both arms on both sides")
```

và trong nhánh `a.command == "variant"`, sau chỗ gọi `variant_tables(...)` và trước `_save(...)`: khi `a.gains`, thêm `variant_gains(tables["pairs"])` vào các bảng được ghi và thêm một câu ghi chú ("`gains`: online minus frozen-prefix on each side, `delta` = variant gain - base gain, paired by algorithm, stream and seed; the interval over source blocks is descriptive"); sau khi ghi, với `a.strict and a.gains and gains["gains"].empty`, thoát 1 với thông báo nói "no cell with both arms on both sides (--gains --strict)". Đọc nhánh đó trước khi chèn để giữ đúng thứ tự ghi rồi mới thoát mà nhánh đang theo.

- [ ] **Step 4: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings.py tests/test_v2_campaign_files.py -q`
Expected: mọi test qua.

- [ ] **Step 5: Chạy thử ba bước chạy thử của `inherit_v2`**

Ba bước `preflight inherit_v2 ...` dựng và đọc bản thu nhỏ trong `conf_pipeline/out/_preflight/` (thư mục của các bản thu nhỏ, do `runall` quản lý). Chạy chúng trên một bản sao sạch của repo, không phải trong repo, theo cách người rà của kế hoạch 4 đã làm: chép cây làm việc vào thư mục tạm, symlink `data` và `river`, rồi chạy `runall --execute --only "preflight e3_mechanism_v2 runs"` và ba bước `preflight inherit_v2 ...` ở đó. Expected: 48 job ok; bộ đọc biến thể có cặp ở cả hai thủ tục, `gains` có dòng; `inheritance` có dòng cho mỗi thuật toán. Ghi số đếm vào báo cáo.

- [ ] **Step 6: Câu commit gợi ý**

`feat(readings_v2): variant --gains, the online minus frozen-prefix gain on each side, paired`

---

### Task 8: Runbook và bản thiết kế

**Files:**
- Modify: `docs/FULL_RUN_V2.md`
- Modify: `docs/superpowers/specs/2026-11-19-prelock-design.md` (hàng 6 của bảng kế hoạch)

- [ ] **Step 1: Runbook**

Thêm vào `docs/FULL_RUN_V2.md`, ở mục mô tả các campaign đọc cạnh campaign khác (cạnh đoạn về `lam_v2` và `lam_real_v2`), một đoạn văn xuôi tiếng Việt nói: `inherit_v2` chạy gì (hai thủ tục, bốn hoặc ít thuật toán hơn theo quyết định ở cổng, bảy luồng thật và bốn luồng drift tham số, seed của `e3_mechanism_v2`); mô hình con được tạo thế nào và khi nào rơi về cách dựng mới; hai phép đọc của nó và phép đọc nào trả lời câu hỏi nào (tỉ lệ con thừa kế; mỗi thủ tục cạnh sinh đôi của nó; mức tăng của tune liên tục ở hai bên); nó nằm ngoài các họ so sánh đã khai báo; ba bước chạy thử ở pha `prelock`; số bước của kế hoạch chạy theo pha sau Task 6; và lượt thử cùng quyết định ở cổng nằm ở `docs/INHERIT_PILOT.md`.

- [ ] **Step 2: Bản thiết kế**

Hàng 6 của bảng kế hoạch: ghi file kế hoạch này, các quyết định tác giả đã chốt, ngày lượt thử, kết quả ở cổng, và những chỗ code đi khác kế hoạch (nếu có) ở mục "Sửa sau các lượt rà" cuối file kế hoạch này. Nếu tác giả quyết định không chạy campaign, hàng 6 ghi điều đó và lý do.

- [ ] **Step 3: Câu commit gợi ý**

`docs(prelock): runbook and design row for inherit_v2`

---

## Tự rà kế hoạch theo bản thiết kế

- Việc M của bản thiết kế: `benchmark/tuning/inherit.py` (Task 1), `EnsembleConfig.child_init` (Task 2), `run.py`, `manifest.py` (Task 3), "làm thử trước khi quyết định" (Task 4, 5). `_common.py` không cần sửa: thừa kế là thiết lập của giao thức, không phải thủ tục mới (quyết định 9), nên `ARMS`, `OPTIONAL_ARMS` giữ nguyên.
- Bảng mức khả thi của việc M: SOStream, DBSTREAM chính xác (Task 1, quy tắc đọc lúc dùng); DenStream cần tính lại `_time_period`, đặt lại hệ số quên của từng micro-cluster, bỏ bộ nhớ đệm, `n_samples_init` vô tác dụng sau khởi tạo (Task 1, đủ cả bốn); CluStream không đổi được `max_micro_clusters` (Task 1, rơi về dựng mới); BIRCH, HPStream, STREAMKMeans, RepStream không làm (quyết định 2). Bản thiết kế viết "DBSTREAM cần xả các lần giảm trọng số còn treo"; lúc viết kế hoạch này tôi thấy bước gom cụm của DBSTREAM đọc trọng số chưa suy giảm, nên xả cũng đổi hành vi, và đề xuất không xả (quyết định 4).
- Quyết định của tác giả theo việc M ở mục 5 của bản thiết kế ("làm hay không sau khi thử; thuật toán nào; tham số vô tác dụng giữ hay bỏ"): cổng Task 5 (hai điều đầu) và quyết định 7.
- Chi phí bản thiết kế ghi "+225 job" là cho ba thuật toán và một thủ tục; kế hoạch này đề xuất hai thủ tục (quyết định 10) và bốn thuật toán, tức tới 600 job.
- Năm mục của Review Focus đều có test: mục 1 ở `test_a_parent_without_a_model_gives_a_fresh_child`, mục 2 ở `test_denstream_still_buffering_...`, mục 3 ở `test_a_child_with_its_parents_parameters_...`, mục 4 ở `test_the_child_shares_no_state_with_its_parent`, mục 5 ở `test_an_algorithm_without_a_rule_...` (hai file) và `test_the_driver_refuses_inheritance_...`.
- Tên dùng chéo giữa các task: `inherit_model`, `Inheritance(path, reason, changed, inert)`, `CHILD_INITS`, `supports`, `RULES` (Task 1) được Task 2, 3, 6 dùng đúng tên; sự kiện `birth` có `init`, `init_reason`, `inert` (Task 2) được `run.log_lifecycle` đọc (Task 3); dòng tóm tắt có `births_by_init`, `inherit_reasons`, `inert_params` (Task 3) được `inheritance_table` đọc (Task 4); `variant_gains` (Task 7) được `variant_args` gọi qua cờ `--gains` (Task 6).

## Sửa sau các lượt rà (23/11/2026)

Kế hoạch được thực hiện ngày 23/11 theo lời tác giả ("làm cả A và B nhưng theo kế hoạch của bạn"): mỗi task một tác tử làm (sonnet; opus cho Task 6 và lượt sửa chung) và một tác tử rà (opus), một lượt rà toàn bộ (fable), một lượt sửa chung. Những chỗ code đi khác câu chữ ở trên:

- Task 1: test so cả trạng thái (tham số của hàm dựng, `kwargs`, các trường suy ra, cấu trúc đã học) chứ không chỉ nhãn dự đoán, vì trên các cụm tách xa phép so nhãn không bắt được một tham số bị quên của DBSTREAM hay DenStream; phép kiểm không dùng chung trạng thái so `pickle.dumps` của mô hình cha trước và sau khi con học. Khi dựng lại bước k-means của CluStream ném `TypeError` (một khoá lạ trong `kwargs`), quy tắc đổi nó thành `CannotInherit`. Chú thích ghi dòng nguồn của River (`denstream.py:171-173`, `clustream.py:252-263`).
- Task 2: một lỗi bất ngờ trong lúc thừa kế (không phải `CannotInherit`) được ghi thành `init = "fresh"` với lý do `inheritance failed: <loại>: <thông điệp>`, và con được dựng mới; nhờ vậy mọi con tiến hoá dưới `inherit` đều mang `init`, và tỉ lệ đặt tại chỗ không bị thổi phồng.
- Task 4: dòng kết quả ghi số trạng thái thành viên ở khoá `member_status_counts`, không phải `member_status`. Bảng `inheritance` có thêm `n_matched`, `error_share_matched`, `wall_s_matched`: tiêu chí (c) của cổng so `error_share_matched` với `base_error_share`, trên cùng các lần chạy có cặp; dòng của thư mục gốc được lọc về `child_init` fresh; thư mục thiếu `runs.jsonl` bị từ chối trước khi ghi gì.
- Task 4, lượt thử: chạy hai thư mục cùng lúc, mỗi bên sáu worker, `--timeout 172800`. Lượt thử tự dừng khi mã của framework đổi trong lúc chạy và được chạy tiếp với `--allow-code-change`; các job CluStream bị dừng trước khi hết luồng vì đã rõ là trượt tiêu chí (b). Chi tiết ở `docs/INHERIT_PILOT.md`.
- Task 5: cổng áp đúng ba tiêu chí của quyết định 12; `INHERIT_ALGOS = ["SOStream", "DBSTREAM", "DenStream"]`, 450 job, bản thu nhỏ 36 job.
- Task 6: danh sách `inits` trong `closed_conditions` được dựng như `lams` (bản phác ném `KeyError` khi phép đo tự chạy một cách sinh con khác `fresh`); `inheritance_step` theo đúng mẫu của `lam_factors_step` (bước chạy thử không có khoá `blocking`, tức là chặn theo mặc định của `runall`). Thêm test ghép job sinh đôi của bản thu nhỏ.
- Task 7: phép kiểm qua `subprocess` khẳng định thông điệp "no cell with both arms on both sides" (phép kiểm "gains" của bản phác luôn đạt vì đường dẫn tạm của pytest chứa chữ đó).
- Task 7, Step 5: chạy trên một bản sao của repo trong thư mục tạm; bản thu nhỏ `e3_mechanism_v2` 378/378 job, `inherit_v2` 36/36, bộ đọc biến thể 36 cặp đều đọc được, `inheritance` 100% con đặt tại chỗ.

Còn treo, cần tác giả xem trước khi khoá: lý do "the parent has no model" cũng dùng cho một cha đã ném lỗi nhưng còn adapter (giữ nguyên câu chữ); lý do dựng mới là chữ tự do; sự kiện sinh có thêm ba khoá dưới `inherit` mà `LIFECYCLE_SCHEMA` không đổi; tỉ lệ thời gian giữa hai cách sinh con chưa được đo sạch.
