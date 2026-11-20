# Trước khi khoá, kế hoạch 3/7: thuật toán trên thư mục v2, quy tắc dư địa, mức trần của τ

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Sửa ba chỗ chữ mà kế hoạch 2 để lại; cho các bộ đọc cũ đọc `HPStreamStableLabels` ở chỗ của HPStream trên thư mục v2 và in nó là `HPStream` trong mọi bảng (hai quyết định của tác giả ngày 20/11/2026); và thêm hai cách đọc phải có trước khi khoá: các so sánh cơ chế chỉ trên những ô còn dư địa, và mức trần cho Kendall τ giữa hai chế độ. Hai việc còn lại của hàng 3 trong bản thiết kế (static reference theo khối cửa sổ xen kẽ, bộ đọc ghép thư mục biến thể với thư mục gốc) nằm ở kế hoạch kế tiếp.

**Architecture:** Không thêm module. Mỗi cách đọc là một hàm thuần ở module đang giữ loại việc đó, cộng một lớp mỏng ở dòng lệnh. Mọi giá trị là quyết định nghiên cứu nằm trong `build_v2.DECLARED`; bước của kế hoạch chạy lấy đối số từ đó, và phép đọc nào kiểm giá trị với file khai báo thì có một bước chạy thử chặn trên bản thu nhỏ.

**Tech Stack:** Python 3 (venv của repo), pytest, numpy, pandas, scipy (đã có trong venv).

**Spec:** `docs/superpowers/specs/2026-11-19-prelock-design.md` (việc E, F; hàng 3 của bảng kế hoạch) và `docs/ECML2027_WEAKNESSES_AND_PLAN.md` (mục 1.4, 1.5). Kế hoạch 1 và 2 đã vào repo (`e01d8b8`, `b2df472`).

## Global Constraints

- Không sửa cây `river/` (`AGENTS.md`).
- File campaign là file sinh: sửa `conf_pipeline/campaigns/build_v2.py` rồi chạy `.venv/bin/python -m conf_pipeline.campaigns.build_v2`; không sửa tay file JSON.
- Mọi giá trị là quyết định nghiên cứu là giá trị tạm, phải có tên trong `DECLARED["placeholders"]`.
- Hành vi mặc định của các bộ đọc đang có không đổi, trừ chỗ kế hoạch nói rõ (Task 2 đổi tập thuật toán được xếp hạng trên thư mục không có thuật toán gốc).
- Mọi chỉ dẫn sửa đều nằm TRONG một hàm hoặc một danh sách: khi thay một khối thì giữ nguyên mọi thứ kế hoạch không nhắc tới, nhất là dòng `if __name__ == "__main__": main()` ở cuối module. (Ở kế hoạch 2, một chỉ dẫn "thay tới hết" đã làm mất dòng đó.)
- Phép đọc mới nào được kế hoạch chạy gọi bằng `python -m` thì phải có test chạy nó qua `subprocess`, không chỉ gọi hàm `main`.
- Chạy test bằng `PYTHONHASHSEED=0 .venv/bin/python -m pytest` từ gốc repo. Không chạy vòng chờ nền kiểu `while pgrep -f pytest` (nó tự khớp chính nó).
- Docstring và chú thích trong code viết bằng tiếng Anh.
- Không commit, không stage, không stash: tác giả tự commit. Bước cuối của mỗi task chỉ ghi câu commit gợi ý vào báo cáo.

## Định nghĩa dùng trong kế hoạch này

- **Thuật toán không được xếp hạng:** mọi biến thể cài đặt (`_common.IMPL_VARIANTS`), và một biến thể nhãn (`_common.LABEL_VARIANTS`) chỉ khi thuật toán gốc của nó cũng có trong dữ liệu đang đọc. Trên thư mục v2 không có HPStream, nên `HPStreamStableLabels` được xếp hạng. Các hàm đọc giữ tên lớp; file báo cáo in `HPStream` (Task 5).
- **Ô còn dư địa:** một cặp (thuật toán, luồng) mà hiệu "tune liên tục trừ tune đoạn đầu" lớn hơn `headroom.gap` và không thủ tục nào có ARI vùng chấm vượt `headroom.ceiling`.
- **Hai nửa lần lặp:** các seed của bộ tune có trong thư mục, xếp tăng dần; nửa lọc là các seed ở vị trí 0, 2, 4…, nửa đọc là các seed ở vị trí 1, 3, 5…. Một lần chạy cố định không mang seed của bộ tune thì thuộc cả hai nửa.
- **τ giữa hai nửa:** với một chế độ và một luồng, hai nửa lần lặp mỗi nửa xếp hạng các thuật toán theo trung bình của nó; τ là Kendall τ-b giữa hai xếp hạng đó.

## Review Focus

1. Thư mục có cả HPStream lẫn `HPStreamStableLabels` (các lần chạy so cài đặt): biến thể nhãn vẫn phải bị loại như trước, mọi bảng cũ giữ nguyên. Test ở Task 2.
2. Ô chỉ có một lần lặp khi quy tắc dư địa tách hai nửa: không có nửa đọc, ô phải bị loại kèm lý do, không được đọc trên chính nửa đã dùng để lọc. Test ở Task 3.
3. Chế độ chỉ có một lần chạy cho mỗi ô (mặc định tất định): τ giữa hai nửa seed không xác định; bảng phải ghi "no replicate", không ghi τ = 1. Test ở Task 4.
4. Quy tắc dư địa được truyền thiếu (chỉ một trong ba cờ) hoặc khác file khai báo: lệnh phải từ chối trước khi ghi gì, và bản thăm dò phải ghi vào chỗ riêng. Test ở Task 3.
5. Đường dẫn file khai báo nằm ngoài repo (file tạm của test, hoặc `--declared` do người dùng nêu): được in đúng như đã cho; chỉ file trong repo mới được in tương đối, để báo cáo trong gói phát hành không mang đường dẫn của máy. Test ở Task 1.

---

### Task 1: Ba chỗ chữ kế hoạch 2 để lại

**Files:**
- Modify: `conf_pipeline/declared.py` (`shown`, `checked_line`, `UNDECLARED`)
- Modify: `conf_pipeline/readings_declared.py` (hai câu "Declared file:" trong `notes_for` và `notes_sources`)
- Modify: `conf_pipeline/report.py` (một câu trong đoạn "**Replicates.**" của `write_contrasts`)
- Test: `tests/test_v2_declared.py`, `tests/test_v2_readings_declared.py`, `tests/test_conf_report.py`

**Interfaces:**
- Consumes: `declared.DEFAULT`, `declared.sha256_of`.
- Produces: `declared.shown(path: Path) -> str`.

- [ ] **Step 1: Viết test**

Trong `tests/test_v2_declared.py`, thêm `from pathlib import Path` vào các import đầu file và thêm vào cuối file:

```python
def test_a_reading_prints_the_declared_file_relative_to_the_repository_never_the_home_directory():
    assert D.shown(D.DEFAULT) == "conf_pipeline/campaigns/declared_v2.json"
    line = D.checked_line(D.DEFAULT)
    assert "conf_pipeline/campaigns/declared_v2.json" in line and str(Path.home()) not in line
    outside = Path("/somewhere/else/declared.json")
    assert D.shown(outside) == str(outside)                         # a file outside the repository: as given


def test_a_dir_that_names_no_declaration_says_its_values_are_those_of_its_flags():
    assert D.UNDECLARED.startswith("NOT DECLARED")
    assert "flags" in D.UNDECLARED and "placeholders" in D.UNDECLARED
```

Thêm vào cuối `tests/test_v2_readings_declared.py`:

```python
def test_the_notes_of_both_readings_print_the_declared_file_relative_to_the_repository():
    from pathlib import Path

    from conf_pipeline import declared as D

    primary = "\n".join(RD.notes_for({"placeholders": [], "families": [FAM]}, D.DEFAULT, "f" * 64, exploratory=False))
    sources = "\n".join(RD.notes_sources({"placeholders": [], "informative_source": RULE}, D.DEFAULT, "f" * 64,
                                         exploratory=False))
    for text in (primary, sources):
        assert "Declared file: conf_pipeline/campaigns/declared_v2.json" in text
        assert str(Path.home()) not in text
```

Trong `tests/test_conf_report.py`, thêm ngay sau `test_the_contrast_report_prints_replicate_verdicts_per_algorithm_effects_and_leave_one_algorithm_out`:

```python
def test_the_contrast_report_says_where_the_level_of_the_interval_comes_from(tmp_path):
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "o", arms=("default", "scaled_default", "confstream", "frozen_prefix"))
    report.write_contrasts(out)
    md = (out / "report" / "contrasts" / "contrasts.md").read_text()
    assert "the declared `replicates.level`" in md and "a conventional default" not in md
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_declared.py tests/test_v2_readings_declared.py tests/test_conf_report.py -q -k "relative_to_the_repository or names_no_declaration or level_of_the_interval"`
Expected: bốn test FAIL (`shown` chưa có; câu cũ còn trong báo cáo).

- [ ] **Step 3: `declared.py`**

Ngay dưới dòng `CAMPAIGN_MANIFEST = ...` thêm:

```python
REPO_ROOT = Path(__file__).resolve().parents[1]


def shown(path: Path) -> str:
    """``path`` as a reading prints it: relative to the repository when it lies inside it (a report is shipped
    in the release, and an absolute path would carry the directories of the machine that wrote it), as given
    otherwise."""
    p = Path(path)
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)
```

Thay thân hằng `UNDECLARED` bằng:

```python
UNDECLARED = ("NOT DECLARED: this dir names no declared analysis (it was made before one was declared); nothing in "
              "this reading was checked against one, and the margins and thresholds it uses are the values of its "
              "flags: runnable placeholders unless the author set them.")
```

Trong `checked_line`, thay `{path}` trong chuỗi trả về bằng `{shown(path)}` (giữ nguyên `sha256_of(path)`).

- [ ] **Step 4: `readings_declared.py` và `report.py`**

Trong `readings_declared.py`, ở cả `notes_for` và `notes_sources`, thay `Declared file: {path}` bằng `Declared file: {D.shown(path)}`.

Trong `report.write_contrasts`, đoạn "**Replicates.**", thay

```python
        f"difference over its replicates (`se`), its Student interval at level {level:g} (`--level`, a conventional "
        "default, not a decision) and a verdict: `above` or `below` when the interval excludes zero, `undecided` "
```

bằng

```python
        f"difference over its replicates (`se`), its Student interval at level {level:g} (`--level`; the steps of "
        "the plan pass the declared `replicates.level`) and a verdict: `above` or `below` when the interval "
        "excludes zero, `undecided` "
```

- [ ] **Step 5: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_declared.py tests/test_v2_readings_declared.py tests/test_conf_report.py tests/test_conf_followup.py tests/test_conf_selection.py -q`
Expected: mọi test PASS. Test cũ nào so cả chuỗi `D.UNDECLARED` thì dùng hằng nên không đổi; test cũ nào so đường dẫn tuyệt đối của file khai báo mặc định trong một dòng DECLARED thì đổi sang `D.shown(...)`.

- [ ] **Step 6: Câu commit gợi ý (không chạy git)**

`fix(prelock): readings print the declared file relative to the repository; two stale sentences`

---

### Task 2: Các bộ đọc cũ xếp hạng `HPStreamStableLabels` khi HPStream không chạy

Tác giả quyết định ngày 20/11/2026: trên thư mục v2, các bộ đọc cũ đọc `HPStreamStableLabels` thay cho HPStream. Hiện `analyze`, `robustness`, `followup`, `variants` và phần P1.1 của `selection` loại mọi tên trong `_common.variant_algos()`, nên trên thư mục v2 chúng chỉ còn 7 trong 8 thuật toán. Quy tắc mới: một biến thể nhãn chỉ bị loại khi thuật toán gốc của nó cũng có trong dữ liệu đang đọc. Nó giữ tên riêng trong mọi bảng.

**Files:**
- Modify: `conf_pipeline/_common.py` (`unranked_algos`, docstring của `variant_algos`)
- Modify: `conf_pipeline/analyze.py` (`_algos`, `_protocol`)
- Modify: `conf_pipeline/robustness.py` (`_protocol`, `seedless_reference` hoặc hàm chứa dòng `tunable = {...}`)
- Modify: `conf_pipeline/followup.py` (`_ok_runs`, `survivor_summary`, `recovery_rows`, `feasibility_summary`, `cmd_lagged_validity`)
- Modify: `conf_pipeline/variants.py`, `conf_pipeline/selection.py` (`seed_values`, `load_windows`)
- Test: `tests/test_conf_analyze.py`, `tests/test_conf_followup.py`, `tests/test_conf_robustness.py`, `tests/test_conf_selection.py`

**Interfaces:**
- Consumes: `_common.IMPL_VARIANTS`, `_common.LABEL_VARIANTS`; fixture `tests/_split_fixture.make_out_dir(..., algos=...)` nhận được `"HPStreamStableLabels"` và `"DenStreamPatchedFast"` (`EXTRA_ALGOS`).
- Produces: `_common.unranked_algos(present) -> dict[str, str]`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_conf_analyze.py`:

```python
# --- a label variant whose reference never ran is that algorithm's own reading (plan 3 of 2026-11-20) ---

V2_ALGOS = ("DenStream", "RepStream", "SOStream", "HPStreamStableLabels", "DenStreamPatchedFast")
BOTH_ALGOS = ("DenStream", "HPStream", "RepStream", "SOStream", "HPStreamStableLabels", "DenStreamPatchedFast")


def test_a_label_variant_is_unranked_only_beside_its_reference():
    from conf_pipeline import _common as C

    assert C.unranked_algos(V2_ALGOS) == {"DenStreamPatchedFast": "DenStream"}
    assert C.unranked_algos(BOTH_ALGOS) == {"DenStreamPatchedFast": "DenStream", "HPStreamStableLabels": "HPStream"}
    assert C.unranked_algos([]) == {"DenStreamPatchedFast": "DenStream"}      # an implementation variant: always
    assert C.unranked_algos(pd.Series(["HPStreamStableLabels", None, float("nan")])) == {
        "DenStreamPatchedFast": "DenStream"}


def test_the_analysis_ranks_the_label_variant_on_a_dir_without_its_reference_and_not_beside_it(tmp_path):
    from tests._split_fixture import make_out_dir

    v2 = make_out_dir(tmp_path / "v2", arms=("default", "scaled_default", "confstream"), algos=V2_ALGOS)
    assert analyze._algos(report.summary_table(v2)) == ["DenStream", "HPStreamStableLabels", "RepStream", "SOStream"]
    both = make_out_dir(tmp_path / "both", arms=("default", "scaled_default", "confstream"), algos=BOTH_ALGOS)
    assert analyze._algos(report.summary_table(both)) == ["DenStream", "HPStream", "RepStream", "SOStream"]
    paths = analyze.write_analysis(v2)
    ranks = pd.read_csv(next(p for p in paths if p.name == "ranks_confstream.csv"), index_col=0)
    assert "HPStreamStableLabels" in ranks.columns and "DenStreamPatchedFast" not in ranks.columns
```

Thêm vào cuối `tests/test_conf_followup.py`:

```python
def test_the_older_followup_readings_keep_the_label_variant_on_a_dir_without_its_reference(tmp_path):
    from tests._split_fixture import make_out_dir

    algos = ("DenStream", "RepStream", "SOStream", "HPStreamStableLabels", "DenStreamPatchedFast")
    v2 = make_out_dir(tmp_path / "v2", arms=("default", "scaled_default", "confstream", "frozen_prefix"), algos=algos)
    assert set(F._ok_runs(v2)["algo"]) == {"DenStream", "RepStream", "SOStream", "HPStreamStableLabels"}
    assert set(F._ok_runs(v2, protocol=False)["algo"]) == set(algos)
    both = make_out_dir(tmp_path / "both", arms=("default", "scaled_default", "confstream", "frozen_prefix"),
                        algos=("DenStream", "HPStream", "RepStream", "SOStream", "HPStreamStableLabels"))
    assert set(F._ok_runs(both)["algo"]) == {"DenStream", "HPStream", "RepStream", "SOStream"}
    F.cmd_equivalence(v2, n_boot=50, min_denominator=0.0)          # the function: its tables carry the class names
    rep = v2 / "report" / "followup" / "equivalence"
    per_algo = set(pd.read_csv(rep / "equivalence.csv")["algo"]) - {"pooled"}
    assert "HPStreamStableLabels" in per_algo and "DenStreamPatchedFast" not in per_algo
    scales = pd.read_csv(rep / "scales.csv")
    assert set(scales["n_algorithms"]) == {4}                    # the contrasts and the scale read the same four
```

Thêm vào cuối `tests/test_conf_robustness.py` (dùng tên import sẵn có của file cho `robustness`; nếu file gọi nó là `R` thì giữ `R`):

```python
def test_robustness_reads_the_label_variant_on_a_dir_without_its_reference(tmp_path):
    from tests._split_fixture import make_out_dir

    algos = ("DenStream", "RepStream", "SOStream", "HPStreamStableLabels", "DenStreamPatchedFast")
    v2 = make_out_dir(tmp_path / "v2", arms=("default", "scaled_default", "confstream", "frozen_prefix"), algos=algos)
    assert set(R.load_inputs(v2).runs["algo"]) == {"DenStream", "RepStream", "SOStream", "HPStreamStableLabels"}
    both = make_out_dir(tmp_path / "both", arms=("default", "scaled_default", "confstream", "frozen_prefix"),
                        algos=("DenStream", "HPStream", "RepStream", "SOStream", "HPStreamStableLabels"))
    assert set(R.load_inputs(both).runs["algo"]) == {"DenStream", "HPStream", "RepStream", "SOStream"}
```

Thêm vào cuối `tests/test_conf_selection.py`:

```python
def test_the_per_fold_selection_reads_the_label_variant_on_a_dir_without_its_reference(tmp_path):
    algos = ("DenStream", "RepStream", "SOStream", "HPStreamStableLabels", "DenStreamPatchedFast")
    v2 = make_out_dir(tmp_path / "v2", algos=algos)
    values = S.seed_values(S.report.current_runs(v2), arms=("default", "confstream"))
    assert set(values["algo"]) == {"DenStream", "RepStream", "SOStream", "HPStreamStableLabels"}
    both = make_out_dir(tmp_path / "both", algos=(*FX_ALGOS, "HPStreamStableLabels"))
    values = S.seed_values(S.report.current_runs(both), arms=("default", "confstream"))
    assert set(values["algo"]) == set(FX_ALGOS)
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_analyze.py tests/test_conf_followup.py tests/test_conf_robustness.py tests/test_conf_selection.py -q -k "label_variant"`
Expected: năm test FAIL (`unranked_algos` chưa có; `HPStreamStableLabels` chưa nằm trong các tập đọc).

- [ ] **Step 3: `_common.py`**

Thay docstring của `variant_algos` bằng

```python
    """Every variant a reader may leave unranked: ``IMPL_VARIANTS`` and ``LABEL_VARIANTS``, read when called.
    Which of them a reader does leave out depends on what ran: see ``unranked_algos``."""
```

và thêm ngay sau hàm đó:

```python
def unranked_algos(present) -> dict[str, str]:
    """The variants the OTB readers (``analyze``, ``robustness``, ``followup``, ``variants``, P1.1
    ``selection``) do not rank among ``present``, the algorithms of the data being read: every
    implementation variant, and a label variant only when its reference is there too. A label variant
    whose reference never ran (the v2 runs read HPStream through HPStreamStableLabels alone) is that
    algorithm's own reading and is ranked, under its own name. Values that are not names (None, NaN) are
    ignored."""
    names = {a for a in present if isinstance(a, str)}
    return {**IMPL_VARIANTS, **{v: ref for v, ref in LABEL_VARIANTS.items() if ref in names}}
```

- [ ] **Step 4: Các bộ đọc**

Mỗi chỗ dưới đây thay `C.variant_algos()` bằng tập tính từ chính dữ liệu đang đọc. Không đổi gì khác.

`conf_pipeline/analyze.py`:

```python
def _algos(summary: pd.DataFrame | None) -> list[str]:
    """Every ranked algo in ``summary``, over all arms, sorted (``_common.unranked_algos`` left out)."""
    if summary is None or "algo" not in summary:
        return []
    algos = set(summary["algo"].dropna().unique())
    return sorted(algos - set(C.unranked_algos(algos)))


def _protocol(summary: pd.DataFrame | None) -> pd.DataFrame | None:
    """``summary`` without the rows of the algorithms it does not rank (``_common.unranked_algos``)."""
    if summary is None or "algo" not in summary:
        return summary
    return summary[~summary["algo"].isin(list(C.unranked_algos(summary["algo"])))]
```

Vòng lặp `for variant, reference in C.variant_algos().items():` của bảng biến thể trong `analyze.py` giữ nguyên: nó bỏ qua biến thể không có thuật toán gốc.

`conf_pipeline/robustness.py`, hàm `_protocol`: thay dòng `return` bằng

```python
    return df[~df["algo"].isin(list(C.unranked_algos(df["algo"])))].reset_index(drop=True)
```

và ở hàm chứa dòng `tunable = {k: v for k, v in tunable.items() if k[0] not in C.variant_algos()}`, thay dòng đó bằng

```python
    unranked = C.unranked_algos(a for a, _ in tunable)
    tunable = {k: v for k, v in tunable.items() if k[0] not in unranked}
```

`conf_pipeline/followup.py`:
- `_ok_runs`: thay thân từ dòng `runs = runs[runs["status"] == "ok"]` tới dòng `return` bằng

```python
    unranked = C.unranked_algos(runs["algo"])          # decided on every run of the dir, whatever its status
    runs = runs[runs["status"] == "ok"]
    if protocol:
        runs = runs[~runs["algo"].isin(list(unranked))]
    return runs.reset_index(drop=True)
```

  và sửa docstring: "without the algorithms the dir does not rank (``_common.unranked_algos``: the implementation variants, and a label variant beside its reference) unless ``protocol`` is False".
- `survivor_summary`: ngay sau hai dòng gán `e = e.assign(group=...)` và `wins = wins.assign(group=...)`, thêm `unranked = C.unranked_algos(e["algo"])`; thay hai `C.variant_algos()` trong `proto` và `wproto` bằng `unranked`; thay `"variant": unit in C.variant_algos()` bằng `"variant": unit in unranked`.
- `recovery_rows`: thay `~windows["algo"].isin(list(C.variant_algos()))` bằng `~windows["algo"].isin(list(C.unranked_algos(windows["algo"])))`.
- `feasibility_summary`: thêm `unranked = C.unranked_algos(w["algo"])` vào đầu thân hàm và thay `"variant": algo in C.variant_algos()` bằng `"variant": algo in unranked`.
- `cmd_lagged_validity`: thay dòng `proto = ~p["algo"].isin(list(C.variant_algos()))` bằng hai dòng

```python
    unranked = C.unranked_algos(p["algo"])
    proto = ~p["algo"].isin(list(unranked))
```

  và thay `rhos[~rhos["algo"].isin(list(C.variant_algos()))]` bằng `rhos[~rhos["algo"].isin(list(unranked))]`.

`conf_pipeline/variants.py`: thay `~runs["algo"].isin(list(C.variant_algos()))` bằng `~runs["algo"].isin(list(C.unranked_algos(runs["algo"])))`.

`conf_pipeline/selection.py`:
- `seed_values`: thay `~runs["algo"].isin(list(C.variant_algos()))` bằng `~runs["algo"].isin(list(C.unranked_algos(runs["algo"])))`.
- `load_windows`: ngay trước dòng `jobs = {...}` thêm `unranked = C.unranked_algos(ok["algo"])` và thay `if a not in C.variant_algos()` bằng `if a not in unranked`.

Sau khi sửa, chạy `grep -n "variant_algos()" conf_pipeline/*.py`: chỉ còn định nghĩa trong `_common.py` và vòng lặp bảng biến thể của `analyze.py`. Chỗ nào khác còn lại thì sửa theo cùng quy tắc và ghi vào báo cáo.

- [ ] **Step 5: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_analyze.py tests/test_conf_followup.py tests/test_conf_robustness.py tests/test_conf_selection.py tests/test_conf_report.py tests/test_v2_normalised.py -q`
Expected: mọi test PASS. Các test cũ dựng thư mục có HPStream (fixture mặc định) không đổi kết quả. Nếu một test cũ đổi kết quả thì dừng lại và báo, không sửa test cho khớp.

- [ ] **Step 6: Câu commit gợi ý (không chạy git)**

`feat(prelock): the older readers rank a label variant whose reference never ran (HPStreamStableLabels on v2)`

---

### Task 3: Các so sánh cơ chế chỉ trên những ô còn dư địa

Nhóm drift tham số chạm trần và nhiều ô của luồng thật ở sàn, nên một so sánh cơ chế bằng 0 không nói được gì nếu không còn chỗ để hơn. Task này thêm vào báo cáo so sánh một tập con `headroom`: chỉ những ô (thuật toán, luồng) mà hiệu tune liên tục trừ tune đoạn đầu vượt `headroom.gap` và không thủ tục nào vượt `headroom.ceiling`. Vì hiệu đó chính là tổng của các so sánh cơ chế, lọc và đọc trên cùng các lần lặp sẽ tự làm lệch kết quả. `headroom.split` có ba giá trị: `none` (lọc và đọc trên cùng các lần lặp), `alternate` (lọc trên một nửa, đọc trên nửa kia) và `cross` (mỗi nửa lọc cho nửa kia rồi gộp hai phần đọc, nên seed nào cũng được đọc, và luôn được đọc trên ô mà nửa KIA đã chọn). Số đo trên lần chạy cơ chế ngày 13/11 (3 seed mỗi ô): độ lệch chuẩn giữa các seed của hiệu này trên luồng thật có trung vị 0,016, tứ phân vị trên 0,042, lớn nhất 0,21. Với `alternate` trên 5 seed, phần đọc chỉ còn 2 seed mỗi ô: đủ cho trung bình theo khối nguồn, không đủ cho kết luận theo từng ô (khoảng Student với 1 bậc tự do rộng gấp 12,7 lần sai số chuẩn). Vì vậy giá trị tạm là `cross`.

**Files:**
- Modify: `conf_pipeline/analysis_support.py` (`HEADROOM_COLS`, `HEADROOM_SPLITS`, `replicate_halves`, `half_windows`, `headroom_cells`)
- Modify: `conf_pipeline/report.py` (`HEADROOM_SUBSET`, `contrast_tables`, `write_contrasts`, `main`)
- Modify: `conf_pipeline/campaigns/build_v2.py` (`DECLARED["headroom"]["split"]`, `CONTRAST_ARGS`, bước chạy thử); sinh lại các file JSON
- Modify: `docs/FULL_RUN_V2.md` (mục 2, mục 7)
- Test: `tests/test_conf_report.py`, `tests/test_v2_campaign_files.py`

**Interfaces:**
- Consumes: `analysis_support.paired_contrast`, `arm_windows`, `aggregate_contrast`, `seed_key`; `declared.of_dir`, `declared.require`, `declared.head_lines`, `declared.checked_line`, `declared.UNDECLARED`; `build_v2.LEVEL_ARGS`.
- Produces:
  - `analysis_support.replicate_halves(tw) -> tuple[set, set, set]` (nửa lọc, nửa đọc, mọi seed lần lặp);
  - `analysis_support.half_windows(tw, keep: set, every: set) -> pd.DataFrame`;
  - `analysis_support.headroom_cells(tw, metric, gap, ceiling, arms, anchor=("confstream", "frozen_prefix")) -> pd.DataFrame` (cột `HEADROOM_COLS`);
  - `report.contrast_tables(..., headroom: dict | None = None)`: thêm tập con `headroom` và hai bảng `headroom_cells` (thêm cột `filter_half`), `headroom` (cột `report.HEADROOM_SUMMARY_COLS`);
  - cờ `--headroom-gap`, `--headroom-ceiling`, `--headroom-split`, `--declared`, `--exploratory` của `python -m conf_pipeline.report --contrasts`;
  - khoá `DECLARED["headroom"]["split"]`; hằng `build_v2.CONTRAST_ARGS`; bước chặn `preflight e3 contrasts` (kế hoạch chạy 64 bước).

- [ ] **Step 1: Viết test của quy tắc**

Trong `tests/test_conf_report.py`, thêm ngay sau `test_the_contrast_report_says_where_the_level_of_the_interval_comes_from`:

```python
# --- the mechanism contrasts on the cells that have headroom (plan 3 of 2026-11-20) ---------------------

def _mech(values, seeds=(101, 102, 103, 104), fold="covtype"):
    """Tail windows 20 and 21 of DBSTREAM on one stream: ``values``: arm -> the reading of every seed in order."""
    rows = [("DBSTREAM", fold, arm, s, None, None, w, v) for arm, vs in values.items()
            for s, v in zip(seeds, vs) for w in (20, 21)]
    return rows


def test_a_cell_has_headroom_when_continued_tuning_beats_prefix_tuning_and_no_procedure_is_at_the_ceiling():
    tw = _tw(_mech({"confstream": [0.60] * 4, "frozen_prefix": [0.40] * 4, "frozen_ensemble": [0.50] * 4})
             + _mech({"confstream": [0.42] * 4, "frozen_prefix": [0.40] * 4, "frozen_ensemble": [0.41] * 4}, fold="kdd99")
             + _mech({"confstream": [0.99] * 4, "frozen_prefix": [0.70] * 4, "frozen_ensemble": [0.95] * 4}, fold="shuttle")
             + _mech({"confstream": [0.50] * 4}, fold="electricity"))
    h = AS.headroom_cells(tw, "lag_ari_win", gap=0.05, ceiling=0.90,
                          arms=["confstream", "frozen_prefix", "frozen_ensemble"]).set_index("fold")
    assert bool(h.loc["covtype", "eligible"]) and h.loc["covtype", "gap"] == pytest.approx(0.20)
    assert h.loc["covtype", "top_arm"] == "confstream" and h.loc["covtype", "top_value"] == pytest.approx(0.60)
    assert not bool(h.loc["kdd99", "eligible"]) and h.loc["kdd99", "reason"].startswith("gap 0.020 not above 0.05")
    assert not bool(h.loc["shuttle", "eligible"]) and h.loc["shuttle", "reason"].startswith("confstream at 0.990 above 0.9")
    assert not bool(h.loc["electricity", "eligible"]) and h.loc["electricity", "reason"] == "no reading of frozen_prefix"


def test_the_replicates_split_into_a_half_that_filters_and_a_half_that_is_read():
    tw = _tw(_mech({"confstream": [0.6] * 4, "frozen_prefix": [0.4] * 4})
             + [("DBSTREAM", "covtype", "default", None, None, None, w, 0.1) for w in (20, 21)])
    filt, read, every = AS.replicate_halves(tw)
    assert (filt, read, every) == ({101, 103}, {102, 104}, {101, 102, 103, 104})
    half = AS.half_windows(tw, read, every)
    assert set(half.loc[half["arm"] == "confstream", "seed"]) == {102, 104}
    assert len(half[half["arm"] == "default"]) == 2                    # a fixed run made once stays in both halves
```

- [ ] **Step 2: Viết test của báo cáo**

Thêm tiếp, cũng trong `tests/test_conf_report.py`:

```python
def _headroom_dir(tmp_path, split_seeds=(101, 102, 103, 104)):
    """covtype: a clear gain on every seed. kdd99: the gain is there on seeds 101 and 103 only, so a filter on
    those two lets the cell in while the other two, read alone, show nothing."""
    out = tmp_path / "e3_mechanism_v2"
    cov = {"confstream": [0.60] * 4, "frozen_prefix": [0.40] * 4, "frozen_ensemble": [0.50] * 4}
    kdd = {"confstream": [0.60, 0.40, 0.60, 0.40], "frozen_prefix": [0.40] * 4, "frozen_ensemble": [0.40] * 4}
    runs, windows = [], []
    for fold, values in (("covtype", cov), ("kdd99", kdd)):
        for arm, vs in values.items():
            for s, v in zip(split_seeds, vs):
                runs.append(_run("DBSTREAM", arm, s, fold=fold, model_seed=None, tail_from=20))
                windows += [_window("DBSTREAM", arm, s, w, fold=fold, model_seed=None, lag_ari_win=v) for w in (20, 21)]
    _write_jsonl(out / "runs.jsonl", runs)
    _write_jsonl(out / "windows.jsonl", windows)
    return out


def test_the_headroom_subset_reads_only_the_eligible_cells_and_counts_the_others(tmp_path):
    out = _headroom_dir(tmp_path)
    t = report.contrast_tables(out, n_boot=50, headroom={"gap": 0.05, "ceiling": 0.90, "split": "none"})
    cells = t["cells"].query("contrast == 'frozen_ensemble-frozen_prefix' and metric == 'ari'")
    assert set(cells.query("subset == 'all'")["fold"]) == {"covtype", "kdd99"}
    assert set(cells.query("subset == 'headroom'")["fold"]) == {"covtype", "kdd99"}   # kdd99's mean gap is 0.10
    (s,) = t["headroom"].query("group == 'real'").to_dict("records")
    assert (s["n_cells"], s["n_eligible"], s["n_excluded_gap"], s["n_excluded_ceiling"]) == (2, 2, 0, 0)
    assert s["split"] == "none"
    assert "headroom" not in set(report.contrast_tables(out, n_boot=50)["cells"]["subset"])     # not asked for


def test_with_a_split_the_cell_is_filtered_on_one_half_of_the_replicates_and_read_on_the_other(tmp_path):
    out = _headroom_dir(tmp_path)
    t = report.contrast_tables(out, n_boot=50, headroom={"gap": 0.05, "ceiling": 0.90, "split": "alternate"})
    h = t["headroom_cells"].set_index("fold")
    assert bool(h.loc["kdd99", "eligible"]) and h.loc["kdd99", "gap"] == pytest.approx(0.20)   # seeds 101 and 103
    cells = t["cells"].query("contrast == 'confstream-frozen_prefix' and metric == 'ari' and subset == 'headroom'")
    kdd = cells.set_index("fold").loc["kdd99"]
    assert kdd["delta"] == pytest.approx(0.0) and kdd["n_replicates"] == 2                    # seeds 102 and 104
    cov = cells.set_index("fold").loc["covtype"]
    assert cov["delta"] == pytest.approx(0.20) and cov["n_replicates"] == 2
    every = t["cells"].query("contrast == 'confstream-frozen_prefix' and metric == 'ari' and subset == 'all'")
    assert every.set_index("fold").loc["kdd99", "n_replicates"] == 4                         # the full reading stays
    (s,) = t["headroom"].query("group == 'real'").to_dict("records")
    assert (s["split"], s["n_replicates_a"], s["n_replicates_b"]) == ("alternate", 2, 2)


def test_with_a_cross_split_each_half_filters_for_the_other_and_every_seed_is_read_out_of_sample(tmp_path):
    out = _headroom_dir(tmp_path)
    t = report.contrast_tables(out, n_boot=50, headroom={"gap": 0.05, "ceiling": 0.90, "split": "cross"})
    h = t["headroom_cells"].set_index(["fold", "filter_half"])
    assert bool(h.loc[("covtype", "a"), "eligible"]) and bool(h.loc[("covtype", "b"), "eligible"])
    assert bool(h.loc[("kdd99", "a"), "eligible"]) and not bool(h.loc[("kdd99", "b"), "eligible"])
    cells = t["cells"].query("contrast == 'confstream-frozen_prefix' and metric == 'ari' and subset == 'headroom'")
    cells = cells.set_index("fold")
    assert cells.loc["covtype", "n_replicates"] == 4 and cells.loc["covtype", "delta"] == pytest.approx(0.20)
    # kdd99 passes on seeds 101 and 103 only, so only seeds 102 and 104 are read there, and they show no gain
    assert cells.loc["kdd99", "n_replicates"] == 2 and cells.loc["kdd99", "delta"] == pytest.approx(0.0)
    (s,) = t["headroom"].query("group == 'real'").to_dict("records")
    assert (s["split"], s["n_cells"], s["n_eligible"], s["n_eligible_every_half"]) == ("cross", 2, 2, 1)


def test_a_cell_with_one_replicate_cannot_be_split_and_is_left_out_with_the_reason(tmp_path):
    out = _headroom_dir(tmp_path, split_seeds=(101,))
    for split in ("alternate", "cross"):
        t = report.contrast_tables(out, n_boot=50, headroom={"gap": 0.05, "ceiling": 0.90, "split": split})
        assert not t["headroom_cells"]["eligible"].any(), split
        assert set(t["headroom_cells"]["reason"]) == {"no replicate left to read after the split"}, split
        assert "headroom" not in set(t["cells"]["subset"]), split
        (s,) = t["headroom"].query("group == 'real'").to_dict("records")
        assert (s["n_cells"], s["n_eligible"], s["n_excluded_other"]) == (2, 0, 2), split


def test_the_contrast_command_takes_the_declared_headroom_rule_and_refuses_another(tmp_path):
    import json
    import subprocess
    import sys

    from conf_pipeline import _common as C
    from conf_pipeline import declared as D

    out = _headroom_dir(tmp_path)
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": ["headroom"], "families": [],
                                "replicates": {"level": 0.95},
                                "headroom": {"gap": 0.05, "ceiling": 0.90, "split": "cross"}}), encoding="utf-8")
    (out / "campaign").mkdir()
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="headroom.gap = 0.2"):
        report.main(["--out-dir", str(out), "--contrasts", "--declared", str(path), "--headroom-gap", "0.2"])
    assert not (out / "report").exists()
    # run as the plan runs it; the declared values are taken when no flag names them
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.report", "--out-dir", str(out), "--contrasts",
                           "--declared", str(path)], cwd=C.REPO_ROOT, capture_output=True, text=True,
                          env={**__import__("os").environ, "PYTHONHASHSEED": "0"})
    assert done.returncode == 0, done.stderr
    rep = out / "report" / "contrasts"
    assert set(pd.read_csv(rep / "headroom.csv")["split"]) == {"cross"}
    lines = (rep / "contrasts.md").read_text(encoding="utf-8").splitlines()
    assert lines[2].startswith("PLACEHOLDERS NOT DECIDED: headroom") and lines[3].startswith("DECLARED:")
    assert "**Headroom.**" in "\n".join(lines)
    with pytest.raises(SystemExit, match="together"):                 # an undeclared rule is given whole or not at all
        report.main(["--out-dir", str(out), "--contrasts", "--declared", str(path), "--headroom-gap", "0.2",
                     "--exploratory"])
    report.main(["--out-dir", str(out), "--contrasts", "--declared", str(path), "--headroom-gap", "0.2",
                 "--headroom-ceiling", "0.9", "--headroom-split", "none", "--exploratory"])
    assert (out / "report" / "exploratory" / "contrasts" / "contrasts.md").read_text(encoding="utf-8").splitlines()[2] \
        .startswith("EXPLORATORY")
```

Trong `tests/test_v2_campaign_files.py`: đổi `assert len(plan["steps"]) == 63` thành `== 64`; trong `test_the_plan_opens_with_a_preflight_of_every_campaign_that_requires_every_job_ok` đổi danh sách tên bước module thành `["preflight equivalence", "preflight held-out choice", "preflight e3 contrasts", "preflight primary contrasts"]`; và thêm vào cuối file:

```python
def test_the_contrast_steps_are_handed_the_declared_headroom_rule_and_run_once_on_the_miniature():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"] if s.get("module") == "conf_pipeline.report"
             and "--contrasts" in s["args"]}
    assert set(steps) == {"preflight e3 contrasts", "full_v2 contrasts", "e3 contrasts"}
    h = B.DECLARED["headroom"]
    for s in steps.values():
        arg = lambda flag: s["args"][s["args"].index(flag) + 1]  # noqa: E731
        assert (float(arg("--headroom-gap")), float(arg("--headroom-ceiling")), arg("--headroom-split")) == (
            h["gap"], h["ceiling"], h["split"])
        assert float(arg("--level")) == B.DECLARED["replicates"]["level"]
    from conf_pipeline import analysis_support as AS

    assert h["split"] in AS.HEADROOM_SPLITS and "headroom" in B.DECLARED["placeholders"]
    pre = steps["preflight e3 contrasts"]
    assert pre.get("blocking", True) is True and pre["args"][:2] == ["--out-dir", f"{B.OUT}/_preflight/e3_mechanism_v2"]
    assert names.index("preflight e3_mechanism_v2 runs") < names.index(pre["name"]) < names.index("full_v2 runs")
```

- [ ] **Step 3: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_report.py tests/test_v2_campaign_files.py -q -k "headroom or split or one_replicate or preflight or sources_before"`
Expected: các test mới FAIL (`headroom_cells` chưa có; `contrast_tables` chưa nhận `headroom`; kế hoạch có 63 bước).

- [ ] **Step 4: Quy tắc trong `analysis_support.py`**

Thêm ngay trước dòng `# --- scores on the scale of a source block`:

```python
# --- headroom: the cells where a mechanism contrast has room to show ------------------------------

HEADROOM_COLS = ["algo", "fold", "group", "block", "gap", "top_arm", "top_value", "eligible", "reason"]
#: Where a cell is filtered and where it is read: on the same replicates (``none``); filtered on every other
#: replicate and read on the rest (``alternate``); or each half filtering for the other, the two readings
#: pooled, so that every replicate is read and always on cells the OTHER half chose (``cross``).
HEADROOM_SPLITS: tuple[str, ...] = ("none", "alternate", "cross")


def replicate_halves(tw: pd.DataFrame) -> tuple[set, set, set]:
    """``(filter, read, every)``: the tuner seeds of the online runs of ``tw`` in ascending order, those at
    positions 0, 2, 4, ... and those at positions 1, 3, 5, ...; ``every`` is all of them. The split is by
    position, not by value, and never looks at a reading."""
    online = tw[~tw["arm"].isin(list(C.FIXED_ARMS))] if len(tw) else tw
    seeds = sorted({seed_key(s) for s in online["seed"]} - {None}) if len(online) else []
    return set(seeds[0::2]), set(seeds[1::2]), set(seeds)


def half_windows(tw: pd.DataFrame, keep: set, every: set) -> pd.DataFrame:
    """``tw`` restricted to the replicates of ``keep``: a row stays when its seed is in ``keep``, or is no
    replicate seed at all (a fixed run made once has no seed, or a model seed: it stands beside every
    replicate and so belongs to both halves)."""
    seed = tw["seed"].map(seed_key)
    return tw[seed.isin(list(keep)) | ~seed.isin(list(every))]


def headroom_cells(tw: pd.DataFrame, metric: str, gap: float, ceiling: float, arms,
                   anchor: tuple[str, str] = ("confstream", "frozen_prefix")) -> pd.DataFrame:
    """Per (algo, fold) that ``anchor[0]`` reads (``HEADROOM_COLS``): whether a mechanism contrast has room
    to show there.

    ``gap`` of the cell is ``anchor[0] - anchor[1]`` on their common tail windows, the mean over its
    replicates (``paired_contrast``); ``top_value`` the highest tail mean among ``arms`` (each arm's mean
    over its replicates of its mean over its own tail windows) and ``top_arm`` the arm that has it. A cell
    is ``eligible`` when its gap is above ``gap`` and no arm is above ``ceiling``; ``reason`` says why it is
    not. The mechanism contrasts add up to the anchor's gap, so a cell filtered and read on the same
    replicates is selected on what it reports: see ``replicate_halves``."""
    a, b = anchor
    pairs = paired_contrast(tw, a, b, metric)
    cells = (pairs.dropna(subset=["delta"]).groupby(["algo", "fold"], sort=True)["delta"].mean()
             if len(pairs) else pd.Series(dtype=float))
    means: dict[tuple, dict[str, float]] = {}
    for arm in arms:
        aw = arm_windows(tw, arm, metric)
        if aw.empty:
            continue
        # one key per replicate as text: a missing model seed is None, which a groupby key would drop
        aw = aw.assign(_replicate=[f"{r}|{m}" for r, m in zip(aw["replicate"], aw["model_seed"])])
        per_rep = aw.groupby(["algo", "fold", "_replicate"], sort=True)["value"].mean()
        for (algo, fold), v in per_rep.groupby(level=["algo", "fold"]).mean().items():
            means.setdefault((algo, fold), {})[arm] = float(v)
    rows = []
    for key in sorted(k for k, m in means.items() if a in m):
        algo, fold = key
        group, block = _group_block(fold)
        top_arm = max(sorted(means[key]), key=lambda arm: means[key][arm])
        top = means[key][top_arm]
        value = float(cells[key]) if key in cells.index else math.nan
        if b not in means[key] or math.isnan(value):
            reason = f"no reading of {b}" if b not in means[key] else f"no window {a} and {b} both read"
        elif value <= gap + _EPS:
            reason = f"gap {value:.3f} not above {gap:g}"
        elif top > ceiling + _EPS:
            reason = f"{top_arm} at {top:.3f} above {ceiling:g}"
        else:
            reason = "ok"
        rows.append({"algo": algo, "fold": fold, "group": group, "block": block, "gap": value, "top_arm": top_arm,
                     "top_value": top, "eligible": reason == "ok", "reason": reason})
    return pd.DataFrame(rows, columns=HEADROOM_COLS)
```

Thêm vào docstring đầu file một gạch đầu dòng: "**Headroom** (``headroom_cells``, ``replicate_halves``): the cells where continued tuning beats prefix tuning and no procedure is at the ceiling, filtered on one half of the replicates and read on the other when asked."

- [ ] **Step 5: Báo cáo trong `report.py`**

(a) Ngay dưới hằng `POINT_IDENTICAL_SUBSET` thêm:

```python
#: The subset of a contrast read on the cells that have headroom (``analysis_support.headroom_cells``).
HEADROOM_SUBSET = "headroom"
HEADROOM_SUMMARY_COLS = ["group", "n_cells", "n_eligible", "n_eligible_every_half", "n_excluded_gap",
                         "n_excluded_ceiling", "n_excluded_other", "gap", "ceiling", "split", "n_replicates_a",
                         "n_replicates_b"]
```

(b) `contrast_tables`: thêm tham số `headroom: dict | None = None` vào cuối chữ ký, và thêm vào docstring: "``headroom`` (``{"gap", "ceiling", "split"}``): every contrast is also read on the cells that have headroom (``HEADROOM_SUBSET``), decided on ARI from the dir's ``confstream`` and ``frozen_prefix``; with ``split`` ``alternate`` the cells are filtered on one half of the replicates and the subset is read on the other half, with ``cross`` each half filters for the other and the two readings are pooled (``analysis_support.replicate_halves``). ``headroom_cells`` lists every cell per filtering half and why it is in or out, ``headroom`` counts the cells per stream group."

Ngay sau dòng `changed = _scaled_changed(runs)` thêm:

```python
    head_cells, readings, halves = pd.DataFrame(columns=[*AS.HEADROOM_COLS, "filter_half"]), [], (set(), set(), set())
    if headroom is not None:
        split = headroom["split"]
        if split not in AS.HEADROOM_SPLITS:
            raise SystemExit(f"headroom split {split!r} is not one of {AS.HEADROOM_SPLITS}")
        halves = AS.replicate_halves(filled_tw)
        half = {"a": AS.half_windows(filled_tw, halves[0], halves[2]),
                "b": AS.half_windows(filled_tw, halves[1], halves[2])}
        # (the half that filters, the windows the cells are filtered on, the windows that are then read)
        directions = {"none": [("all", filled_tw, filled_tw)], "alternate": [("a", half["a"], half["b"])],
                      "cross": [("a", half["a"], half["b"]), ("b", half["b"], half["a"])]}[split]
        arms = sorted({x for a, b, _ in CONTRASTS for x in (a, b)} & set(filled_tw["arm"])) if len(filled_tw) else []
        parts = []
        for name, filter_tw, read_tw in directions:
            hc = AS.headroom_cells(filter_tw, AS.METRICS["ari"], headroom["gap"], headroom["ceiling"], arms)
            if split != "none" and not (halves[0] and halves[1]):
                hc = hc.assign(eligible=False, reason="no replicate left to read after the split")
            parts.append(hc.assign(filter_half=name))
            readings.append((read_tw, set(zip(hc.loc[hc["eligible"], "algo"], hc.loc[hc["eligible"], "fold"]))))
        head_cells = pd.concat(parts, ignore_index=True)
```

Trong vòng lặp `for metric, col in AS.METRICS.items():`, ngay sau khối `if len(p): support += ...; subsets.append((POINT_IDENTICAL_SUBSET, ...))`, thêm:

```python
            if any(ok for _, ok in readings) and (a, b) != ("scaled_default", "default"):
                kept = []
                for read_tw, ok in readings:        # one reading per filtering half; their replicates are disjoint
                    q = p if read_tw is filled_tw else AS.paired_contrast(read_tw, a, b, col)
                    kept.append(q[[(al, f) in ok for al, f in zip(q["algo"], q["fold"])]])
                subsets.append((HEADROOM_SUBSET, pd.concat(kept, ignore_index=True)))
```

Ngay trước lệnh `return {...}` thêm:

```python
    summary = []
    if headroom is not None and len(head_cells):
        by_cell = head_cells.assign(group=head_cells["group"].astype(object)).groupby(["algo", "fold"], sort=True)
        per = pd.DataFrame({"group": by_cell["group"].first(), "some": by_cell["eligible"].any(),
                            "every": by_cell["eligible"].all(), "reason": by_cell["reason"].first()}).reset_index()
        for group in [*C.STREAM_GROUPS, "all"]:
            sub = per if group == "all" else per[per["group"] == group]
            if sub.empty:
                continue
            out = sub[~sub["some"]]                       # in no reading; counted by the first half's reason
            out_gap = out["reason"].str.startswith("gap ")
            out_top = out["reason"].str.contains(" above ") & ~out_gap
            whole = headroom["split"] == "none"
            summary.append({"group": group, "n_cells": int(len(sub)), "n_eligible": int(sub["some"].sum()),
                            "n_eligible_every_half": int(sub["every"].sum()),
                            "n_excluded_gap": int(out_gap.sum()), "n_excluded_ceiling": int(out_top.sum()),
                            "n_excluded_other": int(len(out) - out_gap.sum() - out_top.sum()),
                            "gap": headroom["gap"], "ceiling": headroom["ceiling"], "split": headroom["split"],
                            "n_replicates_a": len(halves[2]) if whole else len(halves[0]),
                            "n_replicates_b": len(halves[2]) if whole else len(halves[1])})
```

và thêm hai khoá vào dict trả về: `"headroom_cells": head_cells, "headroom": pd.DataFrame(summary, columns=HEADROOM_SUMMARY_COLS),`.

(c) `write_contrasts`: đổi chữ ký thành

```python
def write_contrasts(out_dir: Path, rep_dir: Path | None = None, threshold: float = C.MIN_CEILING_GAIN,
                    level: float = 0.95, headroom: dict | None = None, head: tuple[str, ...] = ()) -> list[Path]:
```

đổi lời gọi thành `t = contrast_tables(out_dir, threshold, level=level, headroom=headroom)`; trong danh sách `lines`, chèn `*head, *([""] if head else []),` ngay sau phần tử `""` đứng liền sau dòng tiêu đề `"# Paired contrasts of the mechanism campaign (E1, E2, E5)"` (để dòng thứ ba của file là dòng đầu của `head`); và ngay sau đoạn "**Replicates.**" (sau phần tử `""` kết thúc đoạn đó) thêm:

```python
    if headroom is not None:
        hs = t["headroom"]
        every = hs[hs["group"] == "all"].iloc[0] if len(hs) and (hs["group"] == "all").any() else None
        how = {"alternate": "filtered on the replicates at even positions of the sorted tuner seeds and read on those "
                            "at odd positions, so the cells are not selected on the readings they report",
               "cross": "filtered twice, once on each half of the replicates (even and odd positions of the sorted "
                        "tuner seeds), and each half is read on the cells the other half let in; the two readings "
                        "are pooled, so every replicate is read and none on a cell it helped to choose",
               "none": "filtered and read on the same replicates, so the subset is selected on what it reports and "
                       "reads high"}[headroom["split"]]
        lines += [f"**Headroom.** A mechanism contrast can only show where there is room for it. The subset "
                  f"`{HEADROOM_SUBSET}` reads each contrast on the (algorithm, stream) cells where `confstream - "
                  f"frozen_prefix` is above {headroom['gap']:g} ARI and no procedure of the dir is above "
                  f"{headroom['ceiling']:g} (`headroom_cells.csv`, with the reason a cell is out; `headroom.csv` "
                  f"counts them per stream group). The cells are {how}."
                  + (f" Of {int(every['n_cells'])} cells, {int(every['n_eligible'])} have headroom; "
                     f"{int(every['n_excluded_gap'])} are out for the gap and {int(every['n_excluded_ceiling'])} for "
                     "the ceiling." if every is not None else " No cell reads both procedures here."), ""]
```

(d) `main`: thêm các cờ ngay sau cờ `--level`:

```python
    parser.add_argument("--headroom-gap", type=float, default=None,
                        help="with --contrasts: also read the cells where confstream - frozen_prefix is above this")
    parser.add_argument("--headroom-ceiling", type=float, default=None,
                        help="with --contrasts: ... and where no procedure's tail ARI is above this")
    parser.add_argument("--headroom-split", default=None, choices=("none", "alternate", "cross"),
                        help="with --contrasts: filter and read the cells on the same replicates, on alternate ones, "
                             "or each half filtering for the other")
    parser.add_argument("--declared", default=None, help="with --contrasts: the declared analysis (default: the campaigns' file)")
    parser.add_argument("--exploratory", action="store_true",
                        help="with --contrasts: read with values the dir's declared analysis does not state, into "
                             "<out-dir>/report/exploratory/contrasts/")
```

và thay khối

```python
    if args.contrasts:
        for p in write_contrasts(Path(args.out_dir), threshold=args.threshold, level=args.level):
            print(p)
        return
```

bằng

```python
    if args.contrasts:
        from . import declared as D

        out_dir = Path(args.out_dir)
        given = {"gap": args.headroom_gap, "ceiling": args.headroom_ceiling, "split": args.headroom_split}
        path = Path(args.declared) if args.declared else None
        rep_dir = None
        if args.exploratory:
            head = D.head_lines(D.load(path), exploratory=True)
            rep_dir = out_dir / C.REPORT_DIR.name / "exploratory"
        else:
            declared = D.of_dir(out_dir, path)
            if declared is None:
                if path is not None:
                    raise SystemExit(f"{out_dir} names no declared analysis, so --declared {path} cannot be checked "
                                     "against it: read it with --exploratory, or without --declared")
                head = [D.UNDECLARED]
            else:
                # a flag that is not given takes the declared value; one that is given must equal it
                given = {k: D.require(declared, f"headroom.{k}", v) for k, v in given.items()}
                D.require(declared, "replicates.level", args.level)
                head = [*D.head_lines(declared, exploratory=False), D.checked_line(path or D.DEFAULT)]
        some = [k for k, v in given.items() if v is not None]
        if some and len(some) < len(given):
            raise SystemExit(f"the headroom rule needs --headroom-gap, --headroom-ceiling and --headroom-split "
                             f"together; given: {some}")
        for p in write_contrasts(out_dir, rep_dir=rep_dir, threshold=args.threshold, level=args.level,
                                 headroom=given if some else None, head=tuple(head)):
            print(p)
        return
```

Dòng `if __name__ == "__main__": main()` ở cuối file giữ nguyên.

- [ ] **Step 6: `build_v2.py`**

Thay dòng `"headroom": {"gap": 0.05, "ceiling": 0.90},` trong `DECLARED` bằng

```python
    # the mechanism contrasts are also read on the (algorithm, stream) cells that have headroom: confstream -
    # frozen_prefix above `gap` and no procedure above `ceiling` (tail ARI); `split`: the cells are filtered and
    # read on the same replicates ("none"), filtered on every other replicate and read on the rest ("alternate"),
    # or each half filters for the other and both readings are pooled ("cross": every replicate is read, none on a
    # cell it helped to choose)
    "headroom": {"gap": 0.05, "ceiling": 0.90, "split": "cross"},
```

Ngay dưới `LEVEL_ARGS` thêm:

```python
#: What every step that writes the paired contrasts is handed, so that the miniature and the real dirs are read alike.
CONTRAST_ARGS = ["--contrasts", *LEVEL_ARGS, "--headroom-gap", str(DECLARED["headroom"]["gap"]),
                 "--headroom-ceiling", str(DECLARED["headroom"]["ceiling"]),
                 "--headroom-split", DECLARED["headroom"]["split"]]
```

Trong `plan()`: ở khối `if name == "e3_mechanism_v2":`, thêm TRƯỚC lệnh `steps.append({"name": "preflight primary contrasts", ...})`:

```python
            # blocking: the contrast report checks the headroom rule against the declared file; run it once here
            steps.append({"name": "preflight e3 contrasts", "module": "conf_pipeline.report",
                          "args": ["--out-dir", f"{OUT}/_preflight/e3_mechanism_v2", *CONTRAST_ARGS]})
```

và thay đối số của hai bước báo cáo: `["--out-dir", full, "--contrasts", *LEVEL_ARGS]` thành `["--out-dir", full, *CONTRAST_ARGS]`, `["--out-dir", f"{OUT}/e3_mechanism_v2", "--contrasts", *LEVEL_ARGS]` thành `["--out-dir", f"{OUT}/e3_mechanism_v2", *CONTRAST_ARGS]`.

Rồi sinh lại: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`

- [ ] **Step 7: Runbook**

Trong `docs/FULL_RUN_V2.md`: mục 2 đổi "63 bước (15 bước preflight" thành "64 bước (16 bước preflight" và câu sau đó thành "Trong 16 bước preflight có 12 campaign thu nhỏ và bốn lần đọc thử" (thêm "báo cáo so sánh trên bản thu nhỏ của `e3_mechanism_v2`" vào danh sách các lần đọc thử); mục 7, ở chỗ nói về báo cáo so sánh, thêm: "Mỗi so sánh còn được đọc trên tập con `headroom`: các ô (thuật toán, luồng) mà tune liên tục hơn tune đoạn đầu quá `headroom.gap` và không thủ tục nào vượt `headroom.ceiling`. Với `headroom.split = cross` (giá trị tạm), mỗi nửa lần lặp lọc ô cho nửa kia rồi hai phần đọc được gộp lại, nên seed nào cũng được đọc và không seed nào được đọc trên ô do chính nó chọn; `headroom.csv` đếm số ô bị loại theo từng lý do và số ô qua được ở cả hai nửa."

- [ ] **Step 8: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_report.py tests/test_v2_campaign_files.py tests/test_v2_readings_declared.py tests/test_conf_campaign.py tests/test_v2_release.py -q`
Expected: mọi test PASS.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | tail -2`
Expected: bước 64 là `release`.

- [ ] **Step 9: Câu commit gợi ý (không chạy git)**

`feat(prelock): the mechanism contrasts on the cells that have headroom, filtered and read on alternate replicates`

---

### Task 4: Mức trần của τ giữa hai chế độ: một chế độ so với chính nó

Kendall τ giữa xếp hạng thuật toán của hai chế độ không có mốc để đối chiếu: với 8 thuật toán, τ giữa hai nửa lần lặp của CÙNG một chế độ đã thấp hơn 1 vì nhiễu. Task này đọc τ đó cho từng chế độ và từng luồng. Chế độ chỉ có một lần chạy cho mỗi ô (cấu hình cố định tất định, được đặt cạnh mọi seed của bộ tune) thì không có hai nửa: phải ghi `no replicate`, không ghi τ = 1.

**Files:**
- Modify: `conf_pipeline/robustness.py` (`SPLIT_HALF_COLS`, `SPLIT_HALF_SUMMARY_COLS`, `split_half_tau`, `split_half_summary`, `_split_half_markdown`, `write_robustness`)
- Modify: `docs/FULL_RUN_V2.md` (mục 7)
- Test: `tests/test_conf_robustness.py`

**Interfaces:**
- Consumes: `robustness.Inputs.seeds` (cột `algo, fold, arm, seed, value`), `robustness.tau_by_fold(xw, yw, keep=None, min_algos=MIN_TAU_ALGOS) -> pd.Series`, `robustness.boot_mean(values, rng, n_boot, by_group) -> (mean, low, high)`, `robustness.ARMS`, `robustness.ALL`, `robustness.MIN_TAU_ALGOS`.
- Produces:
  - `robustness.split_half_tau(seeds, arms=ARMS, min_algos=MIN_TAU_ALGOS) -> pd.DataFrame` (cột `SPLIT_HALF_COLS`);
  - `robustness.split_half_summary(per_fold, rng, n_boot=2000) -> pd.DataFrame` (cột `SPLIT_HALF_SUMMARY_COLS`);
  - hai bảng `split_half_tau.csv`, `split_half_tau_summary.csv` và một mục trong `robustness.md`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_conf_robustness.py` (nếu file chưa có `import numpy as np` thì thêm vào đầu file):

```python
# --- the ceiling of a tau between regimes: one regime against itself (plan 3 of 2026-11-20) --------------

def _half_seeds(values, arm="confstream", fold="covtype"):
    """values: {algo: [the reading of seeds 101, 102, ...]} -> ``Inputs.seeds`` rows of one arm on one fold."""
    return pd.DataFrame([{"algo": a, "fold": fold, "arm": arm, "seed": 101 + i, "value": v}
                         for a, vs in values.items() for i, v in enumerate(vs)])


AGREE = {"A": [0.9, 0.8, 0.9, 0.8], "B": [0.5, 0.6, 0.5, 0.6], "C": [0.1, 0.2, 0.1, 0.2]}
FLIP = {"A": [0.9, 0.1, 0.9, 0.1], "B": [0.5, 0.5, 0.5, 0.5], "C": [0.1, 0.9, 0.1, 0.9]}
ONCE = {"A": [0.4] * 4, "B": [0.2] * 4, "C": [0.1] * 4}


def test_split_half_tau_ranks_the_algorithms_on_two_halves_of_the_replicates():
    (row,) = R.split_half_tau(_half_seeds(AGREE), arms=("confstream",)).to_dict("records")   # 101, 103 against 102, 104
    assert (row["status"], row["tau"], row["n_algos"], row["n_seeds_a"], row["n_seeds_b"]) == ("ok", 1.0, 3, 2, 2)
    assert row["group"] == "real"
    assert R.split_half_tau(_half_seeds(FLIP), arms=("confstream",)).iloc[0]["tau"] == pytest.approx(-1.0)


def test_a_configuration_run_once_has_no_split_half_agreement_to_read():
    for frame, arm in ((_half_seeds(ONCE, arm="default"), "default"),                   # one run beside every seed
                       (_half_seeds({"A": [0.4], "B": [0.2], "C": [0.1]}), "confstream")):   # one seed
        (row,) = R.split_half_tau(frame, arms=(arm,)).to_dict("records")
        assert row["status"] == "no replicate" and row["tau"] != row["tau"]            # NaN, never 1
    two = _half_seeds({"A": [0.4, 0.5], "B": [0.2, 0.1]})
    assert R.split_half_tau(two, arms=("confstream",)).iloc[0]["status"] == "fewer than 3 algorithms in both halves"


def test_the_split_half_summary_averages_the_folds_that_have_a_tau_and_counts_the_others():
    seeds = pd.concat([_half_seeds(AGREE, fold="covtype"), _half_seeds(FLIP, fold="kdd99"),
                       _half_seeds(ONCE, fold="shuttle")], ignore_index=True)
    per_fold = R.split_half_tau(seeds, arms=("confstream",))
    s = R.split_half_summary(per_fold, np.random.default_rng(0), n_boot=50).set_index("group")
    assert (s.loc["real", "n_folds"], s.loc["real", "n_no_replicate"], s.loc["real", "n_other"]) == (2, 1, 0)
    assert s.loc["real", "tau"] == pytest.approx(0.0) and s.loc["real", "tau_spearman_brown"] == pytest.approx(0.0)
    assert s.loc["all", "n_folds"] == 2
    up = R.split_half_summary(R.split_half_tau(_half_seeds(AGREE), arms=("confstream",)),
                              np.random.default_rng(0), n_boot=20).set_index("group")
    assert up.loc["real", "tau_spearman_brown"] == pytest.approx(1.0)                  # 2 * 1 / (1 + 1)


def test_write_robustness_writes_the_split_half_tables_and_their_section(tmp_path):
    paths = R.write_robustness(_toy_out_dir(tmp_path / "out"), n_boot=20)
    half = pd.read_csv(next(p for p in paths if p.name == "split_half_tau.csv"))
    assert len(half) and set(half["arm"]) <= set(R.ARMS) and list(half.columns) == R.SPLIT_HALF_COLS
    summary = pd.read_csv(next(p for p in paths if p.name == "split_half_tau_summary.csv"))
    assert list(summary.columns) == R.SPLIT_HALF_SUMMARY_COLS
    assert "one regime against itself" in next(p for p in paths if p.name == "robustness.md").read_text()
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_robustness.py -q -k "split_half or run_once"`
Expected: bốn test FAIL (`split_half_tau` chưa có).

- [ ] **Step 3: Hai hàm trong `robustness.py`**

Thêm ngay sau hàm `boot_mean` (hàm này đứng ngay sau `tau_by_fold`):

```python
# --- the ceiling of a tau between two regimes: one regime against itself --------------------------

SPLIT_HALF_COLS = ["arm", "fold", "group", "n_algos", "n_seeds_a", "n_seeds_b", "tau", "status"]
SPLIT_HALF_SUMMARY_COLS = ["arm", "group", "n_folds", "n_no_replicate", "n_other", "tau", "low", "high",
                           "tau_spearman_brown"]


def split_half_tau(seeds: pd.DataFrame, arms=ARMS, min_algos: int = MIN_TAU_ALGOS) -> pd.DataFrame:
    """Per (arm, fold): Kendall's tau-b between the two rankings of the algorithms that two halves of the
    arm's replicates give (``SPLIT_HALF_COLS``).

    ``seeds``: ``Inputs.seeds`` (``algo, fold, arm, seed, value``). The seeds an arm has on a fold, in
    ascending order, are split by position: 0, 2, 4, ... against 1, 3, 5, ...; each half ranks the
    algorithms by their mean over its seeds, and the tau is ``tau_by_fold``'s. A tau between two regimes
    cannot be expected above what one regime reaches against itself, so this is the level such a tau is
    read against. ``status``: ``ok``; ``no replicate`` when the fold has fewer than two seeds under the arm,
    or when no algorithm's reading differs from one seed to another (a fixed configuration run once and set
    beside every tuner seed: its halves are one run, and their agreement says nothing); otherwise why there
    is no tau (too few algorithms read in both halves, a ranking that is constant)."""
    rows = []
    for arm in arms:
        sub = seeds[seeds["arm"] == arm]
        for fold, g in sub.groupby("fold", sort=True):
            order = sorted(set(g["seed"].dropna()))
            a, b = set(order[0::2]), set(order[1::2])
            row = {"arm": arm, "fold": fold, "group": C.stream_group(fold), "n_algos": 0, "n_seeds_a": len(a),
                   "n_seeds_b": len(b), "tau": np.nan, "status": "ok"}
            varies = bool((g.groupby("algo")["value"].nunique() > 1).any())
            if not b or not varies:
                row["status"] = "no replicate"
            else:
                xa = g[g["seed"].isin(list(a))].groupby("algo")["value"].mean()
                xb = g[g["seed"].isin(list(b))].groupby("algo")["value"].mean()
                both = xa.index.intersection(xb.index)
                row["n_algos"] = int(len(both))
                tau = tau_by_fold(pd.DataFrame([xa.rename(fold)]), pd.DataFrame([xb.rename(fold)]),
                                  min_algos=min_algos)
                if fold in tau.index:
                    row["tau"] = float(tau[fold])
                else:
                    row["status"] = (f"fewer than {min_algos} algorithms in both halves" if len(both) < min_algos
                                     else "no tau: a ranking is constant")
            rows.append(row)
    return pd.DataFrame(rows, columns=SPLIT_HALF_COLS)


def split_half_summary(per_fold: pd.DataFrame, rng: np.random.Generator, n_boot: int = 2000) -> pd.DataFrame:
    """Per arm and stream group (and ``all``): the mean of ``split_half_tau`` over the folds that have one,
    with ``boot_mean``'s interval (folds drawn within stream groups for ``all``), the folds without a
    replicate and those without a tau for another reason (``SPLIT_HALF_SUMMARY_COLS``).
    ``tau_spearman_brown`` is ``2 tau / (1 + tau)`` of the mean: a split-half agreement rests on half the
    replicates, and the step-up is the usual estimate for all of them, exact for a correlation and only
    indicative for a tau. ``rng`` is this reading's own generator: it must not be the one the published
    intervals are drawn from."""
    rows = []
    for arm, g in per_fold.groupby("arm", sort=False):
        for group in (*C.STREAM_GROUPS, ALL):
            sub = g if group == ALL else g[g["group"] == group]
            if sub.empty:
                continue
            ok = sub[sub["status"] == "ok"].set_index("fold")["tau"]
            mean, low, high = boot_mean(ok, rng, n_boot, by_group=group == ALL)
            rows.append({"arm": arm, "group": group, "n_folds": int(len(ok)),
                         "n_no_replicate": int((sub["status"] == "no replicate").sum()),
                         "n_other": int((~sub["status"].isin(["ok", "no replicate"])).sum()),
                         "tau": mean, "low": low, "high": high,
                         "tau_spearman_brown": (2 * mean / (1 + mean)) if not np.isnan(mean) and mean > -1 else np.nan})
    return pd.DataFrame(rows, columns=SPLIT_HALF_SUMMARY_COLS)
```

- [ ] **Step 4: Ghi bảng và mục markdown**

Thêm ngay trên hàm `_p12_markdown`:

```python
def _split_half_markdown(summary: pd.DataFrame) -> str:
    lines = [
        "## The ceiling of a tau between regimes: one regime against itself", "",
        "Kendall's tau between the rankings two regimes give is read against what one regime reaches against "
        "itself. For every arm and stream, the arm's replicates (tuner seeds on a real stream, realisations on a "
        "generated one) are split by position in the sorted seeds, each half ranks the algorithms by its mean, "
        "and `tau` is the Kendall tau-b between the two rankings (`split_half_tau.csv`), averaged here over the "
        "streams of each group with a bootstrap interval over streams. A tau between two regimes near this level "
        "is as high as the replicates allow; one far below it is a disagreement between the regimes. "
        "`tau_spearman_brown` steps the mean up to the whole set of replicates (2 tau / (1 + tau)): exact for a "
        "correlation, indicative for a tau. `n_no_replicate` counts the streams on which the arm has one run per "
        "algorithm (a deterministic fixed configuration, set beside every tuner seed): there the two halves are "
        "the same run and no agreement is read, never a tau of 1.", "",
        _table(summary), "",
    ]
    return "\n".join(lines)
```

Trong `write_robustness`: ngay sau dòng `fried, kendall = without_folds(summary, arms=ARMS)` thêm

```python
    # its own generator: the published intervals are drawn from the one handed to the P1.2 readings
    half = split_half_tau(inputs.seeds)
    half_summary = split_half_summary(half, np.random.default_rng(boot_seed), n_boot)
```

thêm hai khoá vào dict `tables` (sau `"usable_streams.csv": usable,`): `"split_half_tau.csv": half, "split_half_tau_summary.csv": half_summary,`; và ngay sau dòng `md += "\n" + _p12_markdown(p12, n_boot, boot_seed, min_denominator)` thêm `md += "\n" + _split_half_markdown(half_summary)`.

Nếu `_table` của `robustness.py` có chữ ký khác `_table(df)`, gọi nó theo cách các mục khác của file gọi.

- [ ] **Step 5: Runbook**

Trong `docs/FULL_RUN_V2.md`, mục 7, ở chỗ nói về bước `full_v2 robustness`, thêm: "Báo cáo còn ghi `split_half_tau.csv` và `split_half_tau_summary.csv`: Kendall τ giữa hai nửa lần lặp của cùng một chế độ, là mức để đối chiếu τ giữa hai chế độ. Chế độ chỉ có một lần chạy cho mỗi ô được đếm ở cột `n_no_replicate`." Nếu mục 7 chưa có dòng nào về bước này thì thêm một gạch đầu dòng với nội dung đó.

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_robustness.py tests/test_conf_seeds.py -q`
Expected: mọi test PASS; các test tái lập số đã công bố của `robustness` (nếu có trong hai file này) không đổi, vì phép đọc mới dùng bộ sinh số ngẫu nhiên riêng.

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): the split-half tau of each regime, the level a tau between regimes is read against`

---

### Task 5: Bảng và báo cáo in `HPStream`

Tác giả quyết định ngày 20/11/2026: trong bảng, biến thể nhãn đứng thay HPStream được gọi là `HPStream`. Các hàm đọc vẫn mang tên lớp đã chạy (`HPStreamStableLabels`), để ghép với log thành viên, file reference và manifest không lệch; tên được đổi ở bước cuối, trên chính các file báo cáo mà mỗi dòng lệnh vừa ghi. Chỉ đổi khi thư mục không có HPStream gốc: thư mục có cả hai thì hai tên giữ nguyên. File `.md` có thêm một dòng cuối nói tên in ra là lớp nào. `runs.jsonl`, `windows.jsonl` và manifest không bao giờ bị sửa.

**Files:**
- Modify: `conf_pipeline/_common.py` (`REPORT_SUFFIXES`, `SHOWN_NOTE`, `algos_on_file`, `shown_names`, `relabel_reports`)
- Modify: hàm `main` của `conf_pipeline/report.py`, `analyze.py`, `robustness.py`, `followup.py`, `selection.py`, `readings_v2.py`, `readings_declared.py`
- Modify: `docs/FULL_RUN_V2.md` (mục 6)
- Create: `tests/test_v2_shown_names.py`

**Interfaces:**
- Consumes: `_common.LABEL_VARIANTS`, `_common.read_jsonl`; fixture `tests/_split_fixture.make_out_dir(..., algos=...)`.
- Produces:
  - `_common.algos_on_file(*out_dirs) -> set[str]`;
  - `_common.shown_names(present) -> dict[str, str]` (biến thể -> tên in ra);
  - `_common.relabel_reports(paths, *out_dirs) -> list[Path]` (các file đã được ghi lại).

- [ ] **Step 1: Viết test**

Tạo `tests/test_v2_shown_names.py`:

```python
"""The name a report prints for a label variant that stands for its reference (_common.shown_names)."""
import sys

from conf_pipeline import _common as C
from conf_pipeline import analyze, report
from conf_pipeline import followup as F
from conf_pipeline import robustness as R
from conf_pipeline import selection as S
from tests._split_fixture import make_out_dir

V2 = ("DenStream", "RepStream", "SOStream", "HPStreamStableLabels", "DenStreamPatchedFast")
ARMS = ("default", "scaled_default", "confstream", "frozen_prefix")
REPORTS = (".csv", ".md", ".dat", ".txt")


def test_a_label_variant_is_printed_under_its_references_name_only_where_the_reference_never_ran():
    assert C.shown_names(V2) == {"HPStreamStableLabels": "HPStream"}
    assert C.shown_names(("HPStream", "HPStreamStableLabels", "DenStream")) == {}
    assert C.shown_names(("DenStream", "DenStreamPatchedFast")) == {}       # an implementation variant keeps its name
    assert C.shown_names(["HPStreamStableLabels", None, float("nan")]) == {"HPStreamStableLabels": "HPStream"}


def test_relabelling_rewrites_whole_names_in_reports_and_never_touches_the_logs(tmp_path):
    out = make_out_dir(tmp_path / "v2", arms=ARMS, algos=V2)
    assert C.algos_on_file(out) == set(V2)
    rep = out / "report"
    rep.mkdir()
    (rep / "t.csv").write_text("algo,candidates,value\nHPStreamStableLabels,DenStream;HPStreamStableLabels,1\n")
    (rep / "t.md").write_text("# t\n\nHPStreamStableLabels wins; see members/HPStreamStableLabels__covtype__seed101.jsonl\n")
    (rep / "fig.png").write_bytes(b"\x89PNG HPStreamStableLabels")
    logs = (out / "runs.jsonl").read_text()
    changed = C.relabel_reports([rep], out)
    assert {p.name for p in changed} == {"t.csv", "t.md"}
    assert (rep / "t.csv").read_text() == "algo,candidates,value\nHPStream,DenStream;HPStream,1\n"
    md = (rep / "t.md").read_text()
    assert "HPStream wins" in md and "members/HPStreamStableLabels__covtype__seed101.jsonl" in md   # a file name is kept
    last = md.rstrip().splitlines()[-1]
    assert last.startswith(C.SHOWN_NOTE) and "`HPStream` is the class `HPStreamStableLabels`" in last
    assert (out / "runs.jsonl").read_text() == logs and b"HPStreamStableLabels" in (rep / "fig.png").read_bytes()
    assert C.relabel_reports([rep], out) == []                               # done once: nothing more to rewrite
    both = make_out_dir(tmp_path / "both", arms=ARMS, algos=("DenStream", "HPStream", "HPStreamStableLabels"))
    (both / "t.csv").write_text("algo\nHPStreamStableLabels\n")
    assert C.relabel_reports([both / "t.csv"], both) == []                   # the reference ran too: both keep their names
    assert "HPStreamStableLabels" in (both / "t.csv").read_text()


def _texts(folder):
    return {p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8") for p in sorted(folder.rglob("*"))
            if p.is_file() and p.suffix in REPORTS}


def test_the_report_commands_print_hpstream_on_a_dir_without_the_reference(tmp_path):
    out = make_out_dir(tmp_path / "v2", arms=ARMS, algos=V2)
    analyze.main(["--out-dir", str(out)])
    F.main(["equivalence", "--out-dir", str(out), "--n-boot", "50", "--min-denominator", "0"])
    report.main(["--out-dir", str(out)])
    report.main(["--out-dir", str(out), "--contrasts"])
    S.main(["--out-dir", str(out), "--lobo", "--lobo-plan-from-runs"])
    S.main(["--out-dir", str(out)])
    texts = _texts(out / "report")
    assert len(texts) > 20 and any("HPStream" in t for t in texts.values())
    for name, text in texts.items():
        body = "\n".join(line for line in text.splitlines() if not line.startswith(C.SHOWN_NOTE))
        assert "HPStreamStableLabels" not in body.replace("HPStreamStableLabels__", ""), name
        if name.endswith(".md"):
            assert text.rstrip().splitlines()[-1].startswith(C.SHOWN_NOTE), name
    assert "HPStreamStableLabels" in (out / "runs.jsonl").read_text()        # the logs keep the class that ran
    header = (out / "report" / "ranks_confstream.csv").read_text().splitlines()[0].split(",")
    assert "HPStream" in header and "HPStreamStableLabels" not in header


def test_a_dir_that_holds_the_reference_too_is_written_as_before(tmp_path):
    out = make_out_dir(tmp_path / "both", arms=ARMS, algos=("DenStream", "HPStream", "RepStream", "HPStreamStableLabels"))
    report.main(["--out-dir", str(out), "--contrasts"])
    texts = _texts(out / "report")
    assert any("HPStreamStableLabels" in t for t in texts.values())
    assert not any(C.SHOWN_NOTE in t for t in texts.values())


def test_robustness_and_the_declared_readings_hand_their_files_to_the_relabelling(tmp_path, monkeypatch):
    from conf_pipeline import readings_declared as RD
    from tests.test_conf_robustness import _toy_out_dir
    from tests.test_v2_readings_declared import _sources_dir

    seen = []
    monkeypatch.setattr(C, "relabel_reports", lambda paths, *dirs: seen.append((list(paths), dirs)) or [])
    toy = _toy_out_dir(tmp_path / "toy")
    monkeypatch.setattr(sys, "argv", ["robustness", "--out-dir", str(toy), "--n-boot", "20"])
    R.main()
    paths, dirs = seen[-1]
    assert [str(d) for d in dirs] == [str(toy)] and any(str(p).endswith("robustness.md") for p in paths)
    out, declared = _sources_dir(tmp_path)                    # writes tmp_path/declared.json and tmp_path/full_v2
    RD.main(["sources", "--out-dir", str(out), "--declared", str(declared)])
    paths, dirs = seen[-1]
    assert [str(d) for d in dirs] == [str(out)] and str(paths[0]).endswith("sources")
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_shown_names.py -q`
Expected: năm test FAIL (`shown_names`, `algos_on_file`, `relabel_reports` chưa có).

- [ ] **Step 3: `_common.py`**

Thêm ngay sau hàm `unranked_algos` (Task 2). `read_jsonl` được định nghĩa ở phía dưới trong cùng module; Python chỉ cần nó có mặt lúc hàm được gọi.

```python
#: The report files a display name is applied to: tables, markdown and the data files of figures.
REPORT_SUFFIXES: tuple[str, ...] = (".csv", ".md", ".dat", ".txt")
#: How the line starts that an .md report gains when display names were applied to it.
SHOWN_NOTE = "Display names:"


def algos_on_file(*out_dirs) -> set[str]:
    """Every algorithm a run row of ``runs.jsonl`` names in these out dirs, whatever its status."""
    return {r["algo"] for d in out_dirs for r in read_jsonl(Path(d) / "runs.jsonl")
            if r.get("kind", "run") == "run" and isinstance(r.get("algo"), str)}


def shown_names(present) -> dict[str, str]:
    """The label variants a report prints under their reference's name among ``present`` (the algorithms of
    the dirs read): variant -> printed name. A label variant whose reference never ran is that algorithm
    there (the v2 runs read HPStream through HPStreamStableLabels alone) and, by the author's decision of
    2026-11-20, a table calls it by the reference's name. Empty where the reference ran too: both then keep
    their own names. An implementation variant always keeps its name."""
    names = {a for a in present if isinstance(a, str)}
    return {v: ref for v, ref in LABEL_VARIANTS.items() if v in names and ref not in names}


def relabel_reports(paths, *out_dirs) -> list[Path]:
    """Apply ``shown_names`` of the algorithms on file in ``out_dirs`` to the report files among ``paths``
    (``REPORT_SUFFIXES``; a directory stands for the files in it): every whole-word occurrence of a
    variant's name becomes the printed name, and an .md file gains a closing ``SHOWN_NOTE`` line saying which
    class each printed name is. A name followed by a letter, a digit or an underscore is part of a longer
    name (a log file's) and is left alone. An .md file that already carries the note is skipped, so the call
    can be repeated. Returns the files it rewrote. The readers themselves, the run and window logs and the
    manifests keep the class that ran."""
    import re

    names = shown_names(algos_on_file(*out_dirs))
    if not names:
        return []
    variants = "|".join(re.escape(v) for v in sorted(names, key=len, reverse=True))
    # a name inside a column name (avg_rank_<algo>) is rewritten; a name that goes on (<algo>__<fold>...) is not
    pattern = re.compile(rf"(?<![A-Za-z0-9])({variants})(?![A-Za-z0-9_])")
    note = SHOWN_NOTE + " " + "; ".join(f"`{ref}` is the class `{v}`, the only {ref} these runs hold"
                                        for v, ref in sorted(names.items())) + "."
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(q for q in p.iterdir() if q.is_file()) if p.is_dir() else [p]
    changed = []
    for path in files:
        if path.suffix not in REPORT_SUFFIXES or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if SHOWN_NOTE in text:
            continue
        new = pattern.sub(lambda m: names[m.group(1)], text)
        if path.suffix == ".md":
            new = new.rstrip("\n") + "\n\n" + note + "\n"
        if new != text:
            path.write_text(new, encoding="utf-8")
            changed.append(path)
    return changed
```

- [ ] **Step 4: Bảy dòng lệnh**

Ở mỗi `main` dưới đây, đổi tên hiển thị trên đúng các file vừa ghi, TRƯỚC khi in đường dẫn. Không đổi gì khác trong các hàm ghi; dòng `if __name__ == "__main__": main()` giữ nguyên.

`conf_pipeline/report.py`, `main`: ba chỗ đang viết `for p in write_...(...): print(p)` (scaling sensitivity, contrasts, report) đổi thành cùng một dạng

```python
        paths = write_scaling_sensitivity(Path(args.out_dir))
        C.relabel_reports(paths, args.out_dir)
        for p in paths:
            print(p)
        return
```

(giữ đúng lời gọi `write_...` và các đối số của từng nhánh; nhánh cuối không có `return`).

`conf_pipeline/analyze.py`, `main`: thay vòng lặp cuối bằng

```python
    paths = write_analysis(Path(args.out_dir), full_out_dir=full, level=args.level)
    C.relabel_reports(paths, args.out_dir)
    for p in paths:
        print(p)
```

`conf_pipeline/robustness.py`, `main`: thay vòng lặp cuối bằng

```python
    paths = write_robustness(Path(args.out_dir), n_boot=args.n_boot, boot_seed=args.boot_seed,
                             min_eval_windows=args.min_eval_windows, min_reach_ari=args.min_reach_ari,
                             reference_dirs=refs, min_denominator=args.min_denominator)
    C.relabel_reports(paths, args.out_dir)
    for p in paths:
        print(p)
```

`conf_pipeline/followup.py`, `main`: ngay trước vòng lặp cuối `for p in paths: print(p)` thêm `C.relabel_reports(paths, out)`.

`conf_pipeline/selection.py`, `main`: ở cả hai nhánh (`--lobo` và nhánh cuối), gán kết quả của `write_lobo(...)` / `write_selection(...)` vào `paths`, gọi `C.relabel_reports(paths, args.out_dir)` rồi mới in từng đường dẫn, theo đúng dạng trên.

`conf_pipeline/readings_declared.py`, `main`: thay dòng cuối `print(_save(a.out_dir, a.command, tables, notes, a.exploratory))` bằng

```python
    rep = _save(a.out_dir, a.command, tables, notes, a.exploratory)
    C.relabel_reports([rep], a.out_dir)
    print(rep)
```

`conf_pipeline/readings_v2.py`, `main`: mỗi nhánh đọc những thư mục khác nhau. Ngay trước dòng cuối `print(rep)` thêm

```python
    read = {"replay": lambda: [a.out_dir], "factors": lambda: [a.out_dir],
            "scaling": lambda: [a.rolling, a.prefix], "criterion": lambda: [a.silhouette, a.signals],
            "budgets": lambda: [d.split("=", 1)[1] for d in a.dirs],
            "freeze": lambda: [a.online, *[d.split("=", 1)[1] for d in a.dirs]]}[a.command]()
    C.relabel_reports([rep], *read)
```

Sau khi sửa, chạy `grep -n "relabel_reports" conf_pipeline/*.py`: phải thấy định nghĩa trong `_common.py` và ít nhất một lời gọi trong mỗi module trong bảy module trên (ba trong `report.py`, hai trong `selection.py`).

- [ ] **Step 5: Runbook**

Trong `docs/FULL_RUN_V2.md`, mục 6, thêm một đoạn sau danh sách các phép đọc: "Trong mọi bảng và báo cáo do các dòng lệnh ghi ra, `HPStreamStableLabels` được in là `HPStream` (quyết định của tác giả ngày 20/11/2026: các lần chạy v2 chỉ có HPStream ở bản nhãn ổn định này). Mỗi file `.md` có một dòng `Display names:` ở cuối nói rõ điều đó. `runs.jsonl`, `windows.jsonl`, log thành viên và manifest giữ tên lớp đã chạy; hình `.png` của `analyze` chưa được đổi tên."

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_shown_names.py tests/test_conf_analyze.py tests/test_conf_followup.py tests/test_conf_report.py tests/test_conf_selection.py tests/test_conf_robustness.py tests/test_v2_readings.py tests/test_v2_readings_declared.py -q`
Expected: mọi test PASS. Các test cũ gọi `main` trên thư mục có HPStream gốc (fixture mặc định) không đổi: ở đó không tên nào bị đổi.

- [ ] **Step 7: Cả bộ test và kế hoạch chạy**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q -p no:cacheprovider` (khoảng mười phút; chạy một lần ở tiền cảnh với thời hạn ít nhất 15 phút, không dùng vòng chờ nền)
Expected: không test nào FAIL; số test qua lớn hơn 2 450.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | tail -2`
Expected: bước 64 là `release`.

- [ ] **Step 8: Câu commit gợi ý (không chạy git)**

`feat(prelock): reports print HPStream for the label variant that stands for it; the logs keep the class that ran`

---

## Sửa sau các lượt rà (20/11/2026)

Kế hoạch đã được thực hiện ngày 20/11/2026, mỗi task một tác tử và một lượt rà riêng, rồi một lượt rà toàn bộ, một lượt sửa (F1–F5) và một lượt rà lại. Cả bộ test trên trạng thái cuối: 2 495 qua, 1 bỏ qua, 19 lỗi đã biết trước. Kế hoạch chạy có 64 bước. Tác giả đã commit thành `c141be6`. Sổ ghi đầy đủ, gồm mọi phán quyết: `.superpowers/sdd/2026-11-20-prelock-plan-3-v2-algorithms-headroom-tau/progress.md`.

Những chỗ code đi khác với câu chữ ở trên:

- **Task 3.** `write_contrasts` chỉ ghi `headroom_cells.csv` và `headroom.csv` khi có quy tắc dư địa, để đầu ra mặc định của báo cáo không đổi (kế hoạch viết là luôn ghi). Bước `preflight e3 contrasts` đứng ngay sau `preflight primary contrasts` chứ không đứng trước. Bản thu nhỏ của `e3_mechanism_v2` chạy hai seed của bộ tune (101 và 102) thay vì một: với một seed, bước chạy thử không bao giờ đi vào nhánh tách hai nửa.
- **Task 4.** τ giữa hai nửa không còn tách theo vị trí một lần. Nó là trung bình trên mọi cách chia các lần lặp thành hai nửa (3 cách với 3 hoặc 4 lần lặp, 10 cách với 5, 126 cách với 10; trên 500 cách thì quay về cách tách theo vị trí). Bảng theo luồng có thêm cột `n_varying` (số thuật toán có số đọc đổi giữa các lần lặp) và `n_splits`. Hai nửa đều cho thứ hạng hằng thì không có τ, không đọc là 1. Thuật toán thiếu một lần chạy được đọc trên các seed nó có. Lời văn gọi con số này là mức để đặt cạnh τ giữa hai chế độ, không phải cận trên: nó dựa trên một nửa số lần lặp, và trên luồng sinh hai chế độ dùng chung các bản sinh nên τ giữa hai chế độ có thể vượt nó.
- **Task 5.** Một test của Task 2 đọc `scales.csv` nay mong tên `HPStream`. Lệnh `followup post-freeze` đọc lại `unit_statistics.csv` của `robustness` rồi ghép theo tên thuật toán; cả hai phía được đưa về tên in ra trước khi ghép (`_common.under_shown_names`), nếu không các hàng của HPStream rơi khỏi phép kiểm tái lập mà không có cảnh báo nào.
- **F1.** `followup figure` (dữ liệu của hình 1) lấy trung bình trên các thuật toán của campaign. Trước đó, trên thư mục v2, nó lọc theo danh sách cố định `C.ALGOS`, bỏ `HPStreamStableLabels`, và lấy trung bình trên bảy thuật toán trong khi câu chữ nói tám.
- **F2.** Lời mô tả cách tách `cross` được sửa cho đúng ở bốn chỗ (`report.py`, `analysis_support.py`, chú thích trong `build_v2.py`, runbook): không lần lặp nào được đọc trên ô do chính nó chọn, nhưng ô chỉ được một nửa cho qua thì chỉ được đọc trên nửa còn lại, là nửa đã loại nó, nên con số gộp đọc thấp (thận trọng, không phải không chệch). `n_eligible_every_half` chỉ đếm ô được cả hai nửa cho qua; thêm cột `n_read` (số ô thật sự có số đọc). `contrasts.md` nói phép kiểm trần xét những nhánh nào và so sánh nào không được đọc trên tập con.
- **F3.** `identity_audit --read-run` và `repeat` cũng đổi tên hiển thị trên file chúng ghi; `analyze` và `robustness` giao mọi thư mục chúng đọc cho bước đổi tên.
- **F4.** File khai báo ghi thêm `headroom.anchor` (`confstream`, `frozen_prefix`) và `headroom.metric` (`ari`); hai khoá này không phải giá trị tạm. `report --contrasts` kiểm cả hai như kiểm ba ngưỡng.
- **F5.** Mục τ giữa hai nửa trong `robustness.md`: cột `tau_spearman_brown` là mức gần hơn để so với thứ hạng tính trên cả bộ lần lặp; khi một trong hai chế độ không có lần lặp nào thì τ giữa chúng được đặt cạnh mức của chế độ kia.

Còn treo, đã ghi vào bản thiết kế cho các kế hoạch sau hoặc chờ tác giả:

- **Cách tách `cross` đọc thấp.** Đo trên `conf_pipeline/out/e3_mechanism` (3 seed): 9 ô được đọc, trong đó 3 ô chỉ được một nửa cho qua và đọc ra 0,011; −0,017; −0,014 trong khi trên cả ba seed chúng là 0,062; 0,063; 0,030. Mô phỏng với 5 lần lặp và ngưỡng 0,05: độ chệch của `cross` là −0,002 khi độ lệch chuẩn giữa các lần lặp là 0,03, −0,004 khi 0,05 và −0,012 khi 0,10; của `none` là +0,002; +0,006; +0,018. `alternate` không chệch nhưng chỉ đọc một nửa số lần lặp. Bản không chệch mà vẫn đọc cả hai nửa là tổng hợp riêng từng chiều (nửa này lọc, nửa kia đọc) rồi lấy trung bình hai chiều; nó chưa được viết, và nếu tác giả chọn thì thuộc kế hoạch 3b.
- **Ngưỡng tạm 0,05 và 0,90 trên dữ liệu cũ.** Trên `e3_mechanism` cũ, không ô drift tham số nào còn dư địa (22 trong 32 ô chạm trần, 10 ô dưới ngưỡng), và tập con trên luồng thật chỉ có 5 ô thuộc 2 khối nguồn. Với 2 khối, phép thử đổi dấu không thể cho p nhỏ hơn 0,5.
- **Kế hoạch 3b.** Trên thư mục có cả `HPStream` lẫn `HPStreamStableLabels`, vài bộ đọc tính tập thuật toán bị loại trên những bảng đã lọc khác nhau; cần tính một lần rồi truyền xuống.
- **Kế hoạch 4.** `report --contrasts` đọc thư mục chưa khai báo mà không kiểm gì, nên cần cờ `--require-declared` như hai lệnh kia. Lượt rà lại của lượt sửa còn để lại bốn chỗ chữ trong báo cáo, cũng chuyển sang kế hoạch 4: câu của `followup figure` đọc vụng khi thư mục có đủ tám thuật toán với biến thể nhãn; lời mô tả `cross` chưa nói rằng ô mà nửa kia không có lần lặp nào thì không được đọc; `report.py` và runbook còn viết mọi so sánh đều được đọc trên tập con trong khi `scaled_default-default` thì không; danh sách nhánh của phép kiểm trần đi tới `contrasts.md` qua thuộc tính của bảng, nếu mất thì trang in "(none)" mà không báo lỗi. Thư mục `conf_pipeline/out/_preflight/` hiện có là của ngày 12/11, chưa mang file khai báo: phải xoá trước lượt chạy thử đầu, nếu không hai bước chạy thử đọc nó mà không kiểm gì.
- **Việc nhỏ để nguyên.** `DECLARED["placeholders"]` ghi cả khoá `headroom`, nên dòng đầu của phép đọc nói `headroom` chưa chốt, kể cả hai khoá mới vốn không phải giá trị tạm. Lời trợ giúp của `--headroom-ceiling` còn viết "no procedure". `variants.VARIANT_ALGOS` lọc theo danh sách dựng từ `C.ALGOS`, nhưng không bước nào của kế hoạch chạy v2 gọi `variants`. Hình `.png` của `analyze` chưa đổi tên.

## Quyết định của tác giả mà kế hoạch này để ngỏ

| Khoá hoặc lựa chọn | Giá trị tạm | Điều cần quyết định |
|---|---|---|
| `headroom.gap`, `headroom.ceiling` | 0,05 và 0,90 | Hai ngưỡng của ô còn dư địa. |
| `headroom.split` | `cross` | Mỗi nửa lần lặp lọc cho nửa kia rồi gộp: không seed nào được đọc trên ô do chính nó chọn, nhưng con số gộp đọc thấp (xem phần "Sửa sau các lượt rà"); `alternate` (không chệch, chỉ đọc một nửa số seed); `none` (đủ seed nhưng tự chọn theo chính số nó báo, đọc cao); hoặc bản tổng hợp riêng từng chiều rồi lấy trung bình, không chệch và đọc đủ seed, chưa được viết. Tác giả hỏi ngày 20/11 liệu 2–3 seed có đủ và đã đồng ý dùng `cross` làm giá trị tạm. |
| τ giữa hai nửa | cả hai cột đều được ghi | Bài trích τ thô hay τ đã nâng theo Spearman–Brown. Không cần đổi code. |
| Tên trong bảng | `HPStream` | Đã chốt ngày 20/11: bảng và báo cáo in `HPStream` (Task 5). Còn lại một lựa chọn nhỏ: hình `.png` của `analyze` chưa được đổi tên. |

## Chỗ kế hoạch này đi khác bản thiết kế

- Hàng 3 của bảng kế hoạch trong bản thiết kế gồm bốn việc E, F, H, I. Kế hoạch này làm E và F, cộng hai việc đầu (ba chỗ chữ; `HPStreamStableLabels`). Việc H (static reference chọn và đọc trên các khối cửa sổ xen kẽ) và việc I (bộ đọc ghép thư mục biến thể với thư mục gốc, `lag_ari_all_win` trong báo cáo) chuyển sang kế hoạch kế tiếp, vì chúng cần đọc kỹ cách sweep chạy theo từng bản sinh ở v2 và cách một giá trị ghim đi vào dòng `runs.jsonl`; viết chúng khi chưa đọc xong sẽ cho mã không chạy thử được.
- Việc E trong bản thiết kế ghi bảng `headroom_pairs`; ở đây là hai bảng `headroom_cells` (từng ô, kèm lý do) và `headroom` (đếm theo nhóm luồng).
- Việc F ghi "ô chỉ có một lần chạy ghi no replicate": quy tắc ở đây là theo (chế độ, luồng), khi không thuật toán nào có số đọc khác nhau giữa các seed.
- Thêm một bước chạy thử chặn (`preflight e3 contrasts`), theo bài học của kế hoạch 2: phép đọc nào kiểm giá trị với file khai báo thì chạy một lần trên bản thu nhỏ trước khi khoá. Kế hoạch chạy thành 64 bước.
- Task 5 (bảng in `HPStream`) không có trong bản thiết kế: nó thực hiện quyết định của tác giả ngày 20/11. Tên được đổi trên file báo cáo sau khi ghi, không đổi trong các hàm đọc, để mọi phép ghép theo tên thuật toán (log thành viên, `oracle_static.json`, manifest) vẫn dùng tên lớp đã chạy.

Các đoạn mã của Task 2 (`unranked_algos`), Task 3 (`headroom_cells`, `replicate_halves`, `half_windows`, cùng các con số của test tách hai nửa và đổi vai hai nửa), Task 4 (`split_half_tau`, `split_half_summary`) và Task 5 (`shown_names`, `relabel_reports`) đã được trích từ chính file này và chạy trên fixture của repo ngày 20/11/2026 (mã chưa vào module). Phần sửa bên trong `report.contrast_tables`, `report.main`, các chỗ thay `variant_algos()` và bảy lời gọi `relabel_reports` chưa được chạy thử. `robustness` không chạy được trên fixture tách seed (thiếu file sweep, lỗi có từ trước), nên test của Task 5 chỉ kiểm rằng nó giao file cho bước đổi tên.

## Ngoài kế hoạch này

- Việc H và I: kế hoạch kế tiếp (xem trên).
- Cờ `--require-declared`, thứ tự trước khi khoá trong runbook, đọc lại mốc k-means sau commit khoá: kế hoạch 4.
- Các cờ `--no-fill-identical`, `--campaign-config`, `--metric nmi` của `selection --lobo` chưa được kiểm với file khai báo: chờ tác giả quyết định.

