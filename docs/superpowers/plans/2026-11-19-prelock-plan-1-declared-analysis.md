# Trước khi khoá, kế hoạch 1/7: lõi suy luận và file khai báo phân tích

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Đưa vào `conf_pipeline` một file khai báo phân tích được sinh cùng các campaign, các phép suy luận cho mẫu nhỏ, và phép đọc các so sánh chính ở mức khối nguồn, để mọi phép đọc sau này kiểm được mình có đúng với điều đã khai báo trước khi chạy hay không.

**Architecture:** `build_v2.py` sinh `declared_v2.json` và ghi mã băm của nó vào mọi file campaign; `campaign.check_resume` từ chối resume khi mã băm đổi. Ba module mới, mỗi module một việc: `inference.py` (hàm thuần trên dãy số), `declared.py` (nạp và kiểm file khai báo), `readings_declared.py` (phép đọc `primary`). Các bộ đọc cũ không đổi.

**Tech Stack:** Python 3 (venv của repo), pytest, numpy, pandas, scipy 1.18 (đã có trong venv).

**Spec:** `docs/superpowers/specs/2026-11-19-prelock-design.md` (việc C) và `docs/ECML2027_WEAKNESSES_AND_PLAN.md` (mục 1.1, 1.10).

## Global Constraints

- Không sửa cây `river/` (`AGENTS.md`).
- File campaign là file sinh: sửa `conf_pipeline/campaigns/build_v2.py` rồi chạy `.venv/bin/python -m conf_pipeline.campaigns.build_v2`; không sửa tay file JSON.
- Mọi giá trị là quyết định nghiên cứu (ba so sánh chính, các ngưỡng) là giá trị tạm, phải có tên trong `DECLARED["placeholders"]`.
- Chạy test bằng `PYTHONHASHSEED=0 .venv/bin/python -m pytest`.
- Docstring và chú thích trong code viết bằng tiếng Anh, như phần còn lại của repo.
- Commit chỉ khi tác giả bảo; mỗi bước "Commit" dưới đây là một điểm dừng để hỏi nếu tác giả chưa cho phép commit cả đợt.

## Review Focus

1. Một khối có giá trị đúng bằng 0: phép kiểm đổi dấu vẫn phải cho p hợp lệ (0 không đổi khi đổi dấu), không chia cho 0. Test ở Task 1.
2. Một so sánh không có giá trị nào (nhánh không chạy trên nhóm luồng đó): hàng của nó phải còn trong bảng, không p, không bị bác bỏ, và không được tính vào số phép kiểm của Holm. Test ở Task 4.
3. Thư mục kết quả tạo ra trước khi có file khai báo (ví dụ các thư mục preflight cũ): phép đọc phải từ chối kèm lời chỉ sang `--exploratory`, không âm thầm đọc. Test ở Task 3.
4. Họ so sánh có 4 đơn vị: bảng phải ghi rõ không thể bác bỏ ở mức đã khai báo (`attainable = False`), không chỉ in p = 0,125. Test ở Task 4.
5. File khai báo bị sửa tay sau khi sinh: `tests/test_v2_campaign_files.py` phải báo lệch, và `declared.check` phải từ chối thư mục đã tạo dưới bản cũ. Test ở Task 2 và Task 3.

---

### Task 1: Suy luận cho mẫu nhỏ (`conf_pipeline/inference.py`)

**Files:**
- Create: `conf_pipeline/inference.py`
- Test: `tests/test_v2_inference.py`

**Interfaces:**
- Consumes: không gì từ task khác.
- Produces:
  - `sign_flip_exact(values, alternative: str = "two-sided") -> dict` với các khoá `n`, `mean`, `p`, `p_min`, `n_arrangements`;
  - `t_interval(values, level: float = 0.95) -> tuple[float, float, float]` trả `(mean, low, high)`;
  - `paired_se(values) -> float`;
  - hằng `MAX_EXACT_N: int`, `ALTERNATIVES: tuple[str, ...]`.

- [ ] **Step 1: Viết test (sẽ hỏng vì chưa có module)**

Tạo `tests/test_v2_inference.py`:

```python
"""conf_pipeline.inference: every rule on a sample small enough to enumerate by hand."""
import math

import pytest

from conf_pipeline import inference as I


def test_three_values_of_one_sign_reach_the_smallest_two_sided_p():
    r = I.sign_flip_exact([1.0, 2.0, 3.0])
    assert (r["n"], r["n_arrangements"]) == (3, 8)
    assert r["p"] == pytest.approx(2 / 8) and r["p_min"] == pytest.approx(2 / 8)
    assert r["mean"] == pytest.approx(2.0)


def test_a_mixed_sign_sample_counts_every_arrangement_at_least_as_extreme():
    # the sums of +-1 +-2 +-3 are 6, 0, 2, -4, 4, -2, 0, -6; the observed sum is 2
    r = I.sign_flip_exact([1.0, -2.0, 3.0])
    assert r["p"] == pytest.approx(6 / 8) and r["mean"] == pytest.approx(2 / 3)


def test_seven_blocks_of_one_sign_give_two_over_128():
    assert I.sign_flip_exact([0.1] * 7)["p"] == pytest.approx(2 / 128)


def test_the_one_sided_alternatives():
    assert I.sign_flip_exact([1.0, 2.0, 3.0], "greater")["p"] == pytest.approx(1 / 8)
    assert I.sign_flip_exact([1.0, 2.0, 3.0], "less")["p"] == pytest.approx(1.0)
    assert I.sign_flip_exact([1.0, 2.0, 3.0], "greater")["p_min"] == pytest.approx(1 / 8)


def test_a_zero_value_keeps_the_test_valid():
    # |values| = 0, 1, 2: the sums are 3, 3, 1, 1, -1, -1, -3, -3; observed 3
    r = I.sign_flip_exact([0.0, 1.0, 2.0])
    assert r["p"] == pytest.approx(4 / 8)
    assert I.sign_flip_exact([0.0, 0.0])["p"] == pytest.approx(1.0)


def test_missing_values_are_dropped_and_an_empty_sample_has_no_p():
    assert I.sign_flip_exact([1.0, None, float("nan"), 2.0])["n"] == 2
    empty = I.sign_flip_exact([])
    assert empty["n"] == 0 and math.isnan(empty["p"]) and math.isnan(empty["p_min"])


def test_more_units_than_can_be_enumerated_and_an_unknown_alternative_are_refused():
    with pytest.raises(ValueError, match="at most"):
        I.sign_flip_exact([1.0] * (I.MAX_EXACT_N + 1))
    with pytest.raises(ValueError, match="alternative"):
        I.sign_flip_exact([1.0], "both")


def test_the_t_interval_and_the_standard_error_by_hand():
    mean, low, high = I.t_interval([1.0, 2.0, 3.0])
    half = 4.302652729911275 / math.sqrt(3)          # t(0.975, 2 df) times sd / sqrt(n), sd = 1
    assert mean == pytest.approx(2.0) and (low, high) == pytest.approx((2 - half, 2 + half))
    assert I.paired_se([1.0, 2.0, 3.0]) == pytest.approx(1 / math.sqrt(3))
    assert math.isnan(I.paired_se([1.0])) and math.isnan(I.t_interval([1.0])[1])
    assert math.isnan(I.t_interval([])[0])
```

- [ ] **Step 2: Chạy để thấy test hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_inference.py -q`
Expected: FAIL, `ImportError: cannot import name 'inference' from 'conf_pipeline'`.

- [ ] **Step 3: Viết module**

Tạo `conf_pipeline/inference.py`:

```python
"""Small-sample inference for the declared analysis: an exact sign-flip test, a t interval and the
standard error of paired differences.

Pure functions on a sequence of numbers, one per unit of inference (a source block, a stream, a
realisation). Nothing here reads a run or knows a campaign.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

#: The largest sample the sign-flip test enumerates (2 ** 16 arrangements). Above it the caller must
#: choose an approximation; this module makes none.
MAX_EXACT_N = 16
ALTERNATIVES: tuple[str, ...] = ("two-sided", "greater", "less")
_EPS = 1e-12


def _clean(values) -> np.ndarray:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    return v[~np.isnan(v)]


def sign_flip_exact(values, alternative: str = "two-sided") -> dict:
    """Exact sign-flip test of a zero mean of paired differences.

    Under the null every difference is as likely to have had the other sign, so the reference
    distribution is the sum of the absolute values under all ``2 ** n`` sign assignments. ``p`` is the
    share of assignments whose sum is at least as extreme as the observed one; ``p_min`` the smallest
    value ``p`` can take for this ``n`` (``2 / 2 ** n`` two-sided, ``1 / 2 ** n`` one-sided). ``None``
    and NaN values are dropped; an empty sample has no ``p``. A zero difference stays in the sample:
    it contributes zero to every sum, which keeps the test valid and conservative.
    """
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}, got {alternative!r}")
    v = _clean(values)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": math.nan, "p": math.nan, "p_min": math.nan, "n_arrangements": 0}
    if n > MAX_EXACT_N:
        raise ValueError(f"the exact test enumerates at most {MAX_EXACT_N} units, got {n}")
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    sums = signs @ np.abs(v)
    observed = float(v.sum())
    if alternative == "two-sided":
        hits = np.abs(sums) >= abs(observed) - _EPS
        p_min = min(1.0, 2.0 / len(sums))
    elif alternative == "greater":
        hits = sums >= observed - _EPS
        p_min = 1.0 / len(sums)
    else:
        hits = sums <= observed + _EPS
        p_min = 1.0 / len(sums)
    return {"n": int(n), "mean": float(v.mean()), "p": float(hits.mean()), "p_min": float(p_min),
            "n_arrangements": int(len(sums))}


def paired_se(values) -> float:
    """Standard error of the mean of paired differences; NaN with fewer than two values."""
    v = _clean(values)
    return float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) >= 2 else math.nan


def t_interval(values, level: float = 0.95) -> tuple[float, float, float]:
    """``(mean, low, high)``: the Student interval of the mean on ``n - 1`` degrees of freedom; the
    bounds are NaN with fewer than two values, the mean too on an empty sample."""
    from scipy.stats import t as student

    v = _clean(values)
    if len(v) == 0:
        return math.nan, math.nan, math.nan
    mean = float(v.mean())
    if len(v) < 2:
        return mean, math.nan, math.nan
    half = float(student.ppf(0.5 + level / 2, len(v) - 1)) * paired_se(v)
    return mean, mean - half, mean + half
```

- [ ] **Step 4: Chạy để thấy test qua**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_inference.py -q`
Expected: `8 passed`.

- [ ] **Step 5: Commit (hỏi tác giả trước)**

```bash
git add conf_pipeline/inference.py tests/test_v2_inference.py
git commit -m "feat(prelock): exact sign-flip test, t interval and paired standard error"
```

---

### Task 2: File khai báo phân tích do `build_v2` sinh, ghi vào mọi campaign

**Files:**
- Modify: `conf_pipeline/campaigns/build_v2.py` (hằng mới sau `OPERATIONAL`; `_campaign`; `files`)
- Modify: `conf_pipeline/campaign.py` (`check_resume`)
- Create (sinh ra): `conf_pipeline/campaigns/declared_v2.json`; mọi file `conf_pipeline/campaigns/*.json` được sinh lại
- Test: `tests/test_v2_campaign_files.py`, `tests/test_conf_campaign.py`

**Interfaces:**
- Consumes: không gì từ task khác.
- Produces:
  - `build_v2.DECLARED: dict` với các khoá `schema`, `placeholders`, `families`, `equivalence`, `informative_source`, `headroom`; mỗi phần tử của `families` có `name`, `campaign`, `group`, `unit`, `metric`, `alternative`, `alpha`, `contrasts` (danh sách cặp `[arm_a, arm_b]`);
  - `build_v2.DECLARED_FILE = "declared_v2.json"`, `build_v2.DECLARED_TEXT: str`, `build_v2.DECLARED_REF = {"file": ..., "sha256": ...}`;
  - mọi cấu hình campaign có khoá `declared_analysis` bằng `DECLARED_REF`; khoá này nằm trong `manifest["config"]`.

- [ ] **Step 1: Viết test (sẽ hỏng)**

Thêm vào cuối `tests/test_v2_campaign_files.py`:

```python
def test_every_campaign_names_the_declared_analysis_by_its_hash():
    import hashlib

    text = (DIR / B.DECLARED_FILE).read_text(encoding="utf-8")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert json.loads(text) == B.DECLARED and B.DECLARED_REF["sha256"] == sha
    for name in B.campaigns():
        cfg = K.load_config(DIR / f"{name}.json")
        assert cfg["declared_analysis"] == {"file": f"conf_pipeline/campaigns/{B.DECLARED_FILE}", "sha256": sha}, name


def test_a_family_declares_at_most_three_primary_contrasts_among_the_arms_its_campaign_runs():
    camps = B.campaigns()
    assert B.DECLARED["families"], "the declared analysis names no family"
    for fam in B.DECLARED["families"]:
        assert 1 <= len(fam["contrasts"]) <= 3, fam["name"]
        assert {arm for pair in fam["contrasts"] for arm in pair} <= set(camps[fam["campaign"]]["arms"]), fam["name"]
        assert fam["unit"] == "block" and fam["group"] in C.STREAM_GROUPS


def test_every_placeholder_names_a_key_of_the_declared_analysis():
    for key in B.DECLARED["placeholders"]:
        cur = B.DECLARED
        for part in key.split("."):
            assert part in cur, key
            cur = cur[part]
```

Thêm vào cuối `tests/test_conf_campaign.py`:

```python
def test_resume_is_refused_when_the_declared_analysis_changed(cfg, inv, tmp_path):
    ref = {"file": "conf_pipeline/campaigns/declared_v2.json", "sha256": "a" * 64}
    made = lambda r: _manifest(cfg, inv, tmp_path, config={"declared_analysis": r})  # noqa: E731
    old, _, _ = K.check_resume(None, made(ref), workers=8, argv=[])
    _, kind, _ = K.check_resume(old, made(ref), workers=8, argv=[])
    assert kind == "resumed"
    with pytest.raises(SystemExit, match="declared_analysis"):
        K.check_resume(old, made({**ref, "sha256": "b" * 64}), workers=8, argv=[])
```

- [ ] **Step 2: Chạy để thấy test hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_campaign_files.py tests/test_conf_campaign.py -q -k "declared"`
Expected: FAIL, `AttributeError: module 'conf_pipeline.campaigns.build_v2' has no attribute 'DECLARED_FILE'`; test của `check_resume` hỏng vì không có `SystemExit`.

- [ ] **Step 3: Sửa `build_v2.py`**

Thêm `import hashlib` cạnh `import json` ở đầu file. Ngay sau định nghĩa `OPERATIONAL`, thêm:

```python
#: The analysis declared before the runs (docs/ECML2027_WEAKNESSES_AND_PLAN.md, work package 1): the primary
#: contrasts of each family, the equivalence margins, the rule that calls a real source informative and the
#: headroom rule of the mechanism contrasts. Every key listed under "placeholders" holds a runnable placeholder,
#: not a decision: the author replaces it before the lock. The file is written beside the campaigns, every
#: campaign names it by its hash, and conf_pipeline.declared refuses a reading that departs from it.
DECLARED = {
    "schema": 1,
    "placeholders": ["families", "equivalence.relative", "informative_source", "headroom"],
    "families": [
        {"name": "real", "campaign": "e3_mechanism_v2", "group": "real", "unit": "block", "metric": "ari",
         "alternative": "two-sided", "alpha": 0.05,
         "contrasts": [["confstream", "frozen_prefix"], ["confstream", "portfolio_renewal"],
                       ["frozen_ensemble", "frozen_prefix"]]},
    ],
    "equivalence": {"absolute": PROTOCOL["equivalence_margin"], "relative": 0.25},
    "informative_source": {"method": "kmeans", "min_ari": 0.10},
    "headroom": {"gap": 0.05, "ceiling": 0.90},
}
DECLARED_FILE = "declared_v2.json"
DECLARED_TEXT = json.dumps(DECLARED, indent=2) + "\n"
DECLARED_REF = {"file": f"conf_pipeline/campaigns/{DECLARED_FILE}",
                "sha256": hashlib.sha256(DECLARED_TEXT.encode("utf-8")).hexdigest()}
```

Trong `_campaign`, thêm khoá vào `cfg` (dòng dựng `cfg`):

```python
    cfg = {"schema": 1, "name": name, "description": description, "out_dir": f"{OUT}/{name}",
           "folds": [*real, *synth], "arms": arms, "groups": groups or _groups(real, synth, algos),
           "protocol": {**PROTOCOL, **(protocol or {})}, "locked_to_repo_constants": [],
           "operational": dict(OPERATIONAL), "declared_analysis": dict(DECLARED_REF)}
```

Trong `files`, thêm file khai báo:

```python
def files() -> dict[str, str]:
    """File name -> text, for every campaign, the declared analysis and the plan."""
    out = {f"{name}.json": json.dumps(cfg, indent=2) + "\n" for name, cfg in campaigns().items()}
    out[DECLARED_FILE] = DECLARED_TEXT
    out["v2_all.json"] = json.dumps(plan(), indent=2) + "\n"
    return out
```

- [ ] **Step 4: Sửa `campaign.check_resume`**

Trong `conf_pipeline/campaign.py`, ngay sau vòng lặp `for key in ("name", "protocol", "operational"):` của `check_resume`, thêm:

```python
    # the analysis declared before the runs travels with the campaign: a dir made under one declaration is
    # not continued under another
    M._diff("declared_analysis", (old.get("config") or {}).get("declared_analysis"),
            (new.get("config") or {}).get("declared_analysis"), diffs)
```

- [ ] **Step 5: Sinh lại các file campaign**

Run: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: một dòng `wrote .../declared_v2.json` và một dòng cho mỗi file campaign và `v2_all.json`.

- [ ] **Step 6: Chạy test của hai file**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_campaign_files.py tests/test_conf_campaign.py -q`
Expected: mọi test qua, kể cả `test_the_files_on_disk_are_what_the_builder_writes`.

- [ ] **Step 7: Kiểm kế hoạch vẫn dựng được**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | tail -5`
Expected: in danh sách bước như trước, không lỗi (lệnh này không chạy job nào).

- [ ] **Step 8: Commit (hỏi tác giả trước)**

```bash
git add conf_pipeline/campaigns/build_v2.py conf_pipeline/campaigns/*.json conf_pipeline/campaign.py \
        tests/test_v2_campaign_files.py tests/test_conf_campaign.py
git commit -m "feat(prelock): a declared analysis written beside the campaigns and named by every one"
```

---

### Task 3: Nạp và kiểm file khai báo (`conf_pipeline/declared.py`)

**Files:**
- Create: `conf_pipeline/declared.py`
- Test: `tests/test_v2_declared.py`

**Interfaces:**
- Consumes: file `conf_pipeline/campaigns/declared_v2.json` của Task 2; khoá `config.declared_analysis.sha256` trong `<out_dir>/campaign/manifest.json`.
- Produces:
  - `DEFAULT: Path`, `MAX_PRIMARY = 3`;
  - `sha256_of(path) -> str`;
  - `load(path: Path | None = None) -> dict`, thoát bằng `SystemExit` khi một họ có 0 hoặc hơn `MAX_PRIMARY` so sánh;
  - `check(out_dir: Path, path: Path | None = None) -> dict`, thoát bằng `SystemExit` khi thư mục không có manifest campaign, không ghi file khai báo, hoặc ghi mã băm khác;
  - `value(declared: dict, key: str)` với `key` dạng `"a.b"`;
  - `require(declared: dict, key: str, given=None)`, trả giá trị đã khai báo, thoát khi `given` khác nó.

- [ ] **Step 1: Viết test (sẽ hỏng)**

Tạo `tests/test_v2_declared.py`:

```python
"""conf_pipeline.declared: what a reading may and may not do with the analysis declared before the runs."""
import json

import pytest

from conf_pipeline import declared as D

FAM = {"name": "real", "campaign": "e3_mechanism_v2", "group": "real", "unit": "block", "metric": "ari",
       "alternative": "two-sided", "alpha": 0.05, "contrasts": [["confstream", "frozen_prefix"]]}


def _file(tmp_path, families):
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": [], "families": families,
                                "equivalence": {"absolute": 0.05, "relative": 0.25}}), encoding="utf-8")
    return path


def _campaign_dir(root, sha):
    out = root / "out"
    (out / "campaign").mkdir(parents=True)
    config = {"declared_analysis": {"file": "x", "sha256": sha}} if sha else {}
    (out / "campaign" / "manifest.json").write_text(json.dumps({"config": config}), encoding="utf-8")
    return out


def test_the_file_on_disk_loads_and_states_its_placeholders():
    d = D.load()
    assert d["schema"] == 1 and d["families"] and isinstance(d["placeholders"], list)


def test_a_family_with_four_primary_contrasts_or_none_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="at most 3"):
        D.load(_file(tmp_path, [{**FAM, "contrasts": [["a", "b"]] * 4}]))
    with pytest.raises(SystemExit, match="at most 3"):
        D.load(_file(tmp_path, [{**FAM, "contrasts": []}]))


def test_a_dir_made_under_this_file_is_accepted_and_any_other_is_refused(tmp_path):
    f = _file(tmp_path, [FAM])
    assert D.check(_campaign_dir(tmp_path / "a", D.sha256_of(f)), f)["families"][0]["name"] == "real"
    with pytest.raises(SystemExit, match="changed since"):
        D.check(_campaign_dir(tmp_path / "b", "0" * 64), f)
    with pytest.raises(SystemExit, match="before the analysis was declared"):
        D.check(_campaign_dir(tmp_path / "c", None), f)
    with pytest.raises(SystemExit, match="no campaign manifest"):
        D.check(tmp_path / "nowhere", f)


def test_a_reading_cannot_be_handed_a_value_that_was_not_declared(tmp_path):
    d = D.load(_file(tmp_path, [FAM]))
    assert D.value(d, "equivalence.relative") == 0.25
    assert D.require(d, "equivalence.absolute") == 0.05 == D.require(d, "equivalence.absolute", 0.05)
    with pytest.raises(SystemExit, match="declared analysis says 0.05"):
        D.require(d, "equivalence.absolute", 0.02)
```

- [ ] **Step 2: Chạy để thấy test hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_declared.py -q`
Expected: FAIL, `ImportError: cannot import name 'declared' from 'conf_pipeline'`.

- [ ] **Step 3: Viết module**

Tạo `conf_pipeline/declared.py`:

```python
"""The analysis declared before the runs, and the checks a reading makes against it.

``conf_pipeline/campaigns/build_v2.py`` writes ``declared_v2.json`` beside the campaigns: the primary
contrasts of each family, the equivalence margins, the rule that calls a real source informative, the
headroom rule. Every campaign names the file by its SHA-256, so a campaign's manifest says under which
declaration its runs were made. A reading of a declared quantity calls ``check`` on the out dir, which
refuses a dir made under another declaration, and ``require`` on every value it is handed, which
refuses a value that was not declared. An undeclared reading is still possible, as an exploratory one,
and is written apart from the declared ones by the reading that offers it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent / "campaigns" / "declared_v2.json"
#: Primary contrasts a family may declare. With seven source blocks an exact two-sided sign-flip test
#: reaches 2 / 2 ** 7 = 0.0156 at best, which survives Holm's correction at 0.05 over three tests
#: (0.05 / 3 = 0.0167) and over no more.
MAX_PRIMARY = 3
CAMPAIGN_MANIFEST = Path("campaign") / "manifest.json"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path: Path | None = None) -> dict:
    """The declared analysis; a family with no primary contrast or more than ``MAX_PRIMARY`` is refused."""
    declared = json.loads(Path(path or DEFAULT).read_text(encoding="utf-8"))
    for fam in declared.get("families", []):
        if not 1 <= len(fam["contrasts"]) <= MAX_PRIMARY:
            raise SystemExit(f"family {fam['name']} declares {len(fam['contrasts'])} primary contrasts: one at "
                             f"least and at most {MAX_PRIMARY} (more can never pass Holm's correction with seven "
                             "source blocks)")
    return declared


def check(out_dir: Path, path: Path | None = None) -> dict:
    """``load(path)``, after checking that the campaign that made ``out_dir`` named this very file."""
    path = Path(path or DEFAULT)
    manifest = Path(out_dir) / CAMPAIGN_MANIFEST
    if not manifest.exists():
        raise SystemExit(f"{out_dir} has no campaign manifest: a declared reading needs the campaign that made "
                         "the runs")
    ref = (json.loads(manifest.read_text(encoding="utf-8")).get("config") or {}).get("declared_analysis")
    if not ref:
        raise SystemExit(f"{out_dir} was made before the analysis was declared; read it with --exploratory")
    have = sha256_of(path)
    if ref.get("sha256") != have:
        raise SystemExit(f"the declared analysis changed since {out_dir} was made: its campaign names "
                         f"{ref.get('sha256')}, {path} is {have}; read it with --exploratory")
    return load(path)


def value(declared: dict, key: str):
    """``declared["a"]["b"]`` for ``key = "a.b"``."""
    cur = declared
    for part in key.split("."):
        cur = cur[part]
    return cur


def require(declared: dict, key: str, given=None):
    """The declared value of ``key``; a reading handed another value (``given``) is refused."""
    want = value(declared, key)
    if given is not None and given != want:
        raise SystemExit(f"{key} = {given!r} was asked for, the declared analysis says {want!r}; an undeclared "
                         "value is read with --exploratory")
    return want
```

- [ ] **Step 4: Chạy để thấy test qua**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_declared.py -q`
Expected: `4 passed`.

- [ ] **Step 5: Commit (hỏi tác giả trước)**

```bash
git add conf_pipeline/declared.py tests/test_v2_declared.py
git commit -m "feat(prelock): readings check the out dir and their values against the declared analysis"
```

---

### Task 4: Phép đọc các so sánh chính (`conf_pipeline/readings_declared.py`) và bước của kế hoạch

**Files:**
- Create: `conf_pipeline/readings_declared.py`
- Modify: `conf_pipeline/campaigns/build_v2.py` (`plan`: thêm một bước đọc), rồi sinh lại `v2_all.json`
- Modify: `docs/FULL_RUN_V2.md` (mục 2: số bước; mục 6: một dòng cho phép đọc mới)
- Test: `tests/test_v2_readings_declared.py`, `tests/test_v2_campaign_files.py`

**Interfaces:**
- Consumes:
  - `inference.sign_flip_exact`, `inference.t_interval` (Task 1);
  - `declared.load`, `declared.check` (Task 3); cấu trúc một họ của `DECLARED["families"]` (Task 2);
  - `analysis_support.run_table(out_dir)`, `analysis_support.tail_windows(out_dir, runs, extra=AS.SUPPORT_EXTRA)`, `analysis_support.paired_contrast(tw, arm_a, arm_b, column)`, `analysis_support.aggregate_contrast(pairs)["blocks"]` (các cột `group`, `block`, `delta`, `n_algorithms`), `analysis_support.METRICS` (đã có);
  - `robustness.holm(pvalues) -> list` (đã có; p thiếu giữ nguyên `None` và không được đếm);
  - `readings_v2._markdown(df) -> str` (đã có).
- Produces:
  - `unit_values(tw: pd.DataFrame, family: dict) -> pd.DataFrame` với các cột `family`, `contrast`, `unit`, `delta`, `n_algorithms`;
  - `primary_table(units: pd.DataFrame, family: dict) -> pd.DataFrame` với các cột `family`, `contrast`, `n_units`, `mean`, `t_low`, `t_high`, `n_above_0`, `n_below_0`, `p`, `p_min`, `p_holm`, `attainable`, `rejected`;
  - `families_of(declared: dict, out_dir: Path) -> list[dict]`;
  - `cmd_primary(out_dir: Path, declared: dict) -> dict[str, pd.DataFrame]` với hai bảng `primary` và `units`;
  - lệnh `python -m conf_pipeline.readings_declared primary --out-dir DIR [--declared FILE] [--exploratory]`;
  - bước `primary contrasts` trong `v2_all.json`.

- [ ] **Step 1: Viết test (sẽ hỏng)**

Tạo `tests/test_v2_readings_declared.py`:

```python
"""conf_pipeline.readings_declared: the primary contrasts, on tables small enough to check by hand."""
import pandas as pd
import pytest

from conf_pipeline import _common as C
from conf_pipeline import readings_declared as RD

FAM = {"name": "real", "campaign": "e3_mechanism_v2", "group": "real", "unit": "block", "metric": "ari",
       "alternative": "two-sided", "alpha": 0.05,
       "contrasts": [["confstream", "frozen_prefix"], ["confstream", "portfolio_renewal"],
                     ["frozen_ensemble", "frozen_prefix"]]}


def _units(values_by_contrast):
    rows = [("real", contrast, f"b{i}", v, 8) for contrast, values in values_by_contrast.items()
            for i, v in enumerate(values)]
    return pd.DataFrame(rows, columns=["family", "contrast", "unit", "delta", "n_algorithms"])


def _tw(rows):
    df = pd.DataFrame(rows, columns=["algo", "fold", "arm", "seed", "model_seed", "config_id", "window", "lag_ari_win"])
    return df.astype({"seed": object, "model_seed": object, "config_id": object})


def test_seven_blocks_of_one_sign_pass_holm_over_three_contrasts_and_only_just():
    u = _units({"confstream-frozen_prefix": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07],
                "confstream-portfolio_renewal": [0.01, -0.01, 0.02, -0.02, 0.0, 0.01, -0.01],
                "frozen_ensemble-frozen_prefix": [0.03, 0.02, -0.01, 0.04, 0.01, 0.02, 0.05]})
    t = RD.primary_table(u, FAM).set_index("contrast")
    first = t.loc["confstream-frozen_prefix"]
    assert first["p"] == pytest.approx(2 / 128) and first["p_min"] == pytest.approx(2 / 128)
    assert first["p_holm"] == pytest.approx(3 * 2 / 128) and bool(first["rejected"]) and bool(first["attainable"])
    assert (first["n_units"], first["n_above_0"], first["n_below_0"]) == (7, 7, 0)
    assert first["mean"] == pytest.approx(0.04) and first["t_low"] < 0.04 < first["t_high"]
    assert not bool(t.loc["confstream-portfolio_renewal", "rejected"])
    assert list(t.index) == ["confstream-frozen_prefix", "confstream-portfolio_renewal",
                             "frozen_ensemble-frozen_prefix"]


def test_a_family_of_four_units_can_never_be_rejected_and_the_table_says_so():
    fam = {**FAM, "contrasts": [["confstream", "frozen_prefix"]]}
    row = RD.primary_table(_units({"confstream-frozen_prefix": [0.2, 0.3, 0.4, 0.5]}), fam).iloc[0]
    assert row["p"] == pytest.approx(2 / 16) and not bool(row["attainable"]) and not bool(row["rejected"])


def test_a_contrast_without_a_value_keeps_its_row_and_is_not_counted_by_holm():
    fam = {**FAM, "contrasts": [["confstream", "frozen_prefix"], ["confstream", "portfolio_renewal"]]}
    t = RD.primary_table(_units({"confstream-frozen_prefix": [0.1] * 7}), fam).set_index("contrast")
    empty = t.loc["confstream-portfolio_renewal"]
    assert empty["n_units"] == 0 and not bool(empty["rejected"]) and not bool(empty["attainable"])
    assert t.loc["confstream-frozen_prefix", "p_holm"] == pytest.approx(2 / 128)


def test_the_unit_is_the_source_block_with_the_insects_variants_as_one():
    rows = []
    for fold, gain in (("covtype", 0.10), ("insects_abrupt_balanced", 0.20), ("insects_gradual_balanced", 0.40)):
        for w in (22, 23):
            rows.append(("DBSTREAM", fold, "confstream", 101, None, None, w, 0.5 + gain))
            rows.append(("DBSTREAM", fold, "frozen_prefix", 101, None, None, w, 0.5))
    fam = {**FAM, "contrasts": [["confstream", "frozen_prefix"]]}
    u = RD.unit_values(_tw(rows), fam)
    assert C.source_block("insects_abrupt_balanced") == C.source_block("insects_gradual_balanced")
    assert u.set_index("unit")["delta"].to_dict() == pytest.approx(
        {C.source_block("covtype"): 0.10, C.source_block("insects_abrupt_balanced"): 0.30})
    assert set(u["contrast"]) == {"confstream-frozen_prefix"} and set(u["family"]) == {"real"}


def test_a_stream_of_another_group_does_not_enter_the_family():
    rows = []
    for fold in ("covtype", "scale_drift"):
        rows.append(("DBSTREAM", fold, "confstream", 101, None, None, 22, 0.9))
        rows.append(("DBSTREAM", fold, "frozen_prefix", 101, None, None, 22, 0.5))
    fam = {**FAM, "contrasts": [["confstream", "frozen_prefix"]]}
    assert list(RD.unit_values(_tw(rows), fam)["unit"]) == [C.source_block("covtype")]


def test_a_unit_other_than_the_block_is_refused():
    with pytest.raises(SystemExit, match="only 'block'"):
        RD.unit_values(_tw([]), {**FAM, "unit": "realisation"})


def test_a_family_is_read_on_the_dir_of_its_campaign_only(tmp_path):
    declared = {"families": [FAM]}
    assert RD.families_of(declared, tmp_path / "e3_mechanism_v2") == [FAM]
    assert RD.families_of(declared, tmp_path / "full_v2") == []
```

Thêm vào cuối `tests/test_v2_campaign_files.py`:

```python
def test_the_plan_reads_the_primary_contrasts_on_the_dir_of_every_declared_family():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = [s for s in plan["steps"] if s.get("module") == "conf_pipeline.readings_declared"]
    dirs = {s["args"][s["args"].index("--out-dir") + 1] for s in steps if s["args"][0] == "primary"}
    assert dirs == {f"{B.OUT}/{fam['campaign']}" for fam in B.DECLARED["families"]}
    names = [s["name"] for s in plan["steps"]]
    for s in steps:
        assert s["blocking"] is False and names.index(s["name"]) > names.index("e3_mechanism_v2 runs")
```

- [ ] **Step 2: Chạy để thấy test hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings_declared.py -q`
Expected: FAIL, `ImportError: cannot import name 'readings_declared' from 'conf_pipeline'`.

- [ ] **Step 3: Viết module**

Tạo `conf_pipeline/readings_declared.py`:

```python
"""Readings of the analysis declared before the runs (conf_pipeline/campaigns/declared_v2.json).

    python -m conf_pipeline.readings_declared primary --out-dir conf_pipeline/out/e3_mechanism_v2

``primary``: every primary contrast of the families whose campaign made ``--out-dir``, at the family's
unit of inference (the source block), with an exact sign-flip test, Holm's correction within the family,
a t interval, and the value of every unit. The tables go under
``<out-dir>/report/readings_declared/primary/``. ``--exploratory`` reads a dir that was not made under
the declared file, or under another one (``--declared``), and writes under
``<out-dir>/report/exploratory/primary/`` instead: such a reading is never a declared one.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import _common as C
from . import analysis_support as AS
from . import declared as D
from . import inference as I

UNIT_COLS = ["family", "contrast", "unit", "delta", "n_algorithms"]


def unit_values(tw: pd.DataFrame, family: dict) -> pd.DataFrame:
    """One row per (contrast, unit) of ``family``: ``a - b`` on the family's stream group, one value per
    source block (``analysis_support.aggregate_contrast``'s ``blocks``: a block's variants are averaged
    first, then its algorithms weighted equally)."""
    if family["unit"] != "block":
        raise SystemExit(f"family {family['name']}: unit {family['unit']!r} is not read here, only 'block'")
    column = AS.METRICS[family["metric"]]
    rows = []
    for a, b in family["contrasts"]:
        blocks = AS.aggregate_contrast(AS.paired_contrast(tw, a, b, column))["blocks"]
        if not len(blocks):
            continue
        for _, r in blocks[blocks["group"] == family["group"]].iterrows():
            rows.append({"family": family["name"], "contrast": f"{a}-{b}", "unit": r["block"],
                         "delta": float(r["delta"]), "n_algorithms": int(r["n_algorithms"])})
    return pd.DataFrame(rows, columns=UNIT_COLS)


def primary_table(units: pd.DataFrame, family: dict) -> pd.DataFrame:
    """One row per declared contrast of ``family``, in the declared order: the number of units, their
    mean with a t interval, the units above and below zero, the exact sign-flip ``p``, the smallest
    ``p`` this number of units allows (``p_min``), Holm's adjustment over the family's contrasts that
    have a ``p``, whether a rejection at the family's ``alpha`` is attainable at all (``p_min`` times
    the number of tests), and whether the contrast is rejected. A contrast without a value keeps its
    row, with no ``p``, and is not counted by the correction."""
    from .robustness import holm

    rows = []
    for a, b in family["contrasts"]:
        name = f"{a}-{b}"
        values = units.loc[units["contrast"] == name, "delta"].tolist() if len(units) else []
        test = I.sign_flip_exact(values, family["alternative"])
        mean, low, high = I.t_interval(values)
        rows.append({"family": family["name"], "contrast": name, "n_units": test["n"], "mean": mean,
                     "t_low": low, "t_high": high, "n_above_0": int(sum(v > 0 for v in values)),
                     "n_below_0": int(sum(v < 0 for v in values)), "p": test["p"], "p_min": test["p_min"]})
    out = pd.DataFrame(rows)
    adjusted = holm(out["p"].tolist())
    n_tests = sum(p is not None for p in adjusted)
    alpha = float(family["alpha"])
    out["p_holm"] = pd.Series(adjusted, dtype=object)
    out["attainable"] = [bool(pm == pm and pm * n_tests <= alpha) for pm in out["p_min"]]
    out["rejected"] = [bool(p is not None and p <= alpha) for p in adjusted]
    return out


def families_of(declared: dict, out_dir: Path) -> list[dict]:
    """The declared families whose campaign made ``out_dir``: a campaign writes into the dir of its name."""
    return [fam for fam in declared.get("families", []) if fam["campaign"] == Path(out_dir).name]


def cmd_primary(out_dir: Path, declared: dict) -> dict[str, pd.DataFrame]:
    families = families_of(declared, out_dir)
    if not families:
        raise SystemExit(f"no declared family names the campaign {Path(out_dir).name}")
    runs = AS.run_table(out_dir)
    tw = AS.tail_windows(out_dir, runs, extra=AS.SUPPORT_EXTRA)
    units = pd.concat([unit_values(tw, fam) for fam in families], ignore_index=True)
    table = pd.concat([primary_table(units[units["family"] == fam["name"]], fam) for fam in families],
                      ignore_index=True)
    return {"primary": table, "units": units}


def _save(out_dir: Path, name: str, tables: dict[str, pd.DataFrame], notes: list[str], exploratory: bool) -> Path:
    from .readings_v2 import _markdown

    rep = Path(out_dir) / C.REPORT_DIR.name / ("exploratory" if exploratory else "readings_declared") / name
    rep.mkdir(parents=True, exist_ok=True)
    md = [f"# {name}", "", *notes, ""]
    for key, df in tables.items():
        df.to_csv(rep / f"{key}.csv", index=False)
        md += [f"## {key}", "", _markdown(df) if len(df) else "(no rows)", ""]
    (rep / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m conf_pipeline.readings_declared", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    sp = sub.add_parser("primary")
    sp.add_argument("--out-dir", type=Path, required=True)
    sp.add_argument("--declared", type=Path, default=None, help="the declared analysis (default: the campaigns' file)")
    sp.add_argument("--exploratory", action="store_true",
                    help="read a dir that was not made under the declared file; the tables go under report/exploratory/")
    a = ap.parse_args(argv)
    declared = D.load(a.declared) if a.exploratory else D.check(a.out_dir, a.declared)
    notes = ["The primary contrasts declared before the runs, one value per source block.",
             "`p`: exact two-sided sign-flip test unless the family declares another alternative; `p_min`: the "
             "smallest p this number of units allows; `p_holm`: Holm's adjustment within the family; `attainable`: "
             "whether a rejection at the family's alpha is possible at all with this many units and tests.",
             "Every other quantity of the reports is descriptive."]
    if a.exploratory:
        notes.insert(0, "EXPLORATORY: this dir was not checked against the declared analysis.")
    print(_save(a.out_dir, "primary", cmd_primary(a.out_dir, declared), notes, a.exploratory))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Chạy test của module**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings_declared.py -q`
Expected: `7 passed`.

- [ ] **Step 5: Thêm bước đọc vào kế hoạch**

Trong `conf_pipeline/campaigns/build_v2.py`, hàm `plan`, ngay sau bước `e3 prefix identity` (dòng `steps.append({"name": "e3 prefix identity", ...})`), thêm:

```python
    # the primary contrasts declared before the runs, one reading per campaign a family names
    for campaign_name in dict.fromkeys(fam["campaign"] for fam in DECLARED["families"]):
        steps.append({"name": f"primary contrasts ({campaign_name})", "module": "conf_pipeline.readings_declared",
                      "blocking": False, "args": ["primary", "--out-dir", f"{OUT}/{campaign_name}"]})
```

Run: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: `wrote .../v2_all.json` cùng các file khác.

- [ ] **Step 6: Cập nhật runbook**

Trong `docs/FULL_RUN_V2.md`:

- mục 2, sửa câu đếm bước thành: `In 58 bước (12 bước preflight, 24 bước chạy, 11 phép đọc, 10 bước báo cáo và bước cuối là gói phát hành), bước nào đã xong và số job của từng giai đoạn. Không chạy gì.`
- mục 6, sửa `Mười bước đọc` thành `Mười một bước đọc` và thêm một dòng vào danh sách:

```markdown
- `readings_declared primary` trên `e3_mechanism_v2`: các so sánh chính đã khai báo trong
  `conf_pipeline/campaigns/declared_v2.json`, một giá trị cho mỗi khối nguồn, kiểm đổi dấu chính xác và hiệu
  chỉnh Holm trong từng họ. Phép đọc từ chối thư mục không được tạo dưới đúng file khai báo đó; `--exploratory`
  đọc được nhưng ghi vào `report/exploratory/`.
```

- [ ] **Step 7: Chạy test của các file campaign và đếm bước**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_campaign_files.py -q`
Expected: mọi test qua.

Run: `.venv/bin/python -c "import json; print(len(json.load(open('conf_pipeline/campaigns/v2_all.json'))['steps']))"`
Expected: `58`. Nếu số khác, sửa câu đếm bước trong runbook cho khớp con số in ra.

- [ ] **Step 8: Chạy cả bộ test**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q`
Expected: không test nào hỏng. (Test `STREAMKMeans` trong `tests/test_conf_seeds.py` phụ thuộc thứ tự và chỉ hỏng khi chạy riêng; chạy cả bộ thì qua.)

- [ ] **Step 9: Commit (hỏi tác giả trước)**

```bash
git add conf_pipeline/readings_declared.py conf_pipeline/campaigns/build_v2.py conf_pipeline/campaigns/v2_all.json \
        docs/FULL_RUN_V2.md tests/test_v2_readings_declared.py tests/test_v2_campaign_files.py
git commit -m "feat(prelock): the declared primary contrasts read at block level, exact test and Holm"
```

---

## Sửa sau lượt rà toàn bộ (19/11/2026)

Bốn task trên đã thực hiện và qua lượt rà riêng. Lượt rà toàn bộ nêu năm điểm nên sửa và nâng hai góp ý nhỏ
lên; chúng được sửa trong một lượt duy nhất, rồi rà lại. Code hiện tại khác phần chữ ở trên tại các chỗ sau.

| Mục | Thay đổi so với phần chữ ở trên |
|---|---|
| F1 | Số phép kiểm của Holm là số so sánh **đã khai báo** của họ; so sánh không có giá trị được tính như p = 1 trong hiệu chỉnh, hàng của nó vẫn không có p và không bị bác bỏ. Điều này thay cho mục 2 của Review Focus. Cột `attainable` là Holm áp lên các p nhỏ nhất đạt được, nên không còn mâu thuẫn với `rejected`. |
| F2 | `declared.load` kiểm từng họ: đủ khoá, tên không trùng, `alternative` và `metric` hợp lệ, 0 < `alpha` < 1, mỗi so sánh là một cặp hai tên khác nhau và không lặp. |
| F3 | Ghi chú của phép đọc do `readings_declared.notes_for` dựng: đường dẫn và mã băm của file khai báo, phía kiểm định và alpha của từng họ, và dòng đầu `PLACEHOLDERS NOT DECIDED: …` khi còn giá trị tạm. `campaign.check_declared` chạy ở dry run và `--execute`: từ chối khi file khai báo trên đĩa không đúng mã băm mà cấu hình ghi, và in các giá trị tạm còn mở. |
| F4 | `release.READER_MODULES` có `conf_pipeline.readings_declared`; file khai báo được chép vào `configs/` của gói; mỗi thư mục ghi `declared_matches_release`. |
| F5 | `DECLARED` có khoá `axis_rule` (quy tắc chọn trục bài, mục 1.10), là giá trị tạm. |
| F6 | Có test cho `cmd_primary`, `_save` và `main` trên một thư mục kết quả nhỏ. |
| F7 | Bước chặn `preflight primary contrasts` chạy phép đọc trên bản thu nhỏ của `e3_mechanism_v2`; kế hoạch có 59 bước, trong đó 13 bước preflight. |

Hai chỗ còn lại sau lượt rà lại, chưa sửa (theo quy trình chỉ có một lượt sửa):

- **Runbook đặt việc chốt các giá trị tạm sau lượt 1.** Làm theo đúng như vậy thì bước `preflight primary contrasts`
  kiểm bản khai báo tạm, các thư mục preflight ghi `declared_matches_release: false` và `rebuild.sh` báo bước đó
  hỏng. Thứ tự đúng: chốt các giá trị tạm, sinh lại file, rồi mới chạy lượt 1 trên các thư mục `_preflight` mới.
  Sửa ở kế hoạch 4, nơi thứ tự trước khi khoá được viết lại.
- **Một câu trong ghi chú của phép đọc nói quá.** "a two-sided rejection at alpha 0.05 needs all seven units on one
  side" chỉ đúng cho lần bác bỏ đầu tiên của họ; ở các bước sau của Holm, một so sánh có sáu trên bảy đơn vị cùng
  phía vẫn có thể bị bác bỏ. Cột `rejected` thì đúng. Sửa ở task đầu của kế hoạch 2.

## Ngoài kế hoạch này

- Họ so sánh trên hai nhóm luồng tổng hợp: đơn vị là bản sinh hay luồng là quyết định của tác giả (thiết kế, mục 5, việc C). Khi có quyết định, `unit_values` nhận thêm một đơn vị; kế hoạch này từ chối mọi đơn vị khác `block`.
- Kiểm các giá trị khác của file khai báo (`equivalence`, `informative_source`, `headroom`) thuộc kế hoạch 2 và 3, nơi các phép đọc dùng chúng được viết.
- Thứ tự mới của kế hoạch chạy và trường `phase` thuộc kế hoạch 4.
