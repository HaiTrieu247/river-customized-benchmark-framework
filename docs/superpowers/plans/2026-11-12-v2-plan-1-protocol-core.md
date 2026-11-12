# Full run v2, kế hoạch 1/6: lõi giao thức

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Đưa vào `conf_pipeline` những thay đổi giao thức mà mọi lần chạy v2 cần: bảng luồng v2, bản sinh theo từng lần chạy, bỏ gate khỏi mặc định, pin đến được mô hình, và các chỉ số mới.

**Architecture:** Mọi thay đổi nằm ở tầng lập job và ghi kết quả (`_common.py`, `run.py`, `sweep.py`, `manifest.py`). Bộ tune (`benchmark/tuning/confstream.py`) không đổi. Bản ghi cũ vẫn đọc và resume được: mỗi hành vi mới được bật bằng giá trị cấu hình mới, giá trị cũ giữ nghĩa cũ.

**Tech Stack:** Python 3 (venv của repo), pytest, River fork đang cài, numpy, pandas, scikit-learn (chỉ trong test, để đối chiếu ARI).

**Spec:** `docs/superpowers/specs/2026-11-12-full-run-v2-design.md` (mục 2, 3.1–3.3, 4, 9).

## Sáu kế hoạch của spec

| # | Kế hoạch | Mục spec | Phụ thuộc |
|---|---|---|---|
| 1 | Lõi giao thức (file này) | 2, 3.1–3.3, 4 | – |
| 2 | Static reference theo bản sinh, campaign ba giai đoạn | 3.4, 5.1 | 1 |
| 3 | `runall`: một lệnh, kế hoạch `v2_all.json`, kiểm tra lặp lại, các file campaign | 5.2–5.4, 6, 12.2, 12.3, 12.6, 12.7, 12.10 | 1, 2 |
| 4 | Các phân tích: tương đương, phát lại cùng tập cửa sổ, bộ đọc shadow, chọn tiêu chí theo khối, ba cách đọc scaling, phân tích theo yếu tố | 12.1, 12.3–12.6 | 1 |
| 5 | Đo tài nguyên và gói phát hành | 12.8 | 1 |
| 6 | Đồng bộ bài | 7 | 1–5 |

Kế hoạch 2–6 được viết khi kế hoạch trước nó xong, vì chúng dựa vào tên hàm và trường dữ liệu mà kế hoạch trước chốt.

## Global Constraints

- Không sửa repo River (`AGENTS.md`).
- `FOLDS` không đổi; bảng v2 là `FOLDS_V2`.
- Tuner seed luồng thật: 101, 102, 103, 104, 105. Bản sinh r ∈ 1…10: tuner seed `100 + r`, data seed `1000 + r`. Bản chọn của static reference: data seed 1000.
- Data seed số nguyên giữ nghĩa cũ; thư mục cũ đọc và resume được.
- `--no-runtime-gate` vẫn được chấp nhận.
- Giới hạn bộ nhớ 2 048 MB và 10 000 micro-cluster giữ nguyên.
- Chạy test bằng `PYTHONHASHSEED=0 .venv/bin/python -m pytest`.
- Commit chỉ khi user bảo; mỗi bước "Commit" dưới đây là một điểm dừng để hỏi nếu user chưa cho phép commit cả đợt.

## Review Focus

1. Resume một thư mục cũ (data seed số nguyên, có gate) bằng code mới: phải chạy tiếp như trước, không bị từ chối vì trường mới. Test ở Task 3 và Task 4.
2. `--data-seed per_run` với chính sách `shared`: phải bị từ chối kèm thông báo, không âm thầm chạy. Test ở Task 2.
3. Luồng `*_std` và `*_raw` ở chế độ `per_run`: bản sao phải lấy đúng bản sinh của luồng gốc. Test ở Task 2.
4. Cửa sổ không có nhãn nào (luồng thiếu nhãn): `lag_ari_win_all` phải là `None`, không phải 0 hay 1. Test ở Task 6.
5. Pin một tham số không phải bộ đệm khởi tạo: hành vi không đổi so với hiện nay. Test ở Task 5.

---

### Task 1: Bảng luồng v2

**Files:**
- Modify: `conf_pipeline/_common.py` (ngay sau định nghĩa `NATURAL_DRIFT_FOLDS`)
- Test: `tests/test_v2_panel.py` (tạo mới)

**Interfaces:**
- Produces: `C.REAL_FOLDS_V2: tuple[str, ...]`, `C.FOLDS_V2: tuple[str, ...]`, `C.UNSCALED_TWIN_FOLDS_V2: tuple[str, ...]`.

- [ ] **Step 1: Viết test**

```python
"""The v2 panel: 13 real streams in 7 source blocks, 7 synthetic ones; FOLDS untouched."""
from conf_pipeline import _common as C


def test_the_v2_panel_adds_rialto_and_sensor_and_leaves_the_old_panel_alone():
    assert C.REAL_FOLDS_V2 == C.REAL_FOLDS + ("rialto", "sensor")
    assert C.FOLDS_V2 == C.REAL_FOLDS_V2 + C.SYNTH_FOLDS
    assert len(C.REAL_FOLDS_V2) == 13 and len(C.FOLDS_V2) == 20
    assert len(C.FOLDS) == 18 and "rialto" not in C.FOLDS


def test_the_v2_real_streams_form_seven_source_blocks_and_are_real():
    assert len({C.source_block(f) for f in C.REAL_FOLDS_V2}) == 7
    assert {C.stream_group(f) for f in C.REAL_FOLDS_V2} == {"real"}


def test_one_unscaled_twin_per_v2_block():
    assert C.UNSCALED_TWIN_FOLDS_V2 == (
        "covtype_raw", "kdd99_raw", "insects_abrupt_balanced_raw", "electricity_raw", "shuttle_raw",
        "rialto_raw", "sensor_raw")
    assert set(C.UNSCALED_TWIN_FOLDS_V2) <= set(C.UNSCALED_TWIN_FOLDS)
```

- [ ] **Step 2: Chạy, thấy fail** — `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_panel.py -q`; mong đợi `AttributeError: REAL_FOLDS_V2`.

- [ ] **Step 3: Cài đặt** (đặt sau khối định nghĩa `UNSCALED_TWIN_FOLDS`, vì dùng `_first_of_each_block`)

```python
#: The panel of the v2 full run (docs/superpowers/specs/2026-11-12-full-run-v2-design.md, section 2):
#: the real streams of ``FOLDS`` plus Rialto and Sensor, seven source blocks. ``FOLDS`` keeps meaning
#: "what out/full ran".
REAL_FOLDS_V2: tuple[str, ...] = REAL_FOLDS + ("rialto", "sensor")
FOLDS_V2: tuple[str, ...] = REAL_FOLDS_V2 + SYNTH_FOLDS
UNSCALED_TWIN_FOLDS_V2: tuple[str, ...] = tuple(
    f"{f}{UNSCALED_TWIN_SUFFIX}" for f in _first_of_each_block(REAL_FOLDS_V2))
```

- [ ] **Step 4: Chạy, thấy pass** — cùng lệnh; mong đợi `3 passed`. Nếu `source_block("rialto")` không trả khối riêng, đọc `_VARIANT_OF` trong `_common.py` và sửa test cho đúng thực tế rồi báo lại, không sửa `source_block`.

- [ ] **Step 5: Commit** — `git add conf_pipeline/_common.py tests/test_v2_panel.py && git commit -m "feat(v2): the v2 panel, 13 real streams in 7 blocks"`

---

### Task 2: Bản sinh theo từng lần chạy (`per_run`)

**Files:**
- Modify: `conf_pipeline/_common.py` (cạnh `DATA_SEED`), `conf_pipeline/run.py` (`job_seeds`, `build_parser`, `plan_jobs`), `conf_pipeline/sweep.py` (đối số `--data-seed`)
- Test: `tests/test_v2_realisations.py` (tạo mới)

**Interfaces:**
- Produces:
  - `C.DATA_SEED_PER_RUN = "per_run"`, `C.DATA_SEED_OFFSET = 900`, `C.SELECTION_DATA_SEED = 1000`
  - `C.parse_data_seed(value: str | int) -> int | str` (trả `"per_run"` hoặc số nguyên)
  - `C.data_seed_of(fold: str, tuner_seed: int | None, mode: int | str) -> int | None`
  - `run.job_seeds(..., per_run: bool = False)`
  - Mỗi job và mỗi dòng `runs.jsonl` có `data_seed` (số nguyên trên luồng sinh, `None` trên luồng thật ở chế độ `per_run`) và `data_seed_mode`.

- [ ] **Step 1: Viết test**

```python
"""Per-run realisations of the generated streams (spec section 3.2)."""
import argparse
import hashlib
import json

import pytest

from conf_pipeline import _common as C
from conf_pipeline import run


def _sha(fold, data_seed, n=600):
    h = hashlib.sha256()
    for i, (x, y) in enumerate(C.load_fold(fold, n_samples=n, data_seed=data_seed)):
        if i >= n:
            break
        h.update(json.dumps([sorted(x.items()), y], default=float).encode())
    return h.hexdigest()


def test_the_data_seed_of_a_generated_fold_is_its_tuner_seed_plus_900():
    assert C.data_seed_of("scale_drift", 101, "per_run") == 1001
    assert C.data_seed_of("scale_drift_std", 110, "per_run") == 1010
    assert C.data_seed_of("covtype", 101, "per_run") is None
    assert C.data_seed_of("scale_drift", 101, 42) == 42          # the old meaning
    assert C.data_seed_of("covtype", 101, 42) == 42


def test_parse_data_seed():
    assert C.parse_data_seed("per_run") == "per_run"
    assert C.parse_data_seed("42") == 42 and C.parse_data_seed(7) == 7
    with pytest.raises(ValueError):
        C.parse_data_seed("perrun")


def test_two_realisations_differ_and_a_scaled_copy_reads_its_base():
    assert _sha("scale_drift", 1001) != _sha("scale_drift", 1002)
    assert _sha("scale_drift_std", 1001) == _sha("scale_drift", 1001)   # same points; the driver scales


def test_fixed_arms_run_once_per_realisation_under_per_run():
    tuner = list(range(101, 111))
    kw = dict(policy="split", tuner_seeds=tuner, model_seed=201, fixed_model_seeds=[201])
    det = run.job_seeds("DBSTREAM", "default", per_run=True, **kw)
    assert [j["seed"] for j in det] == tuner and all(j["tuner_seed"] is None for j in det)
    assert all(j["model_seed"] is None for j in det)
    seeded = run.job_seeds("CluStream", "default", per_run=True, **kw)
    assert [j["seed"] for j in seeded] == tuner and {j["model_seed"] for j in seeded} == {201}
    online = run.job_seeds("DBSTREAM", "confstream", per_run=True, **kw)
    assert [(j["seed"], j["tuner_seed"]) for j in online] == [(t, t) for t in tuner]
    # without per_run nothing changes
    assert run.job_seeds("DBSTREAM", "default", **kw) == [{"seed": None, "tuner_seed": None, "model_seed": None}]


def _plan(tmp_path, *extra):
    argv = ["--algos", "DBSTREAM", "--folds", "scale_drift,covtype", "--arms", "default,confstream",
            "--out-dir", str(tmp_path / "o"), "--dry-run", *extra]
    return run.plan_jobs(run.build_parser().parse_args(argv))[0]


def test_plan_jobs_gives_every_arm_of_a_realisation_the_same_data_seed(tmp_path):
    jobs = _plan(tmp_path, "--data-seed", "per_run", "--tuner-seeds", "101,102")
    synth = [j for j in jobs if j["fold"] == "scale_drift"]
    assert {(j["arm"], j["seed"], j["data_seed"]) for j in synth} == {
        ("default", 101, 1001), ("default", 102, 1002), ("confstream", 101, 1001), ("confstream", 102, 1002)}
    real = [j for j in jobs if j["fold"] == "covtype"]
    assert {j["data_seed"] for j in real} == {None}
    assert [j["seed"] for j in real if j["arm"] == "default"] == [None]      # deterministic, one run
    assert {j["data_seed_mode"] for j in jobs} == {"per_run"}


def test_per_run_needs_the_split_policy_and_consecutive_tuner_seeds(tmp_path):
    with pytest.raises(SystemExit, match="split"):
        _plan(tmp_path, "--data-seed", "per_run", "--seed-policy", "shared", "--seeds", "1,2")
    with pytest.raises(SystemExit, match="consecutive from 101"):
        _plan(tmp_path, "--data-seed", "per_run", "--tuner-seeds", "101,103")


def test_an_integer_data_seed_plans_as_before(tmp_path):
    jobs = _plan(tmp_path, "--data-seed", "42", "--tuner-seeds", "101,102")
    assert {j["data_seed"] for j in jobs} == {42} and {j["data_seed_mode"] for j in jobs} == {42}
    assert [j["seed"] for j in jobs if j["fold"] == "scale_drift" and j["arm"] == "default"] == [None]
```

- [ ] **Step 2: Chạy, thấy fail** — `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_realisations.py -q`; mong đợi lỗi thiếu `data_seed_of`.

- [ ] **Step 3: Cài đặt trong `_common.py`** (ngay sau `DATA_SEED = 42`)

```python
#: ``per_run``: on a generated fold every run draws its own realisation, data seed = tuner seed +
#: ``DATA_SEED_OFFSET`` (spec 2026-11-12, section 3.2); real folds have no data seed. An integer keeps
#: the meaning it had: one data seed for the whole out dir.
DATA_SEED_PER_RUN = "per_run"
DATA_SEED_OFFSET = 900
#: The realisation a static reference is selected on, outside the ten it is read on (tuner seeds 101-110).
SELECTION_DATA_SEED = 1000


def parse_data_seed(value) -> int | str:
    if value == DATA_SEED_PER_RUN:
        return DATA_SEED_PER_RUN
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"--data-seed takes an integer or {DATA_SEED_PER_RUN!r}, got {value!r}") from None
```

và, sau định nghĩa `is_synthetic`:

```python
def data_seed_of(fold: str, tuner_seed: int | None, mode: int | str) -> int | None:
    """The data seed a run of ``fold`` reads under ``mode`` (``parse_data_seed``)."""
    if mode != DATA_SEED_PER_RUN:
        return int(mode)
    if not is_synthetic(fold):
        return None
    if tuner_seed is None:
        raise ValueError(f"per_run: a run of the generated fold {fold!r} needs the tuner seed of its realisation")
    return int(tuner_seed) + DATA_SEED_OFFSET
```

- [ ] **Step 4: Cài đặt trong `run.py`**

`job_seeds`: thêm tham số `per_run: bool = False`, và thay nhánh `split` của arm cố định:

```python
    if arm in C.FIXED_ARMS:
        if per_run:
            # one run per realisation: the data differ, so even a deterministic algorithm repeats nothing
            return [{"seed": t, "tuner_seed": None, "model_seed": m}
                    for t in tuner_seeds for m in (fixed_model_seeds if seeded else [None])]
        if not seeded:
            return [{"seed": None, "tuner_seed": None, "model_seed": None}]
        return [{"seed": m, "tuner_seed": None, "model_seed": m} for m in fixed_model_seeds]
```

(Với một model seed cố định, khoá `seed = t` là duy nhất. Nếu `fixed_model_seeds` có hơn một phần tử ở chế độ `per_run`, `plan_jobs` từ chối: xem dưới.)

`build_parser`: đổi `--data-seed` thành `type=C.parse_data_seed` (trong cả `run.py` và `sweep.py`), cập nhật help: `"seed of the synthetic streams' generators, one per out dir, or 'per_run': one realisation per run"`.

`plan_jobs`: sau khi xác định `policy` và `seed_kw`, thêm

```python
    data_mode = C.parse_data_seed(args.data_seed)
    per_run_mode = data_mode == C.DATA_SEED_PER_RUN
    if per_run_mode:
        if policy != "split":
            raise SystemExit("--data-seed per_run needs the split seed policy: a realisation is named by its tuner seed")
        tuner = list(seed_kw["tuner_seeds"])
        if tuner != list(range(101, 101 + len(tuner))):
            raise SystemExit(f"--data-seed per_run: tuner seeds must be consecutive from 101, got {tuner}")
        if len(seed_kw["fixed_model_seeds"]) != 1:
            raise SystemExit("--data-seed per_run takes one fixed model seed: a run is keyed by its realisation")
```

và thay dòng dựng `planned` cùng trường `data_seed` của job:

```python
    planned = [(algo, fold, arm, seeds_of) for algo, fold, arm in product(algos, _csv(args.folds), arms)
               for seeds_of in job_seeds(algo, arm, policy, **seed_kw,
                                         **({"per_run": per_run_mode and C.is_synthetic(fold)}
                                            if policy == "split" else {}))]
```

```python
            "data_seed": C.data_seed_of(fold, seeds_of["seed"] if per_run_mode else None, data_mode),
            "data_seed_mode": data_mode,
```

Ở mọi chỗ `run.py` gọi `C.load_fold(..., data_seed=...)` cho một job, truyền `job["data_seed"]` (với luồng thật ở `per_run` là `None`: truyền `C.DATA_SEED`, vì loader thật bỏ qua nó). Tìm bằng `grep -n "data_seed" conf_pipeline/run.py`. Dòng kết quả (`summary`) ghi thêm `data_seed` và `data_seed_mode` của job.

- [ ] **Step 5: Chạy, thấy pass** — lệnh ở Step 2; mong đợi `7 passed`. Sau đó chạy `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_seeds.py tests/test_conf_pipeline.py -q` và mong đợi không test nào hỏng.

- [ ] **Step 6: Commit** — `git commit -m "feat(v2): per-run realisations of the generated streams (--data-seed per_run)"`

---

### Task 3: Manifest theo (luồng, data seed)

**Files:**
- Modify: `conf_pipeline/manifest.py` (các chỗ dùng `protocol["data_seed"]`: dòng 241–243, 256, 410; `_JOB_DEFAULTS`)
- Test: `tests/test_v2_realisations.py` (thêm)

**Interfaces:**
- Consumes: `job["data_seed"]`, `job["data_seed_mode"]` (Task 2).
- Produces: `manifest["protocol"]["data_seed"]` là `"per_run"` hoặc số nguyên; `manifest["streams"]` có một mục cho mỗi `stream_key(fold, job["data_seed"])`.

- [ ] **Step 1: Viết test** (thêm vào `tests/test_v2_realisations.py`)

```python
from conf_pipeline import manifest as M


def test_the_manifest_keeps_one_stream_entry_per_realisation(tmp_path):
    jobs = _plan(tmp_path, "--data-seed", "per_run", "--tuner-seeds", "101,102")
    m = M.build(jobs) if hasattr(M, "build") else M.new_manifest(jobs)   # the builder run.main uses
    keys = set(m["streams"])
    assert {"scale_drift/data_seed=1001", "scale_drift/data_seed=1002", "covtype"} <= keys
    assert m["protocol"]["data_seed"] == "per_run"


def test_an_integer_data_seed_manifest_is_unchanged(tmp_path):
    jobs = _plan(tmp_path, "--data-seed", "42", "--tuner-seeds", "101")
    m = M.build(jobs) if hasattr(M, "build") else M.new_manifest(jobs)
    assert "scale_drift/data_seed=42" in m["streams"] and m["protocol"]["data_seed"] == 42
```

Trước khi viết test, mở `conf_pipeline/manifest.py` quanh dòng 230–260 để lấy đúng tên hàm dựng manifest từ danh sách job và thay biểu thức `M.build(...) if ... else ...` bằng lời gọi đó.

- [ ] **Step 2: Chạy, thấy fail** — mong đợi `KeyError` hoặc thiếu khoá `data_seed=1001`.

- [ ] **Step 3: Cài đặt** — trong `manifest.py`:
  - Giá trị `protocol["data_seed"]` lấy từ `job["data_seed_mode"]` (mặc định trong `_JOB_DEFAULTS`: `"data_seed_mode": None`, đọc là `job["data_seed"]` khi thiếu, để job cũ không đổi).
  - Thêm hàm

    ```python
    def job_data_seed(job: dict, protocol: dict):
        """The data seed of ``job``'s stream: its own under per_run, the protocol's otherwise."""
        return job.get("data_seed") if protocol["data_seed"] == C.DATA_SEED_PER_RUN else protocol["data_seed"]
    ```

  - Ở ba chỗ đang gọi `stream_key(j["fold"], protocol["data_seed"])`, `stream_spec(..., protocol["data_seed"])` và ở hàm ghi `content_sha256` (dòng 410), dùng `job_data_seed(job, protocol)`. Hàm ghi mã băm hiện nhận `fold`; thêm tham số `data_seed` và sửa nơi gọi trong `run.py` để truyền `job["data_seed"]`.

- [ ] **Step 4: Chạy, thấy pass** — `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_realisations.py tests/test_conf_manifest.py -q`; mong đợi tất cả pass.

- [ ] **Step 5: Commit** — `git commit -m "feat(v2): the manifest records a content hash per (stream, data seed)"`

---

### Task 4: Bỏ gate khỏi mặc định

**Files:**
- Modify: `conf_pipeline/run.py:1171-1173, 1327, 1417`, `conf_pipeline/sweep.py:459-460, 488`, `conf_pipeline/campaign.py:266`
- Test: `tests/test_v2_gate.py` (tạo mới)

**Interfaces:**
- Produces: `run`/`sweep` có cờ `--runtime-gate`; `job["runtime_factor"]` là `None` trừ khi có cờ đó.

- [ ] **Step 1: Viết test**

```python
"""No runtime gate unless asked for (spec section 4.1)."""
from conf_pipeline import _common as C
from conf_pipeline import run


def _jobs(tmp_path, *extra):
    argv = ["--algos", "DBSTREAM", "--folds", "covtype", "--arms", "confstream", "--tuner-seeds", "101",
            "--out-dir", str(tmp_path / "o"), "--dry-run", *extra]
    return run.plan_jobs(run.build_parser().parse_args(argv))[0]


def test_the_cli_plans_without_a_runtime_gate(tmp_path):
    assert {j["runtime_factor"] for j in _jobs(tmp_path)} == {None}


def test_runtime_gate_turns_it_back_on(tmp_path):
    assert {j["runtime_factor"] for j in _jobs(tmp_path, "--runtime-gate")} == {C.RUNTIME_FACTOR}
    assert {j["runtime_factor"] for j in _jobs(tmp_path, "--runtime-gate", "--runtime-factor", "10")} == {10.0}


def test_the_old_flag_is_still_accepted(tmp_path):
    assert {j["runtime_factor"] for j in _jobs(tmp_path, "--no-runtime-gate")} == {None}
```

- [ ] **Step 2: Chạy, thấy fail** — test đầu fail vì mặc định hiện là 30.

- [ ] **Step 3: Cài đặt** — trong `run.py`:

```python
    parser.add_argument("--runtime-gate", action="store_true",
                        help="E10 variant: shed a member whose window runtime exceeds --runtime-factor times the "
                             "fastest eligible member's (off by default since 2026-11-12: it makes a run depend "
                             "on machine load)")
    parser.add_argument("--no-runtime-gate", action="store_true", help="accepted for old commands; the default now")
```

và thay hai biểu thức `None if args.no_runtime_gate else …` bằng `float(args.runtime_factor) if args.runtime_gate else None`. Nếu cả `--runtime-gate` và `--no-runtime-gate` cùng có mặt: `raise SystemExit("give --runtime-gate or --no-runtime-gate, not both")`. Làm tương tự trong `sweep.py` (dòng 488: `gate = {} if args.runtime_gate else {"runtime_factor": None}`; đọc đoạn quanh đó để giữ đúng nghĩa của `gate`). Trong `campaign.py:266`, đổi thành: thêm `--runtime-gate` khi `protocol["runtime_gate"]` là true, không thêm gì khi false.

- [ ] **Step 4: Chạy** — `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_gate.py tests/test_conf_campaign.py tests/test_conf_pipeline.py -q`. Test cũ nào dựa vào mặc định có gate thì thêm `--runtime-gate` vào lời gọi của nó, không đổi điều test đó kiểm.

- [ ] **Step 5: Cập nhật `conf_pipeline/make_notebook.py`** — dòng `COMMON_ARGS += [] if RUNTIME_GATE else ["--no-runtime-gate"]` thành `COMMON_ARGS += ["--runtime-gate"] if RUNTIME_GATE else []`; chạy `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_otb_notebook.py -q` (test này sinh lại notebook).

- [ ] **Step 6: Commit** — `git commit -m "feat(v2): no runtime gate by default; --runtime-gate for the E10 variant"`

---

### Task 5: Pin đến được mô hình

**Files:**
- Modify: `conf_pipeline/run.py:79-92` (`_make_adapter_factory`), nơi gọi nó, và `summary` (quanh dòng 826)
- Test: `tests/test_mechanism_branches.py` (sửa test ở dòng 241), `tests/test_v2_pins.py` (tạo mới)

**Interfaces:**
- Produces: `_make_adapter_factory(algo, h, pinned: frozenset[str] = frozenset())`; dòng kết quả có `constructor_params` (đối số của mô hình xuất phát) khi có pin.

- [ ] **Step 1: Viết test**

```python
"""A pin reaches the model as given (spec section 4.2)."""
from conf_pipeline import run
from conf_pipeline.spaces import clamp_init_buffers


def _inner(model):
    # the adapter wraps the River estimator; walk to the object that owns n_samples_init
    for obj in (model, getattr(model, "model", None), getattr(model, "clusterer", None)):
        if obj is not None and hasattr(obj, "n_samples_init"):
            return obj
    raise AssertionError("no n_samples_init on the adapter; read benchmark.algorithms for the attribute path")


def test_a_pinned_init_buffer_is_not_clamped_but_an_unpinned_one_is():
    params = {"n_samples_init": 2000}
    assert clamp_init_buffers("HPStream", params, 1000)["n_samples_init"] == 1000
    pinned = run._make_adapter_factory("HPStream", 1000, pinned=frozenset({"n_samples_init"}))(dict(params), 201)
    assert _inner(pinned).n_samples_init == 2000
    clamped = run._make_adapter_factory("HPStream", 1000)(dict(params), 201)
    assert _inner(clamped).n_samples_init == 1000


def test_a_pin_on_another_parameter_changes_nothing_about_the_clamp():
    f = run._make_adapter_factory("HPStream", 1000, pinned=frozenset({"decay_rate"}))
    assert _inner(f({"n_samples_init": 2000}, 201)).n_samples_init == 1000
```

Nếu `HPStream` trong không gian tìm kiếm không có tham số tên `decay_rate`, thay bằng một tham số khác của `SPACES["HPStream"]` không thuộc `INIT_BUFFER_PARAMS`.

- [ ] **Step 2: Chạy, thấy fail** — `TypeError: unexpected keyword 'pinned'`.

- [ ] **Step 3: Cài đặt**

```python
def _make_adapter_factory(algo: str, h: int, pinned: frozenset[str] = frozenset()):
    """Build one member's adapter; its initialisation buffer never exceeds the window ``h``
    (``clamp_init_buffers``), except for a parameter the command pinned (``--pin``, E9): a pin is the
    experimenter's value and reaches the model as given."""
    def make(params: dict, seed: int):
        kept = {k: params[k] for k in pinned if k in params}
        kw = {**clamp_init_buffers(algo, params, h), **kept}
        if accepts_seed(algo):
            kw.setdefault("seed", seed)
        return get_algorithm(algo, scaler=C.SCALER, **kw)
    return make
```

Ở nơi `run_ensemble` gọi `_make_adapter_factory(algo, h)`, truyền `pinned=frozenset(pins or {})`. Ở `post_resolve` (hàm kẹp cấu hình con của bộ tune; tìm bằng `grep -n "post_resolve" conf_pipeline/run.py`), giữ nguyên giá trị của các tham số đã pin theo cùng cách. Trong `summary`, cạnh `summary["pins"]`, thêm `summary["constructor_params"] = {**clamp_init_buffers(algo, start[0], h), **dict(pins)}`.

- [ ] **Step 4: Sửa test cũ** — trong `tests/test_mechanism_branches.py` quanh dòng 241, thêm khẳng định `row["constructor_params"]["n_samples_init"] == 2000` bên cạnh khẳng định về `start_params`.

- [ ] **Step 5: Chạy** — `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_pins.py tests/test_mechanism_branches.py -q`; mong đợi tất cả pass.

- [ ] **Step 6: Commit** — `git commit -m "fix(E9): a pinned init buffer reaches the model; the row records the constructor params"`

---

### Task 6: `lag_ari_win_all` và trung bình NMI, purity trên vùng chấm

**Files:**
- Modify: `conf_pipeline/run.py` (`_external` ở dòng 102–108, khối tóm tắt quanh dòng 700–725)
- Test: `tests/test_v2_metrics.py` (tạo mới)

**Interfaces:**
- Produces: mỗi dòng `windows.jsonl` có `lag_ari_win_all`; mỗi dòng `runs.jsonl` có `lag_ari_win_all_tail_mean`, `lag_nmi_win_tail_mean`, `lag_purity_win_tail_mean`.
- Hàm thuần `run.ari_all(y_true: list, y_pred: list) -> float | None`.

- [ ] **Step 1: Viết test**

```python
"""ARI on every labelled window, single-class ones included (spec section 4.3)."""
import pytest
from sklearn.metrics import adjusted_rand_score

from conf_pipeline import run


@pytest.mark.parametrize("y, p", [
    ([0, 0, 1, 1, 2, 2], [5, 5, 7, 7, 7, 9]),          # several classes
    ([3, 3, 3, 3], [1, 1, 1, 1]),                      # one class, one cluster -> 1
    ([3, 3, 3, 3], [1, 1, 2, 2]),                      # one class, split output -> 0
])
def test_ari_all_agrees_with_sklearn(y, p):
    assert run.ari_all(y, p) == pytest.approx(adjusted_rand_score(y, p))


def test_ari_all_is_undefined_without_labels():
    assert run.ari_all([], []) is None
    assert run.ari_all([None, None], [1, 2]) is None


def test_the_tail_means_cover_the_evaluation_region_only():
    rows = [{"window": w, "lag_ari_win_all": v, "lag_nmi_win": v, "lag_purity_win": v}
            for w, v in ((21, 0.0), (22, 0.5), (23, 1.0))]
    out = run.tail_means(rows, first_tail_window=22)
    assert out == {"lag_ari_win_all_tail_mean": 0.75, "lag_nmi_win_tail_mean": 0.75,
                   "lag_purity_win_tail_mean": 0.75}
```

- [ ] **Step 2: Chạy, thấy fail** — thiếu `ari_all`.

- [ ] **Step 3: Cài đặt**

```python
def ari_all(y_true, y_pred) -> float | None:
    """ARI on the labelled points of a window, whatever the number of true classes: the sensitivity
    reading beside ``lag_ari_win``, which is None on a single-class window. sklearn's conventions:
    1 when both partitions are trivial, 0 when one true class is split."""
    pairs = [(a, b) for a, b in zip(y_true, y_pred) if a is not None and b is not None]
    if not pairs:
        return None
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score([a for a, _ in pairs], [b for _, b in pairs]))


def tail_means(rows: list[dict], first_tail_window: int) -> dict:
    def mean(key):
        vals = [r[key] for r in rows if r.get("window", -1) >= first_tail_window and r.get(key) is not None]
        return float(sum(vals) / len(vals)) if vals else None
    return {"lag_ari_win_all_tail_mean": mean("lag_ari_win_all"),
            "lag_nmi_win_tail_mean": mean("lag_nmi_win"), "lag_purity_win_tail_mean": mean("lag_purity_win")}
```

Nối vào luồng ghi: ở nơi dòng cửa sổ của incumbent trễ được dựng (cùng chỗ `lag_ari_win` được ghi; tìm bằng `grep -n '"lag_ari_win"\|lag_.*_win' conf_pipeline/run.py`), thêm `lag_ari_win_all = ari_all(nhãn thật của cửa sổ, nhãn snapshot đầu cửa sổ của incumbent)`. Hai danh sách đó là đầu vào của `window_metrics` hiện tại; nếu `WindowOutcome` không giữ chúng, thêm trường `ari_all: float | None` vào `WindowOutcome` và tính nó ở nơi `window_metrics` được tính trong `benchmark/tuning/confstream.py`, bằng đúng hàm này. Ở khối tóm tắt, hợp nhất `tail_means(lag_rows, first_tail_window)` vào `summary`, với `first_tail_window` là biến `tail` mà `_mean("lag_ari_win", tail)` đang dùng (đọc dòng 700–720 để lấy đúng nghĩa của `tail`: nếu nó là tập chỉ số chứ không phải ngưỡng, viết `tail_means` nhận tập đó và sửa test tương ứng).

- [ ] **Step 4: Test đầu-cuối** (thêm vào `tests/test_v2_metrics.py`): chạy một job nhỏ như `tests/test_conf_seeds.py::_run` làm, trên một luồng có đoạn một lớp, rồi kiểm:

```python
def test_a_run_writes_the_new_readings(tmp_path):
    from tests.test_conf_seeds import _run          # the suite's small-run helper
    summary, windows = _run("DBSTREAM", "default", log=tmp_path)
    assert "lag_ari_win_all_tail_mean" in summary and "lag_nmi_win_tail_mean" in summary
    multi = [w for w in windows if w.get("lag_ari_win") is not None]
    assert all(w["lag_ari_win_all"] == pytest.approx(w["lag_ari_win"]) for w in multi)
```

Mở `tests/test_conf_seeds.py::_run` để xem nó trả gì và sửa hai dòng đầu của test cho khớp (nếu nó chỉ trả `summary`, đọc `windows.jsonl` từ thư mục log).

- [ ] **Step 5: Chạy** — `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_metrics.py tests/test_conf_seeds.py -q`; mong đợi tất cả pass (golden cũ không đổi vì chỉ thêm trường).

- [ ] **Step 6: Commit** — `git commit -m "feat(v2): ARI on every labelled window, NMI and purity over the evaluation region"`

---

### Task 7: Tài liệu và toàn bộ test

**Files:**
- Modify: `docs/SEED_RULES.md` (bảng mục 2: dòng data seed; thêm mục "Chế độ per_run"), `conf_pipeline/README.md` (đoạn mới đề ngày 2026-11-12)

- [ ] **Step 1:** Trong `docs/SEED_RULES.md`, sửa dòng `data seed` của bảng thành: cờ `--data-seed`, giá trị một số nguyên cho cả thư mục hoặc `per_run`; thêm mục mô tả đúng ba quy tắc của Task 2 (data seed = tuner seed + 900 trên luồng sinh; mọi arm chạy một lần cho mỗi bản sinh; cần `split`, tuner seed liên tiếp từ 101, một model seed cố định) và ghi `tests/test_v2_realisations.py` là test của chúng.
- [ ] **Step 2:** Trong `conf_pipeline/README.md`, thêm đoạn "**Giao thức v2, lõi (2026-11-12).**" liệt kê `FOLDS_V2`, `--data-seed per_run`, mặc định không gate và `--runtime-gate`, pin, ba chỉ số mới.
- [ ] **Step 3:** Chạy toàn bộ: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q` (khoảng 12 phút). Mong đợi số test qua bằng số trước đó (2 168) cộng số test mới, không test nào hỏng.
- [ ] **Step 4: Commit** — `git commit -m "docs(v2): seed rules and README for the v2 protocol core"`
