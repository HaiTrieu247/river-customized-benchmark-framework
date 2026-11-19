"""The analysis declared before the runs, and the checks a reading makes against it.

``conf_pipeline/campaigns/build_v2.py`` writes ``declared_v2.json`` beside the campaigns: the primary
contrasts of each family, the equivalence margins, the rule that calls a real source informative, the
headroom rule, the rule that picks the paper's main axis. ``load`` refuses a malformed declaration, so the
generator's tests catch it before the lock. Every campaign names the file by its SHA-256, so a campaign's manifest says under which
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


FAMILY_KEYS = ("name", "campaign", "group", "unit", "metric", "alternative", "alpha", "contrasts")


def _check_family(fam, position: int) -> str:
    """The family's name, after refusing a malformed family (``SystemExit`` naming it)."""
    from .analysis_support import METRICS
    from .inference import ALTERNATIVES

    label = f"family {fam.get('name') if isinstance(fam, dict) and fam.get('name') else f'#{position}'}"
    if not isinstance(fam, dict):
        raise SystemExit(f"{label} is not an object with the keys {list(FAMILY_KEYS)}")
    lack = [k for k in FAMILY_KEYS if k not in fam]
    if lack:
        raise SystemExit(f"{label} lacks {lack}")
    contrasts = fam["contrasts"]
    if not isinstance(contrasts, list):
        raise SystemExit(f"{label}: contrasts must be a list of pairs of arms, got {contrasts!r}")
    if not 1 <= len(contrasts) <= MAX_PRIMARY:
        raise SystemExit(f"{label} declares {len(contrasts)} primary contrasts: one at "
                         f"least and at most {MAX_PRIMARY} (more can never pass Holm's correction with seven "
                         "source blocks)")
    seen = set()
    for pair in contrasts:
        if not (isinstance(pair, list) and len(pair) == 2 and all(isinstance(a, str) for a in pair)
                and pair[0] != pair[1]):
            raise SystemExit(f"{label}: the contrast {pair!r} is not a pair of two different strings")
        if frozenset(pair) in seen:
            raise SystemExit(f"{label}: the contrast {pair!r} is repeated (a reversed pair is the same contrast)")
        seen.add(frozenset(pair))
    if fam["alternative"] not in ALTERNATIVES:
        raise SystemExit(f"{label}: alternative {fam['alternative']!r} is not one of {ALTERNATIVES}")
    if fam["metric"] not in METRICS:
        raise SystemExit(f"{label}: metric {fam['metric']!r} is not one of {sorted(METRICS)}")
    alpha = fam["alpha"]
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0 < alpha < 1:
        raise SystemExit(f"{label}: alpha {alpha!r} is not a number strictly between 0 and 1")
    return fam["name"]


def load(path: Path | None = None) -> dict:
    """The declared analysis, refused (``SystemExit`` naming the family and the problem) when it is
    malformed: no ``families`` list; a family lacking one of ``FAMILY_KEYS``; two families of one name;
    an ``alternative`` not in ``inference.ALTERNATIVES``; a ``metric`` not in
    ``analysis_support.METRICS``; an ``alpha`` that is not a number strictly between 0 and 1; no primary
    contrast or more than ``MAX_PRIMARY``; a contrast that is not a pair of two different strings, or
    one repeated within its family (the reversed pair counts as a repeat)."""
    declared = json.loads(Path(path or DEFAULT).read_text(encoding="utf-8"))
    families = declared.get("families") if isinstance(declared, dict) else None
    if not isinstance(families, list):
        raise SystemExit(f"{path or DEFAULT} has no family list: the declared analysis needs a 'families' list")
    names = set()
    for position, fam in enumerate(families, 1):
        name = _check_family(fam, position)
        if name in names:
            raise SystemExit(f"family {name} is declared twice: every family needs a name of its own")
        names.add(name)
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
