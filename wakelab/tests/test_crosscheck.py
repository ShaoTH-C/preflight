from __future__ import annotations

import json
import re
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from contract.contracts import CaseSpec
from wakelab import analysis, validity

ROOT = Path(__file__).resolve().parents[1]

DRIVER = """
import {{ selfTest }} from {mod};
process.stdout.write(JSON.stringify(selfTest(), (_k, v) =>
  (typeof v === 'number' && !Number.isFinite(v) ? {{ __f: String(v) }} : v)));
"""


def _revive(x):
    if isinstance(x, dict):
        if set(x) == {"__f"}:
            return float(x["__f"])
        return {k: _revive(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_revive(v) for v in x]
    return x


@pytest.fixture(scope="module")
def web(tmp_path_factory):
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node on PATH")
    tmp = tmp_path_factory.mktemp("crosscheck")

    # node strips types but does not know tsconfig paths
    src = tmp / "src"
    shutil.copytree(ROOT / "web/src", src)
    contract = tmp / "contract.ts"
    shutil.copy(ROOT / "contract/contract.ts", contract)
    relative = re.compile(r"from '(\.[^']*)'")

    def fix(m):
        spec = m.group(1)
        return m.group(0) if "." in spec.rsplit("/", 1)[-1] else f"from '{spec}.ts'"

    for path in src.rglob("*.ts"):
        text = path.read_text(encoding="utf-8")
        path.write_text(
            relative.sub(fix, text).replace("'@contract'", f"'{contract.as_uri()}'"),
            encoding="utf-8")

    driver = tmp / "crosscheck.mjs"
    driver.write_text(DRIVER.format(mod=json.dumps((src / "selftest.ts").as_uri())),
                      encoding="utf-8")
    out = subprocess.run([node, str(driver)], capture_output=True, text=True,
                         encoding="utf-8")
    if out.returncode != 0:
        pytest.fail(f"node driver failed:\n{out.stderr}")
    return _revive(json.loads(out.stdout))


# the one check allowed to differ, a budgeted SOR never reaches 1e-9
SPLIT = {"divergence": "pressure_residual"}


def _mine(payload, key):
    args = dict(payload["cases"][key])
    spec = CaseSpec.from_dict(payload["specs"][args.pop("spec")])
    return validity.assess(spec, **args)


DECLARED_PY = re.compile(r'id="([a-z_0-9]+)"')
DECLARED_TS = re.compile(r"id: '([a-z_0-9]+)'")


def _declared():
    py = set(DECLARED_PY.findall(
        (ROOT / "wakelab/validity.py").read_text(encoding="utf-8")))
    ts = set(DECLARED_TS.findall(
        (ROOT / "web/src/validity.ts").read_text(encoding="utf-8")))
    return {SPLIT.get(i, i) for i in py}, ts


def test_both_engines_declare_the_same_checks():
    py, ts = _declared()
    assert py - ts == set(), f"python declares these and the browser does not: {py - ts}"
    assert ts - py == set(), f"the browser declares these and python does not: {ts - py}"


def test_every_declared_check_is_reached_by_a_case(web):
    declared, _ = _declared()
    reached = {c["id"] for v in web["validity"].values() for c in v["checks"]}
    reached |= {SPLIT.get(c.id, c.id)
                for key in web["cases"] for c in _mine(web, key).checks}
    assert declared - reached == set(), (
        f"declared but no case reaches them: {declared - reached}")


def test_every_check_agrees_field_for_field(web):
    for key in web["cases"]:
        mine = _mine(web, key)
        theirs = web["validity"][key]
        got = {c["id"]: c for c in theirs["checks"]}
        assert [SPLIT.get(c.id, c.id) for c in mine.checks] == [
            c["id"] for c in theirs["checks"]], (
            f"{key}: different checks or different order")
        for c in mine.checks:
            if c.id in SPLIT:
                continue
            t = got[c.id]
            where = f"{key}/{c.id}"
            assert c.status == t["status"], where
            assert c.threshold == t["threshold"], where
            assert c.note == t["note"], where
            assert c.ref == t["ref"], where
            if c.measured is None or t["measured"] is None:
                assert c.measured is None and t["measured"] is None, where
            elif math.isnan(c.measured):
                assert math.isnan(t["measured"]), where
            else:
                assert c.measured == pytest.approx(t["measured"], rel=1e-12), where


def test_the_two_strouhal_transforms_agree(web):
    sig = web["signals"]
    for key, (t_key, s_key, args) in {
        "s1": ("s1t", "s1", ()), "s2": ("s2t", "s2", ()), "s3": ("s3t", "s3", ()),
        "s4": ("s4t", "s4", ()), "s5": ("s5t", "s5", ()), "s6": ("s6t", "s6", ()),
        "s7": ("s7t", "s7", ()), "s8": ("s8t", "s8", ()),
        "s1_scaled": ("s1t", "s1", (2.5, 0.75)),
    }.items():
        mine = analysis.strouhal(np.array(sig[t_key]), np.array(sig[s_key]), *args)
        theirs = web["strouhal"][key]
        if mine[0] is None or theirs[0] is None:
            assert mine[0] is None and theirs[0] is None, key
        else:
            assert mine[0] == pytest.approx(theirs[0], rel=1e-11), key
        assert mine[1] == pytest.approx(theirs[1], rel=1e-10), key


def test_the_two_cycle_counts_agree(web):
    sig = web["signals"]
    cases = {
        "c1": (sig["s1t"], 0.2, (), ), "c2": (sig["s1t"], None, ()),
        "c3": (sig["s1t"], 0, ()), "c4": (sig["s1t"], -0.3, ()),
        "c5": ([1.0], 0.2, ()), "c6": (sig["s2t"], 0.23, (2.0, 0.5)),
    }
    for key, (t, st, args) in cases.items():
        mine = analysis.cycles_in_window(np.array(t), st, *args)
        assert mine == pytest.approx(web["cycles"][key], rel=1e-12), key


def test_the_two_summaries_agree(web):
    h = web["history"]
    for key, mask in (("windowed", h["mask"]), ("empty", [False] * len(h["mask"]))):
        mine = analysis.summarise(np.array(h["t"]), np.array(h["cd"]),
                                  np.array(h["cl"]), np.array(mask))
        theirs = web["summarise"][key]
        if not mine:
            assert theirs is None, key
            continue
        assert set(mine) == set(theirs), key
        for field, value in mine.items():
            if value is None or theirs[field] is None:
                assert value is None and theirs[field] is None, f"{key}/{field}"
            else:
                assert value == pytest.approx(theirs[field], rel=1e-10), f"{key}/{field}"


def test_the_two_recirculation_lengths_agree(web):
    for key, f in WAKE_FIELDS.items():
        u = _wake_field(f)
        mine = analysis.recirculation_length(u, f["h"], f["bodyX"], f["bodyY"], f["d"])
        theirs = web["recirc"][key]
        if mine is None or theirs is None:
            assert mine is None and theirs is None, key
        else:
            assert mine == pytest.approx(theirs, rel=1e-12), key


WAKE_FIELDS = {
    "r1": {"nx": 200, "ny": 120, "h": 0.1, "bodyX": 6, "bodyY": 6, "d": 1,
           "zero": 8.37, "jref": 60},
    "r2": {"nx": 160, "ny": 97, "h": 0.125, "bodyX": 6, "bodyY": 9.125, "d": 1,
           "zero": 8.37, "jref": 72},
    "r3": {"nx": 200, "ny": 120, "h": 0.1, "bodyX": 6, "bodyY": 6, "d": 1,
           "zero": -1.0, "jref": 60},
    "r4": {"nx": 200, "ny": 120, "h": 0.1, "bodyX": 6, "bodyY": 6, "d": 1,
           "zero": 5.0, "jref": 60},
}


def _wake_field(f):
    i = np.arange(f["nx"] + 1)[:, None]
    j = np.arange(f["ny"])[None, :]
    return 0.3 * (i * f["h"] - f["zero"]) + 0.002 * (j - f["jref"])
