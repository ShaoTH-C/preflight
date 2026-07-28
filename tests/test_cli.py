from __future__ import annotations

import json

import pytest

from flyingqual.cli import EXIT_BAD_USAGE, EXIT_OK, EXIT_REFUSED, EXIT_UNTRUSTWORTHY, main
from flyingqual.log.synth import planted_longitudinal, synth_log
from tests.test_log_read import write_dataflash_text


def run(argv, capsys):
    code = main(argv)
    return code, capsys.readouterr()


def test_spec_prints_the_ladder_and_its_provenance(capsys):
    code, out = run(["spec", "--metric", "zeta_sp", "--category", "B"], capsys)
    assert code == EXIT_OK
    assert "3.2.2.1.2" in out.out
    assert "Single-source" in out.out
    assert out.out.count("zeta_sp") == 3


def test_spec_refuses_a_class_the_spec_subdivides(capsys):
    code, out = run(["spec", "--metric", "zeta_d", "--category", "C", "--class", "II"], capsys)
    assert code == EXIT_REFUSED
    assert "subdivided" in out.out


def test_spec_json_is_machine_readable(capsys):
    code, out = run(["spec", "--metric", "tau_R", "--category", "A", "--class", "II-L",
                     "--json"], capsys)
    assert code == EXIT_OK
    payload = json.loads(out.out)
    assert [r["level"] for r in payload["requirements"]] == [1, 2, 3]
    assert payload["requirements"][0]["hi"] == pytest.approx(1.4)


def test_spec_covers_every_metric_by_default(capsys):
    code, out = run(["spec", "--category", "B", "--class", "I", "--json"], capsys)
    assert code == EXIT_OK
    payload = json.loads(out.out)
    assert {r["metric"] for r in payload["requirements"]} >= {"zeta_sp", "zeta_p", "tau_R"}


def test_log_reports_a_verdict_from_a_doublet_log(tmp_path, capsys):
    log = synth_log(planted_longitudinal(wn_sp=4.0, zeta_sp=0.6), duration_s=90.0, seed=1)
    path = write_dataflash_text(log, tmp_path / "doublets.log")
    code, out = run(["log", str(path), "--json"], capsys)
    payload = json.loads(out.out)
    assert code in (EXIT_OK, EXIT_UNTRUSTWORTHY)
    assert payload["tier"] == "DOUBLET"
    assert payload["short_period"]["zeta"] == pytest.approx(0.6, rel=0.15)
    assert payload["excitation"]["elevator"]["excited"]


def test_log_refuses_a_cruise_log_with_exit_code_2(tmp_path, capsys):
    log = synth_log(planted_longitudinal(), duration_s=90.0, input_kind="cruise", seed=1)
    path = write_dataflash_text(log, tmp_path / "cruise.log")
    code, out = run(["log", str(path), "--json"], capsys)
    assert code == EXIT_REFUSED
    payload = json.loads(out.out)
    assert "short_period" not in payload
    assert "coherence" in payload["refusal"]["reason"]
    assert "doublet" in payload["refusal"]["fix"]


def test_log_text_output_names_the_fix_when_it_refuses(tmp_path, capsys):
    log = synth_log(planted_longitudinal(), duration_s=90.0, input_kind="cruise", seed=2)
    path = write_dataflash_text(log, tmp_path / "cruise.log")
    code, out = run(["log", str(path)], capsys)
    assert code == EXIT_REFUSED
    assert "REFUSED" in out.out and "fix:" in out.out


def test_log_reports_a_bad_column_mapping_as_usage(tmp_path, capsys):
    p = tmp_path / "f.csv"
    p.write_text("t,q\n0,0.1\n", encoding="utf-8")
    code, _ = run(["log", str(p), "--columns", "{not json"], capsys)
    assert code == EXIT_BAD_USAGE


def test_log_reads_a_csv_through_an_explicit_mapping(tmp_path, capsys):
    log = synth_log(planted_longitudinal(wn_sp=4.0, zeta_sp=0.6), duration_s=90.0, seed=4)
    rl_t = log.channels["IMU"].t
    rows = ["t,pitch_deg,q,elev"]
    att, aetr = log.channels["ATT"], log.channels["AETR"]
    import numpy as np
    pitch = np.interp(rl_t, att.t, att.data["Pitch"])
    elev = np.interp(rl_t, aetr.t, aetr.data["Elev"])
    for i, t in enumerate(rl_t):
        rows.append(f"{t:.6f},{pitch[i]:.6f},{log.channels['IMU'].data['GyrY'][i]:.6f},"
                    f"{elev[i]:.6f}")
    p = tmp_path / "flight.csv"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    mapping = json.dumps({"ATT": {"Pitch": "pitch_deg"}, "IMU": {"GyrY": "q"},
                          "AETR": {"Elev": "elev"}})
    code, out = run(["log", str(p), "--columns", mapping, "--time-column", "t", "--json"],
                    capsys)
    assert code in (EXIT_OK, EXIT_UNTRUSTWORTHY)
    assert json.loads(out.out)["short_period"]["zeta"] == pytest.approx(0.6, rel=0.2)


def test_an_unreadable_path_is_reported_not_traced_back(tmp_path, capsys):
    code, out = run(["log", str(tmp_path / "missing.log")], capsys)
    assert code == EXIT_BAD_USAGE
    assert "Error" in out.err or "error" in out.err.lower()


jsbsim = pytest.importorskip("jsbsim")


def test_model_reproduces_the_readme_numbers(capsys):
    code, out = run(["model", "B747", "--alt", "20000", "--kcas", "350", "--json"], capsys)
    payload = json.loads(out.out)
    assert code == EXIT_OK
    assert payload["trustworthy"]
    assert payload["short_period"]["wn_rad_s"] == pytest.approx(1.7145, abs=5e-4)
    assert payload["short_period"]["zeta"] == pytest.approx(0.4384, abs=5e-4)


def test_model_exits_nonzero_when_the_verdict_is_unknowable(capsys):
    code, out = run(["model", "B747", "--alt", "20000", "--kcas", "350",
                     "--sigma", "0.10", "--json"], capsys)
    assert code == EXIT_UNTRUSTWORTHY
    assert json.loads(out.out)["worst"] == "WITHIN_DIGITIZATION_UNCERTAINTY"


def test_allow_uncertain_relaxes_only_that_case(capsys):
    code, _ = run(["model", "B747", "--alt", "20000", "--kcas", "350",
                   "--sigma", "0.10", "--allow-uncertain", "--json"], capsys)
    assert code == EXIT_OK


def test_a_stable_phugoid_reaches_level_3_through_the_time_to_double_clause(capsys):
    _, out = run(["model", "B747", "--alt", "20000", "--kcas", "350",
                  "--sigma", "0.10", "--json"], capsys)
    checks = {v["check"]: v for v in json.loads(out.out)["verdicts"]}
    assert "phugoid time to double" in checks
    assert checks["phugoid time to double"]["verdict"] == "LEVEL_3"


def test_an_unknown_model_is_a_usage_error_not_a_traceback(capsys):
    code, _ = run(["model", "not_an_aircraft", "--alt", "1000", "--kcas", "100"], capsys)
    assert code == EXIT_BAD_USAGE
