from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from flyingqual.cli import EXIT_BAD_USAGE, EXIT_OK, EXIT_REFUSED, EXIT_UNTRUSTWORTHY, main
from flyingqual.log.read import from_columns
from flyingqual.log.synth import (
    planted_lateral,
    planted_longitudinal,
    synth_log,
    synth_log_lateral,
)
from tests.test_log_read import write_dataflash_text


def run(argv, capsys):
    code = main(argv)
    return code, capsys.readouterr()


def checks(payload, block=None):
    rows = payload[block]["verdicts"] if block else payload["verdicts"]
    return {v["check"]: v for v in rows}


def refused_metrics(payload, block=None):
    rows = payload[block]["refusals"] if block else payload["refusals"]
    return {r["metric"] for r in rows}


def test_the_shipped_version_is_one_number_in_three_places():
    import re

    from flyingqual import __version__

    cff = (pathlib.Path(__file__).resolve().parents[1] / "CITATION.cff").read_text("utf-8")
    cited = re.search(r"^version:\s*(\S+)\s*$", cff, re.M)
    assert cited is not None, "CITATION.cff has no version field"
    assert cited.group(1) == __version__

    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0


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
    assert payload["longitudinal"]["tier"] == "DOUBLET"
    assert payload["longitudinal"]["short_period"]["zeta"] == pytest.approx(0.6, rel=0.15)
    assert payload["excitation"]["elevator"]["excited"]


def test_an_elevator_doublet_log_still_exits_zero_with_both_axes_asked_for(tmp_path, capsys):
    log = synth_log(planted_longitudinal(wn_sp=4.0, zeta_sp=0.6), duration_s=90.0, seed=1)
    path = write_dataflash_text(log, tmp_path / "doublets.log")
    code, out = run(["log", str(path), "--json"], capsys)
    payload = json.loads(out.out)
    assert code in (EXIT_OK, EXIT_UNTRUSTWORTHY)
    assert payload["lateral"]["verdicts"] == []
    assert payload["lateral"]["worst"] == "NONE"
    assert refused_metrics(payload, "lateral") == {"zeta_d", "tau_R", "T2_s"}
    assert payload["worst"] == payload["longitudinal"]["worst"]


def test_asking_only_for_the_axis_a_log_cannot_support_is_refused(tmp_path, capsys):
    log = synth_log(planted_longitudinal(wn_sp=4.0, zeta_sp=0.6), duration_s=90.0, seed=1)
    path = write_dataflash_text(log, tmp_path / "doublets.log")
    code, out = run(["log", str(path), "--axis", "lat", "--json"], capsys)
    assert code == EXIT_REFUSED
    payload = json.loads(out.out)
    assert "longitudinal" not in payload
    assert payload["verdicts"] == []


def test_log_refuses_a_cruise_log_with_exit_code_2(tmp_path, capsys):
    log = synth_log(planted_longitudinal(), duration_s=90.0, input_kind="cruise", seed=1)
    path = write_dataflash_text(log, tmp_path / "cruise.log")
    code, out = run(["log", str(path), "--json"], capsys)
    assert code == EXIT_REFUSED
    payload = json.loads(out.out)
    assert "short_period" not in payload["longitudinal"]
    lon = payload["longitudinal"]["refusals"][0]
    assert "coherence" in lon["reason"]
    assert "doublet" in lon["fix"]


def test_log_text_output_names_the_fix_when_it_refuses(tmp_path, capsys):
    log = synth_log(planted_longitudinal(), duration_s=90.0, input_kind="cruise", seed=2)
    path = write_dataflash_text(log, tmp_path / "cruise.log")
    code, out = run(["log", str(path)], capsys)
    assert code == EXIT_REFUSED
    assert "REFUSED" in out.out and "fix:" in out.out


def test_a_flight_without_manoeuvres_still_gets_trim_saturation_and_tracking(tmp_path, capsys):
    t = np.arange(0.0, 90.0, 0.1)
    v = np.where(t < 45.0, 16.0, 24.0)
    log = from_columns({
        "ATT": (t, {"Roll": 0.0 * t, "Pitch": np.sin(t), "DesPitch": np.sin(t) + 1.5}),
        "IMU": (t, {"GyrY": 0.0 * t}),
        "CTUN": (t, {"As": v}),
        "AETR": (t, {"Ail": 500.0 * np.sin(t), "Elev": 800.0 - 40.0 * v}),
    })
    path = write_dataflash_text(log, tmp_path / "f.log")
    code, out = run(["log", str(path), "--json"], capsys)
    assert code == EXIT_REFUSED
    flight = json.loads(out.out)["whole_flight"]
    assert flight["trim"]["slope"] == pytest.approx(-40.0, abs=0.1)
    assert flight["on_the_stops"] == {"Ail": 0.0, "Elev": 0.0}
    assert flight["tracking_rms_deg"] == {"pitch": pytest.approx(1.5, abs=0.01)}
    _, out = run(["log", str(path)], capsys)
    assert "elevator trim: -40 " in out.out and "on the stops" in out.out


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
    payload = json.loads(out.out)
    assert payload["longitudinal"]["short_period"]["zeta"] == pytest.approx(0.6, rel=0.2)


def test_an_unreadable_path_is_reported_not_traced_back(tmp_path, capsys):
    code, out = run(["log", str(tmp_path / "missing.log")], capsys)
    assert code == EXIT_BAD_USAGE
    assert "Error" in out.err or "error" in out.err.lower()


@pytest.fixture(scope="module")
def rudder_log(tmp_path_factory):
    log = synth_log_lateral(planted_lateral(), duration_s=180.0, input_kind="rudder", seed=1)
    return write_dataflash_text(log, tmp_path_factory.mktemp("lat") / "rudder.log")


@pytest.fixture(scope="module")
def turn_log(tmp_path_factory):
    log = synth_log_lateral(planted_lateral(), duration_s=180.0, input_kind="turn", seed=1)
    return write_dataflash_text(log, tmp_path_factory.mktemp("lat") / "turn.log")


def test_the_log_path_classifies_the_dutch_roll_against_all_three_table_vi_rows(
        rudder_log, capsys):
    code, out = run(["log", str(rudder_log), "--axis", "lat", "--json"], capsys)
    payload = json.loads(out.out)
    assert code in (EXIT_OK, EXIT_UNTRUSTWORTHY)
    dr = payload["lateral"]["dutch_roll"]
    assert dr["zeta"] == pytest.approx(0.15, rel=0.15)
    assert dr["wn_rad_s"] == pytest.approx(2.5, rel=0.05)
    assert dr["zeta_wn_rad_s"] == pytest.approx(dr["zeta"] * dr["wn_rad_s"], rel=1e-9)
    assert set(checks(payload, "lateral")) == {
        "dutch-roll damping", "dutch-roll frequency", "dutch-roll zeta*wn"}


def test_the_spiral_is_refused_by_name_on_every_log_and_does_not_fail_the_run(
        rudder_log, capsys):
    code, out = run(["log", str(rudder_log), "--axis", "lat", "--json"], capsys)
    payload = json.loads(out.out)
    assert code in (EXIT_OK, EXIT_UNTRUSTWORTHY), "a Dutch roll was classified, so not exit 2"
    spiral = next(r for r in payload["lateral"]["refusals"] if r["metric"] == "T2_s")
    assert "no spiral estimator" in spiral["reason"]
    assert "--axis lat" in spiral["fix"]


def test_the_roll_mode_from_a_turn_log_is_classified_and_flagged_as_a_lower_bound(
        turn_log, capsys):
    code, out = run(["log", str(turn_log), "--axis", "lat"], capsys)
    assert code in (EXIT_OK, EXIT_UNTRUSTWORTHY)
    assert "roll-mode time constant" in out.out
    assert "LOWER BOUND" in out.out
    assert "lower bound on the roll time constant" in out.out


def test_the_lateral_log_block_mirrors_the_longitudinal_one(rudder_log, capsys):
    _, out = run(["log", str(rudder_log), "--json"], capsys)
    payload = json.loads(out.out)
    for name in ("longitudinal", "lateral"):
        assert {"verdicts", "refusals", "notes", "worst"} <= set(payload[name])
    assert payload["verdicts"] == (payload["longitudinal"]["verdicts"]
                                   + payload["lateral"]["verdicts"])


def test_a_refused_longitudinal_axis_does_not_fail_a_run_the_lateral_axis_answered(
        rudder_log, capsys):
    code, out = run(["log", str(rudder_log), "--json"], capsys)
    payload = json.loads(out.out)
    assert payload["longitudinal"]["verdicts"] == []
    assert refused_metrics(payload, "longitudinal") == {"short_period"}
    assert payload["lateral"]["verdicts"], "the Dutch roll is what makes this exit 0"
    assert code in (EXIT_OK, EXIT_UNTRUSTWORTHY)
    assert code != EXIT_REFUSED


jsbsim = pytest.importorskip("jsbsim")


def test_model_reproduces_the_readme_numbers(capsys):
    code, out = run(["model", "B747", "--alt", "20000", "--kcas", "350", "--json"], capsys)
    payload = json.loads(out.out)
    assert code == EXIT_OK
    assert payload["trustworthy"]
    sp = payload["longitudinal"]["short_period"]
    assert sp["wn_rad_s"] == pytest.approx(1.7145, abs=5e-4)
    assert sp["zeta"] == pytest.approx(0.4384, abs=5e-4)


def test_model_classifies_both_axes_by_default(capsys):
    code, out = run(["model", "B747", "--alt", "20000", "--kcas", "350", "--json"], capsys)
    payload = json.loads(out.out)
    assert code == EXIT_OK
    assert payload["axis"] == "both"
    assert set(checks(payload, "lateral")) == {
        "dutch-roll damping", "dutch-roll frequency", "dutch-roll zeta*wn",
        "roll-mode time constant", "spiral time to double"}
    dr = payload["lateral"]["dutch_roll"]
    assert dr["zeta_wn_rad_s"] == pytest.approx(dr["zeta"] * dr["wn_rad_s"], rel=1e-9)
    assert payload["lateral"]["trustworthy"]
    assert payload["lateral"]["phi_dot_row_error"] == 0.0


def test_axis_selects_exactly_one_block(capsys):
    _, out = run(["model", "B747", "--alt", "20000", "--kcas", "350",
                  "--axis", "lon", "--json"], capsys)
    assert "lateral" not in json.loads(out.out)
    _, out = run(["model", "B747", "--alt", "20000", "--kcas", "350",
                  "--axis", "lat", "--json"], capsys)
    assert "longitudinal" not in json.loads(out.out)


def test_the_overall_verdict_is_the_worse_of_the_two_axes(capsys):
    _, out = run(["model", "B747", "--alt", "20000", "--kcas", "350", "--json"], capsys)
    payload = json.loads(out.out)
    order = ("LEVEL_1", "LEVEL_2", "LEVEL_3", "WORSE_THAN_LEVEL_3")
    per_axis = [payload[a]["worst"] for a in ("longitudinal", "lateral")]
    assert payload["worst"] == max(per_axis, key=order.index)


def test_a_convergent_spiral_prints_stable_instead_of_a_fabricated_time(capsys):
    _, out = run(["model", "B747", "--alt", "20000", "--kcas", "350", "--axis", "lat"], capsys)
    assert "convergent, never doubles" in out.out
    assert "spiral time to double" in out.out and "stable" in out.out
    assert "1000000000" not in out.out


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


# every JSBSim model tried has one pair and two real roots, so plant the rest

def plant_lateral(monkeypatch, sys_):
    from flyingqual.adapters import jsbsim_adapter

    def fake(model, altitude_ft, kcas, gamma_deg=0.0, **kw):
        return jsbsim_adapter.LateralLinearizationResult(
            sys=sys_, model=model, altitude_ft=altitude_ft, kcas=kcas,
            x0=np.zeros(4), x0_longitudinal=np.zeros(4), u0={},
            trim_residual=0.0, phi_dot_row_error=0.0)

    monkeypatch.setattr(jsbsim_adapter, "linearize_lateral", fake)


def test_a_divergent_spiral_classifies_on_its_time_to_double_and_still_exits_zero(
        monkeypatch, capsys):
    # T2 = ln2 / 0.1 = 6.93 s, Table VIII Category B is 20/8/4
    plant_lateral(monkeypatch, planted_lateral(lambda_spiral_per_s=0.1))
    code, out = run(["model", "X", "--alt", "1", "--kcas", "1", "--axis", "lat", "--json"],
                    capsys)
    payload = json.loads(out.out)
    assert payload["lateral"]["spiral_time_to_double_s"] == pytest.approx(6.931, abs=1e-3)
    assert checks(payload, "lateral")["spiral time to double"]["verdict"] == "LEVEL_3"
    assert payload["worst"] == "LEVEL_3"
    assert code == EXIT_OK, "a divergent spiral is a verdict, not a failure"


def test_a_coupled_roll_spiral_is_classified_as_a_pair_and_never_split(monkeypatch, capsys):
    from flyingqual.lti import StateSpace
    from tests.test_modes_metrics import _LATERAL_B, _lateral

    plant_lateral(monkeypatch, StateSpace(_lateral(l_phi=-4.0), _LATERAL_B))
    code, out = run(["model", "X", "--alt", "1", "--kcas", "1", "--axis", "lat",
                     "--category", "B", "--json"], capsys)
    payload = json.loads(out.out)
    assert code == EXIT_OK
    assert payload["lateral"]["coupled_roll_spiral"]
    got = checks(payload, "lateral")
    assert "roll-spiral zeta*wn" in got
    assert "roll-mode time constant" not in got and "spiral time to double" not in got
    assert got["roll-spiral zeta*wn"]["value"] == pytest.approx(0.4048, abs=5e-4)
    assert got["roll-spiral zeta*wn"]["verdict"] == "LEVEL_2"
    assert any("coalesced" in n for n in payload["lateral"]["notes"])


def test_a_coupled_roll_spiral_in_category_a_is_refused_not_answered(monkeypatch, capsys):
    from flyingqual.lti import StateSpace
    from tests.test_modes_metrics import _LATERAL_B, _lateral

    plant_lateral(monkeypatch, StateSpace(_lateral(l_phi=-4.0), _LATERAL_B))
    code, out = run(["model", "X", "--alt", "1", "--kcas", "1", "--axis", "lat",
                     "--category", "A", "--json"], capsys)
    payload = json.loads(out.out)
    assert code == EXIT_REFUSED
    assert refused_metrics(payload, "lateral") == {"zeta_rs_wn_rs"}
    assert set(checks(payload, "lateral")) == {
        "dutch-roll damping", "dutch-roll frequency", "dutch-roll zeta*wn"}


def test_a_dutch_roll_that_is_a_straddling_real_pair_is_refused_not_given_a_zeta(
        monkeypatch, capsys):
    from flyingqual.lti import StateSpace
    from tests.test_modes_metrics import _LATERAL_B, _lateral

    plant_lateral(monkeypatch, StateSpace(_lateral(n_v=-0.004), _LATERAL_B))
    code, out = run(["model", "X", "--alt", "1", "--kcas", "1", "--axis", "lat", "--json"],
                    capsys)
    payload = json.loads(out.out)
    assert code == EXIT_REFUSED
    assert payload["lateral"]["dutch_roll"] == {
        "wn_rad_s": None, "zeta": None, "zeta_wn_rad_s": None}
    assert refused_metrics(payload, "lateral") == {"zeta_d"}
    assert "no equivalent" in payload["lateral"]["refusals"][0]["reason"]
    assert set(checks(payload, "lateral")) == {
        "roll-mode time constant", "spiral time to double"}

    _, out = run(["model", "X", "--alt", "1", "--kcas", "1", "--axis", "lat"], capsys)
    assert "dutch roll   : wn = undefined" in out.out


def test_the_coupled_refusal_reaches_the_text_output_too(monkeypatch, capsys):
    from flyingqual.lti import StateSpace
    from tests.test_modes_metrics import _LATERAL_B, _lateral

    plant_lateral(monkeypatch, StateSpace(_lateral(l_phi=-4.0), _LATERAL_B))
    _, out = run(["model", "X", "--alt", "1", "--kcas", "1", "--axis", "lat",
                  "--category", "A"], capsys)
    assert "REFUSED (zeta_rs_wn_rs)" in out.out
    assert "COUPLED" in out.out
