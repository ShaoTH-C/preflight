import json

import pytest

import wakelab
from contract.contracts import CaseSpec, Result, Scalars, Series, SolverInfo, Validity


def spec(re=40.0):
    return wakelab.CaseSpec(
        name="file", kind="external",
        domain=wakelab.Domain(lx=12.0, ly=8.0, nx=96, ny=64),
        body=wakelab.Body(kind="circle", x=3.0, y=4.0, d=1.0),
        flow=wakelab.Flow(re=re, u_inf=1.0),
        time=wakelab.Time(t_end=1.0, t_stats_start=0.0),
    )


def result_for(s):
    return Result(
        spec_hash=s.hash(),
        solver=SolverInfo(name="wakelab", version="0", backend="numpy"),
        scalars=Scalars(cd_mean=1.5),
        series=Series(),
        validity=Validity.of([]),
    )


def test_a_dumped_result_can_be_turned_back_into_its_case(tmp_path):
    s = spec()
    path = tmp_path / "r.json"
    result_for(s).dump(path, s)

    d = json.loads(path.read_text(encoding="utf-8"))
    again = CaseSpec.from_dict(d["spec"])
    assert again.hash() == d["spec_hash"]
    assert again.to_dict() == s.to_dict()


def test_a_result_dumped_with_the_wrong_spec_refuses(tmp_path):
    with pytest.raises(ValueError, match="spec_hash"):
        result_for(spec()).dump(tmp_path / "r.json", spec(re=100.0))


def test_the_spec_is_optional_and_every_other_field_is_where_it_was(tmp_path):
    s = spec()
    bare, carried = tmp_path / "a.json", tmp_path / "b.json"
    result_for(s).dump(bare)
    result_for(s).dump(carried, s)

    a = json.loads(bare.read_text(encoding="utf-8"))
    b = json.loads(carried.read_text(encoding="utf-8"))
    assert "spec" not in a
    assert {k: v for k, v in b.items() if k != "spec"} == a
