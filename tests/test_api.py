import json

import numpy as np

import wakelab
from contract.contracts import SCHEMA_VERSION, CaseSpec, Result


def tiny():
    h = 0.25
    nx, ny = 40, 24
    return wakelab.CaseSpec(
        name="api",
        kind="external",
        domain=wakelab.Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=wakelab.Body(kind="circle", x=2.0, y=ny * h / 2, d=1.0),
        flow=wakelab.Flow(re=40.0, u_inf=1.0),
        time=wakelab.Time(t_end=6.0, t_stats_start=3.0),
    )


def test_public_names_exist():
    for name in wakelab.__all__:
        assert hasattr(wakelab, name), name


def test_run_returns_a_result_that_round_trips_as_json():
    r = wakelab.run(tiny(), sample_every=4)
    assert isinstance(r, Result)
    blob = json.dumps(r.to_dict())
    assert json.loads(blob)["version"] == SCHEMA_VERSION
    assert r.validity.checks, "a result without checks is the thing this project exists to avoid"
    assert r.validity.verdict in ("OK", "MARGINAL", "UNVALIDATED", "INVALID")


def test_spec_round_trips_through_the_contract():
    spec = tiny()
    again = CaseSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert again.hash() == spec.hash()


def test_an_undersized_domain_is_reported_not_silently_accepted():
    r = wakelab.run(tiny(), sample_every=4)
    assert r.scalars.cd_mean is not None and np.isfinite(r.scalars.cd_mean)
    assert r.validity.verdict == "INVALID"
    bad = {c.id for c in r.validity.checks if c.status == "INVALID"}
    assert "resolution_body" in bad, bad
