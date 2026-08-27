import numpy as np

import wakelab
from wakelab.cases import Run


def tiny(t_end=6.0):
    h = 0.25
    nx, ny = 40, 24
    return wakelab.CaseSpec(
        name="stepping",
        kind="external",
        domain=wakelab.Domain(lx=nx * h, ly=ny * h, nx=nx, ny=ny),
        body=wakelab.Body(kind="circle", x=2.0, y=ny * h / 2, d=1.0),
        flow=wakelab.Flow(re=40.0, u_inf=1.0),
        time=wakelab.Time(t_end=t_end, t_stats_start=3.0),
    )


def drive(spec, chunk, **kw):
    r = Run(spec, **kw)
    while r.advance(chunk):
        pass
    return r.result()


def test_chunk_size_does_not_change_the_answer():
    whole = wakelab.run(tiny(), sample_every=4)
    for chunk in (1, 7, 500, 10_000):
        got = drive(tiny(), chunk, sample_every=4)
        assert got.scalars.cd_mean == whole.scalars.cd_mean, chunk
        assert got.scalars.cl_rms == whole.scalars.cl_rms, chunk
        assert got.validity.verdict == whole.validity.verdict, chunk
        assert np.array_equal(got.series.cd, whole.series.cd), chunk
        assert got.perf["steps"] == whole.perf["steps"], chunk


def test_result_is_reread_not_consumed():
    r = Run(tiny(), sample_every=4)
    r.advance(600)
    first = r.result()
    second = r.result()
    assert first.perf["steady_rate"] == second.perf["steady_rate"]
    assert first.scalars.cd_mean == second.scalars.cd_mean
    assert first.validity.verdict == second.validity.verdict


def test_a_run_can_be_read_before_the_window_opens():
    r = Run(tiny(), sample_every=4)
    r.advance(20)
    early = r.result()
    assert early.scalars.cd_mean is None, "nothing is in the averaging window yet"
    assert early.validity.checks, "and it still says why the number is not there"


def test_done_reports_the_end_rather_than_the_caller_guessing():
    r = Run(tiny(t_end=1.0), sample_every=4)
    assert not r.done
    while r.advance(50):
        pass
    assert r.done
    assert r.advance(50) is False, "advancing a finished run is a no-op, not an error"
