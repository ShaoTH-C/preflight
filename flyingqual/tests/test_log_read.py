from __future__ import annotations

import struct

import numpy as np
import pytest

from flyingqual.log.audit import audit
from flyingqual.log.identify import fit_log
from flyingqual.log.read import (
    LogReadError,
    from_columns,
    read_csv,
    read_dataflash_text,
    read_log,
)
from flyingqual.log.resample import resample
from flyingqual.log.synth import planted_longitudinal, synth_log

FMT_HEADER = "FMT, 128, 89, FMT, BBnNZ, Type,Length,Name,Format,Columns"


def write_dataflash_text(log, path, time_column="TimeUS", scale=1e6):
    lines = [FMT_HEADER]
    for k, (name, ch) in enumerate(log.channels.items()):
        cols = ",".join([time_column, *ch.data])
        lines.append(f"FMT, {129 + k}, 40, {name}, Qffff, {cols}")
    for name, ch in log.channels.items():
        fields = list(ch.data)
        for i, t in enumerate(ch.t):
            values = ", ".join(f"{ch.data[f][i]:.9g}" for f in fields)
            lines.append(f"{name}, {int(round(t * scale))}, {values}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def flown():
    return synth_log(planted_longitudinal(wn_sp=4.0, zeta_sp=0.6), duration_s=60.0, seed=3)


def test_text_round_trip_preserves_every_sample(flown, tmp_path):
    back = read_dataflash_text(write_dataflash_text(flown, tmp_path / "f.log"))
    assert set(back.channels) == set(flown.channels)
    for name, original in flown.channels.items():
        got = back.channels[name]
        assert len(got) == len(original)
        assert np.allclose(got.t, original.t - min(c.t[0] for c in flown.channels.values()),
                           atol=2e-6)
        assert set(got.data) == set(original.data)
        for field, column in original.data.items():
            assert np.allclose(got.data[field], column, rtol=1e-8, atol=1e-9)


def test_the_per_channel_clock_stagger_survives_the_round_trip(flown, tmp_path):
    back = read_dataflash_text(write_dataflash_text(flown, tmp_path / "f.log"))
    before = flown.channels["IMU"].t[0] - flown.channels["ATT"].t[0]
    after = back.channels["IMU"].t[0] - back.channels["ATT"].t[0]
    assert before > 0
    assert after == pytest.approx(before, abs=2e-6)


def test_a_read_log_survives_the_whole_pipeline(flown, tmp_path):
    back = read_dataflash_text(write_dataflash_text(flown, tmp_path / "f.log"))
    rl = resample(back)
    assert rl.rate_hz > 0
    assert not rl.refusals
    assert audit(back).axes["elevator"].excited
    fit = fit_log(back)
    assert isinstance(fit.wn_rad_s, float)
    assert fit.wn_rad_s == pytest.approx(4.0, rel=0.05)


def test_rates_are_measured_not_declared(flown, tmp_path):
    back = read_dataflash_text(write_dataflash_text(flown, tmp_path / "f.log"))
    for name, original in flown.channels.items():
        assert back.channels[name].nominal_rate_hz == pytest.approx(
            original.nominal_rate_hz, rel=0.02)


def test_columns_come_from_the_fmt_lines_not_from_a_hard_coded_schema(tmp_path):
    p = tmp_path / "extra.log"
    p.write_text(
        f"{FMT_HEADER}\n"
        "FMT, 130, 40, ATT, Qffff, TimeUS,DesRoll,Roll,DesPitch,Pitch,Yaw,ErrRP,ErrYaw,AEKF\n"
        "ATT, 1000000, 0, 1.5, 0, 2.5, 3, 0, 0, 1\n"
        "ATT, 1040000, 0, 1.6, 0, 2.6, 3, 0, 0, 1\n", encoding="utf-8")
    log = read_dataflash_text(p, messages=("ATT",))
    assert list(log.channels["ATT"].data) == [
        "DesRoll", "Roll", "DesPitch", "Pitch", "Yaw", "ErrRP", "ErrYaw", "AEKF"]
    assert log.channels["ATT"].data["Pitch"].tolist() == [2.5, 2.6]


def test_a_truncated_row_is_dropped_and_counted_not_guessed_at(tmp_path):
    p = tmp_path / "cut.log"
    p.write_text(
        f"{FMT_HEADER}\n"
        "FMT, 130, 40, ATT, Qff, TimeUS,Roll,Pitch\n"
        "ATT, 1000000, 1.0, 2.0\n"
        "ATT, 1040000, 1.1, 2.1\n"
        "ATT, 1080000, 1.2\n", encoding="utf-8")
    log = read_dataflash_text(p, messages=("ATT",))
    assert len(log.channels["ATT"]) == 2
    assert "1 unparseable" in log.source


def test_messages_the_log_does_not_contain_are_named(tmp_path):
    p = tmp_path / "partial.log"
    p.write_text(f"{FMT_HEADER}\n"
                 "FMT, 130, 40, ATT, Qff, TimeUS,Roll,Pitch\n"
                 "ATT, 1000000, 1.0, 2.0\n"
                 "ATT, 1040000, 1.1, 2.1\n", encoding="utf-8")
    log = read_dataflash_text(p)
    assert "AETR" in log.source and "IMU" in log.source


def test_a_log_with_none_of_the_wanted_messages_refuses_with_a_fix(tmp_path):
    p = tmp_path / "gps.log"
    p.write_text(f"{FMT_HEADER}\n"
                 "FMT, 130, 40, GPS, Qff, TimeUS,Lat,Lng\n"
                 "GPS, 1000000, 1.0, 2.0\n", encoding="utf-8")
    with pytest.raises(LogReadError, match="LOG_BITMASK"):
        read_dataflash_text(p)


def test_time_is_rebased_across_channels_not_within_them(tmp_path):
    p = tmp_path / "late.log"
    p.write_text(f"{FMT_HEADER}\n"
                 "FMT, 130, 40, ATT, Qff, TimeUS,Roll,Pitch\n"
                 "FMT, 131, 40, IMU, Qff, TimeUS,GyrX,GyrY\n"
                 "ATT, 10000000, 1.0, 2.0\n"
                 "ATT, 10040000, 1.1, 2.1\n"
                 "IMU, 10007000, 0.0, 0.1\n"
                 "IMU, 10027000, 0.0, 0.2\n", encoding="utf-8")
    log = read_dataflash_text(p)
    assert log.channels["ATT"].t[0] == pytest.approx(0.0)
    assert log.channels["IMU"].t[0] == pytest.approx(0.007, abs=1e-9)


def test_two_imus_in_one_message_are_not_interleaved(tmp_path):
    p = tmp_path / "two.log"
    rows = [f"IMU, {1000000 + 100000 * k}, {i}, {i}.5, 0.1" for k in range(20) for i in (0, 1)]
    p.write_text("\n".join([FMT_HEADER, "FMT, 131, 40, IMU, QBff, TimeUS,I,GyrX,GyrY", *rows]),
                 encoding="utf-8")
    imu = read_dataflash_text(p, messages=("IMU",)).channels["IMU"]
    assert len(imu) == 20
    assert imu.nominal_rate_hz == pytest.approx(10.0)
    assert set(imu.data["GyrX"]) == {0.5}


def write_dataflash_bin(path, messages):
    def message(kind, code, *values):
        return struct.pack("<BBB" + code, 0xA3, 0x95, kind, *values)

    def fmt(kind, code, name, letters, columns):
        return message(128, "BB4s16s64s", kind, 3 + struct.calcsize("<" + code),
                       name.encode(), letters.encode(), columns.encode())

    out = [fmt(128, "BB4s16s64s", "FMT", "BBnNZ", "Type,Length,Name,Format,Columns")]
    for kind, (name, code, columns, rows) in enumerate(messages, 129):
        out.append(fmt(kind, code, name, code, columns))
        out += [message(kind, code, *row) for row in rows]
    path.write_bytes(b"".join(out))
    return path


def test_a_binary_log_reads_with_its_two_imus_apart(tmp_path):
    pytest.importorskip("pymavlink")
    us = [1000000 + 100000 * k for k in range(40)]
    elev = 4500.0 * np.sin(np.arange(40))
    log = read_log(write_dataflash_bin(tmp_path / "f.bin", [
        ("IMU", "QBff", "TimeUS,I,GyrX,GyrY", [(t, i, i + 0.5, 0.25) for t in us for i in (0, 1)]),
        ("AETR", "Qf", "TimeUS,Elev", list(zip(us, elev, strict=True))),
    ]))
    assert set(log.channels) == {"IMU", "AETR"}
    assert len(log.channels["IMU"]) == 40
    assert set(log.channels["IMU"].data["GyrX"]) == {0.5}
    assert log.channels["AETR"].t[-1] == pytest.approx(3.9)
    assert np.allclose(log.channels["AETR"].data["Elev"], elev, atol=1e-3)


def test_a_log_cut_off_after_one_sample_is_refused_not_raised():
    t = np.arange(20) / 50.0
    log = from_columns({"AETR": ([0.0], {"Elev": [0.0]}), "IMU": (t, {"GyrY": np.sin(t)})})
    assert audit(log).verdict.refusals


def test_an_old_log_using_timems_still_reads(tmp_path):
    p = tmp_path / "old.log"
    p.write_text(f"{FMT_HEADER}\n"
                 "FMT, 130, 40, ATT, Iff, TimeMS,Roll,Pitch\n"
                 "ATT, 1000, 1.0, 2.0\n"
                 "ATT, 1040, 1.1, 2.1\n", encoding="utf-8")
    log = read_dataflash_text(p, messages=("ATT",))
    assert log.channels["ATT"].t[-1] == pytest.approx(0.040)


def test_out_of_order_timestamps_are_sorted(tmp_path):
    p = tmp_path / "jumbled.log"
    p.write_text(f"{FMT_HEADER}\n"
                 "FMT, 130, 40, ATT, Qff, TimeUS,Roll,Pitch\n"
                 "ATT, 1080000, 1.2, 2.2\n"
                 "ATT, 1000000, 1.0, 2.0\n"
                 "ATT, 1040000, 1.1, 2.1\n", encoding="utf-8")
    log = read_dataflash_text(p, messages=("ATT",))
    assert log.channels["ATT"].data["Pitch"].tolist() == [2.0, 2.1, 2.2]


def test_read_log_dispatches_on_extension(tmp_path, flown):
    write_dataflash_text(flown, tmp_path / "f.log")
    assert len(read_log(tmp_path / "f.log").channels) == len(flown.channels)
    with pytest.raises(LogReadError, match="column mapping"):
        read_log(tmp_path / "f.csv")


def test_csv_reader_maps_named_columns(tmp_path):
    p = tmp_path / "flight.csv"
    p.write_text("time_s,pitch_deg,q,elev\n"
                 "0.00,1.0,0.01,0.1\n"
                 "0.04,1.1,0.02,0.2\n"
                 "0.08,1.2,0.03,0.3\n", encoding="utf-8")
    log = read_csv(p, {"ATT": {"Pitch": "pitch_deg"},
                       "IMU": {"GyrY": "q"},
                       "AETR": {"Elev": "elev"}}, time_column="time_s")
    assert log.channels["ATT"].data["Pitch"].tolist() == [1.0, 1.1, 1.2]
    assert log.channels["IMU"].nominal_rate_hz == pytest.approx(25.0)


def test_csv_reader_names_the_columns_it_could_not_find(tmp_path):
    p = tmp_path / "flight.csv"
    p.write_text("time_s,pitch_deg\n0.0,1.0\n", encoding="utf-8")
    with pytest.raises(LogReadError, match="q_rad_s"):
        read_csv(p, {"IMU": {"GyrY": "q_rad_s"}}, time_column="time_s")


def test_from_columns_rejects_a_length_mismatch():
    with pytest.raises(LogReadError, match="samples"):
        from_columns({"ATT": ([0.0, 0.1, 0.2], {"Pitch": [1.0, 2.0]})})


def test_from_columns_rejects_an_entirely_empty_log():
    with pytest.raises(LogReadError, match="empty"):
        from_columns({"ATT": ([], {"Pitch": []})})


def test_the_binary_reader_says_what_to_install_when_pymavlink_is_absent(tmp_path,
                                                                        monkeypatch):
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.startswith("pymavlink"):
            raise ImportError("no pymavlink")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    from flyingqual.log.read import read_dataflash_bin
    with pytest.raises(LogReadError, match="mavlogdump"):
        read_dataflash_bin(tmp_path / "nope.bin")
