"""Read-only DDS summary and profile export stream contracts."""

import gzip
import pickle
import struct
from unittest.mock import Mock

import numpy as np
import pytest

from lab_uw.analysis import profiles as profile_maps
from lab_uw.data_io import adaptive_results
from lab_uw.workflows import local_report


def test_report_reads_once_and_disables_io_when_not_requested(
    tmp_path, monkeypatch,
):
    path = tmp_path / "dds.pkl"
    with path.open("wb") as stream:
        for rec_n in (7, 8):
            pickle.dump({
                "acquisition_time_s": float(rec_n),
                "gouge_1_velocity": np.array([.35]),
                "local_continuation_state": {"not_for_rendering": True},
            }, stream)
    read = Mock(wraps=adaptive_results.iter_pickle_objects)
    draw = Mock()
    monkeypatch.setattr(adaptive_results, "iter_pickle_objects", read)
    monkeypatch.setattr(local_report, "plot_local_summary", draw)

    local_report.write_local_summary(path, {"run_local_inversion": False})
    read.assert_not_called()
    draw.assert_not_called()

    local_report.write_local_summary(path, {"run_local_inversion": True})
    read.assert_called_once()
    draw.assert_called_once()
    rows, source = draw.call_args.args
    assert source == path
    assert [row["acquisition_time_s"] for row in rows] == [7., 8.]
    assert all("local_continuation_state" not in row for row in rows)


@pytest.mark.parametrize("compressed", [False, True])
def test_profile_reader_handles_stream_and_rejects_truncated_tail(
    tmp_path, compressed,
):
    path = tmp_path / "profiles.pkl"
    first = {"rec_n": 7}
    second = {"rec_n": 8}
    complete = pickle.dumps(first) + pickle.dumps([second])
    encode = gzip.compress if compressed else bytes
    path.write_bytes(encode(complete))
    assert list(profile_maps.stream_rows(path)) == [first, second]

    damaged = encode(complete + pickle.dumps({"rec_n": 9})[:-2])
    path.write_bytes(damaged)
    with pytest.raises(ValueError, match="Pickle incompleto"):
        list(profile_maps.stream_rows(path))
    assert path.read_bytes() == damaged


def damage_middle_frame(stream, offset):
    """Extend a protocol-4 frame past the next complete object."""
    assert stream[offset:offset + 3] == b"\x80\x04\x95"
    return (
        stream[:offset + 3] + struct.pack("<Q", len(stream) + 1)
        + stream[offset + 11:]
    )


@pytest.mark.parametrize("damage", ["none", "frame", "tail", "invalid"])
@pytest.mark.parametrize("compressed", [False, True])
def test_stream_rejects_ambiguous_decode_errors(tmp_path, compressed, damage):
    path = tmp_path / "run.pkl"
    records = [{"rec_n": number} for number in (7, 8, 9)]
    first, middle, last = (pickle.dumps(row, protocol=4) for row in records)
    content = first + middle + last
    if damage == "frame":
        content = damage_middle_frame(content, len(first))
        assert pickle.loads(content[-len(last):]) == records[-1]
    elif damage == "tail":
        content = content[:-2]
    elif damage == "invalid":
        content = first + b"!"
    original = gzip.compress(content) if compressed else content
    path.write_bytes(original)
    if compressed:
        reader = profile_maps.stream_rows
        failure = (ValueError, "Pickle incompleto")
    else:
        reader = adaptive_results.load_pickle_stream
        failure = (RuntimeError, f"at byte {len(first)}")
        if damage == "tail":
            failure = (RuntimeError, f"at byte {len(first + middle)}")
    if damage == "none":
        assert list(reader(path)) == records
    else:
        with pytest.raises(failure[0], match=failure[1]):
            list(reader(path))
    assert path.read_bytes() == original


def test_profile_reader_rejects_bad_gzip_crc(tmp_path):
    path = tmp_path / "profiles.gz"
    damaged = bytearray(gzip.compress(pickle.dumps({"rec_n": 7})))
    damaged[-8] ^= 1
    path.write_bytes(damaged)
    with pytest.raises(gzip.BadGzipFile, match="CRC check failed"):
        list(profile_maps.stream_rows(path))
    assert path.read_bytes() == damaged


def test_profile_maps_distinguish_reused_and_unavailable_records(tmp_path):
    path = tmp_path / "profiles.pkl"
    with path.open("wb") as stream:
        for record, forward in enumerate((True, False, None)):
            row = dict(rec_n=record, acquisition_time_s=float(record),
                       forward_evaluated=forward)
            if forward is not None:
                row.update(gouge_1_eta=[0., 1.], gouge_1_velocity=[.15, .16],
                           gouge_1_damping=[.03, .04])
            pickle.dump(row, stream)
    data = profile_maps.read_results(path, [1])[1]
    assert data["profile_status"].tolist() == ["estimated", "reused"]
    assert data["unavailable_record"].tolist() == [2]
    selected = profile_maps.select_interval(data, tmin=0., tmax=1.)
    assert not selected["unavailable_record"].size
