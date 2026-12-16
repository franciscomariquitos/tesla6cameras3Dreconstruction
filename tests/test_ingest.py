import struct
from zipfile import ZipFile

from src.shared.ingest.tesla import anomalies, discover, parse_packet, synchronize


def test_sei():
    data = b"\x06\x05\x10BBBi\x18\xac\x02\x25" + struct.pack("<f", 2.5) + b"\x80"
    nal = len(data).to_bytes(4, "big") + data
    assert parse_packet(nal) == ({"frame_seq_no": 300, "vehicle_speed_mps": 2.5}, False)
    assert parse_packet(nal + b"\0\0\0\1\x65")[1]


def test_no_nearest_or_duplicate():
    def frames(ids):
        return [dict(index=i, t=i / 36, frame_seq_no=k) for i, k in enumerate(ids)]

    rows = synchronize(dict(front=frames([1, 2, 3, 4]), back=frames([2, 3, 3, 4])))
    assert [r["cameras"].get("back") for r in rows] == [None, 0, None, 3]
    assert anomalies([1, 3, None, 3, 2]) == dict(
        missing_ids=1, repeated=[3], gaps=[[2, 2]], reversals=1
    )


def test_discovery(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    with ZipFile(raw / "clip.zip", "w") as archive:
        archive.writestr("../clip-front.mp4", b"abc")
        archive.writestr("folder/clip-back.mp4", b"def")
    (raw / "clip-front.mp4").write_bytes(b"own")
    result = discover(raw, tmp_path / "cache")["clip"]
    assert result["front"].read_bytes() == b"own"
    assert result["back"].read_bytes() == b"def"
    assert not (tmp_path / "clip-front.mp4").exists()
