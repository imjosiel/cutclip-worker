import re

import pytest

from artifact_schemas import WordTimestamp
from captions import generate_karaoke_ass


def _words(*specs):
    return [WordTimestamp(word=w, start=s, end=e) for (w, s, e) in specs]


def test_generate_karaoke_ass_requires_words(tmp_path):
    with pytest.raises(ValueError):
        generate_karaoke_ass([], 0.0, tmp_path / "out.ass")


def test_generate_karaoke_ass_offsets_relative_to_clip_start(tmp_path):
    words = _words(("OI", 100.0, 100.4), ("MUNDO", 100.4, 100.9))
    out_path = tmp_path / "out.ass"

    generate_karaoke_ass(words, clip_start_sec=100.0, ass_output_path=out_path)
    content = out_path.read_text(encoding="utf-8")

    # A primeira palavra começa no instante 100.0 (absoluto) -> 0.0 relativo ao clipe.
    assert "Dialogue: 0,0:00:00.00," in content
    assert "OI" in content and "MUNDO" in content


def test_generate_karaoke_ass_events_never_overlap(tmp_path):
    words = _words(("A", 0.0, 0.5), ("B", 0.5, 1.0), ("C", 1.0, 1.5), ("D", 1.5, 2.0), ("E", 2.0, 2.5))
    out_path = tmp_path / "out.ass"
    generate_karaoke_ass(words, clip_start_sec=0.0, ass_output_path=out_path)

    events = [l for l in out_path.read_text(encoding="utf-8").splitlines() if l.startswith("Dialogue:")]

    def parse_ts(ts: str) -> float:
        h, m, rest = ts.split(":")
        s, cs = rest.split(".")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(cs) / 100.0

    parsed = []
    for line in events:
        _, start, end, *_ = line.split(",", 4)
        parsed.append((parse_ts(start), parse_ts(end)))

    parsed.sort()
    for (s1, e1), (s2, _e2) in zip(parsed, parsed[1:]):
        assert e1 <= s2 + 1e-6
