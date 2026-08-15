import pytest
from dynamic_body_tracker import generate_animated_green_ass

def test_ass_generator_strict_non_overlapping_timestamps(tmp_path):
    clip_segments = [
        {
            "words": [
                {"word": "Olá", "start": 1.0, "end": 1.5},
                {"word": "mundo", "start": 1.4, "end": 2.0},  # Overlaps with previous
                {"word": "teste", "start": 2.0, "end": 2.5}
            ]
        }
    ]
    
    out_ass = tmp_path / "test.ass"
    generate_animated_green_ass(clip_segments, clip_start_time=0.0, ass_output_path=out_ass)
    
    assert out_ass.exists()
    content = out_ass.read_text(encoding="utf-8")
    lines = [l for l in content.splitlines() if l.startswith("Dialogue:")]
    
    assert len(lines) == 3
    
    # Parse dialogue start/end times
    def parse_time(ts):
        h, m, s_cs = ts.split(":")
        s, cs = s_cs.split(".")
        return int(h)*3600 + int(m)*60 + int(s) + int(cs)/100.0

    parsed_events = []
    for line in lines:
        parts = line.split(",")
        start_t = parse_time(parts[1])
        end_t = parse_time(parts[2])
        parsed_events.append((start_t, end_t))
        
    # Check strict non-overlap invariant: end_t[i] <= start_t[i+1]
    for i in range(len(parsed_events) - 1):
        curr_end = parsed_events[i][1]
        next_start = parsed_events[i+1][0]
        assert curr_end <= next_start, f"Overlap detected! Event {i} ends at {curr_end} but Event {i+1} starts at {next_start}"
