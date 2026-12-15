"""Place decoded events on a score-time beat line instead of a purely audio-time one.

Events are dictionaries with event_type, onset_beats and dur_beats, where onset_beats
is the audio-time position (frame * DT / sec_per_beat) and note dur_beats is the
predicted duration class. This module needs no torch, so it can also post-process
exported CSV rows.
"""

GRID = 0.125


def snap(value, grid=GRID):
    return round(value / grid) * grid


# Each event starts where the previous one ended, so tempo drift does not accumulate.
# When that running position and the audio-time position disagree by more than
# anchor_tol beats (a duration was wrong), the running position is re-anchored to
# the snapped audio-time position.
def to_score_time(events, anchor_tol=0.375):
    ordered = sorted(events, key=lambda e: (e["onset_beats"], e.get("start_frame", 0)))
    position = None
    result = []
    for event in ordered:
        audio = event["onset_beats"]
        if position is None or abs(audio - position) > anchor_tol:
            position = snap(audio)
        if event["event_type"] == "note":
            duration = event["dur_beats"]
        else:
            duration = max(GRID, snap(event["dur_beats"]))
        result.append({**event, "onset_beats": position, "dur_beats": duration})
        position += duration
    return result


# Measures are laid out on the bar-length grid (from the time signature) up to the
# end of the last event. Returns [] when the meter is unknown.
def grid_measures(events, bar_beats):
    if not bar_beats or bar_beats <= 0 or not events:
        return []
    end = max(e["onset_beats"] + e["dur_beats"] for e in events)
    measures, start = [], 0.0
    while start < end - 1e-9:
        measures.append({"playback_measure": len(measures) + 1,
                         "onset_beats": start, "dur_beats": bar_beats})
        start += bar_beats
    return measures
