"""Build frame-level training targets from the dataset CSVs (no audio needed).

    python build_targets.py path/to/Dataset
    python build_targets.py path/to/Dataset -o path/to/targets --limit 200
    python build_targets.py path/to/Dataset --include-english

WHAT IT DOES
------------
For every recording in splits.csv it builds one small file (targets/<wav path>.npz)
holding one value per LogSTFT frame. The score (note_events.csv) decides WHAT
is sung or played; the metadata (note_times.csv, beat_grids.csv) only decides
WHEN, because the score is in beats and the audio is in seconds.

  1. Align the score's notes to the annotated note fragments in note_times.csv
     (matching by pitch; a score note may map to several fragments, fragments
     with no score note are skipped). Clips where too few notes match by pitch
     are dropped (status poor_alignment) instead of trained on.
  2. From the aligned notes build a beats -> seconds map for the clip, so score
     rests, unmatched notes and measure starts can be placed in time too.
  3. Convert seconds to frames (frame = round(seconds * 22050 / 512), the same
     grid as the LogSTFT and Swift arrays) and fill the arrays below.

The model is trained on these arrays only. The metadata CSVs are never a loss
term; they are used here to place the score in time.

ARRAYS IN EACH .npz  (all length T = number of LogSTFT frames)
-------------------------------------------------------------
state    int8     1 = a score note is sounding, 0 = rest/silence,
                  -1 = unknown (not trained on)
pitch    int16    sounding MIDI pitch on note frames, else -1
alter    int8     written alteration (-2..2) on note frames, else 100
dur      float32  note length in quarter-note beats on note frames, else 0
onset    uint8    1 on the first frame of each aligned note
offset   uint8    1 on the last frame of each aligned note
measure  uint8    1 on the frame where a measure starts
beat     uint8    1 on annotated beat frames (violin only; zeros otherwise)
has_beat_grid     0-d array: 1 if the clip had a beat grid

OTHER OUTPUTS (in the output folder)
------------------------------------
index.csv        one row per recording: status, alignment quality, key, meter
vocab.json       counts of note lengths, alterations, pitches, meters, keys,
                 for choosing the head vocabularies

Requirements: numpy only.
"""
import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path, PurePosixPath
from vocab import DUR_CLASSES, DUR_TOL

import numpy as np

SR = 22050
HOP = 512
DT = HOP / SR                 # seconds per LogSTFT frame
NO_ALTER = 100

SKIP, SUB, SPLIT = 1.0, 1.5, 0.1   # alignment costs
GAP_TOL = 0.05                     # fragments this close count as contiguous (s)

def snap_duration(duration):
    """Snap to the nearest supported duration if within DUR_TOL."""

    nearest = min(DUR_CLASSES, key=lambda x: abs(x - duration))

    if abs(nearest - duration) <= DUR_TOL:
        return nearest

    return duration

def norm(p):
    return str(p).replace("\\", "/").strip()


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def to_int(x, default=None):
    try:
        return int(round(float(x)))
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Loading the CSVs (each is found by file name anywhere under the dataset)
# ---------------------------------------------------------------------------

def parse_fifths(text):
    try:
        return int(dict((k, v) for k, v in json.loads(text))["fifths"])
    except Exception:
        return None


def load_note_events(root):
    raw = defaultdict(list)
    for path in sorted(root.rglob("note_events.csv")):
        for r in rows(path):
            raw[norm(r["source_score"])].append(r)
    scores = {}
    for key, rs in raw.items():
        keep = min(to_int(r.get("part"), 1) for r in rs)
        notes, rests, first = [], [], None
        for r in rs:
            if to_int(r.get("part"), 1) != keep:
                continue
            first = first or r
            on = float(r["onset_beats"])
            d = snap_duration(float(r["dur_beats"]))
            if r["event_type"] == "rest":
                rests.append((on, d))
            elif r["pitch_midi"] != "":
                a = float(r["alter"]) if r.get("alter") not in (None, "") else 0.0
                notes.append((on, d, to_int(r["pitch_midi"]),
                              int(a) if a.is_integer() else NO_ALTER,
                              r["dur_beats_exact"]))
        notes.sort(key=lambda n: (round(n[0], 6), -n[2]))
        mono, last = [], None                    # chords: keep the top note
        for n in notes:
            if last is None or round(n[0], 6) != last:
                mono.append(n)
                last = round(n[0], 6)
        scores[key] = {"notes": mono, "rests": rests, "chords": len(notes) - len(mono),
                       "fifths": parse_fifths(first["key_signature"]) if first else None,
                       "ts": first["time_signature"] if first else ""}
    return scores


def load_note_times(root):
    out = defaultdict(list)
    for path in sorted(root.rglob("note_times.csv")):
        for r in rows(path):
            p, a, b = to_int(r["pitch_midi"]), r["onset_seconds"], r["offset_seconds"]
            if p is None or a == "" or b == "":
                continue
            out[norm(r["wav"])].append((p, float(a), float(b)))
    for v in out.values():
        v.sort(key=lambda x: x[1])
    return out


def load_beat_grids(root):
    out = defaultdict(list)
    for path in sorted(root.rglob("beat_grids.csv")):
        for r in rows(path):
            out[norm(r["wav"])].append((float(r["beat_seconds"]),
                                        r["is_downbeat"].strip().lower() == "true"))
    return out


def load_measures(root):
    tmp = defaultdict(list)
    for path in sorted(root.rglob("measures_table.csv")):
        for r in rows(path):
            tmp[norm(r["source_score"])].append(
                (to_int(r.get("part"), 1), to_int(r["playback_measure"], 0),
                 float(Fraction(r["onset_beats_exact"]))))
    out = {}
    for key, v in tmp.items():
        keep = min(p for p, _, _ in v)
        out[key] = [b for p, _, b in sorted(v) if p == keep]
    return out


# ---------------------------------------------------------------------------
# Aligning score notes to annotated fragments
# ---------------------------------------------------------------------------

def align(S, P, A_on, A_off):
    """Cheapest alignment of score pitches S to fragment pitches P.

    A score note may match one fragment, or several contiguous same-pitch
    fragments (a note split at a word boundary); either side may be skipped.
    Returns [(score_index, first_fragment, end_fragment, pitch_equal), ...].
    """
    n, m = len(S), len(P)
    run = [0] * (m + 1)                 # run[j]: contiguous same-pitch fragments ending at j
    for j in range(1, m + 1):
        same = j >= 2 and P[j - 1] == P[j - 2] and A_on[j - 1] - A_off[j - 2] <= GAP_TOL
        run[j] = run[j - 1] + 1 if same else 1
    INF = 1e18
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0

    def relax(i, j, c, frm):
        if c < D[i][j]:
            D[i][j], B[i][j] = c, frm

    for i in range(n + 1):
        for j in range(m + 1):
            d = D[i][j]
            if d >= INF:
                continue
            if i < n:
                relax(i + 1, j, d + SKIP, (i, j, "s"))
            if j < m:
                relax(i, j + 1, d + SKIP, (i, j, "a"))
            if i < n and j < m:
                relax(i + 1, j + 1, d + (0.0 if S[i] == P[j] else SUB), (i, j, "m"))
                if S[i] == P[j]:
                    k = 2
                    while j + k <= m and run[j + k] >= k:
                        relax(i + 1, j + k, d + SPLIT * (k - 1), (i, j, "p"))
                        k += 1
    i, j, matches = n, m, []
    while (i, j) != (0, 0):
        pi, pj, kind = B[i][j]
        if kind in ("m", "p"):
            matches.append((pi, pj, j, S[pi] == P[pj]))
        i, j = pi, pj
    matches.reverse()
    return D[n][m], matches


def best_alignment(S, A_pitch, A_on, A_off):
    """Try the annotated pitches as-is, then shifted by octaves if they fit badly."""
    best = None
    for shift in (0, -12, 12, -24, 24):
        cost, matches = align(S, [p + shift for p in A_pitch], A_on, A_off)
        exact = sum(1 for m in matches if m[3])
        key = (exact, -cost)
        if best is None or key > best[0]:
            best = (key, shift, matches)
        if shift == 0 and exact >= 0.5 * len(S):
            break
    return best[1], best[2]


def make_beat_map(points):
    """points: [(beat, seconds)]. Returns (function beats->seconds, median sec/beat)."""
    clean = []
    for b, s in points:                      # keep strictly increasing points only
        if not clean or (b > clean[-1][0] and s > clean[-1][1]):
            clean.append((b, s))
    if len(clean) < 2:
        return None, None
    bs = np.array([c[0] for c in clean])
    ss = np.array([c[1] for c in clean])
    med = float(np.median(np.diff(ss) / np.diff(bs)))

    def f(beats):
        b = np.asarray(beats, dtype=float)
        out = np.interp(b, bs, ss)
        out = np.where(b < bs[0], ss[0] + (b - bs[0]) * med, out)
        return np.where(b > bs[-1], ss[-1] + (b - bs[-1]) * med, out)
    return f, med


# ---------------------------------------------------------------------------
# One recording -> frame arrays
# ---------------------------------------------------------------------------

def build_clip(score, frags, T, grid, measure_beats, min_exact):
    """Returns (arrays or None, stats dict). stats['status'] says what happened."""
    notes = score["notes"]
    stats = {"n_notes": len(notes), "n_aligned": 0, "exact_frac": 0.0, "shift": 0,
             "sec_per_beat": "", "labeled_frac": 0.0}
    if not notes:
        stats["status"] = "no_score_notes"
        return None, stats
    if not frags:
        stats["status"] = "no_note_times"
        return None, stats

    shift, matches = best_alignment([n[2] for n in notes], [f[0] for f in frags],
                                    [f[1] for f in frags], [f[2] for f in frags])
    stats["n_aligned"] = len(matches)
    stats["exact_frac"] = round(sum(1 for m in matches if m[3]) / len(notes), 3)
    stats["shift"] = shift
    # Only matches whose pitch equals the score's count as evidence; matches with
    # a different pitch are allowed in the alignment but never make a clip pass.
    if len(matches) < 2 or stats["exact_frac"] < min_exact:
        stats["status"] = "poor_alignment"
        return None, stats

    f, med = make_beat_map([(notes[i][0], frags[j0][1]) for i, j0, _, _ in matches])
    if f is None:
        stats["status"] = "poor_alignment"
        return None, stats
    stats["sec_per_beat"] = round(med, 4)

    def fr(t):
        return int(round(t / DT))

    state = np.full(T, -1, np.int8)
    pitch = np.full(T, -1, np.int16)
    alter = np.full(T, NO_ALTER, np.int8)
    dur = np.zeros(T, np.float32)
    onset = np.zeros(T, np.uint8)
    offset = np.zeros(T, np.uint8)
    measure = np.zeros(T, np.uint8)
    beat = np.zeros(T, np.uint8)

    def span(a, b):
        return max(0, min(a, T)), max(0, min(b, T))

    for on, d in score["rests"]:                         # score rests (placed by the map)
        a, b = span(fr(float(f(on))), fr(float(f(on + d))))
        state[a:b] = 0
    first_on = frags[matches[0][1]][1]
    last_off = frags[matches[-1][2] - 1][2]
    a, b = span(0, fr(first_on))
    state[a:b] = 0                                       # silence before the first note
    a, b = span(fr(last_off), T)
    state[a:b] = 0                                       # silence after the last note

    matched = {i for i, _, _, _ in matches}
    for i, n in enumerate(notes):                        # unmatched notes: timing is a guess
        if i not in matched:
            a, b = span(fr(float(f(n[0]))), fr(float(f(n[0] + n[1]))))
            state[a:b] = -1

    for i, j0, j1, _ in matches:                         # matched notes: real timing
        on, d, p, alt, _ = notes[i]
        a = fr(frags[j0][1])
        b = max(fr(frags[j1 - 1][2]), a + 1)
        if a >= T:
            continue
        a, b = span(a, b)
        state[a:b] = 1
        pitch[a:b] = p
        alter[a:b] = alt
        dur[a:b] = d
        onset[a] = 1
        offset[b - 1] = 1

    if grid:                                             # violin: annotated beats
        for t, is_down in grid:
            k = fr(t)
            if 0 <= k < T:
                beat[k] = 1
                if is_down:
                    measure[k] = 1
    if not grid or not measure.any():                    # everything else: measures table
        for b in measure_beats or []:
            k = fr(float(f(b)))
            if 0 <= k < T:
                measure[k] = 1

    stats["labeled_frac"] = round(float((state >= 0).mean()), 3)
    stats["status"] = "ok"
    return {"state": state, "pitch": pitch, "alter": alter, "dur": dur, "onset": onset,
            "offset": offset, "measure": measure, "beat": beat,
            "has_beat_grid": np.array(1 if grid else 0, np.uint8)}, stats


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Build frame-level targets from the dataset CSVs.")
    ap.add_argument("dataset_root", type=Path)
    ap.add_argument("-o", "--output", type=Path, help="default: <dataset_root>/targets")
    ap.add_argument("--min-exact", type=float, default=0.7,
                    help="drop a clip unless at least this fraction of its score notes matched an "
                         "annotated note of the SAME pitch (default 0.7)")
    ap.add_argument("--include-english", action="store_true",
                    help="also build singing/English (skipped by default: not used for training)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N recordings (testing)")
    args = ap.parse_args()

    root = args.dataset_root
    out_root = args.output or root / "targets"
    splits_path = root / "splits.csv"
    if not splits_path.exists():
        found = sorted(root.rglob("splits.csv"))
        if not found:
            sys.exit(f"splits.csv not found under {root}")
        splits_path = found[0]

    t0 = time.time()
    print("Loading CSVs...", flush=True)
    scores, times = load_note_events(root), load_note_times(root)
    grids, measures = load_beat_grids(root), load_measures(root)
    print(f"  {len(scores)} scores, {len(times)} recordings with note times, "
          f"{len(grids)} with beat grids, {len(measures)} measure tables "
          f"({time.time() - t0:.1f}s)", flush=True)

    recs = list(rows(splits_path))
    if not args.include_english:
        recs = [r for r in recs if not norm(r["wav"]).startswith("singing/English/")]
    if args.limit:
        recs = recs[:args.limit]

    out_root.mkdir(parents=True, exist_ok=True)
    index, status_count, missing = [], Counter(), []
    vocab = {"dur": Counter(), "alter": Counter(), "pitch": Counter(),
             "time_signature": Counter(), "fifths": Counter()}
    for n, r in enumerate(recs, 1):
        wav = norm(r["wav"])
        row = {"split": r["split"], "dataset": r["dataset"], "piece_id": r["piece_id"],
               "wav": wav, "target": "", "frames": "", "fifths": "", "time_signature": "",
               "detail": ""}
        score = scores.get(norm(r["musicxml"]))
        lg = norm(r.get("logstft") or "")
        lg_path = root / lg if lg else None
        if score is None:
            status, stats = "no_score", {}
        elif lg_path is None or not lg_path.exists():
            status, stats = "no_logstft", {}
            row["detail"] = str(lg_path) if lg_path else "splits.csv has no logstft path"
            missing.append(row["detail"])
        else:
            T = int(np.load(lg_path, mmap_mode="r", allow_pickle=False).shape[0])
            arrays, stats = build_clip(score, times.get(wav), T, grids.get(wav),
                                       measures.get(norm(r["musicxml"])), args.min_exact)
            status = stats["status"]
            row.update(frames=T, fifths=score["fifths"] if score["fifths"] is not None else "",
                       time_signature=score["ts"])
            if arrays is not None:
                target = PurePosixPath(wav).with_suffix(".npz")
                dest = out_root / target
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez(dest, **arrays)
                row["target"] = str(target)
                for nt in score["notes"]:
                    vocab["dur"][nt[1]] += 1
                    vocab["alter"][nt[3]] += 1
                    vocab["pitch"][nt[2]] += 1
                vocab["time_signature"][score["ts"]] += 1
                vocab["fifths"][score["fifths"]] += 1
        row.update({k: stats.get(k, "") for k in
                    ("n_notes", "n_aligned", "exact_frac", "shift", "sec_per_beat", "labeled_frac")})
        row["status"] = status
        index.append(row)
        status_count[(r["dataset"], status)] += 1
        if n % 500 == 0:
            print(f"  {n}/{len(recs)} recordings, {time.time() - t0:.0f}s", flush=True)

    cols = ["split", "dataset", "piece_id", "wav", "target", "status", "frames", "n_notes",
            "n_aligned", "exact_frac", "shift", "sec_per_beat", "labeled_frac", "fifths",
            "time_signature", "detail"]
    with open(out_root / "index.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(index)
    with open(out_root / "vocab.json", "w", encoding="utf-8") as f:
        json.dump({k: dict(v.most_common()) for k, v in vocab.items()}, f, indent=1,
                  default=str)

    print(f"\nDone in {time.time() - t0:.0f}s. Output: {out_root}")
    for (ds, st), c in sorted(status_count.items()):
        print(f"  {ds:8s} {st:16s} {c}")
    if missing:
        print(f"\n{len(missing)} recordings have no LogSTFT file at the path in splits.csv. "
              f"First few paths tried:")
        for m in missing[:5]:
            print("  ", m)
        print("  (all of them are in the 'detail' column of index.csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())