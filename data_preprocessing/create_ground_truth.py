"""Create score measures and recording-time annotations without estimating beats."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import wave
import xml.etree.ElementTree as ET

from music21 import exceptions21, stream

if __package__:
    from .normalize_musicxml import parse_exact_score
else:
    from normalize_musicxml import parse_exact_score


LANGUAGE_FOLDERS = {
    "Chinese": "Chinese-005", "English": "English-004",
    "French": "French-010", "German": "German-006",
    "Italian": "Italian-003", "Japanese": "Japanese-002",
    "Korean": "Korean-001", "Spanish": "Spanish-007",
}
MEASURE_FIELDS = (
    "split", "dataset", "piece_id", "source_score", "part", "playback_measure",
    "source_measure", "measure_label", "onset_beats_exact", "dur_beats_exact",
    "time_signature", "meter_status",
)
NOTE_FIELDS = (
    "split", "dataset", "piece_id", "wav", "source_score", "source_annotation",
    "annotation_kind", "source_note_id", "source_part", "pitch_midi",
    "onset_seconds", "offset_seconds", "onset_score_beats", "dur_score_beats",
)
BEAT_FIELDS = (
    "split", "dataset", "piece_id", "wav", "source_score", "source_annotation",
    "beat_seconds", "is_downbeat", "time_signature", "piano", "violin",
)
STATUS_FIELDS = (
    "split", "dataset", "piece_id", "wav", "source_score", "measure_status",
    "note_status", "beat_status", "score_alignment_status", "audio_bounds_status", "details",
)


def manifest_rows(root: Path) -> list[dict[str, str]]:
    with (root / "splits.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"split", "dataset", "piece_id", "wav", "musicxml"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("splits.csv is missing required columns")
        rows = list(reader)
    if not rows:
        raise ValueError("splits.csv has no recordings")
    seen: set[str] = set()
    score_metadata: dict[str, tuple[str, str, str]] = {}
    for row in rows:
        if any(not row[name] for name in required):
            raise ValueError(f"Missing manifest value: {row}")
        if row["dataset"] not in ("singing", "violin", "wind"):
            raise ValueError(f"Unsupported dataset: {row['dataset']}")
        if row["wav"] in seen:
            raise ValueError(f"Duplicate recording in manifest: {row['wav']}")
        seen.add(row["wav"])
        for field in ("wav", "musicxml"):
            relative = Path(row[field])
            path = (root / relative).resolve()
            if relative.is_absolute() or root not in path.parents or not path.is_file():
                raise ValueError(f"Invalid or missing {field}: {row[field]}")
        metadata = (row["split"], row["dataset"], row["piece_id"])
        if row["musicxml"] in score_metadata and score_metadata[row["musicxml"]] != metadata:
            raise ValueError(f"Conflicting score metadata: {row['musicxml']}")
        score_metadata[row["musicxml"]] = metadata
    return rows


def score_meters(path: Path) -> list[list[tuple[str, str]]]:
    root = ET.parse(path).getroot()
    result = []
    for part in root.findall("part"):
        current = ("", "unknown")
        meters = []
        for measure in part.findall("measure"):
            timing_seen = False
            for attributes in measure:
                if attributes.tag in ("note", "forward", "backup"):
                    timing_seen = True
                    continue
                if attributes.tag != "attributes":
                    continue
                times = attributes.findall("time")
                if len(times) > 1:
                    raise ValueError(f"Multiple time signatures in one measure: {path}")
                if not times:
                    continue
                if timing_seen:
                    raise ValueError(f"Time signature after measure timing begins: {path}")
                time = times[0]
                if time.find("senza-misura") is not None:
                    current = ("", "unmetered")
                else:
                    beats = [element.text for element in time.findall("beats")]
                    beat_types = [element.text for element in time.findall("beat-type")]
                    if not beats or len(beats) != len(beat_types) or any(
                            not value for value in beats + beat_types):
                        raise ValueError(f"Unsupported time signature in {path}")
                    current = ("+".join(f"{n}/{d}" for n, d in zip(beats, beat_types)), "specified")
            meters.append(current)
        result.append(meters)
    return result


def measure_rows(path: Path, context: dict[str, str]) -> list[dict]:
    meters = score_meters(path)
    parsed, lengths, _ = parse_exact_score(path)
    expanded = parsed.expandRepeats()
    if len(expanded.parts) != len(lengths) or len(meters) != len(lengths):
        raise ValueError(f"Cannot map score parts to measures: {path}")
    rows = []
    for part_number, part in enumerate(expanded.parts, start=1):
        onset = Fraction()
        for playback_number, measure in enumerate(part.getElementsByClass(stream.Measure), start=1):
            index = measure.editorial.get("exact_measure_index")
            if not isinstance(index, int) or not 0 <= index < len(lengths[part_number - 1]):
                raise ValueError(f"Cannot map repeated measure to source: {path}")
            length = lengths[part_number - 1][index]
            signature, meter_status = meters[part_number - 1][index]
            rows.append({
                **context, "part": part_number, "playback_measure": playback_number,
                "source_measure": index + 1, "measure_label": measure.measureNumberWithSuffix(),
                "onset_beats_exact": str(onset), "dur_beats_exact": str(length),
                "time_signature": signature, "meter_status": meter_status,
            })
            onset += length
    return rows


def finite_number(value: object, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid {field}: {value!r}") from error
    if not math.isfinite(result):
        raise ValueError(f"Invalid {field}: {value!r}")
    return result


def note_interval(pitch: object, start: object, end: object) -> tuple[float, float, float]:
    pitch_value = finite_number(pitch, "pitch")
    onset = finite_number(start, "note onset")
    offset = finite_number(end, "note offset")
    if not 0 <= pitch_value <= 127 or onset < 0 or offset <= onset:
        raise ValueError(f"Invalid note interval: {pitch_value}, {onset}, {offset}")
    return pitch_value, onset, offset


def singer_index(root: Path) -> dict[str, Path]:
    source = root / "source_annotations" / "singing_index.csv"
    result: dict[str, Path] = {}
    for row in read_csv(source, ",", {"wav", "source_annotation"}):
        relative = Path(row["source_annotation"])
        path = (root / relative).resolve()
        if relative.is_absolute() or root not in path.parents or not path.is_file():
            raise ValueError(f"Invalid or missing singer annotation: {row['source_annotation']}")
        if not row["wav"] or row["wav"] in result:
            raise ValueError(f"Missing or duplicate singer WAV in {source}: {row['wav']}")
        result[row["wav"]] = path
    return result


def singer_notes(row: dict[str, str], index: dict[str, Path]) -> list[dict]:
    if row["wav"] not in index:
        raise ValueError(f"Missing singer annotation for {row['wav']}")
    source = index[row["wav"]]
    with source.open(encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {source}")
    notes = []
    for word_index, word in enumerate(data):
        pitches, starts, ends = word["note"], word["note_start"], word["note_end"]
        if not all(isinstance(value, list) for value in (pitches, starts, ends)) or not (
                len(pitches) == len(starts) == len(ends)):
            raise ValueError(f"Mismatched singer note arrays in {source}, word {word_index}")
        for note_index, (pitch, start, end) in enumerate(zip(pitches, starts, ends)):
            if finite_number(pitch, "pitch") == 0:
                continue
            pitch_value, onset, offset = note_interval(pitch, start, end)
            notes.append({
                "source_annotation": str(source), "annotation_kind": "singer_json_derived",
                "source_note_id": f"{word_index}:{note_index}", "source_part": "",
                "pitch_midi": pitch_value, "onset_seconds": onset, "offset_seconds": offset,
                "onset_score_beats": "", "dur_score_beats": "",
            })
    return notes


def relative_annotation_paths(items: list[dict], root: Path) -> None:
    for item in items:
        path = Path(item["source_annotation"]).resolve()
        if root not in path.parents:
            raise ValueError(f"Annotation is outside the dataset: {path}")
        item["source_annotation"] = path.relative_to(root).as_posix()


def read_csv(path: Path, delimiter: str, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter=delimiter)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing columns in {path}")
        return list(reader)


def wind_source(row: dict[str, str], annotations: Path) -> Path:
    match = re.fullmatch(r"(.+)_(\d+)_(.+)", Path(row["wav"]).stem)
    if not match:
        raise ValueError(f"Unrecognized wind recording: {row['wav']}")
    song, number, instrument = match.groups()
    return (annotations / "01_AudioAndAnnotations" / "01_AudioAndAnnotations" /
            song / "alignments" / f"{number}_{instrument}.csv")


def wind_notes(row: dict[str, str], annotations: Path) -> list[dict]:
    source = wind_source(row, annotations)
    annotations = read_csv(source, ";", {
        "pitch", "start_sec", "end_sec", "start_quarter", "dur_quarter", "part",
    })
    notes = []
    for index, annotation in enumerate(annotations):
        pitch, onset, offset = note_interval(
            annotation["pitch"], annotation["start_sec"], annotation["end_sec"])
        score_onset = finite_number(annotation["start_quarter"], "score onset")
        score_duration = finite_number(annotation["dur_quarter"], "score duration")
        if score_onset < 0 or score_duration <= 0:
            raise ValueError(f"Invalid score timing in {source}, row {index + 2}")
        notes.append({
            "source_annotation": str(source), "annotation_kind": "wind_score_alignment",
            "source_note_id": str(index + 1), "source_part": annotation["part"],
            "pitch_midi": pitch, "onset_seconds": onset, "offset_seconds": offset,
            "onset_score_beats": annotation["start_quarter"],
            "dur_score_beats": annotation["dur_quarter"],
        })
    return notes


def check_wind_score_alignment(
        row: dict[str, str], notes: list[dict], events_by_score: dict[str, list[dict]]) -> tuple[str, str]:
    events = events_by_score.get(row["musicxml"])
    if events is None:
        return "unverified", "Normalized score events unavailable"
    if any(event.get("event_type", "note") not in ("note", "rest") for event in events):
        raise ValueError("Invalid event type in normalized score events")
    events = [event for event in events if event.get("event_type", "note") == "note"]
    if len(events) != len(notes):
        return "mismatch", f"Wind alignment has {len(notes)} notes but normalized score has {len(events)}"
    remaining = list(events)
    for note in notes:
        timing_matches = [
            event for event in remaining
            if abs(float(event["onset_beats"]) - float(note["onset_score_beats"])) <= 0.0011
            and abs(float(event["dur_beats"]) - float(note["dur_score_beats"])) <= 0.0011
        ]
        matches = [event for event in timing_matches
                   if abs(float(event["pitch_midi"]) - note["pitch_midi"]) <= 0.01]
        if len(matches) != 1:
            return "mismatch", (
                f"Wind alignment note {note['source_note_id']} has {len(matches)} matching score events "
                f"at beat {note['onset_score_beats']} and pitch {note['pitch_midi']}; "
                f"score pitches at that timing: {[event['pitch_midi'] for event in timing_matches]}"
            )
        remaining.remove(matches[0])
    return "matched", ""


def load_wind_score_events(root: Path) -> dict[str, list[dict]]:
    source = root / "wind" / "musicxml_note_events" / "note_events.csv"
    if not source.is_file():
        return {}
    events: dict[str, list[dict]] = defaultdict(list)
    for row in read_csv(source, ",", {"source_score", "onset_beats", "dur_beats", "pitch_midi"}):
        events[row["source_score"]].append(row)
    return events


def violin_sources(row: dict[str, str], downloads: Path) -> tuple[Path, Path]:
    match = re.fullmatch(r"(\d+)_VN_(dry|hall|studio)", Path(row["wav"]).stem, re.IGNORECASE)
    if not match:
        raise ValueError(f"Unrecognized violin recording: {row['wav']}")
    base = downloads / "KRAISLER" / "KRAISLER" / "annotation_csv"
    number = match.group(1)
    return base / f"{number}_notes_VN.csv", base / f"{number}_beats.csv"


def violin_notes(note_source: Path) -> list[dict]:
    notes = []
    for index, annotation in enumerate(read_csv(note_source, ",", {"midi", "onset", "offset"})):
        pitch, onset, offset = note_interval(annotation["midi"], annotation["onset"], annotation["offset"])
        notes.append({
            "source_annotation": str(note_source), "annotation_kind": "violin_note_annotation",
            "source_note_id": str(index + 1), "source_part": "violin", "pitch_midi": pitch,
            "onset_seconds": onset, "offset_seconds": offset,
            "onset_score_beats": "", "dur_score_beats": "",
        })
    return notes


def violin_beats(beat_source: Path) -> list[dict]:
    beats = []
    signature = ""
    previous = -1.0
    for annotation in read_csv(beat_source, ",", {"beat_time", "beat_type", "time_signature", "piano", "violin"}):
        seconds = finite_number(annotation["beat_time"], "beat time")
        kind = annotation["beat_type"]
        if seconds < 0 or seconds <= previous or kind not in ("b", "db"):
            raise ValueError(f"Invalid beat annotation in {beat_source}: {annotation}")
        previous = seconds
        signature = annotation["time_signature"] or signature
        beats.append({
            "source_annotation": str(beat_source), "beat_seconds": seconds,
            "is_downbeat": kind == "db", "time_signature": signature,
            "piano": annotation["piano"], "violin": annotation["violin"],
        })
    return beats


def sibling_output_folder(root: Path, folder: Path, kind: str) -> Path:
    source = (root / folder).resolve()
    if source == root:
        return root / kind
    return source.with_name(f"{source.name}_{kind}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent.parent / "Dataset")
    parser.add_argument("--output", type=Path, help="put all output in a new directory instead of sibling folders")
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    annotations = root / "source_annotations"
    output = (args.output or root / "ground_truth").resolve()
    try:
        if output.exists():
            raise FileExistsError(f"Output directory already exists: {output}")
        if not output.parent.is_dir():
            raise FileNotFoundError(f"Output parent not found: {output.parent}")
        rows = manifest_rows(root)
        if not args.output:
            destinations: dict[Path, tuple[str, Path]] = {}
            for row in rows:
                score_folder = (root / row["musicxml"]).resolve().parent.relative_to(root)
                wav_folder = (root / row["wav"]).resolve().parent.relative_to(root)
                groups = [("measures_table", score_folder), ("note_times", wav_folder)]
                if row["dataset"] == "violin":
                    groups.append(("beat_grids", wav_folder))
                for kind, folder in groups:
                    destination = sibling_output_folder(root, folder, kind)
                    if destination in destinations and destinations[destination] != (kind, folder):
                        raise ValueError(f"Conflicting ground-truth output directory: {destination}")
                    destinations[destination] = (kind, folder)
            for destination in destinations:
                if destination.exists():
                    raise FileExistsError(f"Ground-truth output directory already exists: {destination}")
        wind_events = load_wind_score_events(root)
        index = singer_index(root) if any(row["dataset"] == "singing" for row in rows) else {}
        totals: Counter = Counter()
        errors: Counter = Counter()
        score_results: dict[str, tuple[str, str]] = {}
        with tempfile.TemporaryDirectory(prefix=".ground-truth-", dir=output.parent) as temp:
            staging = Path(temp) / "output"
            staging.mkdir()
            with ExitStack() as stack:
                writers: dict[tuple[str, Path], csv.DictWriter] = {}
                staged_folders: dict[Path, Path] = {}

                def writer(kind: str, folder: Path, fields: tuple[str, ...]) -> csv.DictWriter:
                    key = (kind, folder)
                    if key not in writers:
                        if args.output:
                            table_folder = staging / kind / folder
                        else:
                            destination = sibling_output_folder(root, folder, kind)
                            table_folder = Path(temp) / f"table-{len(writers)}"
                            staged_folders[destination] = table_folder
                        target = table_folder / f"{kind}.csv"
                        target.parent.mkdir(parents=True, exist_ok=True)
                        file = stack.enter_context(target.open("w", encoding="utf-8", newline=""))
                        writers[key] = csv.DictWriter(file, fieldnames=fields)
                        writers[key].writeheader()
                    return writers[key]

                status_file = stack.enter_context((staging / "status.csv").open("w", encoding="utf-8", newline=""))
                status_writer = csv.DictWriter(status_file, fieldnames=STATUS_FIELDS)
                status_writer.writeheader()
                for number, row in enumerate(rows, start=1):
                    context = {key: row[key] for key in ("split", "dataset", "piece_id", "wav")}
                    context["source_score"] = row["musicxml"]
                    score = row["musicxml"]
                    if score not in score_results:
                        score_context = {key: context[key] for key in ("split", "dataset", "piece_id", "source_score")}
                        try:
                            measures = measure_rows(root / score, score_context)
                        except (OSError, ValueError, ET.ParseError, exceptions21.Music21Exception) as error:
                            score_results[score] = ("error", str(error))
                            errors["score"] += 1
                        else:
                            score_folder = (root / score).resolve().parent.relative_to(root)
                            writer("measures_table", score_folder, MEASURE_FIELDS).writerows(measures)
                            score_results[score] = ("available", "")
                            totals["scores_with_measures"] += 1
                    measure_status, measure_detail = score_results[score]
                    note_status = "available"
                    beat_status = "unavailable_no_annotated_beats"
                    alignment_status = "not_provided"
                    details = [measure_detail] if measure_detail else []
                    notes: list[dict] = []
                    beats: list[dict] = []
                    try:
                        if row["dataset"] == "singing":
                            notes = singer_notes(row, index)
                        elif row["dataset"] == "wind":
                            notes = wind_notes(row, annotations)
                        else:
                            note_source, _ = violin_sources(row, annotations)
                            notes = violin_notes(note_source)
                        relative_annotation_paths(notes, root)
                    except (OSError, ValueError, KeyError, TypeError, csv.Error, json.JSONDecodeError) as error:
                        note_status = "error"
                        errors[f"{row['dataset']}_annotation"] += 1
                        details.append(f"Notes: {error}")
                    if row["dataset"] == "wind":
                        if note_status == "error":
                            alignment_status = "unavailable_notes"
                        else:
                            try:
                                alignment_status, alignment_detail = check_wind_score_alignment(row, notes, wind_events)
                                if alignment_detail:
                                    details.append(alignment_detail)
                                    errors[f"wind_score_alignment_{alignment_status}"] += 1
                            except (ValueError, KeyError, TypeError) as error:
                                alignment_status = "error"
                                errors["wind_score_alignment_error"] += 1
                                details.append(f"Score alignment: {error}")
                    if row["dataset"] == "violin":
                        try:
                            _, beat_source = violin_sources(row, annotations)
                            beats = violin_beats(beat_source)
                            if not beats:
                                raise ValueError(f"No beat annotations in {beat_source}")
                            relative_annotation_paths(beats, root)
                            beat_status = "available"
                        except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
                            beat_status = "error"
                            errors["violin_beats"] += 1
                            details.append(f"Beats: {error}")
                    bounds_status = "not_checked_no_annotations"
                    if note_status == "available" or beat_status == "available":
                        try:
                            with wave.open(str(root / row["wav"]), "rb") as audio:
                                duration = audio.getnframes() / audio.getframerate()
                            out_of_bounds = []
                            if any(note["offset_seconds"] > duration + 0.001 for note in notes):
                                out_of_bounds.append("notes")
                            if any(beat["beat_seconds"] > duration + 0.001 for beat in beats):
                                out_of_bounds.append("beats")
                            bounds_status = "past_end" if out_of_bounds else "within_audio"
                            if out_of_bounds:
                                errors["annotation_past_audio_end"] += 1
                                details.append(f"{', '.join(out_of_bounds)} extend past audio duration {duration:.6f}s")
                        except (OSError, EOFError, ValueError, ZeroDivisionError, wave.Error) as error:
                            bounds_status = "error"
                            errors["audio_duration"] += 1
                            details.append(f"Audio duration: {error}")
                    folder = (root / row["wav"]).resolve().parent.relative_to(root)
                    if note_status == "available":
                        writer("note_times", folder, NOTE_FIELDS).writerows({**context, **item} for item in notes)
                        totals[f"{row['dataset']}_recordings_with_notes"] += 1
                        totals[f"{row['dataset']}_note_rows"] += len(notes)
                    if beat_status == "available":
                        writer("beat_grids", folder, BEAT_FIELDS).writerows({**context, **item} for item in beats)
                        totals[f"{row['dataset']}_recordings_with_beats"] += 1
                        totals[f"{row['dataset']}_beat_rows"] += len(beats)
                    else:
                        totals[f"{row['dataset']}_recordings_without_beats"] += 1
                    status_writer.writerow({
                        **context, "measure_status": measure_status, "note_status": note_status,
                        "beat_status": beat_status, "score_alignment_status": alignment_status,
                        "audio_bounds_status": bounds_status,
                        "details": " | ".join(details).replace(str(root) + os.sep, ""),
                    })
                    if number % 100 == 0:
                        print(f"Processed {number} of {len(rows)} recordings", flush=True)
            with (staging / "summary.json").open("w", encoding="utf-8") as file:
                json.dump({"totals": totals, "errors": errors}, file, indent=2)
                file.write("\n")
            moved: list[tuple[Path, Path]] = []
            try:
                for destination, staged in staged_folders.items():
                    if destination.exists():
                        raise FileExistsError(f"Ground-truth output directory already exists: {destination}")
                    os.rename(staged, destination)
                    moved.append((destination, staged))
                os.rename(staging, output)
            except OSError as error:
                for destination, staged in reversed(moved):
                    try:
                        os.rename(destination, staged)
                    except OSError as rollback_error:
                        raise OSError(f"Could not roll back output folder {destination}: {rollback_error}") from error
                raise
        print(f"Status and summary: {output}")
        if not args.output:
            print("Tables were written to sibling folders beside their source folders.")
        print(f"Recordings: {len(rows)}; annotation/score errors: {sum(errors.values())}")
        print("Beat grids without direct beat annotations are marked unavailable in status.csv.")
        return 1 if errors else 0
    except (OSError, ValueError, csv.Error) as error:
        print(f"Ground-truth generation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
