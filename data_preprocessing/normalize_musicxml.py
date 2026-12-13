"""Convert scores into sounding-note events without rewriting MusicXML.

The event table represents tied notes as one event, including across barlines.
Grace notes and ornament markings are recorded in a separate change log (JSON), and
per-dataset counts summarize the affected notes.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from dataclasses import dataclass, field
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET

from music21 import chord, converter, exceptions21, expressions, note, stream


EVENT_FIELDS = (
    "dataset", "source_score", "piece_id", "part", "event_type", "pitch_midi",
    "step", "alter", "octave", "time_signature", "key_signature", "clef",
    "onset_beats", "dur_beats", "onset_beats_exact", "dur_beats_exact",
    "start_measure", "start_beat",
    "n_merged", "written_tie_segments", "flags",
)
COUNT_FIELDS = (
    "scores", "written_note_heads", "grace_notes", "ornamented_notes",
    "tie_chains", "tied_notes_merged", "unmatched_tie_notes",
    "missing_beats", "sounding_note_events",
)


@dataclass(frozen=True)
class ScoreInput:
    dataset: str
    piece_id: str
    path: Path
    source_score: str


@dataclass
class Segment:
    part: int
    voice: str
    pitch_midi: float
    onset: Fraction
    duration: Fraction
    measure: str
    beat: float | None
    tie_type: str | None
    step: str
    alter: str
    octave: str
    time_signature: str
    key_signature: str
    clef: str
    flags: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class SourceTiming:
    onset: Fraction
    duration: Fraction
    is_grace: bool
    is_rest: bool
    step: str
    alter: str
    octave: str
    time_signature: str
    key_signature: str
    clef: str


def notation_attribute(element: ET.Element) -> str:
    if element.tag == "time":
        if element.find("senza-misura") is not None:
            return "unmetered"
        beats = [child.text for child in element.findall("beats")]
        types = [child.text for child in element.findall("beat-type")]
        if not beats or len(beats) != len(types) or any(not value for value in beats + types):
            raise ValueError("Unsupported MusicXML time signature")
        return "+".join(f"{n}/{d}" for n, d in zip(beats, types))
    return json.dumps([[child.tag, child.text or ""] for child in element], ensure_ascii=False)


def parse_exact_score(path: Path) -> tuple[stream.Score, list[list[Fraction]], dict[str, SourceTiming]]:
    root = ET.parse(path).getroot()
    if root.tag != "score-partwise":
        raise ValueError(f"Expected a partwise MusicXML score: {path}")

    marker = f"__exact_timing_{uuid.uuid4().hex}_"
    timings: dict[str, SourceTiming] = {}
    lengths: list[list[Fraction]] = []
    for xml_part in root.findall("part"):
        divisions: Fraction | None = None
        part_lengths: list[Fraction] = []
        notation: dict[str, dict[str, str]] = {"time": {}, "key": {}, "clef": {}}
        for xml_measure in xml_part.findall("measure"):
            cursor = Fraction()
            maximum = Fraction()
            previous_onset = Fraction()
            measure_items: list[tuple[Fraction, int, int, str, str, str]] = []
            raw_timings: dict[str, tuple[Fraction, Fraction, bool, bool, str, str, str, str]] = {}
            for order, element in enumerate(xml_measure):
                if element.tag == "attributes":
                    text = element.findtext("divisions")
                    if text is not None:
                        divisions = Fraction(text)
                        if divisions <= 0:
                            raise ValueError(f"Invalid MusicXML divisions in {path}")
                    for child in element:
                        if child.tag in notation:
                            staff = child.get("number", "1" if child.tag == "clef" else "*")
                            measure_items.append((cursor, 0, order, child.tag, staff, notation_attribute(child)))
                elif element.tag in ("note", "backup", "forward"):
                    grace = element.tag == "note" and element.find("grace") is not None
                    duration_text = element.findtext("duration")
                    if duration_text is None:
                        if not grace:
                            raise ValueError(f"Missing MusicXML duration in {path}")
                        duration = Fraction()
                    else:
                        if divisions is None:
                            raise ValueError(f"Missing MusicXML divisions in {path}")
                        duration = Fraction(duration_text) / divisions
                        if duration <= 0 and not grace:
                            raise ValueError(f"Nonpositive MusicXML duration in {path}")
                    if element.tag == "backup":
                        cursor -= duration
                        if cursor < 0:
                            raise ValueError(f"MusicXML backup precedes the measure in {path}")
                    elif element.tag == "forward":
                        cursor += duration
                        maximum = max(maximum, cursor)
                    else:
                        is_chord = element.find("chord") is not None
                        onset = previous_onset if is_chord else cursor
                        if not is_chord:
                            previous_onset = onset
                            cursor += duration
                        maximum = max(maximum, onset + duration, cursor)
                        key = f"{marker}{len(timings) + len(raw_timings)}"
                        is_rest = element.find("rest") is not None
                        raw_timings[key] = (
                            onset, duration, grace, is_rest,
                            element.findtext("pitch/step", ""),
                            element.findtext("pitch/alter", "0") if not is_rest else "",
                            element.findtext("pitch/octave", ""),
                            element.findtext("staff", "1"),
                        )
                        measure_items.append((onset, 1, order, key, "", ""))
                        lyric = ET.SubElement(element, "lyric", {"number": "999999"})
                        ET.SubElement(lyric, "text").text = key
                    # Preserve tiny source values in the side table, but give
                    # music21 a nonzero placeholder while it parses the score.
                    if duration_text is not None and duration > 0 and float(duration) < 1 / 131070:
                        assert divisions is not None
                        placeholder = (2 * divisions.numerator + 65535 * divisions.denominator - 1) // (
                            65535 * divisions.denominator)
                        duration_element = element.find("duration")
                        assert duration_element is not None
                        duration_element.text = str(placeholder)
            for _, kind, _, value, staff, text in sorted(measure_items, key=lambda item: item[:3]):
                if kind == 0:
                    if staff == "*":
                        notation[value].clear()
                    notation[value][staff] = text
                else:
                    key = value
                    onset, duration, grace, is_rest, step, alter, octave, staff = raw_timings[key]
                    def current(name: str) -> str:
                        return notation[name].get(staff, notation[name].get("*", ""))
                    timings[key] = SourceTiming(
                        onset, duration, grace, is_rest, step, alter, octave,
                        current("time"), current("key"), current("clef"),
                    )
            part_lengths.append(maximum)
        lengths.append(part_lengths)

    parsed = converter.parseData(ET.tostring(root, encoding="unicode"), format="musicxml")
    if not isinstance(parsed, stream.Score) or len(parsed.parts) != len(lengths):
        raise ValueError(f"Cannot map MusicXML parts to parsed score: {path}")
    found: set[str] = set()
    for part, part_lengths in zip(parsed.parts, lengths):
        measures = list(part.getElementsByClass(stream.Measure))
        if len(measures) != len(part_lengths):
            raise ValueError(f"Cannot map MusicXML measures to parsed score: {path}")
        for index, measure in enumerate(measures):
            measure.editorial["exact_measure_index"] = index
            if not part_lengths[index]:
                part_lengths[index] = fraction(measure.duration.quarterLength)
            for element in measure.recurse().notesAndRests:
                keys = [lyric.text for lyric in element.lyrics
                        if lyric.text is not None and lyric.text.startswith(marker)]
                if not keys and isinstance(element, note.Rest):
                    continue
                members = element.notes if isinstance(element, chord.Chord) else (element,)
                if len(keys) != len(members) or any(key not in timings or key in found for key in keys):
                    raise ValueError(f"Cannot map MusicXML note timing to parsed score: {path}")
                found.update(keys)
                element.editorial["exact_timing_keys"] = keys
                element.lyrics = [lyric for lyric in element.lyrics if lyric.text not in keys]
                if keys and not timings[keys[0]].is_grace:
                    element.duration.quarterLength = timings[keys[0]].duration
    if found != timings.keys():
        raise ValueError(f"MusicXML notes were lost while parsing: {path}")
    return parsed, lengths, timings


def fraction(value: int | float | Fraction) -> Fraction:
    # Rational beat values make tie-contiguity and duration checks reliable.
    if isinstance(value, Fraction):
        return value
    result = Fraction(value).limit_denominator(1_000_000)
    if not math.isclose(float(result), float(value), rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"Cannot represent beat position or duration accurately: {value}")
    return result


def score_inputs(root: Path, manifest: Path) -> list[ScoreInput]:
    # Several recordings can share one score; normalize that score only once.
    scores: dict[Path, ScoreInput] = {}
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"dataset", "piece_id", "musicxml"}.issubset(reader.fieldnames):
            raise ValueError(f"Missing required columns in {manifest}")
        for row in reader:
            relative = Path(row["musicxml"])
            path = (root / relative).resolve()
            if relative.is_absolute() or root not in path.parents:
                raise ValueError(f"Score path must be inside the dataset: {relative}")
            if not path.is_file():
                raise FileNotFoundError(f"MusicXML file not found: {path}")
            if not row["dataset"] or not row["piece_id"]:
                raise ValueError(f"Missing dataset or piece ID for {relative}")
            item = ScoreInput(row["dataset"], row["piece_id"], path, str(relative))
            if path in scores and scores[path] != item:
                raise ValueError(f"Conflicting manifest entries for {relative}")
            scores[path] = item
    if not scores:
        raise ValueError(f"No scores found in {manifest}")
    return list(scores.values())


def voice_name(element: note.GeneralNote, part: stream.Part) -> str:
    # Keep simultaneous voices separate when matching tie continuations.
    site = element.activeSite
    while isinstance(site, stream.Stream) and site is not part:
        if isinstance(site, stream.Voice):
            return str(site.id)
        site = site.activeSite
    return "default"


def segment_details(segment: Segment) -> dict:
    return {
        "part": segment.part,
        "voice": segment.voice,
        "pitch_midi": segment.pitch_midi,
        "onset_beats": float(segment.onset),
        "dur_beats": float(segment.duration),
        "onset_beats_exact": str(segment.onset),
        "dur_beats_exact": str(segment.duration),
        "start_measure": segment.measure,
        "start_beat": segment.beat,
        "tie": segment.tie_type,
    }


def normalize_score(item: ScoreInput) -> tuple[list[dict], list[dict], Counter]:
    parsed, measure_lengths, timings = parse_exact_score(item.path)
    # Expand the playback order before finding ties and use sounding pitches
    # so transposing instruments can be compared on the same pitch scale.
    expanded = parsed.expandRepeats()
    sounding = expanded.toSoundingPitch(inPlace=False)
    ornaments: dict[int, list[str]] = {}
    # Some ornaments span notes rather than appearing in a note's expressions.
    for marking in sounding.spannerBundle:
        if isinstance(marking, (expressions.TrillExtension, expressions.TremoloSpanner,
                                expressions.ArpeggioMarkSpanner)):
            for element in marking.getSpannedElements():
                ornaments.setdefault(id(element), []).append(type(marking).__name__)

    segments: list[Segment] = []
    rest_events: list[dict] = []
    changes: list[dict] = []
    counts = Counter({name: 0 for name in COUNT_FIELDS})
    context = {"dataset": item.dataset, "piece_id": item.piece_id, "source_score": item.source_score}

    def elements_with_measure_offsets(part: stream.Part, lengths: list[Fraction]):
        offset = Fraction()
        for measure in part.getElementsByClass(stream.Measure):
            index = measure.editorial.get("exact_measure_index")
            if not isinstance(index, int) or not 0 <= index < len(lengths):
                raise ValueError(f"Cannot map repeated measure to source in {item.path}")
            for element in measure.recurse().notesAndRests:
                if "exact_timing_keys" not in element.editorial:
                    if isinstance(element, note.Rest):
                        continue
                    raise ValueError(f"Cannot map note to source timing in {item.path}")
                yield element, measure, offset
            offset += lengths[index]

    for part_index, part in enumerate(sounding.parts, start=1):
        if part.atSoundingPitch is not True:
            raise ValueError(f"Cannot determine sounding pitch for part {part_index} in {item.path}")
        for element, measure, measure_offset in elements_with_measure_offsets(part, measure_lengths[part_index - 1]):
            keys = element.editorial.get("exact_timing_keys")
            if not isinstance(keys, list) or any(key not in timings for key in keys):
                raise ValueError(f"Cannot map repeated event to source timing in {item.path}")
            measure_name = measure.measureNumberWithSuffix()
            beat_value = float(element.beat)
            beat = beat_value if math.isfinite(beat_value) else None
            if isinstance(element, note.Rest):
                if len(keys) != 1 or not timings[keys[0]].is_rest:
                    raise ValueError(f"Cannot map rest to source timing in {item.path}")
                timing = timings[keys[0]]
                onset = measure_offset + timing.onset
                rest_events.append({
                    **context, "part": part_index, "event_type": "rest", "pitch_midi": "",
                    "step": "", "alter": "", "octave": "",
                    "time_signature": timing.time_signature, "key_signature": timing.key_signature,
                    "clef": timing.clef, "onset_beats": float(onset),
                    "dur_beats": float(timing.duration), "onset_beats_exact": str(onset),
                    "dur_beats_exact": str(timing.duration), "start_measure": measure_name,
                    "start_beat": beat, "n_merged": 0, "written_tie_segments": "", "flags": "[]",
                })
                continue
            # Represent each chord pitch separately so its ties can be tracked.
            if isinstance(element, chord.Chord):
                members = element.notes
                chord_flag = {"chord"}
            elif isinstance(element, note.Note):
                members = (element,)
                chord_flag = set()
            else:
                raise ValueError(f"Unsupported unpitched note in part {part_index} of {item.path}")

            voice = voice_name(element, part)
            if not isinstance(keys, list) or len(keys) != len(members) or any(key not in timings for key in keys):
                raise ValueError(f"Cannot map repeated note to source timing in {item.path}")
            if beat is None:
                changes.append({**context, "type": "missing_beat", "part": part_index,
                                "onset_beats": float(measure_offset + timings[keys[0]].onset),
                                "start_measure": measure_name})
                counts["missing_beats"] += 1

            for member, key in zip(members, keys):
                timing = timings[key]
                onset = measure_offset + timing.onset
                duration = timing.duration
                marks = list(element.expressions)
                if member is not element:
                    marks.extend(member.expressions)
                mark_names = sorted({
                    *[type(mark).__name__ for mark in marks
                      if isinstance(mark, (expressions.Ornament, expressions.ArpeggioMark))],
                    *ornaments.get(id(element), []),
                    *ornaments.get(id(member), []),
                })
                flags = set(chord_flag)
                if mark_names:
                    flags.add("ornament")
                pitch = float(member.pitch.ps)
                if not pitch.is_integer():
                    flags.add("microtonal")
                tie_type = member.tie.type if member.tie is not None else None
                segment = Segment(part_index, voice, pitch, onset, duration, measure_name, beat, tie_type,
                                  timing.step, timing.alter, timing.octave, timing.time_signature,
                                  timing.key_signature, timing.clef, flags)
                counts["written_note_heads"] += 1
                # Set grace notes aside in the log; keep ornamented main notes.
                if timing.is_grace:
                    counts["grace_notes"] += 1
                    changes.append({**context, "type": "grace_note", **segment_details(segment),
                                    "ornaments": mark_names})
                    continue
                if duration <= 0:
                    raise ValueError(f"Non-grace note has nonpositive duration in {item.path}: {segment_details(segment)}")
                if mark_names:
                    counts["ornamented_notes"] += 1
                    changes.append({**context, "type": "ornament", **segment_details(segment),
                                    "ornaments": mark_names})
                segments.append(segment)

    segments.sort(key=lambda segment: (segment.part, segment.onset, segment.voice, segment.pitch_midi))
    # A pending chain is scoped to one part, voice and sounding pitch.
    pending: dict[tuple[int, str, float], list[Segment]] = {}
    events: list[dict] = []
    emitted_duration = Fraction()

    def emit(chain: list[Segment], *, unmatched: bool = False) -> None:
        nonlocal emitted_duration
        first = chain[0]
        flags = set().union(*(segment.flags for segment in chain))
        if unmatched:
            flags.add("unmatched_tie")
        duration = sum((segment.duration for segment in chain), Fraction())
        emitted_duration += duration
        events.append({
            **context,
            "part": first.part,
            "event_type": "note",
            "pitch_midi": first.pitch_midi,
            "step": first.step, "alter": first.alter, "octave": first.octave,
            "time_signature": first.time_signature, "key_signature": first.key_signature, "clef": first.clef,
            "onset_beats": float(first.onset),
            "dur_beats": float(duration),
            "onset_beats_exact": str(first.onset),
            "dur_beats_exact": str(duration),
            "start_measure": first.measure,
            "start_beat": first.beat,
            "n_merged": len(chain),
            "written_tie_segments": json.dumps([
                {"onset_beats_exact": str(segment.onset), "dur_beats_exact": str(segment.duration),
                 "start_measure": segment.measure, "tie": segment.tie_type,
                 "step": segment.step, "alter": segment.alter, "octave": segment.octave}
                for segment in chain
            ]),
            "flags": json.dumps(sorted(flags)),
        })

    def report_unmatched(chain: list[Segment], reason: str) -> None:
        # Preserve unresolved notes as separate events instead of guessing ties.
        counts["unmatched_tie_notes"] += len(chain)
        changes.append({**context, "type": "unmatched_tie", "reason": reason,
                        "notes": [segment_details(segment) for segment in chain]})
        for segment in chain:
            emit([segment], unmatched=True)

    for segment in segments:
        key = (segment.part, segment.voice, segment.pitch_midi)
        chain = pending.get(key)
        if chain and segment.onset != chain[-1].onset + chain[-1].duration:
            report_unmatched(chain, "Tie continuation is not contiguous")
            del pending[key]
            chain = None
        if segment.tie_type == "start":
            if chain:
                report_unmatched(chain, "Another tie started before the previous tie stopped")
            pending[key] = [segment]
        elif segment.tie_type in ("continue", "stop"):
            if not chain:
                report_unmatched([segment], "Tie continuation or stop has no matching start")
            else:
                chain.append(segment)
                if segment.tie_type == "stop":
                    emit(chain)
                    counts["tie_chains"] += 1
                    counts["tied_notes_merged"] += len(chain)
                    changes.append({**context, "type": "tie_merge",
                                    "notes": [segment_details(note_segment) for note_segment in chain]})
                    del pending[key]
        else:
            if chain:
                report_unmatched(chain, "Tie start has no matching stop")
                del pending[key]
            if segment.tie_type is not None:
                report_unmatched([segment], f"Unsupported tie type: {segment.tie_type}")
            else:
                emit([segment])

    for chain in pending.values():
        report_unmatched(chain, "Tie start has no matching stop")

    # Merging may reduce event count, but must not change total note duration.
    before_duration = sum((segment.duration for segment in segments), Fraction())
    if before_duration != emitted_duration:
        raise ValueError(f"Total sounding duration changed while merging ties in {item.path}")
    counts["sounding_note_events"] = len(events)
    events.extend(rest_events)
    events.sort(key=lambda event: (event["part"], Fraction(event["onset_beats_exact"]),
                                   event["event_type"], event["pitch_midi"]))
    counts["scores"] = 1
    return events, changes, counts


def publish_replacements(
        root: Path, output: Path, staging: Path, staged_folders: dict[Path, Path]) -> Path | None:
    files = [
        (staged / "note_events.csv", folder / "note_events.csv",
         Path("dataset") / folder.relative_to(root) / "note_events.csv")
        for folder, staged in sorted(staged_folders.items())
    ]
    files.extend([
        (staging / name, output / name, Path("metadata") / name)
        for name in ("normalization_log.jsonl", "summary.json")
    ])
    for _, destination, _ in files:
        if destination.exists() and not destination.is_file():
            raise ValueError(f"Output path is not a file: {destination}")
        if destination.parent.exists() and not destination.parent.is_dir():
            raise ValueError(f"Output folder is not a directory: {destination.parent}")

    backup = output.parent / f".note-events-backup-{uuid.uuid4().hex}"
    saved: list[tuple[Path, Path]] = []
    published: list[tuple[Path, Path]] = []
    created_folders: list[Path] = []
    try:
        for staged, destination, backup_relative in files:
            if not destination.parent.exists():
                destination.parent.mkdir()
                created_folders.append(destination.parent)
            if destination.exists():
                saved_file = backup / backup_relative
                saved_file.parent.mkdir(parents=True, exist_ok=True)
                os.rename(destination, saved_file)
                saved.append((destination, saved_file))
            os.rename(staged, destination)
            published.append((destination, staged))
    except OSError as error:
        try:
            for destination, staged in reversed(published):
                os.rename(destination, staged)
            for destination, saved_file in reversed(saved):
                os.rename(saved_file, destination)
            for folder in reversed(created_folders):
                folder.rmdir()
        except OSError as rollback_error:
            raise OSError(f"Could not roll back outputs; inspect backup at {backup}: {rollback_error}") from error
        raise
    return backup if saved else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert MusicXML scores to normalized sounding-note events.")
    parser.add_argument(
        "dataset_root", nargs="?", type=Path,
        default=Path(__file__).resolve().parent.parent / "Dataset",
        help="dataset containing splits.csv",
    )
    parser.add_argument("--score", type=Path, help="normalize one score instead of the dataset manifest")
    parser.add_argument("--piece-id", help="piece ID for --score (default: score filename)")
    parser.add_argument("--output", type=Path, help="place all output in a new directory outside the dataset")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace default dataset tables after backing up existing files")
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    output = (args.output or root.parent / "normalized_note_events").resolve()
    try:
        if args.piece_id and not args.score:
            raise ValueError("--piece-id requires --score")
        if args.overwrite and (args.score or args.output):
            raise ValueError("--overwrite is only supported for the complete dataset with default output")
        if output == root or root in output.parents:
            raise ValueError("Output must be outside the dataset directory")
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"Output directory already exists: {output}")
        if not output.parent.is_dir():
            raise FileNotFoundError(f"Output parent directory not found: {output.parent}")
        if args.score:
            path = args.score.resolve()
            if not path.is_file():
                raise FileNotFoundError(f"MusicXML file not found: {path}")
            inputs = [ScoreInput("custom", args.piece_id or path.stem, path, str(path))]
        else:
            inputs = score_inputs(root, root / "splits.csv")

        def event_folder(item: ScoreInput) -> Path:
            if args.output:
                relative = Path("custom") if args.score else Path(item.source_score).parent
                return output / relative
            if root in item.path.parents:
                if item.path.parent == root:
                    return root / "note_events"
                return item.path.parent.with_name(item.path.parent.name + "_note_events")
            return output / "custom"

        folders = {event_folder(item) for item in inputs}
        for folder in folders:
            if folder.exists() and not args.overwrite:
                raise FileExistsError(f"Event output directory already exists: {folder}")

        # Stage all results outside the dataset before publishing any output.
        with tempfile.TemporaryDirectory(prefix=".note-events-", dir=output.parent) as temp:
            staging = Path(temp) / "metadata"
            staging.mkdir()
            staged_folders = {folder: Path(temp) / f"events-{index}"
                              for index, folder in enumerate(sorted(folders))}
            totals: dict[str, Counter] = {}
            with ExitStack() as stack:
                log_file = stack.enter_context(
                    (staging / "normalization_log.jsonl").open("w", encoding="utf-8", newline="\n"))
                writers: dict[Path, csv.DictWriter] = {}
                for index, item in enumerate(inputs, start=1):
                    try:
                        events, changes, counts = normalize_score(item)
                    except (OSError, ValueError, ET.ParseError, exceptions21.Music21Exception) as error:
                        raise ValueError(f"{item.path}: {error}") from error
                    folder = event_folder(item)
                    if folder not in writers:
                        target = staged_folders[folder] / "note_events.csv"
                        target.parent.mkdir(parents=True, exist_ok=True)
                        events_file = stack.enter_context(target.open("w", encoding="utf-8", newline=""))
                        writers[folder] = csv.DictWriter(events_file, fieldnames=EVENT_FIELDS)
                        writers[folder].writeheader()
                    writer = writers[folder]
                    writer.writerows(events)
                    for change in changes:
                        log_file.write(json.dumps(change, ensure_ascii=False) + "\n")
                    totals.setdefault(item.dataset, Counter()).update(counts)
                    if index % 100 == 0:
                        print(f"Processed {index} of {len(inputs)} scores", flush=True)
            with (staging / "summary.json").open("w", encoding="utf-8") as file:
                json.dump(totals, file, ensure_ascii=False, indent=2)
                file.write("\n")
            if args.overwrite:
                backup = publish_replacements(root, output, staging, staged_folders)
                if backup is not None:
                    print(f"Previous output backed up to: {backup}")
            else:
                moved: list[tuple[Path, Path]] = []
                try:
                    for folder, staged in staged_folders.items():
                        if output in folder.parents:
                            destination = staging / folder.relative_to(output)
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            os.rename(staged, destination)
                        else:
                            if folder.exists():
                                raise FileExistsError(f"Event output directory already exists: {folder}")
                            os.rename(staged, folder)
                            moved.append((folder, staged))
                    os.rename(staging, output)
                except OSError as error:
                    for folder, staged in reversed(moved):
                        try:
                            os.rename(folder, staged)
                        except OSError as rollback_error:
                            raise OSError(f"Could not roll back event folder {folder}: {rollback_error}") from error
                    raise
        for dataset, counts in sorted(totals.items()):
            print(f"{dataset}: {counts['scores']} scores, {counts['grace_notes']} grace notes, "
                  f"{counts['ornamented_notes']} ornamented notes, {counts['tie_chains']} merged tie chains "
                  f"({counts['tied_notes_merged']} written notes), {counts['unmatched_tie_notes']} unmatched tie notes")
        print(f"Log and summary: {output}")
    except (OSError, ValueError, UnicodeError, csv.Error, ET.ParseError, exceptions21.Music21Exception) as error:
        print(f"Normalization failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
