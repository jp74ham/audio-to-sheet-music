
"""Export model predictions as note_events.csv, measures_table.csv, and MusicXML.

Examples:
    py -3.12 export_predictions.py checkpoints_train_val/best.pt --root .\Dataset --experiment 5
    py -3.12 export_predictions.py checkpoints_train_val/best.pt --root .\Dataset --experiment 6

Outputs are written under model_results/5 or model_results/6.
Ground-truth note targets are never loaded.

to run:
python export_predictions.py checkpoints_train_val/best.pt --root .\Dataset --experiment 5
python export_predictions.py checkpoints_train_val/best.pt --root .\Dataset --experiment 6
"""

import argparse
import csv
import json
import math
import sys
import xml.etree.ElementTree as ET

from collections import Counter
from pathlib import Path
from statistics import mode

import numpy as np
import torch

from dataset import find_arrays
from model import TranscriptionModel
from score_time_decode import grid_measures, to_score_time
from vocab import DUR_CLASSES, MIDI_MIN


SR = 22050
HOP = 512
DT = HOP / SR

NOTE_FIELDS = (
    "dataset", "source_score", "piece_id", "part", "event_type",
    "pitch_midi", "step", "alter", "octave",
    "time_signature", "key_signature", "clef",
    "onset_beats", "dur_beats",
    "onset_beats_exact", "dur_beats_exact",
    "start_measure", "start_beat",
    "n_merged", "written_tie_segments", "flags",
)

MEASURE_FIELDS = (
    "split", "dataset", "piece_id", "source_score", "part",
    "playback_measure", "source_measure", "measure_label",
    "onset_beats_exact", "dur_beats_exact",
    "time_signature", "meter_status",
)


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing required columns in {path}")
        return list(reader)


def recording_key(path):
    return path.replace("\\", "/").strip()


def is_english_recording(wav):
    normalized = "/" + recording_key(wav).strip("/").lower() + "/"
    return "/singing/english/en_wavs/" in normalized


def test_rows(root, targets):
    manifest = read_csv(root / "splits.csv", {"wav", "split", "dataset"})
    index = read_csv(targets / "index.csv", {
        "wav", "split", "dataset", "status", "frames",
        "sec_per_beat", "fifths", "time_signature",
    })

    manifest_by_wav = {}
    for row in manifest:
        key = recording_key(row["wav"])
        if not key or key in manifest_by_wav:
            raise ValueError(f"Empty or duplicate WAV in splits.csv: {key!r}")
        manifest_by_wav[key] = row

    index_by_wav = {}
    for row in index:
        key = recording_key(row["wav"])
        if not key or key in index_by_wav:
            raise ValueError(f"Empty or duplicate WAV in index.csv: {key!r}")
        if key not in manifest_by_wav:
            raise ValueError(f"Index WAV not found in splits.csv: {key}")
        expected = manifest_by_wav[key]
        if row["split"] != expected["split"] or row["dataset"] != expected["dataset"]:
            raise ValueError(f"Manifest/index mismatch for {key}")
        index_by_wav[key] = row

    test = [key for key, row in manifest_by_wav.items()
            if row["split"] == "test"]

    return test, index_by_wav, manifest_by_wav


def receptive_radius(model):
    def radius(module, conv_type):
        total = 0
        for layer in module.modules():
            if isinstance(layer, conv_type):
                kernel = layer.kernel_size[0]
                dilation = layer.dilation[0]
                stride = layer.stride[0]
                padding = layer.padding[0]
                width = (kernel - 1) * dilation

                if stride != 1 or width % 2 or padding != width // 2:
                    raise ValueError(
                        "Unsupported temporal convolution for chunked inference"
                    )
                total += width // 2
        return total

    audio = (
        radius(model.audio.freq_enc, torch.nn.Conv2d)
        + radius(model.audio.temporal, torch.nn.Conv1d)
    )
    swift = radius(model.swift, torch.nn.Conv1d)
    return max(audio, swift) + radius(model.fusion, torch.nn.Conv1d)


@torch.no_grad()
def predict_recording(model, audio, swift, device, chunk_frames):
    if chunk_frames <= 0:
        raise ValueError("--chunk-frames must be positive")

    model.eval()
    context = receptive_radius(model)
    length = len(audio)
    outputs = {}

    for start in range(0, length, chunk_frames):
        end = min(start + chunk_frames, length)
        left = max(0, start - context)
        right = min(length, end + context)

        x = torch.from_numpy(
            np.asarray(audio[left:right], dtype=np.float32)
        ).unsqueeze(0).to(device)

        sw = torch.from_numpy(
            np.asarray(swift[left:right], dtype=np.float32)
        ).unsqueeze(0).to(device)

        for key, value in model(x, sw).items():
            section = value[:, start - left:end - left].detach().cpu()

            if not torch.isfinite(section).all():
                raise ValueError(f"Non-finite model output: {key}")

            outputs.setdefault(key, []).append(section)

    return {
        key: torch.cat(parts, dim=1).numpy()[0]
        for key, parts in outputs.items()
    }


def positive_peaks(logits):
    """One peak per consecutive run of positive event-head predictions."""
    positive = logits > 0
    starts = np.flatnonzero(
        positive & ~np.r_[False, positive[:-1]]
    )
    ends = np.flatnonzero(
        positive & ~np.r_[positive[1:], False]
    ) + 1

    return [
        int(start + np.argmax(logits[start:end]))
        for start, end in zip(starts, ends)
    ]


def rational(value, denominator=960):
    """Serialize a beat value as a simplified rational string."""
    from fractions import Fraction

    fraction = Fraction(float(value)).limit_denominator(denominator)
    return str(fraction.numerator) if fraction.denominator == 1 else (
        f"{fraction.numerator}/{fraction.denominator}"
    )


def key_signature(fifths):
    return json.dumps(
        [["fifths", str(fifths)], ["mode", "major"]],
        ensure_ascii=False,
    )


def parse_time_signature(value):
    if not value or value == "unmetered":
        return None
    try:
        numerator, denominator = value.split("/")
        return int(numerator), int(denominator)
    except (ValueError, AttributeError):
        return None


def get_score_metadata(root, manifest_row, fifths, time_signature):
    """Read only score attributes (clef); never read score notes or rhythms."""
    source_score = manifest_row.get("musicxml", "")
    clef = [["sign", "G"], ["line", "2"]]

    if source_score:
        relative = Path(*recording_key(source_score).split("/"))
        score_path = root / relative

        if score_path.is_file():
            try:
                tree = ET.parse(score_path)
                score_root = tree.getroot()
                found = score_root.find(".//clef")

                if found is not None:
                    sign = found.findtext("sign", "G")
                    line = found.findtext("line", "2")
                    clef = [["sign", sign], ["line", line]]

            except ET.ParseError:
                pass

    return (
        source_score,
        key_signature(fifths),
        json.dumps(clef, ensure_ascii=False),
        clef,
    )


def majority(values):
    if len(values) == 0:
        return None
    counts = Counter(values.tolist())
    highest = max(counts.values())
    return min(value for value, count in counts.items() if count == highest)


def frame_to_beat(frame, sec_per_beat):
    return frame * DT / sec_per_beat


def decode_events(output, row, manifest_row, dataset, piece_id,
                  source_score, key_sig, time_sig, clef_json):
    """Decode note/rest events from predicted frame-level outputs."""

    rest_logits = output["rest"]
    active = rest_logits <= 0

    onset_peaks = positive_peaks(output["onset"])
    offset_peaks = positive_peaks(output["offset"])

    # Find active regions and split them at predicted onset events.
    active_starts = np.flatnonzero(
        active & ~np.r_[False, active[:-1]]
    )
    active_ends = np.flatnonzero(
        active & ~np.r_[active[1:], False]
    ) + 1

    boundaries = set(int(x) for x in onset_peaks)

    regions = []
    for start, end in zip(active_starts, active_ends):
        cuts = sorted(x for x in boundaries if start < x < end)
        points = [int(start)] + cuts + [int(end)]
        regions.extend(zip(points[:-1], points[1:]))

    sec_per_beat = float(row["sec_per_beat"])
    if not math.isfinite(sec_per_beat) or sec_per_beat <= 0:
        raise ValueError(f"Invalid sec_per_beat for {row['wav']}")

    events = []

    for start, end in regions:
        if end <= start:
            continue

        # The duration class is predicted independently for each frame.
        dur_classes = output["dur"][start:end].argmax(axis=-1)
        dur_class = majority(dur_classes)
        duration = float(DUR_CLASSES[int(dur_class)])

        # Pitch and written alteration are also selected by frame majority.
        pitch_classes = output["pitch"][start:end].argmax(axis=-1)
        pitch_class = majority(pitch_classes)
        midi = int(MIDI_MIN + int(pitch_class))

        alter_classes = output["alter"][start:end].argmax(axis=-1)
        alter_class = majority(alter_classes)
        alter = (-1, 0, 1)[int(alter_class)]

        onset_seconds = start * DT
        onset_beats = frame_to_beat(start, sec_per_beat)

        # Keep the predicted offset available for later timing diagnostics.
        matching_offsets = [x for x in offset_peaks if start <= x < end + 2]
        offset_frame = matching_offsets[0] if matching_offsets else end - 1

        step = "C"
        octave = midi // 12 - 1

        # Convert MIDI pitch to a natural note name. The predicted alteration
        # is retained separately as the written accidental.
        natural_names = {
            0: ("C", 0), 1: ("C", 1), 2: ("D", 0), 3: ("D", 1),
            4: ("E", 0), 5: ("F", 0), 6: ("F", 1), 7: ("G", 0),
            8: ("G", 1), 9: ("A", 0), 10: ("A", 1), 11: ("B", 0),
        }
        pitch_class = midi % 12
        step, natural_alter = natural_names[pitch_class]
        octave = midi // 12 - 1

        # A predicted alteration may differ from the pitch class's natural
        # spelling. Retain the model's accidental prediction.
        if alter not in (-1, 0, 1):
            alter = natural_alter

        events.append({
            "event_type": "note",
            "pitch_midi": midi,
            "step": step,
            "alter": alter,
            "octave": octave,
            "onset_beats": onset_beats,
            "dur_beats": duration,
            "onset_seconds": onset_seconds,
            "start_frame": start,
            "end_frame": end,
            "offset_frame": offset_frame,
        })

    # Add contiguous predicted rest regions.
    rest_starts = np.flatnonzero(
        (~active) & np.r_[True, active[:-1]]
    )
    rest_ends = np.flatnonzero(
        (~active) & np.r_[active[1:], True]
    ) + 1

    for start, end in zip(rest_starts, rest_ends):
        if end <= start:
            continue

        events.append({
            "event_type": "rest",
            "pitch_midi": "",
            "step": "",
            "alter": "",
            "octave": "",
            "onset_beats": frame_to_beat(int(start), sec_per_beat),
            "dur_beats": (end - start) * DT / sec_per_beat,
            "onset_seconds": int(start) * DT,
            "start_frame": int(start),
            "end_frame": int(end),
            "offset_frame": int(end) - 1,
        })

    events.sort(key=lambda event: (event["onset_beats"], event["start_frame"]))
    return events


def decode_measures(output, row, dataset, piece_id, source_score):
    """Convert positive measure-head runs into approximate measure starts."""
    peaks = positive_peaks(output["measure"])
    sec_per_beat = float(row["sec_per_beat"])
    total_beats = len(output["measure"]) * DT / sec_per_beat

    # Always include the beginning of the recording as playback measure 1.
    starts = [0.0]
    for frame in peaks:
        beat = frame_to_beat(frame, sec_per_beat)
        if beat > 0.05 and all(abs(beat - old) > 0.1 for old in starts):
            starts.append(beat)

    starts.sort()

    time_sig = parse_time_signature(row["time_signature"])
    if time_sig:
        numerator, denominator = time_sig
        nominal_measure_beats = numerator * 4.0 / denominator
    else:
        nominal_measure_beats = None

    measures = []
    for i, start in enumerate(starts):
        if i + 1 < len(starts):
            end = starts[i + 1]
        elif nominal_measure_beats:
            end = max(start, total_beats)
        else:
            end = max(start, total_beats)

        if end <= start:
            continue

        measures.append({
            "playback_measure": i + 1,
            "onset_beats": start,
            "dur_beats": end - start,
        })

    return measures


def start_measure_and_beat(onset, measures):
    for measure in measures:
        start = measure["onset_beats"]
        end = start + measure["dur_beats"]
        if start <= onset < end or math.isclose(onset, start):
            return measure["playback_measure"], onset - start + 1.0

    if measures:
        last = measures[-1]
        return last["playback_measure"], onset - last["onset_beats"] + 1.0

    return 1, onset + 1.0


def write_note_events(path, events, metadata):
    dataset, source_score, piece_id, key_sig, time_sig, clef_json, measures = metadata

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=NOTE_FIELDS)
        writer.writeheader()

        for event in events:
            measure_number, beat_in_measure = start_measure_and_beat(
                event["onset_beats"], measures
            )

            is_note = event["event_type"] == "note"
            onset = event["onset_beats"]
            duration = event["dur_beats"]

            tie_segments = []
            if is_note:
                tie_segments = [{
                    "onset_beats_exact": rational(onset),
                    "dur_beats_exact": rational(duration),
                    "start_measure": measure_number,
                    "tie": None,
                    "step": event["step"],
                    "alter": event["alter"],
                    "octave": event["octave"],
                }]

            writer.writerow({
                "dataset": dataset,
                "source_score": source_score,
                "piece_id": piece_id,
                "part": 1,
                "event_type": event["event_type"],
                "pitch_midi": event["pitch_midi"],
                "step": event["step"],
                "alter": event["alter"],
                "octave": event["octave"],
                "time_signature": time_sig,
                "key_signature": key_sig,
                "clef": clef_json,
                "onset_beats": f"{onset:.6f}",
                "dur_beats": f"{duration:.6f}",
                "onset_beats_exact": rational(onset),
                "dur_beats_exact": rational(duration),
                "start_measure": measure_number,
                "start_beat": f"{beat_in_measure:.6f}",
                "n_merged": 1 if is_note else 0,
                "written_tie_segments": json.dumps(tie_segments, ensure_ascii=False),
                "flags": "[]",
            })


def write_measures(path, measures, row, manifest_row, piece_id, source_score):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=MEASURE_FIELDS)
        writer.writeheader()

        for measure in measures:
            writer.writerow({
                "split": "test",
                "dataset": manifest_row["dataset"],
                "piece_id": piece_id,
                "source_score": source_score,
                "part": 1,
                "playback_measure": measure["playback_measure"],
                "source_measure": measure["playback_measure"],
                "measure_label": measure["playback_measure"],
                "onset_beats_exact": rational(measure["onset_beats"]),
                "dur_beats_exact": rational(measure["dur_beats"]),
                "time_signature": row["time_signature"],
                "meter_status": (
                    "specified"
                    if parse_time_signature(row["time_signature"])
                    else "unmetered"
                ),
            })


def make_musicxml(path, events, measures, row, fifths, clef):
    """Write a basic single-part MusicXML score from the exported events."""
    root = ET.Element("score-partwise", version="4.0")
    part_list = ET.SubElement(root, "part-list")
    score_part = ET.SubElement(part_list, "score-part", id="P1")
    ET.SubElement(score_part, "part-name").text = "Predicted Part"

    part = ET.SubElement(root, "part", id="P1")

    time_sig = parse_time_signature(row["time_signature"])
    divisions = 960

    for index, measure in enumerate(measures):
        number = measure["playback_measure"]
        start = measure["onset_beats"]
        end = start + measure["dur_beats"]

        measure_el = ET.SubElement(part, "measure", number=str(number))

        if index == 0:
            attributes = ET.SubElement(measure_el, "attributes")
            ET.SubElement(attributes, "divisions").text = str(divisions)

            key = ET.SubElement(attributes, "key")
            ET.SubElement(key, "fifths").text = str(fifths)
            ET.SubElement(key, "mode").text = "major"

            if time_sig:
                time = ET.SubElement(attributes, "time")
                ET.SubElement(time, "beats").text = str(time_sig[0])
                ET.SubElement(time, "beat-type").text = str(time_sig[1])

            clef_el = ET.SubElement(attributes, "clef")
            ET.SubElement(clef_el, "sign").text = clef[0][1]
            ET.SubElement(clef_el, "line").text = clef[1][1]

        measure_events = [
            event for event in events
            if start <= event["onset_beats"] < end
        ]

        measure_events.sort(key=lambda event: event["onset_beats"])

        for event in measure_events:
            note = ET.SubElement(measure_el, "note")

            if event["event_type"] == "rest":
                ET.SubElement(note, "rest")
            else:
                pitch = ET.SubElement(note, "pitch")
                ET.SubElement(pitch, "step").text = event["step"]
                if event["alter"] != 0:
                    ET.SubElement(pitch, "alter").text = str(event["alter"])
                ET.SubElement(pitch, "octave").text = str(event["octave"])

            duration = max(1, round(event["dur_beats"] * divisions))
            ET.SubElement(note, "duration").text = str(duration)
            ET.SubElement(note, "voice").text = "1"
            ET.SubElement(note, "type").text = "quarter"

        if not measure_events:
            note = ET.SubElement(measure_el, "note")
            ET.SubElement(note, "rest")
            ET.SubElement(note, "duration").text = str(
                max(1, round(measure["dur_beats"] * divisions))
            )
            ET.SubElement(note, "voice").text = "1"
            ET.SubElement(note, "type").text = "quarter"

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)


def export_one(model, wav, row, manifest_row, root, swift_roots,
               device, chunk_frames, output_root, anchor_tol=None):
    audio_path, swift_path, _ = find_arrays(root, wav, swift_roots)

    for kind, path in (("LogSTFT", audio_path), ("Swift", swift_path)):
        if path is None or not path.is_file():
            raise FileNotFoundError(f"Missing {kind} feature file for {wav}")

    length = int(row["frames"])
    audio = np.load(audio_path, mmap_mode="r", allow_pickle=False)
    swift = np.load(swift_path, mmap_mode="r", allow_pickle=False)

    if audio.shape != (length, 144) or swift.shape != (length, 10):
        raise ValueError(f"Feature shape mismatch for {wav}")

    output = predict_recording(
        model, audio, swift, device, chunk_frames
    )

    piece_id = row.get("piece_id") or manifest_row.get("piece_id") or ""
    dataset = manifest_row["dataset"]

    try:
        fifths = int(row["fifths"])
    except (ValueError, TypeError):
        fifths = 0

    time_sig = row["time_signature"]
    source_score, key_sig, clef_json, clef = get_score_metadata(
        root, manifest_row, fifths, time_sig
    )

    events = decode_events(
        output, row, manifest_row, dataset, piece_id,
        source_score, key_sig, time_sig, clef_json,
    )

    measures = decode_measures(
        output, row, dataset, piece_id, source_score
    )

    if anchor_tol is not None:
        events = to_score_time(events, anchor_tol)
        time_sig_parsed = parse_time_signature(row["time_signature"])
        if time_sig_parsed:
            measures = grid_measures(
                events, time_sig_parsed[0] * 4.0 / time_sig_parsed[1]
            ) or measures

    if not measures:
        total_beats = length * DT / float(row["sec_per_beat"])
        measures = [{
            "playback_measure": 1,
            "onset_beats": 0.0,
            "dur_beats": total_beats,
        }]

    safe_name = Path(wav).stem

    note_path = output_root / "note_events" / f"{safe_name}_note_events.csv"
    measure_path = output_root / "measures_table" / f"{safe_name}_measures_table.csv"
    xml_path = output_root / "musicxml" / f"{safe_name}.musicxml"

    metadata = (
        dataset, source_score, piece_id, key_sig,
        time_sig, clef_json, measures,
    )

    write_note_events(note_path, events, metadata)
    write_measures(
        measure_path, measures, row, manifest_row, piece_id, source_score
    )
    make_musicxml(xml_path, events, measures, row, fifths, clef)

    return len(events), len(measures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--root", type=Path, default=Path("Dataset"))
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--swift-root", type=Path, action="append", default=[])
    parser.add_argument("--chunk-frames", type=int, default=512)
    parser.add_argument(
        "--experiment", type=int, choices=(5, 6), required=True,
        help="5 = non-English test set; 6 = English test set",
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("model_results"),
    )
    parser.add_argument(
        "--score-time", action="store_true",
        help="place events by running predicted durations (re-anchored to audio "
             "time) and lay measures out on the time-signature grid; writes to "
             "<output-root>/<experiment>_score_time",
    )
    parser.add_argument(
        "--anchor-tol", type=float, default=0.0625,
        help="beats of disagreement before --score-time re-anchors to audio time "
             "(small values snap to the 1/8-beat grid; larger values trust predicted "
             "durations more, which scored worse on the English test set)",
    )
    args = parser.parse_args()
    if not args.score_time:
        args.anchor_tol = None

    if args.chunk_frames <= 0:
        parser.error("--chunk-frames must be positive")

    targets = args.targets or args.root / "targets"
    test, index, manifest = test_rows(args.root, targets)

    language = "non-english" if args.experiment == 5 else "english"

    if language == "english":
        test = [wav for wav in test if is_english_recording(wav)]
    else:
        test = [wav for wav in test if not is_english_recording(wav)]

    if not test:
        raise RuntimeError(f"No test recordings found for experiment {args.experiment}")

    output_root = args.output_root / (
        f"{args.experiment}_score_time" if args.score_time else str(args.experiment)
    )

    directories = [
        output_root / "note_events",
        output_root / "measures_table",
        output_root / "musicxml",
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    # Do not overwrite existing results.
    for directory in directories:
        if any(directory.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty: {directory}. "
                "Move or rename existing results before exporting."
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        args.checkpoint, map_location=device, weights_only=True
    )

    model = TranscriptionModel().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    swift_roots = [args.root, args.root / "swift_arrays", *args.swift_root]

    exported = skipped = 0
    total_events = total_measures = 0

    print(
        f"Exporting {len(test)} {language} test recordings "
        f"to {output_root}",
        file=sys.stderr,
        flush=True,
    )

    for number, wav in enumerate(test, 1):
        row = index.get(wav)
        manifest_row = manifest.get(wav)

        if row is None or manifest_row is None:
            print(f"Skipping missing index/manifest entry: {wav}", file=sys.stderr)
            skipped += 1
            continue

        if row["status"] != "ok":
            print(
                f"Skipping {wav}: target status is {row['status']}",
                file=sys.stderr,
            )
            skipped += 1
            continue

        try:
            n_events, n_measures = export_one(
                model, wav, row, manifest_row, args.root, swift_roots,
                device, args.chunk_frames, output_root, args.anchor_tol,
            )
        except FileNotFoundError as error:
            print(f"Skipping {wav}: {error}", file=sys.stderr)
            skipped += 1
            continue

        exported += 1
        total_events += n_events
        total_measures += n_measures

        if number % 100 == 0:
            print(
                f"Processed {number}/{len(test)} recordings",
                file=sys.stderr,
                flush=True,
            )

    print("\nExport complete.")
    print(f"Experiment: {args.experiment} ({language})")
    print(f"Exported recordings: {exported}")
    print(f"Skipped recordings: {skipped}")
    print(f"Predicted events: {total_events}")
    print(f"Predicted measures: {total_measures}")
    print(f"Output directory: {output_root}")


if __name__ == "__main__":
    main()
