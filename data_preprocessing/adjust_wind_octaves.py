import argparse
import csv
import os
from pathlib import Path
import re
import sys
import tempfile
import xml.etree.ElementTree as ET


PITCH_BLOCK = re.compile(r"(<pitch>)(.*?)(</pitch>)", re.DOTALL)
OCTAVE = re.compile(r"(<octave>\s*)([0-9]+)(\s*</octave>)")
ADJUSTMENTS = {
    "Octave higher than notated": 1,
    "Octave lower than notated": -1,
}


def adjust_score(data: bytes, shift: int, path: Path) -> bytes:
    text = data.decode("utf-8")
    root = ET.fromstring(text)
    if root.tag != "score-partwise":
        raise ValueError(f"Unsupported MusicXML root in {path}")
    for tag in ("transpose", "octave-shift", "clef-octave-change", "unpitched"):
        if root.findall(f".//{tag}"):
            raise ValueError(f"Unsupported {tag} in {path}")
    pitches = root.findall(".//note/pitch")
    if not pitches or len(root.findall(".//pitch")) != len(pitches):
        raise ValueError(f"Unsupported or missing pitch elements in {path}")

    def replace_pitch(match: re.Match[str]) -> str:
        body = match.group(2)
        octaves = list(OCTAVE.finditer(body))
        if len(octaves) != 1:
            raise ValueError(f"Expected one octave per pitch in {path}")
        octave = int(octaves[0].group(2)) + shift
        if not 0 <= octave <= 9:
            raise ValueError(f"Adjusted octave out of range in {path}: {octave}")
        body = OCTAVE.sub(lambda m: f"{m.group(1)}{octave}{m.group(3)}", body)
        return match.group(1) + body + match.group(3)

    adjusted, count = PITCH_BLOCK.subn(replace_pitch, text)
    if count != len(pitches):
        raise ValueError(f"Could not safely adjust all pitches in {path}")
    ET.fromstring(adjusted)
    return adjusted.encode("utf-8")


def adjust_dataset(root: Path) -> int:
    root = root.resolve()
    wind = root / "wind"
    metadata = wind / "metadata_tracks_with_comments.csv"
    manifest = root / "splits.csv"
    original_dir = wind / "musicxml_original"
    if original_dir.exists():
        raise FileExistsError(f"Original-score directory already exists: {original_dir}")

    with metadata.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"song_id", "path_audio", "comments"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing required columns in {metadata}")
        metadata_rows = list(reader)
    if not metadata_rows:
        raise ValueError(f"No adjustments in {metadata}")

    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not {"dataset", "wav", "musicxml", "metadata"}.issubset(reader.fieldnames):
            raise ValueError(f"Missing required columns in {manifest}")
        fields = reader.fieldnames
        rows = list(reader)

    by_wav: dict[Path, list[dict[str, str]]] = {}
    for row in rows:
        if row["dataset"] == "wind":
            by_wav.setdefault(Path(row["wav"]), []).append(row)

    changes: list[tuple[Path, Path, bytes]] = []
    seen = set()
    for row in metadata_rows:
        song_id, audio_name, comment = row["song_id"], row["path_audio"], row["comments"]
        if (not song_id or any(char in song_id for char in "\\/") or
                not audio_name or any(char in audio_name for char in "\\/") or
                Path(audio_name).suffix.lower() != ".wav"):
            raise ValueError(f"Invalid metadata recording name: {song_id!r}, {audio_name!r}")
        if comment not in ADJUSTMENTS:
            raise ValueError(f"Unrecognized octave comment for {song_id}: {comment!r}")
        stem = f"{song_id}_{Path(audio_name).stem}"
        if stem in seen:
            raise ValueError(f"Duplicate metadata recording: {stem}")
        seen.add(stem)
        wav = Path("wind") / "wav" / f"{stem}.wav"
        score = Path("wind") / "musicxml" / f"{stem}.musicxml"
        adjusted_score = Path("wind") / "musicxml" / f"{stem}_adjusted.musicxml"
        matches = by_wav.get(wav, [])
        if len(matches) != 1 or Path(matches[0]["musicxml"]) != score:
            raise ValueError(f"Expected exactly one matching manifest row for {wav}")
        if not (root / wav).is_file():
            raise FileNotFoundError(f"Missing recording: {root / wav}")
        if (root / adjusted_score).exists():
            raise FileExistsError(f"Adjusted score already exists: {root / adjusted_score}")
        original = (root / score).read_bytes()
        adjusted = adjust_score(original, ADJUSTMENTS[comment], root / score)
        changes.append((root / score, root / adjusted_score, adjusted))
        matches[0]["musicxml"] = str(adjusted_score)

    with tempfile.TemporaryDirectory(prefix=".octave-adjust-", dir=wind) as temporary:
        staging = Path(temporary)
        for _, adjusted_score, adjusted in changes:
            (staging / adjusted_score.name).write_bytes(adjusted)
        staged_manifest = staging / "splits.csv"
        with staged_manifest.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        original_dir.mkdir()
        for score, _, _ in changes:
            os.rename(score, original_dir / score.name)
        for _, adjusted_score, _ in changes:
            os.rename(staging / adjusted_score.name, adjusted_score)
        os.replace(staged_manifest, manifest)
    return len(changes)


def main() -> int:
    parser = argparse.ArgumentParser(description="Adjust wind scores using octave comments in metadata.")
    parser.add_argument("dataset_root", nargs="?", type=Path, default=Path(__file__).resolve().parent.parent / "Dataset")
    args = parser.parse_args()
    try:
        count = adjust_dataset(args.dataset_root)
    except (OSError, ValueError, UnicodeError, ET.ParseError, csv.Error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Created {count} adjusted scores in {args.dataset_root / 'wind' / 'musicxml'}.")
    print(f"Original scores are preserved in {args.dataset_root / 'wind' / 'musicxml_original'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
