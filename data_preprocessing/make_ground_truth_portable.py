"""Copy source annotations into the dataset and update existing provenance paths."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import uuid

if __package__:
    from .create_ground_truth import LANGUAGE_FOLDERS, manifest_rows, sibling_output_folder, violin_sources, wind_source
else:
    from create_ground_truth import LANGUAGE_FOLDERS, manifest_rows, sibling_output_folder, violin_sources, wind_source


def digest(path: Path) -> bytes:
    result = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            result.update(chunk)
    return result.digest()


def migrate(root: Path, downloads: Path) -> tuple[int, int, Path]:
    root = root.resolve()
    downloads = downloads.resolve()
    destination = root / "source_annotations"
    if destination.exists():
        raise FileExistsError(f"Annotation directory already exists: {destination}")
    rows = manifest_rows(root)
    wanted = {Path(row["wav"]).name.casefold() for row in rows if row["dataset"] == "singing"}
    matches: dict[str, list[Path]] = {}
    for language, folder in LANGUAGE_FOLDERS.items():
        base = downloads / folder / language
        if not base.is_dir():
            continue
        for wav in base.rglob("*.wav"):
            key = wav.name.casefold()
            if key in wanted:
                matches.setdefault(key, []).append(wav)

    note_sources: dict[str, Path] = {}
    beat_sources: dict[str, Path] = {}
    csv_paths: set[Path] = set()
    for row in rows:
        wav = row["wav"]
        if row["dataset"] == "singing":
            found = matches.get(Path(wav).name.casefold(), [])
            if len(found) != 1:
                raise ValueError(f"Expected one original singer WAV, found {len(found)}: {wav}")
            note_sources[wav] = found[0].parent / f"{found[0].stem.split('_', 1)[0]}.json"
        elif row["dataset"] == "violin":
            note_sources[wav], beat_sources[wav] = violin_sources(row, downloads)
        else:
            note_sources[wav] = wind_source(row, downloads)
        folder = (root / wav).resolve().parent.relative_to(root)
        csv_paths.add(sibling_output_folder(root, folder, "note_times") / "note_times.csv")
        if row["dataset"] == "violin":
            csv_paths.add(sibling_output_folder(root, folder, "beat_grids") / "beat_grids.csv")

    def portable(source: Path) -> str:
        source = source.resolve()
        if downloads not in source.parents or not source.is_file():
            raise ValueError(f"Invalid or missing annotation under {downloads}: {source}")
        return (Path("source_annotations") / source.relative_to(downloads)).as_posix()

    sources = {path.resolve() for path in (*note_sources.values(), *beat_sources.values())}
    for source in sources:
        portable(source)
    backup = root.parent / f".ground-truth-source-path-backup-{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory(prefix=".portable-annotations-", dir=root) as temporary:
        temp = Path(temporary)
        staged_annotations = temp / "source_annotations"
        staged_annotations.mkdir()
        staged_csvs: dict[Path, Path] = {}
        for number, path in enumerate(sorted(csv_paths)):
            staged = temp / f"table-{number}.csv"
            expected = beat_sources if path.name == "beat_grids.csv" else note_sources
            with path.open(encoding="utf-8-sig", newline="") as source_file, \
                    staged.open("w", encoding="utf-8", newline="") as target_file:
                reader = csv.DictReader(source_file)
                if not reader.fieldnames or not {"wav", "source_annotation"}.issubset(reader.fieldnames):
                    raise ValueError(f"Missing provenance columns in {path}")
                writer = csv.DictWriter(target_file, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    wav = row["wav"]
                    if wav not in expected or Path(row["source_annotation"]).resolve() != expected[wav].resolve():
                        raise ValueError(f"Unexpected annotation reference in {path} for {wav}")
                    row["source_annotation"] = portable(expected[wav])
                    writer.writerow(row)
            staged_csvs[path] = staged

        with (staged_annotations / "singing_index.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=("wav", "source_annotation"))
            writer.writeheader()
            for row in rows:
                if row["dataset"] == "singing":
                    writer.writerow({"wav": row["wav"], "source_annotation": portable(note_sources[row["wav"]])})

        for number, source in enumerate(sorted(sources), start=1):
            target = staged_annotations / source.relative_to(downloads)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            if digest(source) != digest(target):
                raise OSError(f"Annotation copy verification failed: {source}")
            if number % 1000 == 0:
                print(f"Copied and verified {number} of {len(sources)} annotations", flush=True)

        saved: list[tuple[Path, Path]] = []
        published: list[tuple[Path, Path]] = []
        annotations_published = False
        try:
            os.rename(staged_annotations, destination)
            annotations_published = True
            for path, staged in staged_csvs.items():
                saved_file = backup / path.relative_to(root)
                saved_file.parent.mkdir(parents=True, exist_ok=True)
                os.rename(path, saved_file)
                saved.append((path, saved_file))
                os.rename(staged, path)
                published.append((path, staged))
        except OSError as error:
            try:
                for path, staged in reversed(published):
                    os.rename(path, staged)
                for path, saved_file in reversed(saved):
                    os.rename(saved_file, path)
                if annotations_published:
                    os.rename(destination, staged_annotations)
            except OSError as rollback_error:
                raise OSError(f"Rollback failed; inspect backup at {backup}: {rollback_error}") from error
            raise
    return len(sources), len(staged_csvs), backup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent.parent / "Dataset")
    parser.add_argument("--downloads-root", type=Path, default=Path.home() / "Downloads")
    args = parser.parse_args()
    try:
        sources, tables, backup = migrate(args.dataset_root, args.downloads_root)
    except (OSError, ValueError, csv.Error) as error:
        print(f"Migration failed: {error}", file=sys.stderr)
        return 1
    print(f"Copied {sources} verified source annotations and updated {tables} tables.")
    print(f"Original tables backed up to: {backup}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
