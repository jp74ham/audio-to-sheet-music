"""Download the MusicXML folders of the Hugging Face dataset and turn them into PDFs.

    python convert_dataset.py                       # everything
    python convert_dataset.py --limit-per-folder 5  # quick sample (5 per folder)
    python convert_dataset.py --source my_copy/     # skip the download, use a local copy

Keep this file next to musicxml_to_pdf.py.

WHAT IT DOES
------------
1. Downloads ONLY files that sit inside a folder whose name contains
   "musicxml" (singing/Chinese/ZH_musicxml, violin/musicxml, wind/musicxml,
   ...). The audio files are not downloaded.
2. Converts every .musicxml / .xml / .mxl file in those folders to a PDF.
3. Writes the PDFs to pdfs/, keeping the same folder layout:
       pdfs/singing/Chinese/ZH_musicxml/song.pdf

The dataset is private, so log in once first:
    pip install huggingface_hub
    make a READ token on huggingface
    python -c "from huggingface_hub import login; login()"
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

from musicxml_to_pdf import convert

REPO_ID = "JessAndJovana/audio-to-sheetmusic-dataset"
EXTS = {".musicxml", ".xml", ".mxl"}


def download(repo_id, local_dir, token):
    from huggingface_hub import snapshot_download
    # "*musicxml*/*" matches any file inside a folder with "musicxml" in its
    # name, at any depth.
    return Path(snapshot_download(
        repo_id, repo_type="dataset", local_dir=local_dir, token=token,
        allow_patterns=["*musicxml*/*"]))


def find_scores(root):
    """Score files that live in a folder with 'musicxml' in its name."""
    out = []
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and p.suffix.lower() in EXTS:
            folders = p.relative_to(root).parts[:-1]
            if any("musicxml" in part.lower() for part in folders):
                out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=REPO_ID)
    ap.add_argument("--source", help="folder with an existing copy (skips the download)")
    ap.add_argument("--download-dir", default="dataset_musicxml")
    ap.add_argument("-o", "--output", default="pdfs")
    ap.add_argument("--token", help="Hugging Face token (default: saved login or HF_TOKEN)")
    ap.add_argument("--limit-per-folder", type=int, default=0,
                    help="convert only the first N files of each folder (0 = all)")
    ap.add_argument("--engine", choices=["auto", "verovio", "builtin"], default="auto")
    ap.add_argument("--overwrite", action="store_true",
                    help="redo PDFs that already exist (default: skip them)")
    a = ap.parse_args()

    root = Path(a.source) if a.source else download(a.repo, a.download_dir, a.token)
    scores = find_scores(root)
    if not scores:
        sys.exit(f"No MusicXML files found under {root}")

    if a.limit_per_folder:
        seen = defaultdict(int)
        kept = []
        for p in scores:
            seen[p.parent] += 1
            if seen[p.parent] <= a.limit_per_folder:
                kept.append(p)
        scores = kept

    out_root = Path(a.output)
    failed = []
    for i, src in enumerate(scores, 1):
        rel = src.relative_to(root)
        dst = out_root / rel.with_suffix(".pdf")
        if dst.exists() and not a.overwrite:
            print(f"[{i}/{len(scores)}] skip (exists) {rel}")
            continue
        try:
            used = convert(src, dst, a.engine)
            print(f"[{i}/{len(scores)}] {rel} [{used}]")
        except Exception as e:                       # keep going on a bad file
            print(f"[{i}/{len(scores)}] FAILED {rel}: {e}", file=sys.stderr)
            failed.append((rel, str(e)))

    print(f"\nDone: {len(scores) - len(failed)} converted, {len(failed)} failed. "
          f"PDFs are in {out_root}/")
    if failed:
        log = out_root / "failed.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("\n".join(f"{r}\t{e}" for r, e in failed), encoding="utf-8")
        print(f"Failures listed in {log}")


if __name__ == "__main__":
    main()