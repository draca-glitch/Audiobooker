"""Book assembler: merge per-chapter M4B files into a single book-length M4B with chapter markers.

Takes a YAML manifest listing chapters in order with their titles, probes
each file for duration, generates ffmpeg chapter metadata, and concatenates
everything into one M4B with chapter markers that audiobook players
(Apple Books, Prologue, Smart Audiobook Player, etc.) can navigate.

No re-encoding: the chapters are already AAC, so the assembler just remuxes
them into a single container with -c:a copy. Fast even for long books.

Usage:
    audiobooker-assemble book.yaml --output my-book.m4b

Manifest format (book.yaml):
    title: "My Book Title"
    author: "Author Name"
    chapters:
      - title: "Prologue"
        file: out/abc123.m4b
      - title: "Chapter 1"
        file: out/def456.m4b
      - title: "Chapter 2"
        file: out/ghi789.m4b

Optional keys: series, series_index, cover (image path, embedded as the
cover), narrator, comment. The EPUB ingest writes all of them but narrator.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


class AssembleError(RuntimeError):
    """The book could not be assembled (missing file, ffmpeg failure)."""


def probe_duration_ms(file_path: str, ffprobe: str = "ffprobe") -> int:
    """Get the duration of an audio file in milliseconds using ffprobe."""
    result = subprocess.run(
        [
            ffprobe, "-v", "quiet",
            "-show_entries", "format=duration",
            "-of", "json",
            file_path,
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        raise AssembleError(f"ffprobe failed on {file_path}: {result.stderr}")
    data = json.loads(result.stdout)
    duration_s = float(data["format"]["duration"])
    return int(duration_s * 1000)


def _esc(value: object) -> str:
    """Escape a value for an FFMETADATA1 file."""
    out = str(value)
    for ch in ("\\", "=", ";", "#"):
        out = out.replace(ch, "\\" + ch)
    return out.replace("\n", "\\\n")


def build_metadata(
    chapters: list[dict],
    book_title: str | None = None,
    author: str | None = None,
    *,
    series: str | None = None,
    series_index: str | None = None,
    narrator: str | None = None,
    comment: str | None = None,
) -> str:
    """Build an FFMETADATA1 string with chapter markers and optional book metadata.

    The series goes into `grouping` as "Series #N", the form audiobook
    libraries read from an M4B; the MP4 container has no series tag of its
    own. The narrator goes into `composer`, the usual place for it.
    """
    lines = [";FFMETADATA1"]

    if book_title:
        lines.append(f"title={_esc(book_title)}")
    if author:
        lines.append(f"artist={_esc(author)}")
        lines.append(f"album={_esc(book_title or 'Audiobook')}")
        lines.append(f"album_artist={_esc(author)}")
    lines.append("genre=Audiobook")
    if series:
        grouping = f"{series} #{series_index}" if series_index else str(series)
        lines.append(f"grouping={_esc(grouping)}")
    if narrator:
        lines.append(f"composer={_esc(narrator)}")
    if comment:
        lines.append(f"comment={_esc(comment)}")
    lines.append("")

    cursor_ms = 0
    for ch in chapters:
        duration_ms = ch["duration_ms"]
        lines.append("[CHAPTER]")
        lines.append("TIMEBASE=1/1000")
        lines.append(f"START={cursor_ms}")
        lines.append(f"END={cursor_ms + duration_ms}")
        lines.append(f"title={_esc(ch['title'])}")
        lines.append("")
        cursor_ms += duration_ms

    return "\n".join(lines)


def assemble_book(
    manifest_path: str,
    output_path: str,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    only: list[int] | None = None,
) -> None:
    """Assemble per-chapter audio files into a single M4B with chapter markers.

    only: 1-based chapter numbers to include (a sample of the book). Raises
    AssembleError on a missing file or an ffmpeg failure.
    """
    manifest = Path(manifest_path)
    if not manifest.is_file():
        raise AssembleError(f"manifest not found: {manifest}")

    with manifest.open(encoding="utf-8") as f:
        book = yaml.safe_load(f) or {}

    book_title = book.get("title")
    author = book.get("author")
    chapters = book.get("chapters", []) or []
    if only:
        chapters = [ch for n, ch in enumerate(chapters, 1) if n in set(only)]

    if not chapters:
        raise AssembleError("manifest has no chapters listed")

    # Resolve file paths relative to the manifest's directory
    manifest_dir = manifest.parent
    for ch in chapters:
        ch_path = Path(ch["file"])
        if not ch_path.is_absolute():
            ch_path = manifest_dir / ch_path
        ch["resolved_path"] = str(ch_path.resolve())
        if not ch_path.is_file():
            raise AssembleError(f"chapter file not found: {ch_path}")

    cover = book.get("cover")
    cover_path = None
    if cover:
        cover_path = Path(cover)
        if not cover_path.is_absolute():
            cover_path = manifest_dir / cover_path
        if not cover_path.is_file():
            print(f"WARNING: cover not found, leaving it out: {cover_path}", file=sys.stderr)
            cover_path = None
        else:
            with cover_path.open("rb") as cf:
                magic = cf.read(8)
            if not (magic.startswith(b"\xff\xd8\xff") or magic.startswith(b"\x89PNG\r\n\x1a\n")):
                print(f"WARNING: cover is neither JPEG nor PNG, leaving it out: {cover_path}",
                      file=sys.stderr)
                cover_path = None

    # Probe durations
    total_duration_ms = 0
    for i, ch in enumerate(chapters):
        print(f"  [{i+1}/{len(chapters)}] Probing {ch['title']}...")
        ch["duration_ms"] = probe_duration_ms(ch["resolved_path"], ffprobe=ffprobe)
        total_duration_ms += ch["duration_ms"]
        minutes = ch["duration_ms"] / 60000
        print(f"           {minutes:.1f} min")

    total_minutes = total_duration_ms / 60000
    print(f"\nTotal: {len(chapters)} chapters, {total_minutes:.1f} min")

    # Write ffmpeg concat file list
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False,
                                     encoding="utf-8") as f:
        concat_path = f.name
        for ch in chapters:
            escaped = ch["resolved_path"].replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    # Write ffmpeg metadata file
    metadata_str = build_metadata(
        chapters, book_title=book_title, author=author,
        series=book.get("series"),
        series_index=str(book["series_index"]) if book.get("series_index") is not None else None,
        narrator=book.get("narrator"), comment=book.get("comment"),
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False,
                                     encoding="utf-8") as f:
        metadata_path = f.name
        f.write(metadata_str)

    def _command(with_cover: bool) -> list[str]:
        cmd = [
            ffmpeg, "-y",
            "-f", "concat", "-safe", "0", "-i", concat_path,
            "-i", metadata_path,
        ]
        if with_cover:
            cmd += ["-i", str(cover_path)]
        cmd += ["-map", "0:a", "-map_metadata", "1", "-map_chapters", "1", "-c:a", "copy"]
        if with_cover:
            cmd += ["-map", "2:v", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
        return cmd + ["-movflags", "+faststart", "-f", "ipod", part_path]

    # Written beside the output and moved into place when whole, so a failed
    # run never replaces a finished book with half of one.
    out = Path(output_path)
    part_path = str(out.with_name(out.stem + ".part" + out.suffix))

    # Assemble: concat + chapter markers, no re-encoding (copy codec).
    # Wrap in try/finally so temp files are always cleaned up, even if
    # ffmpeg itself crashes or the process is killed mid-run.
    print(f"Assembling {output_path}...")
    try:
        result = subprocess.run(_command(bool(cover_path)), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode != 0 and cover_path:
            # An image ffmpeg cannot read must not cost the whole book.
            print(f"WARNING: could not embed the cover {cover_path}, assembling without it",
                  file=sys.stderr)
            cover_path = None
            result = subprocess.run(_command(False), capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode == 0:
            os.replace(part_path, output_path)
    finally:
        for tmp in (concat_path, metadata_path, part_path):
            try:
                os.unlink(tmp)
            except OSError:
                pass

    if result.returncode != 0:
        raise AssembleError(f"ffmpeg assemble failed: {result.stderr[-2000:]}")

    size_mb = Path(output_path).stat().st_size / (1024 * 1024)
    print(f"\nDone: {output_path} ({size_mb:.1f} MB, {total_minutes:.1f} min, {len(chapters)} chapters)")
    if book_title:
        print(f"  Title:  {book_title}")
    if author:
        print(f"  Author: {author}")
    print("  Format: M4B with chapter markers" + (", cover embedded" if cover_path else ""))


def main():
    parser = argparse.ArgumentParser(
        description="Assemble per-chapter audio files into a single M4B audiobook with chapter markers",
    )
    parser.add_argument("manifest", help="Path to book manifest YAML (lists chapters in order with titles)")
    parser.add_argument("--output", required=True, help="Output M4B path")
    parser.add_argument("--ffmpeg", default=os.environ.get("AUDIOBOOKER_FFMPEG") or "ffmpeg",
                        help="Path of the ffmpeg binary")
    parser.add_argument("--ffprobe", default=os.environ.get("AUDIOBOOKER_FFPROBE") or "ffprobe",
                        help="Path of the ffprobe binary")
    args = parser.parse_args()

    try:
        from audiobooker.config import find_program
        assemble_book(args.manifest, args.output, ffmpeg=find_program(args.ffmpeg),
                      ffprobe=find_program(args.ffprobe))
    except AssembleError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
