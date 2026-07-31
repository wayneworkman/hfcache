"""Command-line interface for hfcache."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub.errors import HFValidationError
from huggingface_hub.utils import validate_repo_id

from . import __version__
from .cache import blob_bytes, find_snapshot, free_bytes, list_cache
from .config import config_warnings, resolve_cache
from .download import (
    HfcacheError,
    detect_repo_type,
    download,
    repo_metadata,
)

COMMANDS = {"get", "path", "ls"}

# Flags that must reach the top-level parser instead of being rewritten
# into an implicit `get`.
TOP_LEVEL_FLAGS = {"-h", "--help", "--version"}

# Matched case-insensitively against the start of the input; must be
# lowercase here. Repo ids themselves stay case-sensitive.
URL_PREFIXES = (
    "https://www.huggingface.co/",
    "http://www.huggingface.co/",
    "https://huggingface.co/",
    "http://huggingface.co/",
    "https://hf.co/",
    "http://hf.co/",
    "www.huggingface.co/",
    "huggingface.co/",
    "hf.co/",
    "hf://",  # fsspec-style URI: hf://datasets/org/name
)

# Path segments that follow a repo id in huggingface.co browser URLs,
# e.g. .../Qwen/Qwen3.6-27B/tree/main or .../gpt2/blob/main/README.md.
URL_PATH_MARKERS = {
    "tree",
    "blob",
    "resolve",
    "commit",
    "commits",
    "discussions",
    "settings",
    "files",
}


def normalize_repo_id(raw: str) -> "tuple[str, str | None]":
    """Accept whatever was copied from the Hub: a repo id or a full URL.

    Returns (repo_id, repo_type_hint) — the hint is "dataset" when the input
    was a huggingface.co/datasets/... URL, else None.
    """
    repo_id = raw.strip().strip("/")
    lowered = repo_id.lower()
    for prefix in URL_PREFIXES:
        if lowered.startswith(prefix):
            repo_id = repo_id[len(prefix):]
            break
    repo_id = repo_id.split("?", 1)[0].split("#", 1)[0].strip("/")
    repo_type = None
    # "datasets", "models", and "spaces" are reserved namespaces on the Hub,
    # so a leading segment can only be a URL/URI prefix, never an org name.
    if repo_id.startswith("datasets/"):
        repo_type = "dataset"
        repo_id = repo_id[len("datasets/"):]
    elif repo_id.startswith("models/"):
        repo_type = "model"
        repo_id = repo_id[len("models/"):]
    elif repo_id.startswith("spaces/"):
        repo_type = "space"
        repo_id = repo_id[len("spaces/"):]
    parts = repo_id.split("/")
    if len(parts) > 2:
        for i, part in enumerate(parts[1:], start=1):
            if part in URL_PATH_MARKERS:
                parts = parts[:i]
                break
        repo_id = "/".join(parts)
    if repo_id.endswith(".git"):  # git clone URL; ".git" names are reserved
        repo_id = repo_id[: -len(".git")]
    return repo_id, repo_type


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hfcache",
        description=(
            "Cache a HuggingFace model or dataset and print the exact snapshot "
            "path. The path is always the last line on stdout; everything else "
            "goes to stderr."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"hfcache {__version__}"
    )
    sub = parser.add_subparsers(dest="command")

    get_parser = sub.add_parser(
        "get",
        help="download (or verify) a repo, then print its snapshot path "
        "(default command: `hfcache <repo-id>`)",
    )
    get_parser.add_argument("repo_id", help="repo id or huggingface.co URL")
    get_parser.add_argument(
        "--type",
        choices=("model", "dataset"),
        default=None,
        help="skip auto-detection and treat the repo as this type",
    )
    get_parser.add_argument(
        "--force",
        action="store_true",
        help="download even if free disk space appears insufficient",
    )

    path_parser = sub.add_parser(
        "path",
        help="print the snapshot path of an already-cached repo (no network)",
    )
    path_parser.add_argument("repo_id", help="repo id or huggingface.co URL")
    path_parser.add_argument(
        "--type", choices=("model", "dataset"), default=None
    )

    sub.add_parser("ls", help="list every cached repo with its snapshot path")
    return parser


def main(argv: "list[str] | None" = None) -> int:
    argv = list(sys.argv[1:]) if argv is None else list(argv)
    # `hfcache <repo-id> ...` and `hfcache --type dataset <repo-id>` are both
    # implicit `get`; only real subcommands and top-level flags pass through.
    if argv and argv[0] not in COMMANDS and argv[0] not in TOP_LEVEL_FLAGS:
        argv.insert(0, "get")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help(sys.stderr)
        return 1

    cache_dir, source = resolve_cache()
    for warning in config_warnings(cache_dir, source):
        print(f"warning: {warning}", file=sys.stderr)

    try:
        if args.command == "ls":
            return _cmd_ls(cache_dir)

        repo_id, hinted_type = normalize_repo_id(args.repo_id)
        if hinted_type == "space":
            print(
                f"error: {repo_id} is a Space; hfcache handles models and "
                "datasets only",
                file=sys.stderr,
            )
            return 1
        if "@" in repo_id:
            print(
                f"error: revision pinning ({repo_id!r}) is not supported; "
                "pass the plain repo id — hfcache always resolves the latest "
                "snapshot",
                file=sys.stderr,
            )
            return 1
        try:
            validate_repo_id(repo_id)
        except HFValidationError as exc:
            print(
                f"error: invalid repo id {args.repo_id!r}: {exc}",
                file=sys.stderr,
            )
            return 1
        repo_type = args.type or hinted_type
        if args.command == "path":
            return _cmd_path(cache_dir, repo_id, repo_type)
        return _cmd_get(cache_dir, repo_id, repo_type, force=args.force)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except BrokenPipeError:
        # Reader (e.g. `hfcache ls | head`) went away: silence the final
        # stdout flush at interpreter shutdown, exit like SIGPIPE.
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
        return 141


def format_bytes(count: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if count < 1024:
            return f"{count:.1f} {unit}" if unit != "B" else f"{int(count)} B"
        count /= 1024
    return f"{count:.1f} PB"


def _space_note(
    cache_dir: Path, repo_id: str, repo_type: str, total: "int | None"
) -> "tuple[str, str | None]":
    """(stderr note, error) for the pre-download disk-space check.

    Best-effort: when the repo size (total) or free space can't be
    determined the check is skipped rather than blocking the download.
    """
    if total is None:
        return "", None
    remaining = max(0, total - blob_bytes(cache_dir, repo_type, repo_id))
    free = free_bytes(cache_dir)
    if free is None:
        return "", None
    note = f" (~{format_bytes(remaining)} to download, {format_bytes(free)} free)"
    if remaining > free:
        return note, (
            f"not enough free disk space at {cache_dir}: {repo_id} needs "
            f"~{format_bytes(remaining)} more, but only {format_bytes(free)} "
            "is free (use --force to try anyway)"
        )
    return note, None


def _cmd_get(
    cache_dir: Path, repo_id: str, repo_type: "str | None", force: bool = False
) -> int:
    requested = repo_id
    try:
        if repo_type is None:
            repo_type, repo_id = detect_repo_type(repo_id)
        canonical, total = repo_metadata(repo_id, repo_type)
        if canonical:
            repo_id = canonical
        if repo_id != requested:
            print(
                f"warning: {requested} is known on the Hub as {repo_id}; "
                "using the canonical id to avoid a duplicate cache folder",
                file=sys.stderr,
            )
        note, space_error = _space_note(cache_dir, repo_id, repo_type, total)
        if space_error and not force:
            print(f"error: {space_error}", file=sys.stderr)
            return 1
        print(
            f"caching {repo_type} {repo_id} in {cache_dir}{note} ...",
            file=sys.stderr,
        )
        snapshot = download(repo_id, repo_type, cache_dir)
    except HfcacheError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(snapshot)
    return 0


def _cmd_path(cache_dir: Path, repo_id: str, repo_type: "str | None") -> int:
    found = find_snapshot(cache_dir, repo_id, repo_type)
    if found is None:
        print(
            f"error: {repo_id} is not in the cache at {cache_dir}\n"
            f"       run `hfcache {repo_id}` to download it",
            file=sys.stderr,
        )
        return 1
    snapshot = found[1]
    try:
        empty = not any(snapshot.iterdir())
    except OSError:
        empty = False
    if empty:
        print(
            f"warning: the cached snapshot of {repo_id} is empty — the "
            f"download may have been interrupted; re-run `hfcache {repo_id}`",
            file=sys.stderr,
        )
    print(snapshot)
    return 0


def _cmd_ls(cache_dir: Path) -> int:
    try:
        entries, scan_warnings = list_cache(cache_dir)
    except ValueError as exc:
        # scan_cache_dir: the configured cache path exists but is not a
        # directory.
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for warning in scan_warnings:
        print(f"warning: corrupted cache entry skipped: {warning}", file=sys.stderr)
    if not entries:
        print(f"cache at {cache_dir} is empty", file=sys.stderr)
        return 0
    for entry in entries:
        print(
            f"{entry.repo_type}\t{entry.repo_id}\t{entry.size}\t"
            f"{entry.snapshot_path}"
        )
    return 0
