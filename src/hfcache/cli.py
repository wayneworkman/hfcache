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

# Flags that consume the following argv token when not written as --flag=value.
VALUE_FLAGS = {"--type", "--cache-dir"}

# Matched case-insensitively against the start of the input; must be
# lowercase here. Repo ids themselves stay case-sensitive.
URL_PREFIXES = (
    "https://www.huggingface.co/",
    "http://www.huggingface.co/",
    "https://huggingface.co/",
    "http://huggingface.co/",
    "https://hf.co/",
    "http://hf.co/",
    "ssh://git@huggingface.co/",
    "ssh://git@hf.co/",
    "git@huggingface.co:",
    "git@hf.co:",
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
    "raw",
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
    fmt = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(
        prog="hfcache",
        formatter_class=fmt,
        description=(
            "Cache a HuggingFace model or dataset and print its local snapshot "
            "directory path.\n"
            "\n"
            "Shorthand: `hfcache <repo>` runs `hfcache get <repo>`.\n"
            "Flags (`--cache-dir DIR`, `--type {model,dataset}`) may appear "
            "before or after\n"
            "the subcommand or repo argument."
        ),
        epilog=(
            "accepted <repo> formats:\n"
            "  - Repo IDs: `Qwen/Qwen3.6-27B`, `gpt2` (case-insensitive; "
            "canonicalized via Hub)\n"
            "  - Browser/file URLs: `https://huggingface.co/[datasets/]"
            "<org>/<name>[/tree|blob|raw/...]`\n"
            "  - Git clone URLs (HTTPS or `git@hf.co:...`) and `hf://` URIs\n"
            "  - Models and datasets only (Spaces and `@revision` pinning are "
            "rejected; always\n"
            "    resolves the `main`/latest snapshot).\n"
            "\n"
            "stdout / stderr contract (for scripts & AI agents):\n"
            "  - Non-TTY stdout (pipes, `$(...)`, subprocess capture): `get` "
            "and `path` print\n"
            "    ONLY `<snapshot_path>\\n` (single bare line, unquoted).\n"
            "  - TTY stdout (interactive terminal or PTY): `get` and `path` "
            "print a labeled,\n"
            "    shell-quoted block (`Model snapshot path:\\n  '<path>'`). In "
            "PTY-backed agent\n"
            "    runners, pipe through `| cat` or capture with `$(...)` to "
            "get the bare path.\n"
            "  - `ls` always writes `<type>\\t<repo_id>\\t<size>\\t"
            "<snapshot_path>\\n` (TSV) to\n"
            "    stdout, or nothing on stdout (note on stderr, exit 0) when "
            "the cache is empty.\n"
            "  - All progress, warnings, and `error: ...` messages go to "
            "stderr.\n"
            "\n"
            "cache resolution & environment:\n"
            "  Precedence: `--cache-dir DIR` > `HF_HUB_CACHE` > "
            "`HUGGINGFACE_HUB_CACHE`\n"
            "  (deprecated) > `$HF_HOME/hub` > "
            "`$XDG_CACHE_HOME/huggingface/hub` >\n"
            "  `~/.cache/huggingface/hub` (warns on stderr when falling back "
            "to default).\n"
            "  Auth uses `HF_TOKEN` (or saved `hf auth login` token). "
            "Respects `HF_HUB_OFFLINE=1`.\n"
            "\n"
            "exit codes:\n"
            "  0  success\n"
            "  1  operational failure (uncached repo, not found, gated, "
            "low disk space,\n"
            "     invalid repo id, offline/network error)\n"
            "  2  CLI argument/usage error\n"
            "\n"
            "examples:\n"
            "  hfcache Qwen/Qwen3.6-27B                        # download/verify, print path\n"
            "  hfcache org/corpus --type dataset               # skip Hub type auto-detection\n"
            "  hfcache Qwen/Qwen3.6-27B --cache-dir /data/hf   # direct to a specific cache\n"
            "  SNAP=$(hfcache path Qwen/Qwen3.6-27B)           # offline lookup, bare path\n"
            "  hfcache ls --cache-dir /data/hf                 # TSV list of cached snapshots"
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"hfcache {__version__}"
    )
    sub = parser.add_subparsers(dest="command")

    get_parser = sub.add_parser(
        "get",
        formatter_class=fmt,
        help="download (or verify) a repo, then print its snapshot path "
        "(default: `hfcache <repo>`)",
        description=(
            "Download (or verify/resume) a model or dataset into the HF hub "
            "cache and print\n"
            "its snapshot directory path. Checks free disk space against "
            "remaining bytes\n"
            "before starting (override with `--force`).\n"
            "\n"
            "Stdout: bare `<snapshot_path>\\n` when piped/captured; labeled & "
            "shell-quoted on a\n"
            "TTY (use `| cat` in PTY runners for bare output). Progress and "
            "errors go to stderr."
        ),
    )
    get_parser.add_argument(
        "repo_id",
        help="repo id (`org/name`), huggingface.co URL, git clone URL, or `hf://` URI",
    )
    get_parser.add_argument(
        "--type",
        choices=("model", "dataset"),
        default=None,
        help="skip Hub auto-detection (also required for cached fallback when HF_HUB_OFFLINE=1)",
    )
    _add_cache_dir_argument(get_parser)
    get_parser.add_argument(
        "--force",
        action="store_true",
        help="attempt download even if free disk space appears insufficient",
    )

    path_parser = sub.add_parser(
        "path",
        formatter_class=fmt,
        help="print the snapshot path of an already-cached repo (strictly offline)",
        description=(
            "Resolve the local snapshot directory of an already-cached model "
            "or dataset from\n"
            "disk without touching the network (never pulls upstream updates; "
            "matches repo IDs\n"
            "case-insensitively). Exits 1 if the repo is not cached.\n"
            "\n"
            "Stdout: bare `<snapshot_path>\\n` when piped/captured; labeled & "
            "shell-quoted on a\n"
            "TTY (use `| cat` in PTY runners for bare output)."
        ),
    )
    path_parser.add_argument(
        "repo_id",
        help="repo id (`org/name`), huggingface.co URL, git clone URL, or `hf://` URI",
    )
    path_parser.add_argument(
        "--type",
        choices=("model", "dataset"),
        default=None,
        help="restrict lookup to this repo type (by default checks model, then dataset)",
    )
    _add_cache_dir_argument(path_parser)

    ls_parser = sub.add_parser(
        "ls",
        formatter_class=fmt,
        help="list every cached repo as TSV (`type\\trepo_id\\tsize\\tsnapshot_path`)",
        description=(
            "Scan the local hub cache (offline) and print one tab-separated "
            "line per cached\n"
            "repo on stdout:\n"
            "  <repo_type>\\t<repo_id>\\t<size_on_disk>\\t<snapshot_path>\n"
            "\n"
            "If the cache is empty or does not exist yet, stdout is empty, a "
            "note is printed\n"
            "to stderr, and the command exits 0. Corrupted cache entries are "
            "reported on stderr."
        ),
    )
    _add_cache_dir_argument(ls_parser)
    return parser


def _add_cache_dir_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cache-dir",
        metavar="DIR",
        default=None,
        help="use DIR as the hub cache instead of the configured location "
        "(HF_HUB_CACHE / HF_HOME / ...); created if missing. Pass the same "
        "DIR to `path` and `ls` to find what was downloaded there",
    )


def _normalize_argv(argv: "list[str]") -> "list[str]":
    """Route pre-command flags and implicit `get` into subparser order.

    `hfcache <repo-id>`, `hfcache --type dataset <repo-id>`, and
    `hfcache --cache-dir DIR ls` all work by locating the first positional
    token: if it names a subcommand, move it to the front; otherwise insert
    `get`.
    """
    if not argv or argv[0] in TOP_LEVEL_FLAGS:
        return argv
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--":
            break
        if token in VALUE_FLAGS:
            i += 2
            continue
        if token.startswith("-"):
            i += 1
            continue
        if token in COMMANDS:
            return [token, *argv[:i], *argv[i + 1 :]]
        return ["get", *argv]
    return ["get", *argv]


def main(argv: "list[str] | None" = None) -> int:
    argv = list(sys.argv[1:]) if argv is None else list(argv)
    argv = _normalize_argv(argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help(sys.stderr)
        return 1

    if args.cache_dir is not None:
        if not args.cache_dir.strip():
            print("error: --cache-dir cannot be empty", file=sys.stderr)
            return 1
        # Expand ~ and $VAR, collapse .. segments, and make absolute (without
        # chasing symlinks) so the printed snapshot path is valid from anywhere.
        expanded = os.path.expandvars(os.path.expanduser(args.cache_dir))
        cache_dir = Path(os.path.abspath(expanded))
        source = "--cache-dir"
        cache_flag = f" --cache-dir {_quote_arg(str(cache_dir))}"
    else:
        cache_dir, source = resolve_cache()
        cache_flag = ""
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
        if "@" in repo_id and ":" not in repo_id:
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
            return _cmd_path(
                cache_dir, repo_id, repo_type, cache_flag=cache_flag
            )
        return _cmd_get(
            cache_dir,
            repo_id,
            repo_type,
            force=args.force,
            cache_flag=cache_flag,
        )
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


def quote_path(path: str) -> str:
    """Wrap path in quotes that paste cleanly into the platform's shells."""
    if os.name == "nt":
        return '"' + path.replace('"', '""') + '"'
    return "'" + path.replace("'", "'\\''") + "'"


def _quote_arg(value: str) -> str:
    """Quote a CLI argument for display only when it needs shell quoting."""
    if any(ch.isspace() or ch in "\"'" for ch in value):
        return quote_path(value)
    return value


def print_result(repo_type: str, snapshot: "str | Path") -> None:
    """Print the snapshot path as the final output.

    Captured or piped stdout (`$(hfcache ...)`, `| xargs`) gets the bare
    path. On a terminal the path is set apart from the download progress
    above it: a blank line, a label, then the path alone on its own line,
    shell-quoted so it can be copied and pasted into a shell as-is.
    """
    if not sys.stdout.isatty():
        print(snapshot)
        return
    # Progress bars write to stderr; get them out before the result so
    # nothing can land after (or interleave with) the path.
    sys.stderr.flush()
    label = f"{repo_type.capitalize()} snapshot path:"
    print(f"\n{label}\n  {quote_path(str(snapshot))}\n")


def _space_note(
    cache_dir: Path,
    repo_id: str,
    repo_type: str,
    total: "int | None",
    commit: "str | None" = None,
    file_blobs: "dict[str, str] | None" = None,
) -> "tuple[str, str | None]":
    """(stderr note, error) for the pre-download disk-space check.

    Best-effort: when the repo size (total) or free space can't be
    determined the check is skipped rather than blocking the download.
    """
    if total is None:
        return "", None
    already = blob_bytes(
        cache_dir, repo_type, repo_id, commit=commit, file_blobs=file_blobs
    )
    remaining = max(0, total - already)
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
    cache_dir: Path,
    repo_id: str,
    repo_type: "str | None",
    force: bool = False,
    cache_flag: str = "",
) -> int:
    requested = repo_id
    try:
        if repo_type is None:
            repo_type, repo_id = detect_repo_type(repo_id)
        meta = repo_metadata(repo_id, repo_type)
        if meta.repo_id:
            repo_id = meta.repo_id
        if repo_id != requested:
            print(
                f"warning: {requested} is known on the Hub as {repo_id}; "
                "using the canonical id to avoid a duplicate cache folder",
                file=sys.stderr,
            )
        note, space_error = _space_note(
            cache_dir,
            repo_id,
            repo_type,
            meta.total_bytes,
            commit=meta.commit,
            file_blobs=meta.file_blobs,
        )
        if space_error and not force:
            print(f"error: {space_error}", file=sys.stderr)
            return 1
        print(
            f"caching {repo_type} {repo_id} in {cache_dir}{note} ...",
            file=sys.stderr,
        )
        snapshot = download(repo_id, repo_type, cache_dir)
    except HfcacheError as exc:
        print(f"error: {exc.format(cache_flag)}", file=sys.stderr)
        return 1
    print_result(repo_type, snapshot)
    return 0


def _cmd_path(
    cache_dir: Path,
    repo_id: str,
    repo_type: "str | None",
    cache_flag: str = "",
) -> int:
    found = find_snapshot(cache_dir, repo_id, repo_type)
    if found is None:
        print(
            f"error: {repo_id} is not in the cache at {cache_dir}\n"
            f"       run `hfcache {repo_id}{cache_flag}` to download it",
            file=sys.stderr,
        )
        return 1
    repo_type, snapshot = found
    try:
        empty = not any(snapshot.iterdir())
    except OSError:
        empty = False
    if empty:
        print(
            f"warning: the cached snapshot of {repo_id} is empty — the "
            f"download may have been interrupted; re-run "
            f"`hfcache {repo_id}{cache_flag}`",
            file=sys.stderr,
        )
    print_result(repo_type, snapshot)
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
