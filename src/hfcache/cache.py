"""Offline operations against the local hub cache (no network)."""

from __future__ import annotations

import shutil
from collections import namedtuple
from pathlib import Path

from huggingface_hub import scan_cache_dir
from huggingface_hub.errors import CacheNotFound

CacheEntry = namedtuple("CacheEntry", "repo_type repo_id size snapshot_path")


def repo_folder(repo_type: str, repo_id: str) -> str:
    """The cache directory name for a repo, e.g. models--Qwen--Qwen3.6-27B."""
    return f"{repo_type}s--" + repo_id.replace("/", "--")


def find_snapshot(
    cache_dir: Path, repo_id: str, repo_type: "str | None" = None
) -> "tuple[str, Path] | None":
    """Locate the latest cached snapshot of a repo without touching the network.

    Returns (repo_type, snapshot_path), or None if the repo isn't cached.
    An exact-case folder match wins; failing that, folder names are matched
    case-insensitively — the Hub resolves repo ids case-insensitively, so a
    repo cached as models--Qwen--X must be found when asked for as qwen/x
    (offline, there is no way to ask the Hub for the canonical casing).
    """
    candidates = [repo_type] if repo_type else ["model", "dataset"]
    for candidate in candidates:
        snapshot = _latest_snapshot(cache_dir / repo_folder(candidate, repo_id))
        if snapshot is not None:
            return candidate, snapshot
    for candidate in candidates:
        for folder in _folders_matching(cache_dir, repo_folder(candidate, repo_id)):
            snapshot = _latest_snapshot(folder)
            if snapshot is not None:
                return candidate, snapshot
    return None


def _folders_matching(cache_dir: Path, folder_name: str) -> "list[Path]":
    """Cache folders whose name matches folder_name case-insensitively."""
    wanted = folder_name.lower()
    try:
        entries = sorted(d for d in cache_dir.iterdir() if d.is_dir())
    except OSError:
        return []
    return [d for d in entries if d.name.lower() == wanted]


def _latest_snapshot(folder: Path) -> "Path | None":
    """Pick the snapshot refs/main points at, else the most recently modified."""
    snapshots = folder / "snapshots"
    if not snapshots.is_dir():
        return None
    ref_main = folder / "refs" / "main"
    if ref_main.is_file():
        try:
            commit = ref_main.read_text().strip()
        except OSError:
            # Unreadable ref (permissions, NFS hiccup): fall back to the
            # newest snapshot rather than crashing.
            commit = ""
        # An empty ref would make `snapshots / commit` resolve to the
        # snapshots directory itself — never return a non-snapshot path.
        if commit:
            pinned = snapshots / commit
            if pinned.is_dir():
                return pinned
    revisions = [d for d in snapshots.iterdir() if d.is_dir()]
    if not revisions:
        return None
    return max(revisions, key=lambda d: d.stat().st_mtime)


def _safe_size(path: Path) -> "int | None":
    try:
        return path.stat().st_size
    except OSError:
        return None


def blob_bytes(
    cache_dir: Path,
    repo_type: str,
    repo_id: str,
    *,
    commit: "str | None" = None,
    file_blobs: "dict[str, str] | None" = None,
) -> int:
    """Bytes already on disk for the target revision (blobs, partials, copies).

    When file_blobs ({rfilename: etag}) is known, only blobs belonging to that
    revision are counted so stale blobs from older commits don't mask a disk
    shortfall. Non-symlink files in the target snapshot are also counted: on
    Windows (without Developer Mode) and non-symlink filesystems,
    huggingface_hub moves downloaded files out of blobs/ into snapshots/<sha>/.
    """
    folder = cache_dir / repo_folder(repo_type, repo_id)
    wanted = set(file_blobs.values()) if file_blobs is not None else None
    complete_blobs: set[str] = set()
    total = 0
    try:
        blob_entries = list((folder / "blobs").iterdir())
    except OSError:
        blob_entries = []
    for blob in blob_entries:
        incomplete = blob.name.endswith(".incomplete")
        bid = blob.name[: -len(".incomplete")] if incomplete else blob.name
        if wanted is not None and bid not in wanted:
            continue
        size = _safe_size(blob)
        if size is None:
            continue  # blob vanished mid-scan
        total += size
        if not incomplete:
            complete_blobs.add(bid)

    snapshot = (
        (folder / "snapshots" / commit) if commit else _latest_snapshot(folder)
    )
    if snapshot is not None and snapshot.is_dir():
        for entry in snapshot.rglob("*"):
            if entry.is_symlink() or not entry.is_file():
                continue
            if file_blobs is not None:
                rel = entry.relative_to(snapshot).as_posix()
                etag = file_blobs.get(rel)
                if etag is None or etag in complete_blobs:
                    continue
            size = _safe_size(entry)
            if size is not None:
                total += size
    return total


def free_bytes(cache_dir: Path) -> "int | None":
    """Free disk space at the cache location, or None if undeterminable.

    The cache dir may not exist yet; measure the nearest existing ancestor,
    which is on the same filesystem the cache would be created on.
    """
    path = Path(cache_dir).absolute()
    while not path.exists() and path.parent != path:
        path = path.parent
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return None


def list_cache(cache_dir: Path) -> "tuple[list[CacheEntry], list[str]]":
    """(entries, warnings): one entry per cached repo, plus scanner warnings.

    scan_cache_dir silently skips corrupted repos (missing snapshots dir,
    dangling refs, stray files) and reports them via warnings — hiding those
    would make broken repos simply vanish from `hfcache ls`.
    """
    try:
        info = scan_cache_dir(cache_dir)
    except CacheNotFound:
        return [], []
    entries = []
    for repo in info.repos:
        revision = _preferred_revision(list(repo.revisions))
        if revision is None:
            continue
        entries.append(
            CacheEntry(
                repo_type=repo.repo_type,
                repo_id=repo.repo_id,
                size=repo.size_on_disk_str,
                snapshot_path=revision.snapshot_path,
            )
        )
    return sorted(entries), [str(warning) for warning in info.warnings]


def _preferred_revision(revisions):
    for revision in revisions:
        if "main" in revision.refs:
            return revision
    return max(revisions, key=lambda r: r.last_modified, default=None)
