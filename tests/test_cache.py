import os
from types import SimpleNamespace

import pytest
from huggingface_hub.errors import CacheNotFound

import hfcache.cache as cache_mod
from hfcache.cache import (
    CacheEntry,
    blob_bytes,
    find_snapshot,
    free_bytes,
    list_cache,
    repo_folder,
)

from conftest import make_cached_repo


def test_repo_folder_naming():
    assert repo_folder("model", "Qwen/Qwen3.6-27B") == "models--Qwen--Qwen3.6-27B"
    assert repo_folder("dataset", "foo/bar") == "datasets--foo--bar"


def test_find_snapshot_follows_refs_main(tmp_path):
    make_cached_repo(
        tmp_path, "model", "Qwen/Qwen3.6-27B", ["aaa", "bbb"], ref_main="aaa"
    )
    repo_type, snapshot = find_snapshot(tmp_path, "Qwen/Qwen3.6-27B")
    assert repo_type == "model"
    assert snapshot == (
        tmp_path / "models--Qwen--Qwen3.6-27B" / "snapshots" / "aaa"
    )


def test_find_snapshot_strips_whitespace_in_ref(tmp_path):
    folder = make_cached_repo(tmp_path, "model", "org/name", ["aaa"])
    refs = folder / "refs"
    refs.mkdir()
    (refs / "main").write_text("aaa\n")
    assert find_snapshot(tmp_path, "org/name") == (
        "model",
        folder / "snapshots" / "aaa",
    )


def test_find_snapshot_stale_ref_falls_back_to_newest(tmp_path):
    folder = make_cached_repo(
        tmp_path, "model", "org/name", ["old", "new"], ref_main="gone"
    )
    snapshots = folder / "snapshots"
    os.utime(snapshots / "old", (1000, 1000))
    os.utime(snapshots / "new", (2000, 2000))
    assert find_snapshot(tmp_path, "org/name") == (
        "model",
        snapshots / "new",
    )


def test_find_snapshot_no_refs_picks_newest(tmp_path):
    folder = make_cached_repo(tmp_path, "model", "org/name", ["a", "b"])
    snapshots = folder / "snapshots"
    os.utime(snapshots / "a", (2000, 2000))
    os.utime(snapshots / "b", (1000, 1000))
    assert find_snapshot(tmp_path, "org/name") == ("model", snapshots / "a")


def test_find_snapshot_missing_repo(tmp_path):
    assert find_snapshot(tmp_path, "org/name") is None


def test_find_snapshot_nonexistent_cache_dir(tmp_path):
    assert find_snapshot(tmp_path / "no-such-cache", "org/name") is None


def test_find_snapshot_unreadable_ref_falls_back(tmp_path, monkeypatch):
    from pathlib import Path

    make_cached_repo(tmp_path, "model", "org/name", ["abc"], ref_main="abc")

    def deny_read(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "read_text", deny_read)
    repo_type, snapshot = find_snapshot(tmp_path, "org/name")
    assert snapshot.name == "abc"


def test_find_snapshot_empty_ref_never_returns_snapshots_dir(tmp_path):
    folder = make_cached_repo(tmp_path, "model", "org/name", ["abc"])
    refs = folder / "refs"
    refs.mkdir()
    (refs / "main").write_text("\n")
    repo_type, snapshot = find_snapshot(tmp_path, "org/name")
    assert snapshot == folder / "snapshots" / "abc"


def test_find_snapshot_ignores_stray_files_in_snapshots(tmp_path):
    folder = make_cached_repo(tmp_path, "model", "org/name", ["abc"])
    (folder / "snapshots" / "stray.txt").write_text("not a snapshot")
    assert find_snapshot(tmp_path, "org/name") == (
        "model",
        folder / "snapshots" / "abc",
    )


def test_find_snapshot_only_stray_files(tmp_path):
    folder = make_cached_repo(tmp_path, "model", "org/name", [])
    (folder / "snapshots" / "stray.txt").write_text("not a snapshot")
    assert find_snapshot(tmp_path, "org/name") is None


def test_find_snapshot_model_wins_when_both_types_cached(tmp_path):
    make_cached_repo(tmp_path, "model", "org/dual", ["mmm"], ref_main="mmm")
    make_cached_repo(tmp_path, "dataset", "org/dual", ["ddd"], ref_main="ddd")
    repo_type, snapshot = find_snapshot(tmp_path, "org/dual")
    assert repo_type == "model"
    assert snapshot.name == "mmm"
    repo_type, snapshot = find_snapshot(tmp_path, "org/dual", repo_type="dataset")
    assert repo_type == "dataset"
    assert snapshot.name == "ddd"


def test_find_snapshot_case_insensitive_fallback(tmp_path, case_sensitive_fs):
    # `hfcache path` is offline and cannot ask the Hub for canonical casing:
    # a repo cached as models--Qwen--X must be found when asked for as qwen/x.
    make_cached_repo(
        tmp_path, "model", "Qwen/Qwen3.6-27B", ["abc"], ref_main="abc"
    )
    repo_type, snapshot = find_snapshot(tmp_path, "qwen/qwen3.6-27b")
    assert repo_type == "model"
    assert snapshot == (
        tmp_path / "models--Qwen--Qwen3.6-27B" / "snapshots" / "abc"
    )


def test_find_snapshot_exact_case_wins_over_variant(tmp_path, case_sensitive_fs):
    make_cached_repo(tmp_path, "model", "org/NAME", ["upper"], ref_main="upper")
    make_cached_repo(tmp_path, "model", "org/name", ["lower"], ref_main="lower")
    assert find_snapshot(tmp_path, "org/name")[1].name == "lower"
    assert find_snapshot(tmp_path, "org/NAME")[1].name == "upper"


def test_find_snapshot_case_fallback_pick_is_deterministic(
    tmp_path, case_sensitive_fs
):
    # Neither variant matches exactly; sorted() makes the pick stable
    # (uppercase sorts before lowercase in ASCII) instead of depending on
    # directory iteration order.
    make_cached_repo(tmp_path, "model", "org/NAME", ["upper"], ref_main="upper")
    make_cached_repo(tmp_path, "model", "org/name", ["lower"], ref_main="lower")
    repo_type, snapshot = find_snapshot(tmp_path, "org/Name")
    assert snapshot.name == "upper"


def test_find_snapshot_case_fallback_respects_type(tmp_path):
    make_cached_repo(tmp_path, "dataset", "Org/Corpus", ["ccc"], ref_main="ccc")
    assert find_snapshot(tmp_path, "org/corpus", repo_type="model") is None
    repo_type, snapshot = find_snapshot(
        tmp_path, "org/corpus", repo_type="dataset"
    )
    assert repo_type == "dataset"
    assert snapshot.name == "ccc"


def test_find_snapshot_case_fallback_skips_snapshotless_variant(
    tmp_path, case_sensitive_fs
):
    # models--org--NAME sorts before models--org--name but has no snapshots;
    # the fallback must keep scanning instead of giving up on it.
    make_cached_repo(tmp_path, "model", "org/NAME", [])
    make_cached_repo(tmp_path, "model", "org/name", ["abc"], ref_main="abc")
    repo_type, snapshot = find_snapshot(tmp_path, "org/Name")
    assert snapshot.name == "abc"


def test_find_snapshot_empty_snapshots_dir(tmp_path):
    make_cached_repo(tmp_path, "model", "org/name", [])
    assert find_snapshot(tmp_path, "org/name") is None


def test_find_snapshot_falls_back_to_dataset(tmp_path):
    make_cached_repo(tmp_path, "dataset", "org/corpus", ["ccc"], ref_main="ccc")
    repo_type, snapshot = find_snapshot(tmp_path, "org/corpus")
    assert repo_type == "dataset"
    assert snapshot.name == "ccc"


def test_find_snapshot_explicit_type_only_checks_that_type(tmp_path):
    make_cached_repo(tmp_path, "dataset", "org/corpus", ["ccc"], ref_main="ccc")
    assert find_snapshot(tmp_path, "org/corpus", repo_type="model") is None
    assert find_snapshot(tmp_path, "org/corpus", repo_type="dataset") is not None


def _revision(refs, snapshot_path, last_modified=0):
    return SimpleNamespace(
        refs=frozenset(refs),
        snapshot_path=snapshot_path,
        last_modified=last_modified,
    )


def _repo(repo_type, repo_id, size, revisions):
    return SimpleNamespace(
        repo_type=repo_type,
        repo_id=repo_id,
        size_on_disk_str=size,
        revisions=list(revisions),
    )


def test_list_cache_prefers_main_ref(tmp_path, monkeypatch):
    repos = [
        _repo(
            "model",
            "org/name",
            "1.2G",
            [
                _revision(["main"], "/cache/snap-main", last_modified=1),
                _revision([], "/cache/snap-detached", last_modified=2),
            ],
        )
    ]
    monkeypatch.setattr(
        cache_mod, "scan_cache_dir", lambda d: SimpleNamespace(repos=repos, warnings=[])
    )
    assert list_cache(tmp_path) == (
        [CacheEntry("model", "org/name", "1.2G", "/cache/snap-main")],
        [],
    )


def test_list_cache_no_main_ref_uses_latest(tmp_path, monkeypatch):
    repos = [
        _repo(
            "dataset",
            "org/corpus",
            "3.0M",
            [
                _revision([], "/cache/older", last_modified=1),
                _revision([], "/cache/newer", last_modified=2),
            ],
        )
    ]
    monkeypatch.setattr(
        cache_mod, "scan_cache_dir", lambda d: SimpleNamespace(repos=repos, warnings=[])
    )
    assert list_cache(tmp_path) == (
        [CacheEntry("dataset", "org/corpus", "3.0M", "/cache/newer")],
        [],
    )


def test_list_cache_skips_repo_without_revisions(tmp_path, monkeypatch):
    repos = [_repo("model", "org/empty", "0B", [])]
    monkeypatch.setattr(
        cache_mod, "scan_cache_dir", lambda d: SimpleNamespace(repos=repos, warnings=[])
    )
    assert list_cache(tmp_path) == ([], [])


def test_list_cache_sorted(tmp_path, monkeypatch):
    repos = [
        _repo("model", "zzz/last", "1G", [_revision(["main"], "/c/z")]),
        _repo("dataset", "aaa/first", "1G", [_revision(["main"], "/c/a")]),
    ]
    monkeypatch.setattr(
        cache_mod, "scan_cache_dir", lambda d: SimpleNamespace(repos=repos, warnings=[])
    )
    entries, warnings = list_cache(tmp_path)
    assert [e.repo_id for e in entries] == ["aaa/first", "zzz/last"]
    assert warnings == []


def test_list_cache_missing_cache_dir(tmp_path, monkeypatch):
    def raise_not_found(d):
        raise CacheNotFound("no cache", cache_dir=d)

    monkeypatch.setattr(cache_mod, "scan_cache_dir", raise_not_found)
    assert list_cache(tmp_path) == ([], [])


def test_list_cache_scans_make_cached_repo_without_corruption_warnings(tmp_path):
    commit = "0123456789abcdef0123456789abcdef01234567"
    folder = make_cached_repo(
        tmp_path, "model", "org/name", [commit], ref_main=commit
    )
    (folder / "snapshots" / commit / "config.json").write_text("{}")
    entries, warnings = list_cache(tmp_path)
    assert warnings == []
    assert len(entries) == 1
    assert entries[0].repo_id == "org/name"
    assert entries[0].snapshot_path == folder / "snapshots" / commit


def test_blob_bytes_sums_blob_files(tmp_path):
    blobs = tmp_path / "models--org--name" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "aaa").write_bytes(b"x" * 100)
    (blobs / "bbb.incomplete").write_bytes(b"x" * 50)
    assert blob_bytes(tmp_path, "model", "org/name") == 150


def test_blob_bytes_ignores_stale_blobs_from_other_revisions(tmp_path):
    blobs = tmp_path / "models--org--name" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "old_sha").write_bytes(b"x" * 5000)
    (blobs / "old_partial.incomplete").write_bytes(b"x" * 1000)
    (blobs / "cur_sha").write_bytes(b"x" * 100)
    (blobs / "next_sha.incomplete").write_bytes(b"x" * 40)
    assert (
        blob_bytes(
            tmp_path,
            "model",
            "org/name",
            commit="c2",
            file_blobs={"a.bin": "cur_sha", "b.bin": "next_sha"},
        )
        == 140
    )


def test_blob_bytes_counts_moved_snapshot_files_without_double_counting(
    tmp_path,
):
    # On Windows without symlinks (or ExFAT), huggingface_hub moves finished
    # blobs into snapshots/<commit>/; if new_blob=False it may copy instead.
    folder = make_cached_repo(
        tmp_path, "model", "org/name", ["c1"], ref_main="c1"
    )
    blobs = folder / "blobs"
    blobs.mkdir()
    (blobs / "dup_hash").write_bytes(b"x" * 100)
    (blobs / "part_hash.incomplete").write_bytes(b"x" * 30)

    snap = folder / "snapshots" / "c1"
    (snap / "sub").mkdir()
    (snap / "moved.bin").write_bytes(b"x" * 200)
    (snap / "sub" / "nested.bin").write_bytes(b"x" * 50)
    (snap / "duplicated.bin").write_bytes(b"x" * 100)  # already in blobs/
    (snap / "stray.tmp").write_bytes(b"x" * 999)  # not in file_blobs

    assert (
        blob_bytes(
            tmp_path,
            "model",
            "org/name",
            commit="c1",
            file_blobs={
                "moved.bin": "moved_hash",
                "sub/nested.bin": "nested_hash",
                "duplicated.bin": "dup_hash",
                "part.bin": "part_hash",
            },
        )
        == 100 + 30 + 200 + 50
    )


def test_blob_bytes_skips_symlinks_in_snapshot(tmp_path):
    folder = make_cached_repo(
        tmp_path, "model", "org/name", ["c1"], ref_main="c1"
    )
    blobs = folder / "blobs"
    blobs.mkdir()
    blob = blobs / "aaa"
    blob.write_bytes(b"x" * 100)
    link = folder / "snapshots" / "c1" / "weights.bin"
    try:
        link.symlink_to(blob)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    assert (
        blob_bytes(
            tmp_path,
            "model",
            "org/name",
            commit="c1",
            file_blobs={"weights.bin": "aaa"},
        )
        == 100
    )


def test_blob_bytes_ignores_old_snapshot_when_target_commit_differs(tmp_path):
    folder = make_cached_repo(
        tmp_path, "model", "org/name", ["old_c"], ref_main="old_c"
    )
    (folder / "snapshots" / "old_c" / "moved.bin").write_bytes(b"x" * 500)
    assert (
        blob_bytes(
            tmp_path,
            "model",
            "org/name",
            commit="new_c",
            file_blobs={"moved.bin": "new_hash"},
        )
        == 0
    )


def test_blob_bytes_counts_snapshot_regular_files_without_metadata(tmp_path):
    folder = make_cached_repo(
        tmp_path, "model", "org/name", ["c1"], ref_main="c1"
    )
    (folder / "snapshots" / "c1" / "moved.bin").write_bytes(b"x" * 120)
    assert blob_bytes(tmp_path, "model", "org/name") == 120


def test_blob_bytes_skips_snapshot_files_that_vanish_mid_scan(
    tmp_path, monkeypatch
):
    folder = make_cached_repo(
        tmp_path, "model", "org/name", ["c1"], ref_main="c1"
    )
    target = folder / "snapshots" / "c1" / "moved.bin"
    target.write_bytes(b"x" * 120)
    monkeypatch.setattr(cache_mod, "_safe_size", lambda p: None)
    assert blob_bytes(tmp_path, "model", "org/name") == 0


def test_blob_bytes_zero_when_repo_not_cached(tmp_path):
    assert blob_bytes(tmp_path, "model", "org/name") == 0


def test_blob_bytes_skips_files_that_vanish_mid_scan(tmp_path, monkeypatch):
    from pathlib import Path

    blobs = tmp_path / "models--org--name" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "aaa").write_bytes(b"x" * 100)

    def deny_stat(self, *args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(Path, "stat", deny_stat)
    assert blob_bytes(tmp_path, "model", "org/name") == 0


def test_free_bytes_existing_dir(tmp_path):
    free = free_bytes(tmp_path)
    assert isinstance(free, int)
    assert free > 0


def test_free_bytes_walks_up_to_existing_ancestor(tmp_path):
    assert free_bytes(tmp_path / "not" / "yet" / "created") == free_bytes(
        tmp_path
    )


def test_free_bytes_none_on_oserror(tmp_path, monkeypatch):
    def deny_usage(path):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(cache_mod.shutil, "disk_usage", deny_usage)
    assert free_bytes(tmp_path) is None
