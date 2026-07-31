import sys

import pytest

import hfcache.cli as cli_mod
from hfcache import __version__
from hfcache.cache import CacheEntry
from hfcache.cli import format_bytes, main, normalize_repo_id
from hfcache.download import HfcacheError

from conftest import make_cached_repo


@pytest.fixture
def cache_env(tmp_path, monkeypatch):
    """Point HF_HUB_CACHE at a temp dir so no config warning fires."""
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    return tmp_path


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Fail loudly if any CLI test reaches the network-touching functions.

    Tests that expect these calls override them with their own stubs.
    """

    def guard(*args, **kwargs):
        raise AssertionError("unexpected network call")

    monkeypatch.setattr(cli_mod, "detect_repo_type", guard)
    monkeypatch.setattr(cli_mod, "download", guard)
    # Metadata lookup is best-effort; (None, None) skips canonicalization and
    # the disk-space check. Tests that need them override this stub.
    monkeypatch.setattr(
        cli_mod, "repo_metadata", lambda repo_id, repo_type: (None, None)
    )


def test_normalize_plain_id():
    assert normalize_repo_id("Qwen/Qwen3.6-27B") == ("Qwen/Qwen3.6-27B", None)


def test_normalize_strips_whitespace_and_slashes():
    assert normalize_repo_id("  org/name/ ") == ("org/name", None)


def test_normalize_model_url():
    assert normalize_repo_id("https://huggingface.co/Qwen/Qwen3.6-27B") == (
        "Qwen/Qwen3.6-27B",
        None,
    )


def test_normalize_dataset_url_hints_type():
    assert normalize_repo_id(
        "https://huggingface.co/datasets/wayneworkman2012/ww2-synthetic-corpus"
    ) == ("wayneworkman2012/ww2-synthetic-corpus", "dataset")


def test_normalize_bare_dataset_prefix():
    assert normalize_repo_id("datasets/org/corpus") == ("org/corpus", "dataset")


def test_normalize_browser_url_tree():
    assert normalize_repo_id("https://huggingface.co/Qwen/Qwen3.6-27B/tree/main") == (
        "Qwen/Qwen3.6-27B",
        None,
    )


@pytest.mark.parametrize("marker", sorted(cli_mod.URL_PATH_MARKERS))
def test_normalize_strips_every_url_path_marker(marker):
    # Guards the whole URL_PATH_MARKERS set, not just tree/blob.
    assert normalize_repo_id(
        f"https://huggingface.co/org/name/{marker}/main/some/file.txt"
    ) == ("org/name", None)


def test_normalize_browser_url_blob_with_file():
    assert normalize_repo_id(
        "https://huggingface.co/openai/gpt-oss-20b/blob/main/README.md"
    ) == ("openai/gpt-oss-20b", None)


def test_normalize_dataset_browser_url_tree():
    assert normalize_repo_id(
        "https://huggingface.co/datasets/org/corpus/tree/main/data"
    ) == ("org/corpus", "dataset")


def test_normalize_strips_query_string():
    assert normalize_repo_id(
        "https://huggingface.co/Qwen/Qwen3.6-27B?not-for-all-audiences=true"
    ) == ("Qwen/Qwen3.6-27B", None)


def test_normalize_strips_fragment():
    assert normalize_repo_id(
        "https://huggingface.co/Qwen/Qwen3.6-27B#model-card"
    ) == ("Qwen/Qwen3.6-27B", None)


def test_normalize_single_name_repo():
    assert normalize_repo_id("gpt2") == ("gpt2", None)


def test_normalize_single_name_repo_browser_url():
    assert normalize_repo_id("https://huggingface.co/gpt2/tree/main") == (
        "gpt2",
        None,
    )


def test_normalize_preserves_repo_named_like_marker():
    # Two segments only: "blob" here is the repo name, not a URL path marker.
    assert normalize_repo_id("org/blob") == ("org/blob", None)


def test_normalize_hf_scheme_uri():
    assert normalize_repo_id("hf://datasets/org/corpus") == (
        "org/corpus",
        "dataset",
    )
    assert normalize_repo_id("hf://Qwen/Qwen3.6-27B") == (
        "Qwen/Qwen3.6-27B",
        None,
    )


def test_normalize_uppercase_url_prefix_preserves_repo_case():
    assert normalize_repo_id("HTTPS://HUGGINGFACE.CO/Qwen/Qwen3.6-27B") == (
        "Qwen/Qwen3.6-27B",
        None,
    )


def test_normalize_www_url():
    assert normalize_repo_id("https://www.huggingface.co/org/name") == (
        "org/name",
        None,
    )


def test_normalize_git_clone_url():
    assert normalize_repo_id("https://huggingface.co/Qwen/Qwen3.6-27B.git") == (
        "Qwen/Qwen3.6-27B",
        None,
    )


def test_normalize_models_prefix_hints_type():
    assert normalize_repo_id("models/org/name") == ("org/name", "model")


def test_no_args_prints_help(capsys):
    assert main([]) == 1
    assert "usage: hfcache" in capsys.readouterr().err


def test_argv_defaults_to_sys_argv(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["hfcache"])
    assert main() == 1
    assert "usage: hfcache" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_flag_shows_top_level_help(flag, capsys):
    # TOP_LEVEL_FLAGS must keep -h/--help out of the implicit-get rewrite;
    # without it this would show `get`'s help instead.
    with pytest.raises(SystemExit) as excinfo:
        main([flag])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert "usage: hfcache" in out
    assert "{get,path,ls}" in out


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_unknown_flag_exits_2(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--bogus"])
    assert excinfo.value.code == 2


def test_get_without_repo_id_exits_2(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["get"])
    assert excinfo.value.code == 2


def test_invalid_type_choice_exits_2(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["get", "org/name", "--type", "space"])
    assert excinfo.value.code == 2


@pytest.mark.parametrize("bad", ["", "   ", "a/b/c", "org/na me", "/"])
def test_invalid_repo_id_is_rejected_before_any_network(cache_env, bad, capsys):
    assert main([bad]) == 1
    err = capsys.readouterr().err
    assert "error: invalid repo id" in err


@pytest.mark.parametrize("command", ["get", "path"])
def test_invalid_repo_id_rejected_for_all_commands(cache_env, command, capsys):
    assert main([command, "a/b/c"]) == 1
    assert "invalid repo id" in capsys.readouterr().err


def test_bare_repo_id_downloads_and_prints_path(
    cache_env, monkeypatch, capsys
):
    monkeypatch.setattr(
        cli_mod, "detect_repo_type", lambda repo_id: ("model", repo_id)
    )
    monkeypatch.setattr(
        cli_mod,
        "download",
        lambda repo_id, repo_type, cache_dir: "/cache/snapshots/abc",
    )
    assert main(["Qwen/Qwen3.6-27B"]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[-1] == "/cache/snapshots/abc"
    assert "caching model Qwen/Qwen3.6-27B" in err


def test_get_with_explicit_type_skips_detection(cache_env, monkeypatch, capsys):
    def fail_detect(repo_id):
        raise AssertionError("detection should not run")

    monkeypatch.setattr(cli_mod, "detect_repo_type", fail_detect)
    monkeypatch.setattr(
        cli_mod,
        "download",
        lambda repo_id, repo_type, cache_dir: f"/cache/{repo_type}",
    )
    assert main(["get", "org/corpus", "--type", "dataset"]) == 0
    assert capsys.readouterr().out.strip() == "/cache/dataset"


def test_dataset_url_hint_skips_detection(cache_env, monkeypatch, capsys):
    def fail_detect(repo_id):
        raise AssertionError("detection should not run")

    monkeypatch.setattr(cli_mod, "detect_repo_type", fail_detect)
    monkeypatch.setattr(
        cli_mod,
        "download",
        lambda repo_id, repo_type, cache_dir: f"/cache/{repo_type}/{repo_id}",
    )
    assert main(["https://huggingface.co/datasets/org/corpus"]) == 0
    assert capsys.readouterr().out.strip() == "/cache/dataset/org/corpus"


def test_get_reports_errors(cache_env, monkeypatch, capsys):
    def raise_error(repo_id):
        raise HfcacheError("org/missing was not found")

    monkeypatch.setattr(cli_mod, "detect_repo_type", raise_error)
    assert main(["get", "org/missing"]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "error: org/missing was not found" in err


def test_get_reports_download_time_errors(cache_env, monkeypatch, capsys):
    monkeypatch.setattr(
        cli_mod, "detect_repo_type", lambda repo_id: ("model", repo_id)
    )

    def raise_gated(repo_id, repo_type, cache_dir):
        raise HfcacheError("org/name exists as a model but is gated")

    monkeypatch.setattr(cli_mod, "download", raise_gated)
    assert main(["org/name"]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "gated" in err


def test_explicit_type_beats_dataset_url_hint(cache_env, monkeypatch, capsys):
    monkeypatch.setattr(
        cli_mod,
        "download",
        lambda repo_id, repo_type, cache_dir: f"/cache/{repo_type}",
    )
    assert (
        main(["https://huggingface.co/datasets/org/dual", "--type", "model"]) == 0
    )
    assert capsys.readouterr().out.strip() == "/cache/model"


def test_get_lowercase_id_reuses_canonical_cache_folder(
    cache_env, monkeypatch, capsys
):
    # The original bug: `hfcache qwen/qwen3.6-27B` re-downloaded 52 GB into
    # models--qwen--qwen3.6-27B alongside the existing canonical folder. The
    # download must run under the Hub's canonical id, with a warning.
    seen = {}
    monkeypatch.setattr(
        cli_mod,
        "detect_repo_type",
        lambda repo_id: ("model", "Qwen/Qwen3.6-27B"),
    )

    def record_download(repo_id, repo_type, cache_dir):
        seen["repo_id"] = repo_id
        return "/cache/models--Qwen--Qwen3.6-27B/snapshots/abc"

    monkeypatch.setattr(cli_mod, "download", record_download)
    assert main(["qwen/qwen3.6-27B"]) == 0
    out, err = capsys.readouterr()
    assert seen["repo_id"] == "Qwen/Qwen3.6-27B"
    assert "caching model Qwen/Qwen3.6-27B" in err
    assert "qwen/qwen3.6-27B is known on the Hub as Qwen/Qwen3.6-27B" in err
    assert out.strip() == "/cache/models--Qwen--Qwen3.6-27B/snapshots/abc"


def test_get_canonicalizes_when_type_is_explicit(cache_env, monkeypatch, capsys):
    # With --type (or a URL hint) detection is skipped; canonicalization must
    # still happen via the metadata lookup.
    seen = {}
    monkeypatch.setattr(
        cli_mod, "repo_metadata", lambda repo_id, repo_type: ("Org/Name", None)
    )

    def record_download(repo_id, repo_type, cache_dir):
        seen["repo_id"] = repo_id
        return "/cache/snap"

    monkeypatch.setattr(cli_mod, "download", record_download)
    assert main(["org/name", "--type", "model"]) == 0
    assert seen["repo_id"] == "Org/Name"
    assert "canonical" in capsys.readouterr().err


def test_get_follows_hub_rename_to_new_canonical_id(
    cache_env, monkeypatch, capsys
):
    # The Hub redirects renamed/moved repos the same way it resolves casing;
    # the canonical id from the response is what gets cached.
    seen = {}
    monkeypatch.setattr(
        cli_mod, "detect_repo_type", lambda repo_id: ("model", "new-org/name")
    )

    def record_download(repo_id, repo_type, cache_dir):
        seen["repo_id"] = repo_id
        return "/cache/snap"

    monkeypatch.setattr(cli_mod, "download", record_download)
    assert main(["old-org/name"]) == 0
    assert seen["repo_id"] == "new-org/name"
    err = capsys.readouterr().err
    assert "old-org/name is known on the Hub as new-org/name" in err


def test_get_no_canonical_warning_when_id_matches(cache_env, monkeypatch, capsys):
    monkeypatch.setattr(
        cli_mod, "detect_repo_type", lambda repo_id: ("model", repo_id)
    )
    monkeypatch.setattr(
        cli_mod, "download", lambda repo_id, repo_type, cache_dir: "/cache/snap"
    )
    assert main(["Org/Name"]) == 0
    assert "is known on the Hub as" not in capsys.readouterr().err


def test_space_check_counts_existing_blobs_under_canonical_id(
    cache_env, monkeypatch, capsys
):
    # Already-downloaded blobs live under the canonical folder; the space
    # check must subtract them even when the user typed a different case.
    seen = {}
    monkeypatch.setattr(
        cli_mod, "detect_repo_type", lambda repo_id: ("model", "Org/Name")
    )
    monkeypatch.setattr(
        cli_mod,
        "repo_metadata",
        lambda repo_id, repo_type: ("Org/Name", 100 * 1024**2),
    )

    def record_blob_bytes(cache_dir, repo_type, repo_id):
        seen["repo_id"] = repo_id
        return 90 * 1024**2

    monkeypatch.setattr(cli_mod, "blob_bytes", record_blob_bytes)
    monkeypatch.setattr(cli_mod, "free_bytes", lambda cache_dir: 50 * 1024**2)
    monkeypatch.setattr(
        cli_mod, "download", lambda repo_id, repo_type, cache_dir: "/cache/snap"
    )
    assert main(["org/name"]) == 0
    out, err = capsys.readouterr()
    assert seen["repo_id"] == "Org/Name"
    assert "10.0 MB to download" in err


def test_path_matches_cache_entry_case_insensitively(
    cache_env, case_sensitive_fs, capsys
):
    folder = make_cached_repo(
        cache_env, "model", "Qwen/Qwen3.6-27B", ["abc"], ref_main="abc"
    )
    (folder / "snapshots" / "abc" / "config.json").write_text("{}")
    assert main(["path", "qwen/qwen3.6-27B"]) == 0
    out = capsys.readouterr().out.strip()
    assert out == str(
        cache_env / "models--Qwen--Qwen3.6-27B" / "snapshots" / "abc"
    )


def test_single_name_repo_end_to_end(cache_env, monkeypatch, capsys):
    monkeypatch.setattr(
        cli_mod, "detect_repo_type", lambda repo_id: ("model", repo_id)
    )
    monkeypatch.setattr(
        cli_mod,
        "download",
        lambda repo_id, repo_type, cache_dir: f"/cache/{repo_id}",
    )
    assert main(["gpt2"]) == 0
    assert capsys.readouterr().out.strip() == "/cache/gpt2"


def test_flag_before_repo_id_is_implicit_get(cache_env, monkeypatch, capsys):
    monkeypatch.setattr(
        cli_mod,
        "download",
        lambda repo_id, repo_type, cache_dir: f"/cache/{repo_type}",
    )
    assert main(["--type", "dataset", "org/corpus"]) == 0
    assert capsys.readouterr().out.strip() == "/cache/dataset"


def test_repo_named_like_a_command_works_via_get(cache_env, monkeypatch, capsys):
    monkeypatch.setattr(
        cli_mod, "detect_repo_type", lambda repo_id: ("model", repo_id)
    )
    monkeypatch.setattr(
        cli_mod,
        "download",
        lambda repo_id, repo_type, cache_dir: f"/cache/{repo_id}",
    )
    assert main(["get", "ls"]) == 0
    assert capsys.readouterr().out.strip() == "/cache/ls"


@pytest.mark.parametrize(
    "space_input",
    ["https://huggingface.co/spaces/org/app", "spaces/org/app"],
)
def test_spaces_are_rejected_with_clear_message(cache_env, space_input, capsys):
    assert main([space_input]) == 1
    err = capsys.readouterr().err
    assert "Space" in err
    assert "models and datasets only" in err


def test_keyboard_interrupt_exits_130(cache_env, monkeypatch, capsys):
    monkeypatch.setattr(
        cli_mod, "detect_repo_type", lambda repo_id: ("model", repo_id)
    )

    def raise_interrupt(repo_id, repo_type, cache_dir):
        raise KeyboardInterrupt()

    monkeypatch.setattr(cli_mod, "download", raise_interrupt)
    assert main(["org/name"]) == 130
    assert "interrupted" in capsys.readouterr().err


def test_broken_pipe_exits_141_silently(cache_env, monkeypatch, capsys):
    def raise_pipe(cache_dir):
        raise BrokenPipeError()

    monkeypatch.setattr(cli_mod, "list_cache", raise_pipe)
    redirected = {}
    monkeypatch.setattr(cli_mod.os, "open", lambda path, flags: 99)
    monkeypatch.setattr(
        cli_mod.os, "dup2", lambda src, dst: redirected.update(src=src, dst=dst)
    )
    assert main(["ls"]) == 141
    assert redirected == {"src": 99, "dst": 1}


def test_format_bytes():
    assert format_bytes(0) == "0 B"
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KB"
    assert format_bytes(54.2 * 1024**3) == "54.2 GB"
    assert format_bytes(3 * 1024**5) == "3.0 PB"


def _space_stubs(monkeypatch, total, already, free):
    monkeypatch.setattr(
        cli_mod, "repo_metadata", lambda repo_id, repo_type: (repo_id, total)
    )
    monkeypatch.setattr(
        cli_mod, "blob_bytes", lambda cache_dir, repo_type, repo_id: already
    )
    monkeypatch.setattr(cli_mod, "free_bytes", lambda cache_dir: free)
    monkeypatch.setattr(
        cli_mod, "detect_repo_type", lambda repo_id: ("model", repo_id)
    )
    monkeypatch.setattr(
        cli_mod, "download", lambda repo_id, repo_type, cache_dir: "/cache/snap"
    )


def test_get_blocks_when_disk_space_insufficient(cache_env, monkeypatch, capsys):
    _space_stubs(
        monkeypatch, total=50 * 1024**3, already=0, free=10 * 1024**3
    )

    def never_download(repo_id, repo_type, cache_dir):
        raise AssertionError("download must not start")

    monkeypatch.setattr(cli_mod, "download", never_download)
    assert main(["org/big-model"]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert "not enough free disk space" in err
    assert "50.0 GB" in err
    assert "10.0 GB" in err
    assert "--force" in err


def test_get_force_overrides_space_check(cache_env, monkeypatch, capsys):
    _space_stubs(
        monkeypatch, total=50 * 1024**3, already=0, free=10 * 1024**3
    )
    assert main(["org/big-model", "--force"]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == "/cache/snap"
    assert "50.0 GB to download" in err


def test_get_space_check_subtracts_cached_blobs(cache_env, monkeypatch, capsys):
    # 50 GB repo, 45 GB already cached: only 5 GB needed, 10 GB free — fits.
    _space_stubs(
        monkeypatch,
        total=50 * 1024**3,
        already=45 * 1024**3,
        free=10 * 1024**3,
    )
    assert main(["org/big-model"]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == "/cache/snap"
    assert "5.0 GB to download" in err
    assert "10.0 GB free" in err


def test_get_space_check_allows_exact_fit(cache_env, monkeypatch, capsys):
    # The check is strictly `remaining > free`: an exact fit must proceed.
    _space_stubs(
        monkeypatch, total=10 * 1024**3, already=0, free=10 * 1024**3
    )
    assert main(["org/model"]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == "/cache/snap"
    assert "10.0 GB to download, 10.0 GB free" in err


def test_get_space_note_zero_when_fully_cached(cache_env, monkeypatch, capsys):
    # Everything already in the blobs dir: nothing to download, so low free
    # space must not block the (verification-only) run.
    _space_stubs(
        monkeypatch,
        total=10 * 1024**3,
        already=10 * 1024**3,
        free=1 * 1024**3,
    )
    assert main(["org/model"]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == "/cache/snap"
    assert "0 B to download" in err


def test_get_space_check_skipped_when_free_unknown(
    cache_env, monkeypatch, capsys
):
    _space_stubs(monkeypatch, total=50 * 1024**3, already=0, free=None)
    assert main(["org/big-model"]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == "/cache/snap"
    assert "to download" not in err


def test_get_space_check_skipped_when_size_unknown(
    cache_env, monkeypatch, capsys
):
    monkeypatch.setattr(
        cli_mod, "detect_repo_type", lambda repo_id: ("model", repo_id)
    )
    monkeypatch.setattr(
        cli_mod, "download", lambda repo_id, repo_type, cache_dir: "/cache/snap"
    )
    assert main(["org/name"]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == "/cache/snap"
    assert "to download" not in err


def test_ls_surfaces_corrupted_cache_entries(cache_env, monkeypatch, capsys):
    entries = [CacheEntry("model", "org/good", "1G", "/cache/good")]
    scan_warnings = ["Snapshots dir doesn't exist: /cache/models--org--broken"]
    monkeypatch.setattr(
        cli_mod, "list_cache", lambda cache_dir: (entries, scan_warnings)
    )
    assert main(["ls"]) == 0
    out, err = capsys.readouterr()
    assert "org/good" in out
    assert "corrupted cache entry skipped" in err
    assert "models--org--broken" in err


def test_python_m_entry_point(monkeypatch, capsys):
    import runpy

    monkeypatch.setattr(sys, "argv", ["hfcache"])
    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("hfcache", run_name="__main__")
    assert excinfo.value.code == 1
    assert "usage: hfcache" in capsys.readouterr().err


def test_ls_cache_path_is_a_file(tmp_path, monkeypatch, capsys):
    not_a_dir = tmp_path / "notadir"
    not_a_dir.write_text("oops")
    monkeypatch.setenv("HF_HUB_CACHE", str(not_a_dir))
    assert main(["ls"]) == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert "notadir" in err


def test_revision_pinning_rejected_with_hint(cache_env, capsys):
    assert main(["org/name@abc123"]) == 1
    err = capsys.readouterr().err
    assert "revision pinning" in err
    assert "not supported" in err


def test_ls_with_extra_argument_exits_2(cache_env, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["ls", "extra"])
    assert excinfo.value.code == 2


def test_multiple_repo_ids_exit_2(cache_env, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["org/a", "org/b"])
    assert excinfo.value.code == 2


def test_warns_on_relative_cache_path(monkeypatch, capsys):
    monkeypatch.setenv("HF_HUB_CACHE", "relative/cache")
    monkeypatch.setattr(cli_mod, "list_cache", lambda cache_dir: ([], []))
    assert main(["ls"]) == 0
    assert "relative" in capsys.readouterr().err


def test_path_warns_on_empty_snapshot(cache_env, capsys):
    make_cached_repo(cache_env, "model", "org/name", ["abc"], ref_main="abc")
    assert main(["path", "org/name"]) == 0
    out, err = capsys.readouterr()
    assert out.strip().endswith("abc")
    assert "may have been interrupted" in err


def test_path_no_warning_when_snapshot_has_files(cache_env, capsys):
    folder = make_cached_repo(
        cache_env, "model", "org/name", ["abc"], ref_main="abc"
    )
    (folder / "snapshots" / "abc" / "config.json").write_text("{}")
    assert main(["path", "org/name"]) == 0
    out, err = capsys.readouterr()
    assert out.strip().endswith("abc")
    assert "interrupted" not in err


def test_path_emptiness_check_survives_oserror(cache_env, monkeypatch, capsys):
    from pathlib import Path

    make_cached_repo(cache_env, "model", "org/name", ["abc"], ref_main="abc")

    def deny_iterdir(self):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "iterdir", deny_iterdir)
    assert main(["path", "org/name"]) == 0
    out, err = capsys.readouterr()
    assert out.strip().endswith("abc")
    assert "interrupted" not in err


def test_path_prints_cached_snapshot(cache_env, capsys):
    make_cached_repo(cache_env, "model", "org/name", ["abc"], ref_main="abc")
    assert main(["path", "org/name"]) == 0
    out = capsys.readouterr().out.strip()
    assert out == str(cache_env / "models--org--name" / "snapshots" / "abc")


def test_path_missing_repo(cache_env, capsys):
    assert main(["path", "org/name"]) == 1
    err = capsys.readouterr().err
    assert "not in the cache" in err
    assert "hfcache org/name" in err


def test_path_respects_type_flag(cache_env, capsys):
    make_cached_repo(cache_env, "dataset", "org/corpus", ["c"], ref_main="c")
    assert main(["path", "org/corpus", "--type", "model"]) == 1


def test_ls_prints_entries(cache_env, monkeypatch, capsys):
    entries = [
        CacheEntry("model", "org/name", "1.2G", "/cache/snap"),
    ]
    monkeypatch.setattr(cli_mod, "list_cache", lambda cache_dir: (entries, []))
    assert main(["ls"]) == 0
    assert capsys.readouterr().out == "model\torg/name\t1.2G\t/cache/snap\n"


def test_ls_empty_cache(cache_env, monkeypatch, capsys):
    monkeypatch.setattr(cli_mod, "list_cache", lambda cache_dir: ([], []))
    assert main(["ls"]) == 0
    out, err = capsys.readouterr()
    assert out == ""
    assert "empty" in err


def test_warns_when_no_cache_config(monkeypatch, capsys):
    monkeypatch.setattr(cli_mod, "list_cache", lambda cache_dir: ([], []))
    assert main(["ls"]) == 0
    assert "warning: no HuggingFace cache location" in capsys.readouterr().err


def test_warns_on_deprecated_var(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(cli_mod, "list_cache", lambda cache_dir: ([], []))
    assert main(["ls"]) == 0
    assert "deprecated" in capsys.readouterr().err
