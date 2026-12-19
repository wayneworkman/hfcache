import sys

import pytest

import hfcache.cli as cli_mod
from hfcache import __version__
from hfcache.cache import CacheEntry
from hfcache.cli import format_bytes, main, normalize_repo_id
from hfcache.download import HfcacheError, RepoMetadata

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
        cli_mod, "repo_metadata", lambda repo_id, repo_type: RepoMetadata()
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


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("git@hf.co:Qwen/Qwen3.6-27B.git", ("Qwen/Qwen3.6-27B", None)),
        ("git@hf.co:Qwen/Qwen3.6-27B", ("Qwen/Qwen3.6-27B", None)),
        (
            "git@huggingface.co:datasets/org/corpus.git",
            ("org/corpus", "dataset"),
        ),
        ("ssh://git@hf.co/Qwen/Qwen3.6-27B.git", ("Qwen/Qwen3.6-27B", None)),
        (
            "ssh://git@huggingface.co/datasets/org/corpus",
            ("org/corpus", "dataset"),
        ),
    ],
)
def test_normalize_ssh_git_clone_urls(raw, expected):
    assert normalize_repo_id(raw) == expected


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
    assert "stdout / stderr contract" in out
    assert "HF_HUB_CACHE" in out
    assert "exit codes:" in out
    assert "examples:" in out


def test_subcommand_help_documents_options_and_output_contract(capsys):
    for cmd, expected in (
        ("get", "HF_HUB_OFFLINE=1"),
        ("path", "restrict lookup to this repo type"),
        ("ls", "<repo_type>\\t<repo_id>\\t<size_on_disk>\\t<snapshot_path>"),
    ):
        with pytest.raises(SystemExit) as excinfo:
            main([cmd, "--help"])
        assert excinfo.value.code == 0
        assert expected in capsys.readouterr().out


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
        cli_mod,
        "repo_metadata",
        lambda repo_id, repo_type: RepoMetadata("Org/Name", None),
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
        lambda repo_id, repo_type: RepoMetadata(
            "Org/Name", 100 * 1024**2, "sha1", {"w.bin": "etag1"}
        ),
    )

    def record_blob_bytes(
        cache_dir, repo_type, repo_id, *, commit=None, file_blobs=None
    ):
        seen.update(repo_id=repo_id, commit=commit, file_blobs=file_blobs)
        return 90 * 1024**2

    monkeypatch.setattr(cli_mod, "blob_bytes", record_blob_bytes)
    monkeypatch.setattr(cli_mod, "free_bytes", lambda cache_dir: 50 * 1024**2)
    monkeypatch.setattr(
        cli_mod, "download", lambda repo_id, repo_type, cache_dir: "/cache/snap"
    )
    assert main(["org/name"]) == 0
    out, err = capsys.readouterr()
    assert seen == {
        "repo_id": "Org/Name",
        "commit": "sha1",
        "file_blobs": {"w.bin": "etag1"},
    }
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
        cli_mod,
        "repo_metadata",
        lambda repo_id, repo_type: RepoMetadata(repo_id, total),
    )
    monkeypatch.setattr(
        cli_mod,
        "blob_bytes",
        lambda cache_dir, repo_type, repo_id, **kwargs: already,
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


def test_non_hf_ssh_url_reports_invalid_repo_not_revision_pinning(
    cache_env, capsys
):
    assert main(["git@github.com:org/name.git"]) == 1
    err = capsys.readouterr().err
    assert "invalid repo id" in err
    assert "revision pinning" not in err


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


def test_get_cache_dir_overrides_configured_cache(
    cache_env, tmp_path, monkeypatch, capsys
):
    target = tmp_path / "elsewhere"
    seen = {}

    def fake_download(repo_id, repo_type, cache_dir):
        seen["cache_dir"] = cache_dir
        return "/snap"

    monkeypatch.setattr(cli_mod, "download", fake_download)
    assert main(["org/name", "--type", "model", "--cache-dir", str(target)]) == 0
    out, err = capsys.readouterr()
    assert seen["cache_dir"] == target
    assert f"in {target}" in err
    assert out == "/snap\n"


def test_cache_dir_before_repo_id_is_implicit_get(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake_download(repo_id, repo_type, cache_dir):
        seen["cache_dir"] = cache_dir
        return "/snap"

    monkeypatch.setattr(cli_mod, "download", fake_download)
    assert main(["--cache-dir", str(tmp_path), "--type", "model", "org/name"]) == 0
    assert seen["cache_dir"] == tmp_path


def test_cache_dir_suppresses_config_warning(tmp_path, monkeypatch, capsys):
    # Nothing configured in the environment, but --cache-dir says where.
    monkeypatch.setattr(cli_mod, "list_cache", lambda cache_dir: ([], []))
    assert main(["ls", "--cache-dir", str(tmp_path)]) == 0
    assert "warning" not in capsys.readouterr().err


def test_cache_dir_relative_is_made_absolute(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    make_cached_repo(tmp_path / "rel", "model", "org/name", ["abc"], ref_main="abc")
    assert main(["path", "org/name", "--cache-dir", "rel"]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == str(tmp_path / "rel" / "models--org--name" / "snapshots" / "abc")
    assert "is relative" not in err


def test_cache_dir_expands_user(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    seen = {}

    def fake_list(cache_dir):
        seen["cache_dir"] = cache_dir
        return [], []

    monkeypatch.setattr(cli_mod, "list_cache", fake_list)
    assert main(["ls", "--cache-dir", "~/models"]) == 0
    assert seen["cache_dir"] == tmp_path / "models"


def test_path_with_cache_dir_ignores_configured_cache(cache_env, tmp_path, capsys):
    other = tmp_path / "other"
    make_cached_repo(other, "model", "org/name", ["abc"], ref_main="abc")
    assert main(["path", "org/name"]) == 1
    capsys.readouterr()
    assert main(["path", "org/name", "--cache-dir", str(other)]) == 0
    assert capsys.readouterr().out.strip().startswith(str(other))


def test_quote_path_plain(monkeypatch):
    monkeypatch.setattr(cli_mod.os, "name", "posix")
    assert cli_mod.quote_path("/a/b c") == "'/a/b c'"


def test_quote_path_escapes_single_quote(monkeypatch):
    monkeypatch.setattr(cli_mod.os, "name", "posix")
    assert cli_mod.quote_path("/it's") == "'/it'\\''s'"


def test_quote_path_windows_uses_double_quotes(monkeypatch):
    monkeypatch.setattr(cli_mod.os, "name", "nt")
    assert cli_mod.quote_path(r"C:\my models\it's") == r'"C:\my models\it' + "'" + r's"'
    assert cli_mod.quote_path('C:\\weird"dir') == '"C:\\weird""dir"'


class _FakeTty:
    def __init__(self):
        self.parts = []

    def write(self, text):
        self.parts.append(text)

    def flush(self):
        pass

    def isatty(self):
        return True


def test_result_on_terminal_is_labeled_quoted_and_last(cache_env, monkeypatch):
    fake = _FakeTty()
    monkeypatch.setattr(sys, "stdout", fake)
    monkeypatch.setattr(
        cli_mod, "download", lambda repo_id, repo_type, cache_dir: "/c/snap"
    )
    assert main(["org/corpus", "--type", "dataset"]) == 0
    quoted = cli_mod.quote_path("/c/snap")
    assert "".join(fake.parts) == f"\nDataset snapshot path:\n  {quoted}\n\n"


def test_path_on_terminal_is_labeled(cache_env, monkeypatch):
    make_cached_repo(cache_env, "model", "org/name", ["abc"], ref_main="abc")
    fake = _FakeTty()
    monkeypatch.setattr(sys, "stdout", fake)
    assert main(["path", "org/name"]) == 0
    lines = "".join(fake.parts).splitlines()
    snapshot = cache_env / "models--org--name" / "snapshots" / "abc"
    assert lines[1] == "Model snapshot path:"
    assert lines[2] == f"  {cli_mod.quote_path(str(snapshot))}"


@pytest.mark.parametrize("command", ["get", "path", "ls"])
def test_cache_dir_listed_in_subcommand_help(command, capsys):
    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])
    assert exc.value.code == 0
    assert "--cache-dir DIR" in capsys.readouterr().out


def test_cache_dir_without_value_exits_2(cache_env, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["get", "org/name", "--cache-dir"])
    assert exc.value.code == 2
    assert "--cache-dir" in capsys.readouterr().err


@pytest.mark.parametrize("empty", ["", "   "])
def test_empty_cache_dir_is_rejected(cache_env, empty, capsys):
    assert main(["ls", "--cache-dir", empty]) == 1
    err = capsys.readouterr().err
    assert "--cache-dir cannot be empty" in err


def test_space_check_measures_cache_dir(cache_env, tmp_path, monkeypatch, capsys):
    target = tmp_path / "big-disk"
    _space_stubs(monkeypatch, total=50 * 1024**3, already=0, free=0)
    measured = {}

    def record_free(cache_dir):
        measured["free"] = cache_dir
        return 10 * 1024**3

    def record_blobs(cache_dir, repo_type, repo_id, **kwargs):
        measured["blobs"] = cache_dir
        return 0

    monkeypatch.setattr(cli_mod, "free_bytes", record_free)
    monkeypatch.setattr(cli_mod, "blob_bytes", record_blobs)
    assert main(["org/big-model", "--cache-dir", str(target)]) == 1
    out, err = capsys.readouterr()
    assert measured == {"free": target, "blobs": target}
    assert f"not enough free disk space at {target}" in err
    assert out == ""


def test_ls_with_cache_dir_lists_that_cache(cache_env, tmp_path, monkeypatch, capsys):
    target = tmp_path / "other"
    entries = [CacheEntry("dataset", "org/corpus", "3.0M", str(target / "snap"))]

    def fake_list(cache_dir):
        assert cache_dir == target
        return entries, []

    monkeypatch.setattr(cli_mod, "list_cache", fake_list)
    assert main(["ls", "--cache-dir", str(target)]) == 0
    assert capsys.readouterr().out == f"dataset\torg/corpus\t3.0M\t{target / 'snap'}\n"


def test_ls_empty_cache_dir_names_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli_mod, "list_cache", lambda cache_dir: ([], []))
    assert main(["ls", "--cache-dir", str(tmp_path)]) == 0
    assert f"cache at {tmp_path} is empty" in capsys.readouterr().err


def test_path_missing_from_cache_dir_names_it_and_suggests_flag(
    cache_env, tmp_path, capsys
):
    target = tmp_path / "other"
    assert main(["path", "org/name", "--cache-dir", str(target)]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert f"not in the cache at {target}" in err
    assert f"hfcache org/name --cache-dir {target}" in err


def test_path_missing_with_spaced_cache_dir_quotes_suggested_flag(
    cache_env, tmp_path, capsys
):
    target = tmp_path / "my cache"
    assert main(["path", "org/name", "--cache-dir", str(target)]) == 1
    err = capsys.readouterr().err
    assert f"--cache-dir {cli_mod.quote_path(str(target))}" in err


def test_path_empty_snapshot_with_cache_dir_suggests_flag(tmp_path, capsys):
    make_cached_repo(tmp_path, "model", "org/name", ["abc"], ref_main="abc")
    assert main(["path", "org/name", "--cache-dir", str(tmp_path)]) == 0
    err = capsys.readouterr().err
    assert f"re-run `hfcache org/name --cache-dir {tmp_path}`" in err


def test_get_error_with_cache_dir_includes_flag_in_hint(
    tmp_path, monkeypatch, capsys
):
    def raise_offline(repo_id):
        raise HfcacheError(
            f"try `hfcache path {repo_id}`",
            with_flag=lambda flag: f"try `hfcache path {repo_id}{flag}`",
        )

    monkeypatch.setattr(cli_mod, "detect_repo_type", raise_offline)
    assert main(["org/name", "--cache-dir", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert f"try `hfcache path org/name --cache-dir {tmp_path}`" in err


def test_cache_dir_before_ls_subcommand_lists_not_downloads(
    tmp_path, monkeypatch, capsys
):
    seen = {}

    def fake_list(cache_dir):
        seen["cache_dir"] = cache_dir
        return [], []

    monkeypatch.setattr(cli_mod, "list_cache", fake_list)
    assert main(["--cache-dir", str(tmp_path), "ls"]) == 0
    assert seen["cache_dir"] == tmp_path
    assert main([f"--cache-dir={tmp_path}", "ls"]) == 0


def test_cache_dir_and_type_before_path_subcommand(tmp_path, capsys):
    make_cached_repo(tmp_path, "dataset", "org/corpus", ["c"], ref_main="c")
    assert (
        main(["--cache-dir", str(tmp_path), "--type", "dataset", "path", "org/corpus"])
        == 0
    )
    assert capsys.readouterr().out.strip() == str(
        tmp_path / "datasets--org--corpus" / "snapshots" / "c"
    )


def test_cache_dir_before_explicit_get_ls_repo(tmp_path, monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(
        cli_mod, "detect_repo_type", lambda repo_id: ("model", repo_id)
    )

    def fake_download(repo_id, repo_type, cache_dir):
        seen.update(repo_id=repo_id, cache_dir=cache_dir)
        return "/snap"

    monkeypatch.setattr(cli_mod, "download", fake_download)
    assert main(["--cache-dir", str(tmp_path), "get", "ls"]) == 0
    assert seen == {"repo_id": "ls", "cache_dir": tmp_path}


def test_double_dash_treats_subcommand_name_as_repo_id(
    cache_env, monkeypatch, capsys
):
    seen = {}
    monkeypatch.setattr(
        cli_mod, "detect_repo_type", lambda repo_id: ("model", repo_id)
    )

    def fake_download(repo_id, repo_type, cache_dir):
        seen["repo_id"] = repo_id
        return "/snap"

    monkeypatch.setattr(cli_mod, "download", fake_download)
    assert main(["--", "ls"]) == 0
    assert seen["repo_id"] == "ls"


def test_invalid_flag_before_ls_exits_2_without_downloading(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--force", "ls"])
    assert exc.value.code == 2


def test_cache_dir_collapses_parent_segments_and_expands_env(
    tmp_path, monkeypatch, capsys
):
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    target = tmp_path / "a" / "hf"
    make_cached_repo(target, "model", "org/name", ["abc"], ref_main="abc")
    monkeypatch.chdir(sub)
    assert main(["path", "org/name", "--cache-dir", "../hf"]) == 0
    out = capsys.readouterr().out.strip()
    assert ".." not in out
    assert out == str(target / "models--org--name" / "snapshots" / "abc")

    monkeypatch.setenv("HFCACHE_TEST_DIR", str(tmp_path))
    assert main(["path", "org/name", "--cache-dir", "$HFCACHE_TEST_DIR/a/hf"]) == 0
    assert capsys.readouterr().out.strip() == str(
        target / "models--org--name" / "snapshots" / "abc"
    )


def test_cache_dir_with_type_on_path_command(cache_env, tmp_path, capsys):
    other = tmp_path / "other"
    make_cached_repo(other, "dataset", "org/corpus", ["c"], ref_main="c")
    assert main(["path", "org/corpus", "--cache-dir", str(other), "--type", "model"]) == 1
    capsys.readouterr()
    assert main(["path", "org/corpus", "--type", "dataset", "--cache-dir", str(other)]) == 0
    assert capsys.readouterr().out.strip() == str(
        other / "datasets--org--corpus" / "snapshots" / "c"
    )


def test_get_piped_output_is_exactly_the_bare_path(
    cache_env, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        cli_mod, "download", lambda repo_id, repo_type, cache_dir: "/c/it's here"
    )
    assert main(["org/name", "--type", "model", "--cache-dir", str(tmp_path)]) == 0
    out, err = capsys.readouterr()
    assert out == "/c/it's here\n"  # no label, no quotes, nothing else
    assert "snapshot path" not in err


class _Recorder:
    """A stream that logs writes and flushes into a shared event list."""

    def __init__(self, name, events, tty):
        self.name = name
        self.events = events
        self.tty = tty

    def write(self, text):
        self.events.append((self.name, text))

    def flush(self):
        self.events.append((self.name, "<flush>"))

    def isatty(self):
        return self.tty


def test_terminal_result_flushes_progress_then_prints_last(cache_env, monkeypatch):
    events = []
    monkeypatch.setattr(sys, "stdout", _Recorder("out", events, tty=True))
    monkeypatch.setattr(sys, "stderr", _Recorder("err", events, tty=True))

    def fake_download(repo_id, repo_type, cache_dir):
        sys.stderr.write("Fetching 3 files: 100%|####| 3/3\r")
        return "/c/snap"

    monkeypatch.setattr(cli_mod, "download", fake_download)
    assert main(["org/name", "--type", "model"]) == 0
    flush_at = events.index(("err", "<flush>"))
    first_out = next(i for i, (name, _) in enumerate(events) if name == "out")
    assert flush_at < first_out
    # Nothing is written to stderr after the result starts.
    assert all(name == "out" for name, _ in events[first_out:])
    out = "".join(text for name, text in events if name == "out")
    quoted = cli_mod.quote_path("/c/snap")
    assert out == f"\nModel snapshot path:\n  {quoted}\n\n"


def test_terminal_result_quotes_path_with_spaces_and_apostrophe(
    cache_env, monkeypatch
):
    monkeypatch.setattr(cli_mod.os, "name", "posix")
    events = []
    monkeypatch.setattr(sys, "stdout", _Recorder("out", events, tty=True))
    monkeypatch.setattr(
        cli_mod, "download", lambda repo_id, repo_type, cache_dir: "/my models/it's"
    )
    assert main(["org/name", "--type", "model"]) == 0
    out = "".join(text for name, text in events if name == "out")
    assert out.splitlines()[2] == "  '/my models/it'\\''s'"


def test_terminal_result_with_cache_dir_shows_absolute_path(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    make_cached_repo(tmp_path / "rel", "dataset", "org/corpus", ["c"], ref_main="c")
    events = []
    monkeypatch.setattr(sys, "stdout", _Recorder("out", events, tty=True))
    assert main(["path", "org/corpus", "--cache-dir", "rel"]) == 0
    out = "".join(text for name, text in events if name == "out")
    snapshot = tmp_path / "rel" / "datasets--org--corpus" / "snapshots" / "c"
    quoted = cli_mod.quote_path(str(snapshot))
    assert out == f"\nDataset snapshot path:\n  {quoted}\n\n"


def test_terminal_error_prints_no_result_block(cache_env, monkeypatch, capsys):
    events = []
    monkeypatch.setattr(sys, "stdout", _Recorder("out", events, tty=True))
    assert main(["path", "org/missing"]) == 1
    assert [e for e in events if e[0] == "out" and e[1] != "<flush>"] == []
    assert "not in the cache" in capsys.readouterr().err


def test_print_result_accepts_path_objects(tmp_path, monkeypatch, capsys):
    cli_mod.print_result("model", tmp_path)
    assert capsys.readouterr().out == f"{tmp_path}\n"
    events = []
    monkeypatch.setattr(sys, "stdout", _Recorder("out", events, tty=True))
    cli_mod.print_result("model", tmp_path / "a b")
    out = "".join(text for name, text in events if name == "out")
    assert cli_mod.quote_path(str(tmp_path / "a b")) in out
