from types import SimpleNamespace

import httpx
import pytest
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)

import hfcache.download as download_mod
from hfcache.download import (
    HfcacheError,
    detect_repo_type,
    download,
    repo_metadata,
)


def _http_error(cls, message):
    request = httpx.Request("GET", "https://huggingface.co/api")
    return cls(message, response=httpx.Response(404, request=request))


class FakeApi:
    """repo_info stub driven by a {repo_type: outcome} table."""

    def __init__(self, outcomes):
        self.outcomes = outcomes
        self.calls = []

    def repo_info(self, repo_id, repo_type=None):
        self.calls.append((repo_id, repo_type))
        outcome = self.outcomes[repo_type]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _install_api(monkeypatch, outcomes):
    api = FakeApi(outcomes)
    monkeypatch.setattr(download_mod, "HfApi", lambda: api)
    return api


def test_detect_model(monkeypatch):
    api = _install_api(monkeypatch, {"model": object()})
    assert detect_repo_type("org/name") == ("model", "org/name")
    assert api.calls == [("org/name", "model")]


def test_detect_dataset_after_model_miss(monkeypatch):
    api = _install_api(
        monkeypatch,
        {"model": _http_error(RepositoryNotFoundError, "nope"), "dataset": object()},
    )
    assert detect_repo_type("org/corpus") == ("dataset", "org/corpus")
    assert api.calls == [("org/corpus", "model"), ("org/corpus", "dataset")]


def test_detect_adopts_hub_canonical_id(monkeypatch):
    # The Hub resolves ids case-insensitively; the id it reports back is the
    # canonical one and is what everything downstream must cache under.
    _install_api(
        monkeypatch, {"model": SimpleNamespace(id="Qwen/Qwen3.6-27B")}
    )
    assert detect_repo_type("qwen/qwen3.6-27b") == (
        "model",
        "Qwen/Qwen3.6-27B",
    )


def test_detect_gated_model(monkeypatch):
    _install_api(monkeypatch, {"model": _http_error(GatedRepoError, "gated")})
    with pytest.raises(HfcacheError, match="gated"):
        detect_repo_type("org/name")


def test_detect_gated_dataset(monkeypatch):
    _install_api(
        monkeypatch,
        {
            "model": _http_error(RepositoryNotFoundError, "nope"),
            "dataset": _http_error(GatedRepoError, "gated"),
        },
    )
    with pytest.raises(HfcacheError, match="gated"):
        detect_repo_type("org/corpus")


def test_detect_not_found_anywhere(monkeypatch):
    _install_api(
        monkeypatch,
        {
            "model": _http_error(RepositoryNotFoundError, "nope"),
            "dataset": _http_error(RepositoryNotFoundError, "nope"),
        },
    )
    with pytest.raises(HfcacheError, match="not found"):
        detect_repo_type("org/missing")


class MetaApi:
    """repo_info stub returning a fixed repo-info object (or raising)."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def repo_info(self, repo_id, repo_type=None, files_metadata=False):
        self.calls.append((repo_id, repo_type, files_metadata))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _sibling(size):
    return SimpleNamespace(size=size)


def _install_meta_api(monkeypatch, result):
    api = MetaApi(result)
    monkeypatch.setattr(download_mod, "HfApi", lambda: api)
    return api


def test_repo_metadata_sums_files(monkeypatch):
    api = _install_meta_api(
        monkeypatch,
        SimpleNamespace(siblings=[_sibling(100), _sibling(200), _sibling(50)]),
    )
    assert repo_metadata("org/name", "model") == ("org/name", 350)
    assert api.calls == [("org/name", "model", True)]


def test_repo_metadata_ignores_unknown_file_sizes(monkeypatch):
    _install_meta_api(
        monkeypatch, SimpleNamespace(siblings=[_sibling(100), _sibling(None)])
    )
    assert repo_metadata("org/name", "model") == ("org/name", 100)


def test_repo_metadata_no_size_when_no_siblings(monkeypatch):
    _install_meta_api(monkeypatch, SimpleNamespace(siblings=None))
    assert repo_metadata("org/name", "model") == ("org/name", None)


def test_repo_metadata_none_on_any_error(monkeypatch):
    _install_meta_api(monkeypatch, RuntimeError("boom"))
    assert repo_metadata("org/name", "model") == (None, None)


def test_repo_metadata_adopts_hub_canonical_id(monkeypatch):
    _install_meta_api(
        monkeypatch,
        SimpleNamespace(id="Qwen/Qwen3.6-27B", siblings=[_sibling(10)]),
    )
    assert repo_metadata("qwen/qwen3.6-27b", "model") == (
        "Qwen/Qwen3.6-27B",
        10,
    )


def test_download_returns_snapshot_path(monkeypatch, tmp_path):
    seen = {}

    def fake_snapshot_download(repo_id, repo_type, cache_dir):
        seen.update(repo_id=repo_id, repo_type=repo_type, cache_dir=cache_dir)
        return "/cache/models--org--name/snapshots/abc"

    monkeypatch.setattr(
        download_mod, "snapshot_download", fake_snapshot_download
    )
    result = download("org/name", "model", tmp_path)
    assert result == "/cache/models--org--name/snapshots/abc"
    assert seen == {
        "repo_id": "org/name",
        "repo_type": "model",
        "cache_dir": str(tmp_path),
    }


def test_download_gated(monkeypatch, tmp_path):
    def raise_gated(**kwargs):
        raise _http_error(GatedRepoError, "gated")

    monkeypatch.setattr(download_mod, "snapshot_download", raise_gated)
    with pytest.raises(HfcacheError, match="gated"):
        download("org/name", "model", tmp_path)


def test_download_not_found(monkeypatch, tmp_path):
    def raise_missing(**kwargs):
        raise _http_error(RepositoryNotFoundError, "nope")

    monkeypatch.setattr(download_mod, "snapshot_download", raise_missing)
    with pytest.raises(HfcacheError, match="not found"):
        download("org/name", "model", tmp_path)


def test_detect_network_down_suggests_offline_path(monkeypatch):
    _install_api(
        monkeypatch, {"model": httpx.ConnectError("Connection refused")}
    )
    with pytest.raises(HfcacheError, match="works offline"):
        detect_repo_type("org/name")


def test_detect_server_error(monkeypatch):
    _install_api(
        monkeypatch,
        {"model": _http_error(HfHubHTTPError, "500 Internal Server Error")},
    )
    with pytest.raises(HfcacheError, match="Hub returned an error"):
        detect_repo_type("org/name")


def test_download_network_down_suggests_offline_path(monkeypatch, tmp_path):
    def raise_timeout(**kwargs):
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(download_mod, "snapshot_download", raise_timeout)
    with pytest.raises(HfcacheError, match="works offline"):
        download("org/name", "model", tmp_path)


def test_download_server_error(monkeypatch, tmp_path):
    def raise_server_error(**kwargs):
        raise _http_error(HfHubHTTPError, "429 Too Many Requests")

    monkeypatch.setattr(download_mod, "snapshot_download", raise_server_error)
    with pytest.raises(HfcacheError, match="Hub returned an error"):
        download("org/name", "model", tmp_path)


def test_detect_offline_mode_enabled(monkeypatch):
    from huggingface_hub.errors import OfflineModeIsEnabled

    _install_api(monkeypatch, {"model": OfflineModeIsEnabled("offline")})
    with pytest.raises(HfcacheError, match="HF_HUB_OFFLINE"):
        detect_repo_type("org/name")


def test_download_offline_mode_not_mistaken_for_filesystem_error(
    monkeypatch, tmp_path
):
    from huggingface_hub.errors import OfflineModeIsEnabled

    def raise_offline(**kwargs):
        raise OfflineModeIsEnabled("offline")

    monkeypatch.setattr(download_mod, "snapshot_download", raise_offline)
    # OfflineModeIsEnabled subclasses OSError; it must not be reported as a
    # filesystem error.
    with pytest.raises(HfcacheError, match="HF_HUB_OFFLINE"):
        download("org/name", "model", tmp_path)


def test_download_local_miss_not_reported_as_filesystem_error(
    monkeypatch, tmp_path
):
    # A cache miss with the Hub unreachable (HF_HUB_OFFLINE=1, or the network
    # dropping mid-lookup) raises LocalEntryNotFoundError — a FileNotFoundError
    # subclass in hub 1.x, which used to land in the OSError handler and be
    # reported as "filesystem error while writing to <cache>".
    from huggingface_hub.errors import LocalEntryNotFoundError

    def raise_local_miss(**kwargs):
        raise LocalEntryNotFoundError(
            "Cannot find an appropriate cached snapshot folder for the "
            "specified revision on the local disk and outgoing traffic has "
            "been disabled."
        )

    monkeypatch.setattr(download_mod, "snapshot_download", raise_local_miss)
    with pytest.raises(HfcacheError) as excinfo:
        download("org/name", "model", tmp_path)
    message = str(excinfo.value)
    assert "filesystem error" not in message
    assert "not fully cached locally" in message
    assert "hfcache ls" in message


def test_download_filesystem_error(monkeypatch, tmp_path):
    def raise_disk_full(**kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(download_mod, "snapshot_download", raise_disk_full)
    with pytest.raises(HfcacheError, match="filesystem error"):
        download("org/name", "model", tmp_path)
