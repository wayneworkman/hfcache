"""Download repos into the hub cache via the huggingface_hub API."""

from __future__ import annotations

import importlib
from collections import namedtuple
from pathlib import Path
from typing import Callable

from huggingface_hub import HfApi, snapshot_download
from tqdm import tqdm as _std_tqdm
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
)

RepoMetadata = namedtuple(
    "RepoMetadata",
    "repo_id total_bytes commit file_blobs",
    defaults=(None, None, None, None),
)


def _transport_errors(
    modules: "tuple[str, ...]" = ("httpx", "httpx2"),
) -> "tuple[type[BaseException], ...]":
    """TransportError classes from whichever httpx major version hub uses.

    huggingface_hub 1.x uses httpx; 2.x moved to httpx2.
    """
    errors: list[type[BaseException]] = []
    for name in modules:
        try:
            mod = importlib.import_module(name)
        except ModuleNotFoundError:
            continue
        errors.append(mod.TransportError)
    return tuple(errors)


TRANSPORT_ERRORS = _transport_errors()


class HfcacheError(Exception):
    """A failure with a user-facing message (printed without a traceback)."""

    def __init__(
        self,
        message: str,
        *,
        with_flag: "Callable[[str], str] | None" = None,
    ) -> None:
        super().__init__(message)
        self._with_flag = with_flag

    def format(self, cache_flag: str = "") -> str:
        if cache_flag and self._with_flag is not None:
            return self._with_flag(cache_flag)
        return str(self)


def _gated_message(repo_id: str, repo_type: str) -> str:
    return (
        f"{repo_id} exists as a {repo_type} but is gated: make sure HF_TOKEN is "
        "set and you have accepted the repo's terms on huggingface.co"
    )


def _not_found_message(repo_id: str) -> str:
    return (
        f"{repo_id} was not found on the Hub as a model or a dataset "
        "(private repos require a valid HF_TOKEN)"
    )


def _network_message(
    repo_id: str, exc: BaseException, cache_flag: str = ""
) -> str:
    return (
        f"could not reach the Hub ({exc}); if {repo_id} is already cached, "
        f"`hfcache path {repo_id}{cache_flag}` works offline"
    )


def _network_error(repo_id: str, exc: BaseException) -> HfcacheError:
    return HfcacheError(
        _network_message(repo_id, exc),
        with_flag=lambda flag: _network_message(repo_id, exc, flag),
    )


def _hub_error_message(repo_id: str, exc: Exception) -> str:
    return f"the Hub returned an error for {repo_id}: {exc}"


def _local_miss_message(
    repo_id: str, exc: Exception, cache_flag: str = ""
) -> str:
    return (
        f"{repo_id} is not fully cached locally and the Hub could not be "
        f"reached to download the rest ({exc}); `hfcache ls{cache_flag}` "
        "shows what is cached"
    )


def _local_miss_error(repo_id: str, exc: Exception) -> HfcacheError:
    return HfcacheError(
        _local_miss_message(repo_id, exc),
        with_flag=lambda flag: _local_miss_message(repo_id, exc, flag),
    )


def _offline_message(repo_id: str, cache_flag: str = "") -> str:
    return (
        "offline mode is enabled (HF_HUB_OFFLINE is set); "
        f"`hfcache path {repo_id}{cache_flag}` resolves cached repos without "
        f"the network, and `hfcache {repo_id} --type model|dataset"
        f"{cache_flag}` can use a cached copy"
    )


def _offline_error(repo_id: str) -> HfcacheError:
    return HfcacheError(
        _offline_message(repo_id),
        with_flag=lambda flag: _offline_message(repo_id, flag),
    )


def detect_repo_type(repo_id: str) -> "tuple[str, str]":
    """Ask the Hub whether repo_id is a model or a dataset.

    Returns (repo_type, canonical_repo_id). The Hub resolves repo ids
    case-insensitively (and follows renames), but the local cache layout is
    case-sensitive — caching under the id as typed instead of the Hub's
    canonical id would create a second cache folder and re-download
    everything.
    """
    api = HfApi()
    for repo_type in ("model", "dataset"):
        try:
            info = api.repo_info(repo_id, repo_type=repo_type)
            return repo_type, getattr(info, "id", None) or repo_id
        except GatedRepoError as exc:
            raise HfcacheError(_gated_message(repo_id, repo_type)) from exc
        except RepositoryNotFoundError:
            continue
        except HfHubHTTPError as exc:
            raise HfcacheError(_hub_error_message(repo_id, exc)) from exc
        except OfflineModeIsEnabled as exc:
            raise _offline_error(repo_id) from exc
        except TRANSPORT_ERRORS as exc:
            raise _network_error(repo_id, exc) from exc
    raise HfcacheError(_not_found_message(repo_id))


def _sibling_etag(sibling: object) -> "str | None":
    lfs = getattr(sibling, "lfs", None)
    sha256 = getattr(lfs, "sha256", None) if lfs is not None else None
    return sha256 or getattr(sibling, "blob_id", None)


def repo_metadata(repo_id: str, repo_type: str) -> RepoMetadata:
    """Revision and file-size metadata from the Hub.

    Best-effort: empty RepoMetadata() when the Hub can't be consulted — any
    failure here must not block the download itself, which reports its own
    (friendlier) errors. total_bytes is None when the Hub doesn't report one.
    """
    api = HfApi()
    try:
        info = api.repo_info(repo_id, repo_type=repo_type, files_metadata=True)
    except Exception:
        return RepoMetadata()
    siblings = info.siblings or []
    total = sum(sibling.size or 0 for sibling in siblings)
    file_blobs: dict[str, str] = {}
    for sibling in siblings:
        rfilename = getattr(sibling, "rfilename", None)
        etag = _sibling_etag(sibling)
        if rfilename and etag:
            file_blobs[rfilename] = etag
    return RepoMetadata(
        repo_id=getattr(info, "id", None) or repo_id,
        total_bytes=total or None,
        commit=getattr(info, "sha", None),
        file_blobs=file_blobs or None,
    )


def _close_leaked_progress_bars() -> None:
    """Close tqdm bars left open by snapshot_download.

    huggingface_hub 2.x creates progress bars in snapshot_download without
    closing them; if left alive in a reference cycle, tqdm.__del__ redraws
    them on stderr during interpreter shutdown — after hfcache has already
    printed the snapshot path on stdout.
    """
    for bar in list(getattr(_std_tqdm, "_instances", ())):
        bar.close()


def download(repo_id: str, repo_type: str, cache_dir: Path) -> str:
    """Download (or verify) a repo and return its snapshot path."""
    try:
        try:
            return snapshot_download(
                repo_id=repo_id, repo_type=repo_type, cache_dir=str(cache_dir)
            )
        finally:
            _close_leaked_progress_bars()
    except GatedRepoError as exc:
        raise HfcacheError(_gated_message(repo_id, repo_type)) from exc
    except RepositoryNotFoundError as exc:
        raise HfcacheError(_not_found_message(repo_id)) from exc
    except HfHubHTTPError as exc:
        raise HfcacheError(_hub_error_message(repo_id, exc)) from exc
    except TRANSPORT_ERRORS as exc:
        raise _network_error(repo_id, exc) from exc
    # OfflineModeIsEnabled subclasses ConnectionError (an OSError), so it
    # must be caught before the filesystem handler below.
    except OfflineModeIsEnabled as exc:
        raise _offline_error(repo_id) from exc
    # A cache miss while the Hub is unreachable (offline mode or a network
    # failure mid-lookup) surfaces as LocalEntryNotFoundError, which
    # subclasses FileNotFoundError — without this clause it would be
    # misreported as a filesystem write error.
    except LocalEntryNotFoundError as exc:
        raise _local_miss_error(repo_id, exc) from exc
    except OSError as exc:
        raise HfcacheError(
            f"filesystem error while writing to {cache_dir}: {exc}"
        ) from exc
