"""Download repos into the hub cache via the huggingface_hub API."""

from __future__ import annotations

from pathlib import Path

import httpx
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
)


class HfcacheError(Exception):
    """A failure with a user-facing message (printed without a traceback)."""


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


def _network_message(repo_id: str, exc: Exception) -> str:
    return (
        f"could not reach the Hub ({exc}); if {repo_id} is already cached, "
        f"`hfcache path {repo_id}` works offline"
    )


def _hub_error_message(repo_id: str, exc: Exception) -> str:
    return f"the Hub returned an error for {repo_id}: {exc}"


def _local_miss_message(repo_id: str, exc: Exception) -> str:
    return (
        f"{repo_id} is not fully cached locally and the Hub could not be "
        f"reached to download the rest ({exc}); `hfcache ls` shows what is "
        "cached"
    )


def _offline_message(repo_id: str) -> str:
    return (
        "offline mode is enabled (HF_HUB_OFFLINE is set); "
        f"`hfcache path {repo_id}` resolves cached repos without the network, "
        f"and `hfcache {repo_id} --type model|dataset` can use a cached copy"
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
            raise HfcacheError(_offline_message(repo_id)) from exc
        except httpx.TransportError as exc:
            raise HfcacheError(_network_message(repo_id, exc)) from exc
    raise HfcacheError(_not_found_message(repo_id))


def repo_metadata(
    repo_id: str, repo_type: str
) -> "tuple[str | None, int | None]":
    """(canonical_repo_id, total_download_size_bytes) from the Hub.

    Best-effort: (None, None) when the Hub can't be consulted — any failure
    here must not block the download itself, which reports its own
    (friendlier) errors. The size is None when the Hub doesn't report one.
    """
    api = HfApi()
    try:
        info = api.repo_info(repo_id, repo_type=repo_type, files_metadata=True)
    except Exception:
        return None, None
    total = sum(sibling.size or 0 for sibling in (info.siblings or []))
    return getattr(info, "id", None) or repo_id, total or None


def download(repo_id: str, repo_type: str, cache_dir: Path) -> str:
    """Download (or verify) a repo and return its snapshot path."""
    try:
        return snapshot_download(
            repo_id=repo_id, repo_type=repo_type, cache_dir=str(cache_dir)
        )
    except GatedRepoError as exc:
        raise HfcacheError(_gated_message(repo_id, repo_type)) from exc
    except RepositoryNotFoundError as exc:
        raise HfcacheError(_not_found_message(repo_id)) from exc
    except HfHubHTTPError as exc:
        raise HfcacheError(_hub_error_message(repo_id, exc)) from exc
    except httpx.TransportError as exc:
        raise HfcacheError(_network_message(repo_id, exc)) from exc
    # OfflineModeIsEnabled subclasses ConnectionError (an OSError), so it
    # must be caught before the filesystem handler below.
    except OfflineModeIsEnabled as exc:
        raise HfcacheError(_offline_message(repo_id)) from exc
    # A cache miss while the Hub is unreachable (offline mode or a network
    # failure mid-lookup) surfaces as LocalEntryNotFoundError, which
    # subclasses FileNotFoundError — without this clause it would be
    # misreported as a filesystem write error.
    except LocalEntryNotFoundError as exc:
        raise HfcacheError(_local_miss_message(repo_id, exc)) from exc
    except OSError as exc:
        raise HfcacheError(
            f"filesystem error while writing to {cache_dir}: {exc}"
        ) from exc
