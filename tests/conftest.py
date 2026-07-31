import pytest

HF_ENV_VARS = [
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "HF_HOME",
    "XDG_CACHE_HOME",
]


@pytest.fixture(autouse=True)
def clean_hf_env(monkeypatch):
    """Isolate every test from the machine's real HF configuration."""
    for var in HF_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def case_sensitive_fs(tmp_path_factory):
    """Skip tests that need cache folders differing only by letter case.

    On case-insensitive filesystems (macOS and Windows defaults) such folders
    collapse into one, so both the tested scenario and the test setup itself
    are impossible there. Probe the actual filesystem rather than the
    platform: macOS volumes can be case-sensitive and Linux mounts can be
    case-insensitive.
    """
    probe = tmp_path_factory.mktemp("case-probe")
    (probe / "A").mkdir()
    if (probe / "a").is_dir():
        pytest.skip("requires a case-sensitive filesystem")


def make_cached_repo(
    cache_dir, repo_type, repo_id, commits, ref_main=None
):
    """Build a realistic hub-cache repo folder with the given snapshot dirs."""
    folder = cache_dir / (f"{repo_type}s--" + repo_id.replace("/", "--"))
    snapshots = folder / "snapshots"
    snapshots.mkdir(parents=True)
    for commit in commits:
        (snapshots / commit).mkdir()
    if ref_main is not None:
        refs = folder / "refs"
        refs.mkdir()
        (refs / "main").write_text(ref_main + "\n")
    return folder
