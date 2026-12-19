<p align="center">
  <img src="assets/logo.svg" alt="hfcache — a terminal tile with the last output line highlighted" width="300">
</p>

# hfcache

Cache a HuggingFace model or dataset and print the **exact snapshot path** — the
path you pin in `vllm serve`, `from_pretrained(...)`, or a bash alias.

```console
$ hfcache Qwen/Qwen3.6-27B
caching model Qwen/Qwen3.6-27B in /fast/model_cache ...
Fetching 22 files: 100%|████████████████████████| 22/22 [00:00<00:00, 1543.17it/s]

Model snapshot path:
  '/fast/model_cache/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9'

```

## Why

The task is always the same: *"just cache it and give me the path."* Doing that
with the stock tooling has friction that hfcache removes:

- **Paste anything from the Hub's copy button — or the URL.** The stock
  `hf download` needs `--repo-type dataset` for datasets, but the copy button
  gives you a bare id like `wayneworkman2012/ww2-synthetic-corpus` with no hint
  of what it is. hfcache auto-detects model vs. dataset.
- **Get the path of something already cached without touching the network.**
  `hf download` re-checks the Hub every time and will pull upstream updates —
  exactly what you don't want when you've pinned a snapshot for serving.
  `hfcache path` resolves the snapshot from disk alone.
- **Know where your cache actually is.** The ecosystem resolves the cache
  location through a silent chain of environment variables. hfcache checks it
  on every run and **warns you if nothing is configured** — before 50&nbsp;GB
  lands on the wrong disk — and if you're relying on a deprecated variable.
- **Know it will fit before it starts.** hfcache compares the repo's size
  (minus whatever is already cached) against free disk space at the cache
  location and refuses to start a download that can't finish
  (override with `--force`).
- **The path stands on its own.** On a terminal, the snapshot path comes
  last, after all download progress, on its own line, labeled, and
  shell-quoted, so it's easy to copy and pastes into a shell as-is.
- **Scriptable by construction.** When stdout is piped or captured, only the
  bare path is printed; progress and warnings go to stderr.
  `$(hfcache path ...)` just works.
- **Download wherever you want.** `--cache-dir DIR` puts a single download on
  another disk without touching your environment.

**hfcache works *with* your existing configuration, never against it.** It
reads the same environment variables with the same precedence as
`huggingface_hub` itself and downloads into the same cache layout. There is no
config file of its own and no second cache: everything hfcache downloads is
immediately visible to `transformers`, `vllm`, `datasets`, and the `hf` CLI —
and vice versa.

## Install

```bash
pip install hfcache
```

Or from a checkout: `pip install .`

hfcache installs into whatever Python environment is currently active — your
system Python, a venv or conda env you've activated, whatever. It never
creates or manages an environment of its own.

## Usage

```bash
hfcache Qwen/Qwen3.6-27B                  # download (or verify), print snapshot path
hfcache org/corpus --type dataset         # skip auto-detection
hfcache https://huggingface.co/datasets/org/corpus   # URLs work too
hfcache path Qwen/Qwen3.6-27B             # path of an already-cached repo, no network
hfcache ls                                # everything in the cache, with paths
hfcache Qwen/Qwen3.6-27B --cache-dir /data/hf   # download into /data/hf instead
hfcache path Qwen/Qwen3.6-27B --cache-dir /data/hf
hfcache ls --cache-dir /data/hf
```

Paste whatever you have: plain repo ids, browser URLs (including
`/tree/...`/`/blob/...` pages and query strings), git clone URLs, and
`hf://` URIs all normalize to the right repo. Casing doesn't matter either:
the Hub resolves repo ids case-insensitively but the cache layout does not,
so hfcache adopts the Hub's canonical id (with a warning when it differs) —
`hfcache qwen/qwen3.6-27B` reuses the cache entry for `Qwen/Qwen3.6-27B`
instead of downloading a 52 GB duplicate into a second folder, and
`hfcache path` matches cached repos case-insensitively. With
`HF_HUB_OFFLINE=1` set, `hfcache path` keeps working and network commands
fail with a clear message.

### Output

When stdout is a terminal, the result is printed after everything else and
set apart from the download progress:

```text

Model snapshot path:
  '/fast/model_cache/models--Qwen--Qwen3.6-27B/snapshots/6a9e13bd6fc8f0983b9b99948120bc37f49c13e9'

```

The path is shell-quoted — single-quoted on Unix (`'` escaped as `'\''`) and
double-quoted on Windows — so double-clicking inside the quotes (or selecting
the quoted line when the path contains spaces) copies something you can paste
straight into a shell. When stdout is piped or captured (`$(...)`, `| xargs`,
redirected to a file), hfcache prints only the bare, unquoted path, so scripts
need no parsing. `hfcache ls` always prints its tab-separated table.

### Choosing where to download

By default hfcache uses your configured HF cache (see
[Configuration](#configuration)). `--cache-dir DIR` overrides it for that one
command. It works with `get`, `path`, and `ls` and can go before or after the
subcommand or repo id:

```bash
hfcache Qwen/Qwen3.6-27B --cache-dir /data/hf
hfcache --cache-dir /data/hf org/corpus --type dataset
hfcache --cache-dir /data/hf ls
```

- `DIR` is used as a hub cache: files land in the standard layout
  (`DIR/models--Qwen--Qwen3.6-27B/snapshots/<commit>/...`) and the printed
  path is the snapshot folder inside it. Several repos can share one `DIR`, and
  re-running resumes or verifies instead of downloading again.
- `DIR` is created if it does not exist. `~` and environment variables are
  expanded, and a relative `DIR` is resolved against the current directory, so
  the printed path is always absolute.
- The free-space check measures the disk that `DIR` is on.
- Other tools (and hfcache without the flag) won't look in `DIR` on their own.
  Use the printed path directly, pass the same `--cache-dir` to
  `hfcache path` / `hfcache ls`, or point `HF_HUB_CACHE` at `DIR` to make it
  your default cache.

The intended workflow:

```bash
vllm serve $(hfcache path Qwen/Qwen3.6-27B) --served-model-name Qwen/Qwen3.6-27B ...
```

## Configuration

hfcache uses whatever you already have. Cache location precedence (same as
`huggingface_hub`):

1. `HF_HUB_CACHE` — hub cache only
2. `HF_HOME` — cache lives at `$HF_HOME/hub` (also controls token, assets)
3. `XDG_CACHE_HOME` — cache at `$XDG_CACHE_HOME/huggingface/hub`
4. default: `~/.cache/huggingface/hub` (hfcache warns when this fallback is in use)

`--cache-dir DIR` on the command line overrides all of these for that one
command (and silences the "nothing configured" warning).

Gated/private repos authenticate via your existing `HF_TOKEN` (or a saved
`hf auth login` token), handled by `huggingface_hub` as usual.

## Supported operating systems

- Linux
- macOS
- Windows

Anywhere Python ≥ 3.10 and `huggingface_hub` ≥ 1.0 run.

## Development

```bash
git clone https://github.com/wayneworkman/hfcache.git
cd hfcache
pip install -e ".[dev]"     # editable install into the active environment
pytest          # enforces 100% coverage
```

As with a regular install, this goes into the currently active Python
environment; activate the one you want first.

## About the author

Created by [Wayne Workman](https://github.com/wayneworkman)

[![Blog](https://img.shields.io/badge/Blog-wayne.theworkmans.us-blue)](https://wayne.theworkmans.us/)
[![GitHub](https://img.shields.io/badge/GitHub-wayneworkman-181717?logo=github)](https://github.com/wayneworkman)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Wayne_Workman-0077B5?logo=linkedin)](https://www.linkedin.com/in/wayne-workman-a8b37b353/)
[![SpinnyLights](https://img.shields.io/badge/SpinnyLights-wayneworkman-764ba2)](https://spinnylights.com/wayneworkman)

## License

The WCPULT License — see [LICENSE](LICENSE).
