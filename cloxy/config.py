"""
All runtime configuration, read once from environment variables.

Other modules access these as `config.NAME` (not `from config import NAME`)
so tests can monkeypatch a value and have every reader see it.
"""
import os
from pathlib import Path


def _flag(name: str, default: str = "") -> bool:
    return os.environ.get(name, default) not in ("", "0", "false", "False", "no")


def _load_env_file(path: str) -> None:
    """
    Read KEY=VALUE lines into the environment without overriding anything
    already set. Lets a client machine keep CLOXY_URL / CLOXY_API_KEY in
    ~/.cloxy/client.env so `cloxy status`, `cloxy recall` and `cloxy mcp`
    just work.
    """
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip().strip('"').strip("'")
                if key.startswith("CLOXY_") or key in ("FASTEMBED_CACHE_PATH", "HF_TOKEN"):
                    os.environ.setdefault(key, value)
    except OSError:
        pass


# --- Storage (first: the env file lives here) ---
DATA_DIR = os.environ.get("CLOXY_DATA_DIR", os.path.expanduser("~/.cloxy"))
_load_env_file(os.path.join(DATA_DIR, "client.env"))
DB_PATH = os.path.join(DATA_DIR, "memory.db")
CONFIG_PATH = Path(os.environ.get("CLOXY_CONFIG", os.path.join(DATA_DIR, "config.json")))

# --- Server ---
PORT = int(os.environ.get("CLOXY_PORT", 9055))
# Bind loopback-only by default. Set CLOXY_HOST=0.0.0.0 to expose on the network
# (do that only behind CLOXY_API_KEY — see the Security section of the README).
HOST = os.environ.get("CLOXY_HOST", "127.0.0.1")
API_KEY = os.environ.get("CLOXY_API_KEY", "")  # empty = no auth
URL = os.environ.get("CLOXY_URL", f"http://127.0.0.1:{PORT}")  # what clients (CLI, MCP) talk to

# --- Web proxy ---
USER_AGENT = os.environ.get(
    "CLOXY_USER_AGENT",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
)
FETCH_TIMEOUT = float(os.environ.get("CLOXY_FETCH_TIMEOUT", 30))
MAX_CONTENT_LENGTH = 500_000      # bytes read from a fetched page (streamed, then cut)
MAX_REDIRECTS = 5                 # each hop is re-checked by the SSRF guard
# Allow the proxy to reach private/loopback/link-local addresses. Off by default
# so an exposed instance can't be used to pivot into internal services / cloud
# metadata (169.254.169.254). Set CLOXY_ALLOW_PRIVATE_URLS=1 for local scraping.
ALLOW_PRIVATE_URLS = _flag("CLOXY_ALLOW_PRIVATE_URLS")

# --- Air-gapped mode ---
# CLOXY_OFFLINE=1: no web fetch/search/verify, models load only from the local
# cache (never downloaded), and an upstream LLM must be on loopback or a private
# network. Set before any Hugging Face library is imported (mlx-lm is lazy).
OFFLINE = _flag("CLOXY_OFFLINE")
if OFFLINE:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# --- Memory ---
# Default embedder: Snowflake Arctic Embed S (US origin, Apache 2.0, 384-dim).
# Until v5.4 the default was BAAI/bge-small-en-v1.5. An existing DB keeps the
# model it was built with unless CLOXY_EMBED_MODEL is set (memory.adopt_stored_embed);
# `cloxy reembed` moves it to the current default.
EMBED_MODEL_DEFAULT = "snowflake/snowflake-arctic-embed-s"
EMBED_MODEL_EXPLICIT = "CLOXY_EMBED_MODEL" in os.environ
EMBED_MODEL = os.environ.get("CLOXY_EMBED_MODEL", EMBED_MODEL_DEFAULT)
EMBED_DIM = int(os.environ.get("CLOXY_EMBED_DIM", 384))

ARCTIC_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def default_embed_prefixes(model: str) -> tuple:
    """
    (query prefix, passage prefix) the model was trained with. E5 models
    expect "query: " / "passage: " and measurably lose recall without them
    (fastembed does not add them); Arctic Embed prefixes queries only; BGE
    and most others take raw text.
    """
    name = model.rsplit("/", 1)[-1].lower()
    if name.startswith("e5-") or "-e5-" in name or name.startswith("multilingual-e5"):
        return ("query: ", "passage: ")
    if name.startswith("snowflake-arctic-embed"):
        return (ARCTIC_QUERY_PREFIX, "")
    return ("", "")


_QUERY_PREFIX, _PASSAGE_PREFIX = default_embed_prefixes(EMBED_MODEL)
EMBED_QUERY_PREFIX = os.environ.get("CLOXY_EMBED_QUERY_PREFIX", _QUERY_PREFIX)
# Recorded in the DB like the model; changing it means `cloxy reembed`.
EMBED_PASSAGE_PREFIX = os.environ.get("CLOXY_EMBED_PASSAGE_PREFIX", _PASSAGE_PREFIX)
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
MAX_INGEST_CHARS = 2_000_000      # cap on a single /ingest_text payload
# Optional cross-encoder rerank of the top candidates (extra model download).
RERANK = _flag("CLOXY_RERANK")
RERANK_MODEL = os.environ.get("CLOXY_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")

# --- Conversation watcher (live ingest of Claude Code + Codex sessions) ---
WATCH = _flag("CLOXY_WATCH", "1")
WATCH_DIRS = [
    os.path.expanduser(p) for p in
    os.environ.get("CLOXY_WATCH_DIRS", "~/.claude/projects:~/.codex/sessions").split(os.pathsep)
    if p
]


def inbox_dir() -> str:
    """Where `cloxy push` from other machines lands: inbox/<host>/<agent>/<path>."""
    return os.path.join(DATA_DIR, "inbox")


def watch_dirs() -> list:
    """The session directories that exist right now, the push inbox included."""
    return [d for d in WATCH_DIRS + [inbox_dir()] if os.path.isdir(d)]


# `cloxy push`: local session roots to mirror to CLOXY_URL, as agent=dir pairs.
PUSH_SOURCES = [
    (agent, os.path.expanduser(d)) for agent, d in
    (pair.split("=", 1) for pair in os.environ.get(
        "CLOXY_PUSH_SOURCES", "claude=~/.claude/projects,codex=~/.codex/sessions").split(",")
     if "=" in pair)
]
PUSH_INTERVAL = float(os.environ.get("CLOXY_PUSH_INTERVAL", 10))
PUSH_MAX_BYTES = 4_000_000        # raw bytes per /push request
WATCH_INTERVAL = float(os.environ.get("CLOXY_WATCH_INTERVAL", 5))
WATCH_SETTLE = 2.0                # seconds a file must be quiet before we read it

# --- Local LLM ---
EAGER_LLM = _flag("CLOXY_EAGER_LLM")
# Prepend relevant memory to every /v1/chat/completions request by default.
# Per-request override: {"memory": true|false} in the body.
CHAT_MEMORY = _flag("CLOXY_CHAT_MEMORY")
CHAT_MEMORY_TOP_K = int(os.environ.get("CLOXY_CHAT_MEMORY_TOP_K", 5))
# Ask the model to cite injected memory inline as [n] and return the sources
# behind each number. Per-request override: {"citations": true|false}.
CHAT_CITATIONS = _flag("CLOXY_CHAT_CITATIONS")
# Citation check: sources are compared in windows of this many chars, and a
# citation is flagged when another source matches the sentence better by more
# than this cosine margin (embedding sims are compressed, so keep it small).
CITE_WINDOW = int(os.environ.get("CLOXY_CITE_WINDOW", 300))
CITE_MARGIN = float(os.environ.get("CLOXY_CITE_MARGIN", 0.02))

# --- Upstream / clustered LLM ---
# Point chat at an OpenAI-compatible server instead of loading MLX in-process.
# `cloxy cluster serve` starts one (mlx_lm.server under mlx.launch, sharded
# across the hostfile's Macs over JACCL/ring); set this to its URL. Memory
# injection still happens here, before the request leaves.
LLM_URL = os.environ.get("CLOXY_LLM_URL", "").rstrip("/")
LLM_API_KEY = os.environ.get("CLOXY_LLM_API_KEY", "")   # sent as Bearer if set
LLM_TIMEOUT = float(os.environ.get("CLOXY_LLM_TIMEOUT", 600))

# --- MLX distributed cluster (`cloxy cluster ...`) ---
HOSTFILE = os.environ.get("CLOXY_HOSTFILE", os.path.join(DATA_DIR, "hostfile.json"))
CLUSTER_BACKEND = os.environ.get("CLOXY_CLUSTER_BACKEND", "jaccl")
CLUSTER_PORT = int(os.environ.get("CLOXY_CLUSTER_PORT", 9056))
