# CLOXY

**Give your local AI eyes and memory — native to your Mac.**

Cloxy is one process that gives any AI tool three things it doesn't have on its own:

- **Memory that keeps itself.** Cloxy watches your Claude Code and Codex sessions and ingests them as they happen — one memory shared by every agent you run, on every machine you run them on. Ask "what did we decide about the auth flow last week" and get the actual conversation back — dated, tagged with the project, ranked by a hybrid semantic + keyword search.
- **Eyes.** A web proxy that turns any URL into clean text, markdown, or a CSS-selected extract, and a `/verify` endpoint that ranks a page's passages against a claim.
- **A local LLM** (optional, Apple Silicon). `cloxy init` picks an MLX model that fits your unified memory; `/v1/chat/completions` serves it OpenAI-style — with your memory injected if you want.

All of it is exposed as an **MCP server**, so Claude Code, Cursor, Continue, and Zed pick it up with one line. Nothing leaves your machine.

## Install

Requires Python 3.11+. macOS (Apple Silicon) for the local LLM; the proxy, memory, and MCP server run anywhere.

```bash
pipx install cloxy             # proxy + memory + MCP
pipx install "cloxy[mlx]"      # + Apple Silicon LLM

# or from a clone
pip install ".[mlx]"

# or the bleeding edge straight from GitHub
pipx install "git+https://github.com/roygurner-gif/cloxy"
```

## Quick start

```bash
cloxy start              # server on http://127.0.0.1:9055 — the watcher ingests ~/.claude/projects + ~/.codex/sessions
cloxy status             # memories, watcher, index sizes
cloxy recall "what port does the staging cluster use"
```

Keep it running across logins (macOS):

```bash
cloxy install-service    # launchd agent; logs in ~/.cloxy/logs/cloxy.log
```

### Give Claude Code the tools

```bash
claude mcp add cloxy -- cloxy mcp
```

or in `.mcp.json` (Claude Code, Cursor, Continue, Zed all read this shape):

```json
{ "mcpServers": { "cloxy": { "command": "cloxy", "args": ["mcp"] } } }
```

Tools exposed: `recall`, `remember`, `forget`, `fetch`, `search_page`, `verify`, `projects`, `memory_status`. The MCP server is a thin client of the running Cloxy server (`CLOXY_URL`), so every editor shares one index and one embedder.

**Server on another machine?** Put the address and key in `~/.cloxy/client.env` on the client and the CLI / MCP server pick them up:

```
CLOXY_URL=http://192.168.1.20:9055
CLOXY_API_KEY=…
```

To feed that server this machine's agent sessions too, run `cloxy push` on the client:

```bash
cloxy push               # every 10s: send new session lines to CLOXY_URL
cloxy push --once        # one pass (cron / a timer)
```

It sends only complete lines that are new since the last pass, tagged with the byte offset they start at, to `POST /push`. The server appends them to a mirror under `~/.cloxy/inbox/<host>/<agent>/` — refusing any slice that doesn't line up, and telling the client where to resume — and its watcher ingests the mirror like local sessions. Same API key as everything else; no ssh, no rsync. `--host` sets the name this machine appears under (default: its hostname).

## How memory works

```
~/.claude/projects/**/*.jsonl  ─┐
~/.codex/sessions/**/*.jsonl   ─┼─watcher (5s)──▶  parse new lines from last byte offset
~/.cloxy/inbox/  (cloxy push)  ─┘
                                                       │
                                            pack whole messages into ~1500-char chunks
                                            header: [2026-09-12 14:40 · rmbr · Board colors]
                                                       │
                                     embed (arctic-s)  ─┼─ SQLite: content + project + session
                                                        │           + ts_start/ts_end + metadata
                                        numpy vector index   +   FTS5 keyword index
                                                       │
                              /recall = dense ⊕ BM25 (reciprocal rank fusion) × recency
```

- **Incremental.** Each session file is tracked by byte offset. Only new lines are read. The last, still-growing chunk is stored so it's searchable immediately and replaced on the next pass.
- **Every agent.** Claude Code and Codex CLI sessions are recognised per file (by name, else by the first line); harness plumbing — system reminders, Codex's environment/AGENTS.md preamble, tool calls, reasoning — is dropped, and each memory records which `agent` wrote it.
- **Dated and scoped.** Every memory carries the session's working directory (project), timestamps, git branch, and title. Filter with `project`, `since`, `until`.
- **Hybrid.** Dense vectors catch meaning; FTS5 catches the exact port number, hostname, or flag that embeddings blur. Results are fused and gently tilted toward recent memories (30-day half-life; `recency_weight` 0–1). The `score` on each hit is the fused rank value (typically 0.01–0.04), so compare hits within one query by order, not by magnitude — it is not a cosine similarity like `/verify` reports.
- **Asymmetric embeddings.** A short question is embedded differently from the long text it searches. Models trained that way get their prefixes automatically (Arctic Embed: a search instruction on queries; E5: `query: ` / `passage: `); fastembed does not add them, and without them E5 recall drops sharply. Override with `CLOXY_EMBED_QUERY_PREFIX` / `CLOXY_EMBED_PASSAGE_PREFIX`.
- **Optional reranker.** `CLOXY_RERANK=1` runs a small cross-encoder over the top 20.
- **Self-cleaning.** Delete one memory, a whole source, or force a re-ingest; the vector and keyword indexes stay in sync.

Existing v3/v4 databases migrate in place on first start.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/recall` | Hybrid search. `{query, top_k, mode: hybrid\|dense\|keyword, project, since, until, recency_weight, rerank}` |
| `POST` | `/ingest_text` | Store any text. `{text, source, project?, metadata?}` |
| `POST` | `/ingest_convos` | Run an ingest pass now. `{convo_dir?, force?}` |
| `GET` | `/projects` | Projects present in memory with counts and date ranges |
| `POST` | `/push` | Receive session lines from `cloxy push`. `{host, agent, path, offset, data (base64, whole lines), replace?}` → `{size}`; 409 + `{size}` if the offset doesn't match |
| `GET` | `/ingest_status` | Watcher state |
| `GET` | `/memory_stats` | Counts, sources, index sizes |
| `DELETE` | `/memory/{id}` | Delete one memory |
| `POST` | `/forget` | Delete memories by source prefix (`convo:`, a session id, `manual`…) |
| `POST` | `/reindex` | Rebuild the vector + keyword indexes from the DB |
| `POST` | `/fetch` | Fetch a URL. `{url, mode: clean\|raw\|markdown\|extract, selector?, headers?}` |
| `POST` | `/search` | Fetch a URL, return lines containing a pattern |
| `POST` | `/verify` | Fetch a URL, rank passages by semantic match to a claim |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat (streaming or not). Extra: `memory`, `memory_top_k`, `memory_project`, `citations` |
| `GET` | `/v1/models` | The currently loaded model |
| `GET` | `/health` | Health + watcher summary |

### Examples

```bash
# recall, scoped to one project since a date
curl -s localhost:9055/recall -H 'content-type: application/json' \
  -d '{"query":"why did we switch to WAL mode","project":"cloxy","since":"2026-09-01","top_k":3}'

# remember something
curl -s localhost:9055/ingest_text -H 'content-type: application/json' \
  -d '{"text":"Staging DB is read-only on Fridays.","source":"decision","project":"/w/infra"}'

# read a page as clean text
curl -s localhost:9055/fetch -H 'content-type: application/json' \
  -d '{"url":"https://example.com","mode":"clean"}'

# check a claim against a page
curl -s localhost:9055/verify -H 'content-type: application/json' \
  -d '{"url":"https://example.com/press","claim":"Revenue grew 12% year over year","top_k":3}'
```

`/verify` returns the top-K passages with cosine scores. The caller decides support/contradiction — Cloxy stays a tool, not a judge.

## Local LLM (Apple Silicon)

```bash
pip install ".[mlx]"
cloxy init               # detects chip + memory, recommends MLX models that fit, downloads your pick
cloxy start
```

The model loads on first request (or at startup with `CLOXY_EAGER_LLM=1`). Any OpenAI-compatible client works:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:9055/v1", api_key="not-required")
resp = client.chat.completions.create(
    model="cloxy",
    messages=[{"role": "user", "content": "What did we decide about the auth flow?"}],
    extra_body={"memory": True},          # prepend relevant recall to the prompt
)
print(resp.choices[0].message.content)
```

#### Citations

Ask for `"citations": true` (it implies `memory`) and the model is told to cite the injected memories inline as `[1]`, `[2]`. The response gains a `cloxy_citations` object (on the final chunk when streaming):

```json
{
  "sources": [{"n": 1, "id": 412, "source": "fleischner-2017", "date": "2026-11-01",
               "snippet": "Solid nodule <6 mm, low-risk: no routine follow-up…", "cited": true}],
  "unknown": [],
  "checks": [{"claim": "A 4 mm solid nodule needs no routine follow-up.", "cited": [1],
              "support": {"1": 0.86}, "best_match": 1, "verdict": "ok"}],
  "flagged": 0
}
```

`checks` embeds each cited sentence against every injected source and flags it as `better_match_elsewhere` when a different source fits it better, or `unknown_source` when it cites a number that wasn't given. It catches mis-attributed citations; it does not prove a claim is true — a sentence that misstates its own source can still pass. Load reference material with `POST /ingest_text` (with a descriptive `source`) to make it citable.

Continue.dev / Cursor: add an OpenAI-compatible model with base URL `http://localhost:9055/v1` and any API key (or your `CLOXY_API_KEY`).

> Claude Code speaks the Anthropic Messages API, not the OpenAI one, so it can't use Cloxy as its *model* — but it uses Cloxy's memory and eyes through MCP (above).

Why MLX: it's Apple's framework for the unified-memory architecture, it runs in-process (no daemon, no HTTP hop between proxy and model), and it's fast on M-series parts. Cross-platform inference via `llama-cpp-python` is planned as a separate extra.

### A model bigger than one Mac (MLX distributed / JACCL)

Shard one model across several Macs with MLX's own distributed stack. Cloxy drives Apple's tools (`mlx.distributed_config`, `mlx.launch`, `mlx_lm server`); it does not shard anything itself:

```bash
# every Mac: same python path with cloxy[mlx] installed, passwordless ssh from this one
cloxy cluster setup --hosts m4-a.local,m4-b.local,m4-c.local --backend jaccl-ring --auto-setup
cloxy cluster serve --model mlx-community/Qwen3-235B-A22B-4bit      # rank 0 = first host, port 9056
CLOXY_LLM_URL=http://m4-a.local:9056 cloxy start                      # memory + chat, cluster as the brain
cloxy cluster status
```

| Backend | Link | When |
|---|---|---|
| `jaccl` | RDMA over Thunderbolt 5, every pair of Macs cabled | lowest latency; macOS 26.2+ with RDMA enabled |
| `jaccl-ring` | RDMA over Thunderbolt 5, each Mac cabled to two neighbours | more Macs than TB ports |
| `ring` | TCP over any network | always works, slowest |

`setup` writes `~/.cloxy/hostfile.json` (RDMA devices per pair); `--auto-setup` lets mlx configure the Thunderbolt interfaces and needs sudo on each Mac. `serve` picks pipeline parallel (layers split, ~1 sync per token) on `ring` and tensor parallel on `jaccl` — tensor syncs every layer of every token, which only pays on RDMA (two M4 minis over Wi-Fi: tensor 0.85 tok/s, pipeline 27–36 tok/s). Override with `--pipeline` / `--tensor`; flags after `--` go to `mlx_lm server` (e.g. `-- --max-tokens 4096`). With `CLOXY_LLM_URL` set, `/v1/chat/completions` injects memory here and forwards to the cluster — no model loads in the cloxy process. The same variable works for any OpenAI-compatible server (Ollama, LM Studio, vLLM).

> `mlx_lm server` has no auth; rank 0 binds `0.0.0.0`. Keep the cluster on a private network and expose only cloxy (with `CLOXY_API_KEY`).

## CLI

```
cloxy start [--host H] [--port P]   run the server
cloxy mcp                           MCP stdio server (for editors)
cloxy recall QUERY [-k N] [--project P] [--since D] [--until D] [--mode M] [--full] [--json]
cloxy ingest [DIR] [--force]        run an ingest pass now
cloxy push [--once] [--interval S] [--host NAME]   mirror this machine's sessions to CLOXY_URL
cloxy status                        health, memory, watcher
cloxy reembed                       re-embed every memory (after changing model/prefix; server stopped)
cloxy install-service | uninstall-service   launchd (macOS)
cloxy init | show | list            local LLM setup
cloxy cluster setup --hosts A,B,... [--over thunderbolt|ethernet] [--backend jaccl|jaccl-ring|ring] [--auto-setup]
cloxy cluster serve [--model ID] [--port P] [--pipeline] [-- MLX_LM_SERVER_FLAGS]
cloxy cluster status                 hostfile + whether CLOXY_LLM_URL answers
```

## Configuration

Everything is an environment variable.

| Variable | Default | Description |
|---|---|---|
| `CLOXY_PORT` | `9055` | Server port |
| `CLOXY_HOST` | `127.0.0.1` | Bind address. `0.0.0.0` exposes it on the network — set an API key |
| `CLOXY_URL` | `http://127.0.0.1:9055` | Where the CLI and MCP server find the server |
| `CLOXY_API_KEY` | *(none)* | API key (`X-API-Key` header). Empty = open |
| `CLOXY_DATA_DIR` | `~/.cloxy` | Database, LLM config, logs, downloaded embedding models (`models/`) |
| `FASTEMBED_CACHE_PATH` | `$CLOXY_DATA_DIR/models` | Where embedding/reranker models are cached (set explicitly to share an existing cache) |
| `CLOXY_WATCH` | `1` | Run the conversation watcher |
| `CLOXY_WATCH_DIRS` | `~/.claude/projects:~/.codex/sessions` | Directories to watch (`:`-separated). `~/.cloxy/inbox` is always watched too |
| `CLOXY_WATCH_INTERVAL` | `5` | Seconds between scans |
| `CLOXY_PUSH_SOURCES` | `claude=~/.claude/projects,codex=~/.codex/sessions` | What `cloxy push` mirrors, as `agent=dir` pairs |
| `CLOXY_PUSH_INTERVAL` | `10` | Seconds between `cloxy push` passes |
| `CLOXY_OFFLINE` | *(unset)* | `1` = air-gapped: no web fetch, models load from cache only, LLM upstream must be local. See [Air-gapped](#air-gapped) |
| `CLOXY_EMBED_MODEL` | `snowflake/snowflake-arctic-embed-s` | Embedding model (recorded in the DB; an existing DB keeps its model unless this is set; change it, then `cloxy reembed`) |
| `CLOXY_EMBED_DIM` | `384` | Must match the model |
| `CLOXY_EMBED_QUERY_PREFIX` | by model | Prepended to every query before embedding (Arctic's search instruction, `query: ` for E5, empty otherwise) |
| `CLOXY_EMBED_PASSAGE_PREFIX` | by model | Prepended to stored text before embedding (`passage: ` for E5). Recorded in the DB; change it, then `cloxy reembed` |
| `CLOXY_RERANK` | *(unset)* | `1` to rerank the top 20 with a cross-encoder |
| `CLOXY_RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Reranker |
| `CLOXY_CHAT_MEMORY` | *(unset)* | `1` to inject memory into every chat completion by default |
| `CLOXY_CHAT_MEMORY_TOP_K` | `5` | How many memories to inject |
| `CLOXY_CHAT_CITATIONS` | *(unset)* | `1` to ask for inline `[n]` citations + `cloxy_citations` by default |
| `CLOXY_CITE_MARGIN` | `0.02` | How much better another source must match before a citation is flagged |
| `CLOXY_CITE_WINDOW` | `300` | Source window size (chars) for the citation check |
| `CLOXY_ALLOW_PRIVATE_URLS` | *(unset)* | `1` lets the proxy fetch private/loopback addresses (SSRF risk) |
| `CLOXY_USER_AGENT` | Chrome UA | User agent for web requests |
| `CLOXY_FETCH_TIMEOUT` | `30` | Web fetch timeout, seconds |
| `CLOXY_CONFIG` | `~/.cloxy/config.json` | LLM config written by `cloxy init` |
| `CLOXY_EAGER_LLM` | *(unset)* | `1` loads the LLM at startup |
| `CLOXY_LLM_URL` | *(unset)* | Forward chat to this OpenAI-compatible server (e.g. a `cloxy cluster serve` rank 0) instead of in-process MLX |
| `CLOXY_LLM_API_KEY` | *(unset)* | Sent upstream as `Authorization: Bearer` |
| `CLOXY_LLM_TIMEOUT` | `600` | Upstream request timeout, seconds |
| `CLOXY_HOSTFILE` | `~/.cloxy/hostfile.json` | MLX distributed hostfile for `cloxy cluster` |
| `CLOXY_CLUSTER_BACKEND` | `jaccl` | Backend when neither `--backend` nor the hostfile names one |
| `CLOXY_CLUSTER_PORT` | `9056` | Port `cloxy cluster serve` gives `mlx_lm server` |

## Air-gapped

Set `CLOXY_OFFLINE=1` on networks with no internet path:

- `/fetch`, `/search` and `/verify` return 403 without opening a connection.
- The embedding model loads only from the local cache; if it isn't there, cloxy stops with a message saying what to copy. Prepare the cache on a connected machine (run cloxy once with the same `CLOXY_EMBED_MODEL`), then carry `~/.cloxy/models` across. MLX chat models likewise load only from the Hugging Face cache.
- A `CLOXY_LLM_URL` upstream must resolve to loopback or a private network.
- `/health` reports `"offline": true`.

**Model origin.** The default embedder is Snowflake Arctic Embed S (US, Apache 2.0). Until v5.4 it was BAAI bge-small (Beijing Academy of AI). For DoD work, FY26 NDAA §1532 bars contractors from using AI from companies on the Section 1260H list, so check any model you swap in, chat models included.

## Security

- **Loopback by default.** Nothing is reachable off your machine unless you set `CLOXY_HOST=0.0.0.0`.
- **If you expose it, set an API key.** Otherwise anyone on the network can read and write your memory. The key is compared in constant time.
- **SSRF guard.** `/fetch`, `/search`, `/verify` resolve the target and refuse private, loopback, link-local, and cloud-metadata addresses — and re-check every redirect hop (max 5). Bodies are streamed and cut at 500 KB; binary content types are refused.
- **Your transcripts stay local.** The watcher reads the session directories on this machine and writes to `~/.cloxy/memory.db`. They leave it only if you run `cloxy push`, and then only to the `CLOXY_URL` you set. No telemetry.
- **`/push` writes only inside the inbox.** Host, agent, and every path component are validated; anything that resolves outside `~/.cloxy/inbox` is refused. The only outbound traffic is `/fetch` requests you make and one-time model downloads.

## Docker (proxy + memory + MCP; no LLM, no watcher)

```bash
docker build -t cloxy .
docker run -p 9055:9055 -v cloxy-data:/data -e CLOXY_API_KEY=change-me cloxy
# or: docker compose up -d
```

The image binds `0.0.0.0` (containers need that) — set `CLOXY_API_KEY`. Feed it with `/ingest_text` or `/ingest_convos` against a mounted directory.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

The suite (no network, no models) covers the SSRF guard and redirect walking, cache keys, hybrid recall and filters, incremental ingest, migration, the MCP tools, and the OpenAI request shapes.

## FAQ

**Does it work offline?** Yes. Memory, recall, and the local LLM are offline once models are downloaded. `/fetch` needs the network.

**What if I change the embedding model?** Cloxy refuses to start against a database built with a different model, dimension, or passage prefix, and tells you why. Stop the server, run `cloxy reembed` with the new settings (every memory is re-embedded in place; a few minutes per few thousand chunks on Apple Silicon), then start it again.

**I was already on an E5 model before v5.1.** Your memories were embedded without the `passage: ` prefix, so the first start after upgrading refuses with a prefix mismatch. `cloxy reembed` fixes it once; to keep the old behaviour instead, set `CLOXY_EMBED_PASSAGE_PREFIX=` and `CLOXY_EMBED_QUERY_PREFIX=` (both empty).

**Can I use a model not in the catalog?** `cloxy init` → Custom → any Hugging Face MLX id (usually `mlx-community/...`).

**How is this different from Ollama / LM Studio?** They serve models. Cloxy is the memory and eyes around a model — with a small model of its own on Apple Silicon. Point Cloxy at Ollama's OpenAI endpoint if you prefer it as the brain; the memory works the same.

**Is my data sent anywhere?** No.

## Pairs well with

- [Zero Station](https://github.com/roygurner-gif/zero-station): ephemeral macOS/Linux VMs on Apple Silicon for running agents in isolation (`pipx install zero-station`)
- [DefendR](https://github.com/roygurner-gif/defendr): AI-powered SIEM + red team toolkit for building a home cyber range on a Mac (`pip install defendr`)

## License

MIT
