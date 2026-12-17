"""Air-gapped mode (CLOXY_OFFLINE) and the embedder default change (v5.4)."""
import asyncio
import socket

import pytest

from cloxy import config, memory, proxy
from cloxy.backends import openai_backend

# The module-scoped `client` fixture replaces memory.init_embedder with a fake;
# keep the real one for the offline-embedder test.
REAL_INIT_EMBEDDER = memory.init_embedder


# --- offline: no web fetch -------------------------------------------------

@pytest.mark.parametrize("path,body", [
    ("/fetch", {"url": "https://site.example/page"}),
    ("/search", {"url": "https://site.example/page", "pattern": "revenue"}),
    ("/verify", {"url": "https://site.example/page", "claim": "quarterly revenue"}),
])
def test_offline_refuses_every_web_route(client, monkeypatch, path, body):
    monkeypatch.setattr(config, "OFFLINE", True)
    r = client.post(path, json=body)
    assert r.status_code == 403
    assert "offline" in r.text


def test_offline_safe_get_never_opens_a_client(monkeypatch):
    monkeypatch.setattr(config, "OFFLINE", True)
    monkeypatch.setattr(proxy, "_make_client", lambda: pytest.fail("client opened offline"))
    with pytest.raises(proxy.FetchError) as e:
        asyncio.run(proxy.safe_get("https://site.example/page"))
    assert e.value.status == 403


def test_fetch_still_works_when_online(client):
    assert client.post("/fetch", json={"url": "https://site.example/page"}).status_code == 200


def test_health_reports_offline(client, monkeypatch):
    monkeypatch.setattr(config, "OFFLINE", True)
    assert client.get("/health").json()["offline"] is True


# --- offline: LLM upstream must be local ------------------------------------

def _dns(table):
    def gai(host, *a, **k):
        if host not in table:
            raise socket.gaierror("no such host")
        return [(2, 1, 6, "", (table[host], 0))]
    return gai


@pytest.mark.parametrize("url,local", [
    ("http://127.0.0.1:8080", True),
    ("http://llm.lan:8080", True),
    ("http://10.0.0.10:9056", True),
    ("http://[::1]:8080", True),
    ("https://api.example.com", False),
    ("http://unknown.invalid", False),
    ("", False),
])
def test_is_local_url(monkeypatch, url, local):
    monkeypatch.setattr(proxy.socket, "getaddrinfo", _dns({
        "127.0.0.1": "127.0.0.1", "::1": "::1", "10.0.0.10": "10.0.0.10",
        "llm.lan": "192.168.1.20", "api.example.com": "93.184.216.34"}))
    assert proxy.is_local_url(url) is local


def test_offline_refuses_public_llm_upstream(monkeypatch):
    monkeypatch.setattr(config, "OFFLINE", True)
    monkeypatch.setattr(config, "LLM_URL", "https://api.example.com")
    monkeypatch.setattr(proxy.socket, "getaddrinfo", _dns({"api.example.com": "93.184.216.34"}))
    with pytest.raises(openai_backend.UpstreamError) as e:
        openai_backend._client()
    assert e.value.status == 403


def test_offline_allows_lan_llm_upstream(monkeypatch):
    monkeypatch.setattr(config, "OFFLINE", True)
    monkeypatch.setattr(config, "LLM_URL", "http://10.0.0.10:9056")
    monkeypatch.setattr(proxy.socket, "getaddrinfo", _dns({"10.0.0.10": "10.0.0.10"}))
    assert openai_backend._client() is not None


# --- offline: embedder never downloads --------------------------------------

def test_offline_embedder_is_local_only(monkeypatch, tmp_path):
    seen = {}

    def fake(model_name, **kw):
        seen.update(kw)
        raise ValueError("not cached")
    monkeypatch.setattr(config, "OFFLINE", True)
    monkeypatch.setattr(memory, "TextEmbedding", fake)
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="not in"):
        REAL_INIT_EMBEDDER()
    assert seen["local_files_only"] is True


# --- embedder default + adopting the stored model ---------------------------

def test_default_embedder_is_arctic():
    assert config.EMBED_MODEL_DEFAULT == "snowflake/snowflake-arctic-embed-s"
    assert config.default_embed_prefixes(config.EMBED_MODEL_DEFAULT) == (config.ARCTIC_QUERY_PREFIX, "")


@pytest.fixture
def default_embed(monkeypatch):
    for k in ("CLOXY_EMBED_DIM", "CLOXY_EMBED_QUERY_PREFIX", "CLOXY_EMBED_PASSAGE_PREFIX"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(config, "EMBED_MODEL_EXPLICIT", False)
    monkeypatch.setattr(config, "EMBED_MODEL", config.EMBED_MODEL_DEFAULT)
    monkeypatch.setattr(config, "EMBED_DIM", 384)
    monkeypatch.setattr(config, "EMBED_QUERY_PREFIX", config.ARCTIC_QUERY_PREFIX)
    monkeypatch.setattr(config, "EMBED_PASSAGE_PREFIX", "")


def test_existing_bge_db_keeps_bge(default_embed):
    stored = {"embed_model": "BAAI/bge-small-en-v1.5", "embed_dim": "384", "embed_passage_prefix": ""}
    memory.adopt_stored_embed(stored)
    assert config.EMBED_MODEL == "BAAI/bge-small-en-v1.5"
    assert config.EMBED_QUERY_PREFIX == "" and config.EMBED_PASSAGE_PREFIX == ""
    assert memory.embed_meta_problem(stored, has_data=True) is None


def test_existing_e5_large_db_keeps_model_dim_and_prefixes(default_embed):
    stored = {"embed_model": "intfloat/multilingual-e5-large", "embed_dim": "1024",
              "embed_passage_prefix": "passage: "}
    memory.adopt_stored_embed(stored)
    assert (config.EMBED_MODEL, config.EMBED_DIM) == ("intfloat/multilingual-e5-large", 1024)
    assert (config.EMBED_QUERY_PREFIX, config.EMBED_PASSAGE_PREFIX) == ("query: ", "passage: ")
    assert memory.embed_meta_problem(stored, has_data=True) is None


def test_explicit_model_is_not_overridden(default_embed, monkeypatch):
    monkeypatch.setattr(config, "EMBED_MODEL_EXPLICIT", True)
    stored = {"embed_model": "BAAI/bge-small-en-v1.5", "embed_dim": "384"}
    memory.adopt_stored_embed(stored)
    assert config.EMBED_MODEL == config.EMBED_MODEL_DEFAULT
    assert "cloxy reembed" in memory.embed_meta_problem(stored, has_data=True)


def test_fresh_db_uses_default(default_embed):
    memory.adopt_stored_embed({})
    assert config.EMBED_MODEL == config.EMBED_MODEL_DEFAULT
