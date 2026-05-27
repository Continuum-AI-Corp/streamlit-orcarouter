"""L2/L2.5: chat / stream / list_models behaviour and the model-id helpers."""

import pytest

from st_orcarouter import OrcaRouterConnection
from st_orcarouter.connection import (
    _ensure_namespace,
    _is_chat_model,
)
from tests.fakes import NO_CHOICES


def _connect(**kwargs):
    return OrcaRouterConnection("orcarouter", api_key="sk-orca-x", **kwargs)


# --- pure helpers (no runtime needed) ----------------------------------------

@pytest.mark.parametrize(
    "given,expected",
    [
        ("auto", "orcarouter/auto"),
        ("openai/gpt-4o", "openai/gpt-4o"),
        ("orcarouter/auto", "orcarouter/auto"),
    ],
)
def test_ensure_namespace(given, expected):
    assert _ensure_namespace(given) == expected


@pytest.mark.parametrize(
    "model_id,is_chat",
    [
        ("openai/gpt-5", True),
        ("anthropic/claude-opus-4.7", True),
        ("openai/text-embedding-3-large", False),
        ("openai/gpt-image-1", False),
        ("openai/whisper-1", False),
        ("openai/gpt-4o-tts", False),
        ("openai/gpt-5-codex", False),
        ("openai/gpt-5-pro", False),
        ("openai/gpt-5.2-pro", False),
    ],
)
def test_is_chat_model(model_id, is_chat):
    assert _is_chat_model(model_id) is is_chat


# --- chat ---------------------------------------------------------------------

def test_chat_prefixes_bare_model_and_returns_content(patch_openai):
    conn = _connect()
    conn.client.response_content = "hello there"
    out = conn.chat("hi", model="auto")
    assert out == "hello there"
    call = conn.client.create_calls[-1]
    assert call["model"] == "orcarouter/auto"
    assert call["messages"] == [{"role": "user", "content": "hi"}]
    assert "stream" not in call  # non-streaming path


def test_chat_accepts_message_list_and_forwards_params(patch_openai):
    conn = _connect()
    msgs = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
    conn.chat(msgs, model="openai/gpt-4o", temperature=0.2, reasoning_effort="high")
    call = conn.client.create_calls[-1]
    assert call["model"] == "openai/gpt-4o"
    assert call["messages"] == msgs
    assert call["temperature"] == 0.2
    assert call["reasoning_effort"] == "high"


# --- stream -------------------------------------------------------------------

def test_stream_yields_content_and_filters_none(patch_openai):
    conn = _connect()
    conn.client.stream_chunks = ["He", "llo", None, NO_CHOICES, "!"]
    chunks = list(conn.stream("hi"))
    assert chunks == ["He", "llo", "!"]
    call = conn.client.create_calls[-1]
    assert call["stream"] is True
    assert call["model"] == "orcarouter/auto"


# --- list_models --------------------------------------------------------------

def test_list_models_filters_and_sorts(patch_openai):
    conn = _connect()
    conn.client.model_ids = [
        "openai/gpt-4o",
        "anthropic/claude-opus-4.7",
        "openai/text-embedding-3-large",
        "openai/gpt-image-1",
    ]
    models = conn.list_models()
    assert models == ["anthropic/claude-opus-4.7", "openai/gpt-4o"]


def test_list_models_no_filter_returns_all(patch_openai):
    conn = _connect()
    conn.client.model_ids = ["openai/gpt-4o", "openai/text-embedding-3-large"]
    models = conn.list_models(chat_only=False)
    assert models == ["openai/gpt-4o", "openai/text-embedding-3-large"]
