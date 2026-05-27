"""L1/L2: _connect builds the OpenAI client with the right key/url/headers."""

import pytest

from st_orcarouter import OrcaRouterConnection
from st_orcarouter.connection import DEFAULT_BASE_URL


def _connect(**kwargs):
    return OrcaRouterConnection("orcarouter", **kwargs)


def test_api_key_kwarg_wins_over_env(patch_openai, monkeypatch):
    monkeypatch.setenv("ORCAROUTER_API_KEY", "sk-orca-env")
    conn = _connect(api_key="sk-orca-kwarg")
    assert conn.client.init_kwargs["api_key"] == "sk-orca-kwarg"


def test_api_key_from_env(patch_openai, monkeypatch):
    monkeypatch.setenv("ORCAROUTER_API_KEY", "sk-orca-env")
    conn = _connect()
    assert conn.client.init_kwargs["api_key"] == "sk-orca-env"


def test_missing_key_raises(patch_openai, monkeypatch):
    monkeypatch.delenv("ORCAROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="No OrcaRouter API key"):
        _connect()


def test_default_base_url_and_attribution_headers(patch_openai, monkeypatch):
    monkeypatch.delenv("ORCAROUTER_API_KEY", raising=False)
    conn = _connect(api_key="sk-orca-x")
    init = conn.client.init_kwargs
    assert init["base_url"] == DEFAULT_BASE_URL
    assert init["default_headers"]["HTTP-Referer"] == "https://www.orcarouter.ai/"
    assert init["default_headers"]["X-Title"] == "streamlit"


def test_base_url_override(patch_openai):
    conn = _connect(api_key="sk-orca-x", base_url="https://example.test/v1")
    assert conn.client.init_kwargs["base_url"] == "https://example.test/v1"


def test_user_headers_override_attribution(patch_openai):
    conn = _connect(api_key="sk-orca-x", default_headers={"X-Title": "my-app"})
    assert conn.client.init_kwargs["default_headers"]["X-Title"] == "my-app"
    # Non-overridden attribution headers are still present.
    assert (
        conn.client.init_kwargs["default_headers"]["HTTP-Referer"]
        == "https://www.orcarouter.ai/"
    )
