"""A Streamlit connection for OrcaRouter.

OrcaRouter (https://www.orcarouter.ai) is an OpenAI-compatible LLM gateway with
adaptive routing across 150+ models. This module exposes it through Streamlit's
``st.connection`` extension mechanism so apps can talk to it with the same
ergonomics as Streamlit's built-in connections.

I'm an engineer on the OrcaRouter team.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Mapping, Union

from streamlit.connections import BaseConnection
from streamlit.runtime.caching import cache_data

if TYPE_CHECKING:
    from openai import OpenAI

__all__ = ["OrcaRouterConnection"]

# --- OrcaRouter defaults (see orcarouter-shared-notes.md §2, §4) --------------
DEFAULT_BASE_URL = "https://api.orcarouter.ai/v1"
DEFAULT_MODEL = "orcarouter/auto"

# Attribution headers so OrcaRouter's console can attribute traffic to Streamlit
# (shared-notes §12). User-supplied headers take precedence.
_ATTRIBUTION_HEADERS = {
    "HTTP-Referer": "https://www.orcarouter.ai/",
    "X-Title": "streamlit",
}

# Name-based filter for non-chat models when chat_only=True. /v1/models does not
# carry endpoint-type metadata, so we fall back to the name patterns from
# shared-notes §14 / §16 (image / video / tts / stt / embedding / rerank / codex
# / *-pro responses-only models).
_NON_CHAT_RE = re.compile(
    r"(imagen|dall-e|gpt-image|grok-imagine|embedding|whisper|transcrib|rerank|tts)",
    re.IGNORECASE,
)
_GPT5_PRO_RE = re.compile(r"(?:.*/)?gpt-5(?:\.\d+)?-pro", re.IGNORECASE)

Messages = Union[str, Iterable[Mapping[str, Any]]]


def _ensure_namespace(model: str) -> str:
    """Prefix a bare router name with ``orcarouter/``.

    OrcaRouter's backend keys channels by the namespaced model id, so a bare
    ``auto`` returns ``503 No available channel`` (shared-notes §4). Fully
    qualified ids such as ``openai/gpt-4o`` already contain a ``/`` and are
    returned unchanged.
    """
    return model if "/" in model else f"orcarouter/{model}"


def _as_messages(messages: Messages) -> list[dict[str, Any]]:
    """Accept either a prompt string or a ready-made list of chat messages."""
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    return [dict(m) for m in messages]


def _is_chat_model(model_id: str) -> bool:
    name = model_id.lower()
    if _NON_CHAT_RE.search(name):
        return False
    if name.endswith("-speech"):
        return False
    if "codex" in name:
        return False
    if _GPT5_PRO_RE.match(name):
        return False
    return True


class OrcaRouterConnection(BaseConnection["OpenAI"]):
    """Connect to OrcaRouter's OpenAI-compatible API from a Streamlit app.

    Configure the API key in ``.streamlit/secrets.toml``::

        [connections.orcarouter]
        api_key = "sk-orca-xxxx"

    then use it in your app::

        import streamlit as st

        conn = st.connection(
            "orcarouter", type="st_orcarouter.OrcaRouterConnection"
        )

        # One-shot, cached completion.
        st.write(conn.chat("Tell me a joke", ttl=3600))

        # Token-by-token streaming straight into the chat UI.
        st.write_stream(conn.stream("Write a short story"))

        # Populate a model picker.
        model = st.selectbox("Model", conn.list_models())

        # Full OpenAI client for anything not wrapped here.
        conn.client.embeddings.create(...)

    The API key is resolved in this order: the ``api_key`` keyword argument to
    ``st.connection``, the ``[connections.<name>]`` secrets section, then the
    ``ORCAROUTER_API_KEY`` environment variable. Get a key at
    https://www.orcarouter.ai/console.
    """

    def _connect(self, **kwargs: Any) -> "OpenAI":
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "st-orcarouter needs the 'openai' package. "
                "Install it with: pip install openai"
            ) from exc

        secrets = self._secrets

        api_key = (
            kwargs.pop("api_key", None)
            or secrets.get("api_key")
            or os.environ.get("ORCAROUTER_API_KEY")
        )
        if not api_key:
            raise ValueError(
                "No OrcaRouter API key found. Set it via "
                'st.connection(..., api_key="sk-orca-..."), a '
                "[connections.<name>] section in .streamlit/secrets.toml, or the "
                "ORCAROUTER_API_KEY environment variable. "
                "Get a key at https://www.orcarouter.ai/console."
            )

        base_url = (
            kwargs.pop("base_url", None)
            or secrets.get("base_url")
            or DEFAULT_BASE_URL
        )

        # Merge attribution headers; anything the user passes wins.
        headers = dict(_ATTRIBUTION_HEADERS)
        headers.update(kwargs.pop("default_headers", None) or {})

        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers=headers,
            **kwargs,
        )

    @property
    def client(self) -> "OpenAI":
        """The underlying authenticated :class:`openai.OpenAI` client."""
        return self._instance

    def chat(
        self,
        messages: Messages,
        *,
        model: str = DEFAULT_MODEL,
        ttl: Union[float, int, None] = None,
        **params: Any,
    ) -> str:
        """Return a single (non-streaming) completion as a string.

        Results are cached with ``st.cache_data``; pass ``ttl`` (seconds) to
        expire them. Extra keyword arguments (``temperature``,
        ``reasoning_effort``, ``extra_body``, ...) are forwarded to the OpenAI
        chat-completions call unchanged (shared-notes §15).
        """
        model = _ensure_namespace(model)
        msgs = _as_messages(messages)

        @cache_data(show_spinner="Running OrcaRouter query...", ttl=ttl)
        def _chat(
            connection_name: str,
            model: str,
            messages: list[dict[str, Any]],
            params: dict[str, Any],
        ) -> str:
            resp = self._instance.chat.completions.create(
                model=model, messages=messages, **params
            )
            return resp.choices[0].message.content or ""

        # Disambiguate the cache key per connection / model / ttl so unrelated
        # calls don't collide (mirrors Streamlit's own SQLConnection.query).
        _chat.__qualname__ = (
            f"{_chat.__qualname__}_{self._connection_name}_{model}_{ttl}"
        )
        return _chat(self._connection_name, model, msgs, params)

    def stream(
        self,
        messages: Messages,
        *,
        model: str = DEFAULT_MODEL,
        **params: Any,
    ) -> Iterator[str]:
        """Yield content deltas for a streaming completion.

        The returned generator yields plain strings, so it can be passed
        directly to ``st.write_stream``. Streaming responses are not cached.
        """
        model = _ensure_namespace(model)
        msgs = _as_messages(messages)

        completion = self._instance.chat.completions.create(
            model=model, messages=msgs, stream=True, **params
        )
        for chunk in completion:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    def list_models(
        self,
        *,
        ttl: Union[float, int, None] = 3600,
        chat_only: bool = True,
    ) -> list[str]:
        """Return the model ids this API key can use, sorted alphabetically.

        Calls the OpenAI-compatible ``GET /v1/models`` endpoint (authenticated),
        so the list reflects what your workspace can actually route to. With
        ``chat_only`` (default) image / video / audio / embedding / rerank
        models are filtered out by name. Cached with ``st.cache_data``; pass
        ``ttl=None`` to cache indefinitely.
        """

        @cache_data(ttl=ttl)
        def _list(connection_name: str, chat_only: bool) -> list[str]:
            ids = [m.id for m in self._instance.models.list().data]
            if chat_only:
                ids = [m for m in ids if _is_chat_model(m)]
            return sorted(ids)

        _list.__qualname__ = (
            f"{_list.__qualname__}_{self._connection_name}_{chat_only}"
        )
        return _list(self._connection_name, chat_only)
