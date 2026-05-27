"""Lightweight fakes for the OpenAI client used in offline tests (L1/L2/L2.5)."""

from __future__ import annotations

import types

# Sentinel for a streamed chunk that carries no choices (keep-alive frames).
NO_CHOICES = object()


class FakeOpenAI:
    """Stand-in for ``openai.OpenAI`` that records calls and returns canned data.

    Each instance exposes ``.init_kwargs`` (what ``_connect`` passed in),
    ``.create_calls`` (every ``chat.completions.create`` kwargs dict), and
    mutable ``.response_content`` / ``.stream_chunks`` / ``.model_ids`` knobs.
    """

    instances: list["FakeOpenAI"] = []

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.create_calls: list[dict] = []
        self.response_content = "default-response"
        self.stream_chunks: list = []
        self.model_ids: list[str] = []
        parent = self

        class _Completions:
            def create(self, **kw):
                parent.create_calls.append(kw)
                if kw.get("stream"):
                    return parent._build_chunks()
                return parent._build_response()

        class _Models:
            def list(self):
                return types.SimpleNamespace(
                    data=[types.SimpleNamespace(id=i) for i in parent.model_ids]
                )

        self.chat = types.SimpleNamespace(completions=_Completions())
        self.models = _Models()
        FakeOpenAI.instances.append(self)

    def _build_response(self):
        msg = types.SimpleNamespace(content=self.response_content)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    def _build_chunks(self):
        for chunk in self.stream_chunks:
            if chunk is NO_CHOICES:
                yield types.SimpleNamespace(choices=[])
            else:
                delta = types.SimpleNamespace(content=chunk)
                yield types.SimpleNamespace(
                    choices=[types.SimpleNamespace(delta=delta)]
                )
