import pytest
from streamlit.runtime.caching import cache_data

from tests.fakes import FakeOpenAI


@pytest.fixture(autouse=True)
def _clear_cache():
    """Streamlit's cache is process-global; isolate tests from each other."""
    cache_data.clear()
    yield
    cache_data.clear()


@pytest.fixture
def patch_openai(monkeypatch):
    """Replace ``openai.OpenAI`` with the recording fake.

    ``_connect`` does ``from openai import OpenAI`` at call time, so patching the
    attribute on the ``openai`` module is enough.
    """
    import openai

    FakeOpenAI.instances = []
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    return FakeOpenAI
