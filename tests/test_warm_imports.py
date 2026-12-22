"""Client resource access must need no imports after integration load.

openai resolves client resource accessors through PEP 562 stubs, and the
importlib.import_module those stubs run is a blocking call Home Assistant
flags when it happens inside the event loop (first speech/transcription/chat
request). The stubs cache resolutions in their module globals only after the
first attribute access, so the integration pre-imports the leaf modules AND
touches every accessor through a throwaway client while the module is loaded
in the loader's executor. Afterwards no runtime path can reach import_module.
"""

import importlib
import sys

import openai
import pytest


def test_integration_import_warms_openai_resource_modules() -> None:
    """Importing the integration loads the SDK modules used at runtime."""
    import custom_components.ha_assist_openai_compatible  # noqa: F401 -- the import IS the test

    for module in (
        "openai.resources.models",
        "openai.resources.chat.completions.completions",
        "openai.resources.responses.responses",
        "openai.resources.audio.speech",
        "openai.resources.audio.transcriptions",
    ):
        assert module in sys.modules, f"{module} is not pre-loaded"


def test_client_resource_access_needs_no_imports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After importing the integration, client accessors resolve import-free."""
    import custom_components.ha_assist_openai_compatible  # noqa: F401 -- the import IS the warm-up

    calls: list[str] = []
    real_import_module = importlib.import_module

    def spy(name: str, package: str | None = None):
        calls.append(name)
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", spy)

    client = openai.AsyncOpenAI(api_key="x", base_url="http://x.test/v1")
    assert client.chat.completions is not None
    assert client.models is not None
    assert client.responses is not None
    assert client.audio.speech is not None
    assert client.audio.transcriptions is not None

    assert calls == [], f"accessors triggered imports inside the loop: {calls}"
