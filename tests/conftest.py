from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from forgeron.checkpoints import CheckpointManager
from forgeron.config import Config
from forgeron.tools.base import ToolContext
from forgeron.web.http import WebClient


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory, monkeypatch):
    """Configuration, cache et sessions isolés dans un dossier temporaire."""
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / "cache"))
    for var in ("FORGERON_MODEL", "FORGERON_PROVIDER", "OLLAMA_HOST", "FORGERON_APPROVAL_MODE"):
        monkeypatch.delenv(var, raising=False)
    return home


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def config() -> Config:
    return Config({"web": {"engines": ["duckduckgo"]}})


def make_ctx(workspace: Path, config: Config | None = None, handler=None) -> ToolContext:
    config = config or Config()
    factory = None
    if handler is not None:
        factory = lambda: WebClient(transport=httpx.MockTransport(handler), cache_path=None, max_retries=0)  # noqa: E731
    return ToolContext(workspace=workspace.resolve(), config=config, checkpoints=CheckpointManager(), web_factory=factory)


@pytest.fixture
def ctx(workspace, config) -> ToolContext:
    return make_ctx(workspace, config)
