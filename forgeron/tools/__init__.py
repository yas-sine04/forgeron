"""Registre des outils de l'agent."""

from __future__ import annotations

from ..config import Config
from .base import Tool, ToolContext, ToolError, ToolRegistry, ToolResult
from .codebase import Outline, SearchCodebase
from .docs import DocsLookup, PackageInfo
from .files import DeleteFile, EditFile, ListDir, ReadFile, WriteFile
from .git import Git
from .plan import UpdatePlan
from .search import GlobFiles, Grep
from .shell import RunCommand
from .stackoverflow import StackOverflowSearch
from .web_tools import CodeSearch, FetchUrl, WebSearch

LOCAL_TOOLS: list[type[Tool]] = [
    ReadFile, ListDir, GlobFiles, Grep, SearchCodebase, Outline, Git,
    EditFile, WriteFile, DeleteFile, RunCommand, UpdatePlan,
]
WEB_TOOLS: list[type[Tool]] = [WebSearch, FetchUrl, DocsLookup, PackageInfo, StackOverflowSearch, CodeSearch]


def build_registry(config: Config) -> ToolRegistry:
    reg = ToolRegistry()
    disabled = set(config.get("tools.disabled", []) or [])
    classes = LOCAL_TOOLS + (WEB_TOOLS if config.get("web.enabled", True) else [])
    for cls in classes:
        if cls.name not in disabled:
            reg.register(cls())
    return reg


__all__ = ["Tool", "ToolContext", "ToolError", "ToolRegistry", "ToolResult", "build_registry"]
