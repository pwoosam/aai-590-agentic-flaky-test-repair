"""Keep Copilot routing and Qwen patch proposals on separate interfaces."""

import asyncio
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from agent_framework import Message
from agent_framework.exceptions import AgentException
from agent_framework.github import GitHubCopilotAgent
from copilot import CopilotClient
from pydantic import ConfigDict, create_model

from .prompting import coordinator_message

BASE = "unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit"
REVISION = "84f4805873850233fe5b2b156d3e3435425b4098"
QWEN_7B_BASE = "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit"
QWEN_7B_REVISION = "4858886f896bd05db823557fc5cbc4ac28342af7"
QWEN_CHECKPOINTS = {"3b": (BASE, REVISION), "7b": (QWEN_7B_BASE, QWEN_7B_REVISION)}
COORDINATOR = "gpt-6.1-sol"
QWEN_TIMEOUT_SECONDS = 300
QWEN_MAX_TOKENS = 2048
_FINISH_REASONS = {"stop", "length", "content_filter", "tool_calls", "function_call"}
SENSITIVE_TEXT = re.compile(
    r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----|"
    r"\bgh[pousr]_[A-Za-z0-9]{20,}\b|\bAKIA[A-Z0-9]{16}\b|"
    r"https?://[^/\s:]+:[^/\s@]+@|"
    r"(?i:\b(?:password|access[_-]?token|api[_-]?key)\b)\s*[=:]\s*"
    r"""["'][A-Za-z0-9_+/=-]{20,}["']"""
)


class ProviderFailure(Exception):
    pass


@dataclass(frozen=True)
class Proposal:
    text: str
    finish_reason: str | None = None


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class Qwen:
    endpoint: str
    model: str
    adapter_sha256: str | None = None
    timeout: int = QWEN_TIMEOUT_SECONDS
    max_tokens: int = QWEN_MAX_TOKENS
    mode: str = "live"
    api_key: str | None = field(default=None, repr=False)
    checkpoint: str = "3b"

    def __post_init__(self):
        url = urlparse(self.endpoint)
        local = url.hostname in {"localhost", "127.0.0.1", "::1"}
        if (
            not url.hostname
            or url.username
            or url.password
            or not (url.scheme == "https" or (url.scheme == "http" and local))
        ):
            raise ValueError("Qwen endpoint must use HTTPS or loopback HTTP")

    def _request(self, payload):
        headers = {"Content-Type": "application/json"}
        token = (
            self.api_key if self.api_key is not None else os.environ.get("QWEN_API_KEY")
        )
        if token and self.mode == "live":
            headers["Authorization"] = f"Bearer {token}"
        request = Request(self.endpoint, json.dumps(payload).encode(), headers)
        try:
            with build_opener(_NoRedirect).open(
                request, timeout=self.timeout
            ) as response:
                body = response.read(150_001)
            if len(body) > 150_000:
                raise ProviderFailure("provider_response_too_large")
            return json.loads(body)
        except HTTPError as exc:
            raise ProviderFailure(f"provider_http_{exc.code}") from exc
        except TimeoutError as exc:
            raise ProviderFailure("provider_timeout") from exc
        except (URLError, OSError, UnicodeError, ValueError) as exc:
            raise ProviderFailure("provider_invalid_or_unreachable") from exc

    async def propose(self, messages) -> str:
        return (await self.propose_with_metadata(messages)).text

    async def propose_with_metadata(self, messages) -> Proposal:
        if self.checkpoint == "7b" and any(
            SENSITIVE_TEXT.search(item["content"]) for item in messages
        ):
            raise ProviderFailure("provider_sensitive_input_blocked")
        body = await asyncio.to_thread(
            self._request,
            {
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": self.max_tokens,
            },
        )
        try:
            choice = body["choices"][0]
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty candidate")
            if body["model"] != self.model:
                raise ValueError("unexpected provider model")
            if self.mode == "live":
                identity = body["reproflake_model"]
                base, revision = QWEN_CHECKPOINTS[self.checkpoint]
                if (
                    identity["base"] != base
                    or identity["revision"] != revision
                    or identity["quantization"] != "bnb-4bit-nf4"
                    or identity["adapter_sha256"] != self.adapter_sha256
                    or identity["chat_template"] != "qwen2.5-instruct"
                    or identity["do_sample"] is not False
                ):
                    raise ValueError("unexpected model configuration")
            reason = choice.get("finish_reason")
            return Proposal(
                content,
                (
                    reason
                    if isinstance(reason, str) and reason in _FINISH_REASONS
                    else None
                ),
            )
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderFailure("provider_model_or_response_mismatch") from exc


class Replay:
    mode = "replay"

    def __init__(self, path: Path):
        self.responses = iter(json.loads(path.read_text(encoding="utf-8")))

    async def propose(self, messages):
        response = next(self.responses, None)
        if not isinstance(response, str):
            raise ProviderFailure("replay_exhausted")
        return response

    async def propose_with_metadata(self, messages) -> Proposal:
        return Proposal(await self.propose(messages))


def copilot_options(root, model):
    return {
        "model": model,
        "available_tools": [],
        "mcp_servers": {},
        "enable_config_discovery": False,
        "skip_custom_instructions": True,
        "enable_skills": False,
        "working_directory": root,
        "enable_session_store": False,
        "enable_host_git_operations": False,
    }


@dataclass(frozen=True)
class PilotCopilot:
    model: str
    mode: str = "copilot_live_smoke"

    async def propose_with_metadata(self, messages) -> Proposal:
        if any(SENSITIVE_TEXT.search(item["content"]) for item in messages):
            raise ProviderFailure("provider_sensitive_input_blocked")
        payload = [
            Message(role=item["role"], contents=[item["content"]]) for item in messages
        ]
        with tempfile.TemporaryDirectory(prefix="reproflake-proposal-") as root:
            try:
                async with CopilotClient(
                    working_directory=root, use_logged_in_user=True
                ) as client:
                    agent = GitHubCopilotAgent(
                        client=client, default_options=copilot_options(root, self.model)
                    )
                    async with agent:
                        result = await asyncio.wait_for(
                            agent.run(payload), timeout=QWEN_TIMEOUT_SECONDS
                        )
                        if (result.additional_properties or {}).get(
                            "model"
                        ) != self.model or not result.text.strip():
                            raise ProviderFailure("provider_model_or_response_mismatch")
                        return Proposal(result.text)
            except TimeoutError as exc:
                raise ProviderFailure("provider_timeout") from exc
            except (AgentException, OSError, RuntimeError) as exc:
                raise ProviderFailure("provider_invalid_or_unreachable") from exc


async def coordinate(allowed: tuple[str, ...], signal: str, model=COORDINATOR) -> str:
    # Only public recipe labels reach Copilot, not the project source or raw logs.
    with tempfile.TemporaryDirectory(prefix="reproflake-coordinator-") as root:
        try:
            async with CopilotClient(
                working_directory=root, use_logged_in_user=True
            ) as client:
                models = await asyncio.wait_for(client.list_models(), timeout=20)
                if model not in {item.id for item in models}:
                    raise ProviderFailure("coordinator_model_unavailable")
                agent = GitHubCopilotAgent(
                    client=client,
                    default_options=copilot_options(root, model),
                )
                async with agent:
                    route_schema = create_model(
                        "Route",
                        __config__=ConfigDict(extra="forbid"),
                        route=(Literal[allowed], ...),
                    )
                    result = await asyncio.wait_for(
                        agent.run(
                            coordinator_message(allowed, signal),
                            options={"response_format": route_schema},
                        ),
                        timeout=45,
                    )
                    selected = route_schema.model_validate_json(result.text).route
                    if (result.additional_properties or {}).get("model") != model:
                        raise ProviderFailure("coordinator_model_mismatch")
                    if selected not in allowed:
                        raise ProviderFailure("invalid_coordinator_route")
                    return selected
        except ValueError as exc:
            raise ProviderFailure("invalid_coordinator_route") from exc
        except (AgentException, OSError, RuntimeError, TimeoutError) as exc:
            raise ProviderFailure("coordinator_unavailable") from exc
