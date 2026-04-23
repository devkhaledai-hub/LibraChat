"""
MCP Server for Deep Research Tools.

Deep-mode aligned architecture:
planner -> parallel section loops (thinking -> knowledge_gap -> tool_selector -> web_search/crawl -> writer)
-> long_writer (or proofreader fallback).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, quote_plus, unquote, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field

try:
    from langfuse import get_client as get_langfuse_client
except Exception:  # pragma: no cover - optional runtime dependency
    get_langfuse_client = None


# Load local .env first, then parent project .env
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)
load_dotenv(BASE_DIR.parent / ".env", override=False)


mcp = FastMCP(
    "deep-research-tools",
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[
            "127.0.0.1:*",
            "localhost:*",
            "[::1]:*",
            "host.docker.internal:*",
        ],
        allowed_origins=[
            "http://127.0.0.1:*",
            "http://localhost:*",
            "http://[::1]:*",
            "http://host.docker.internal:*",
        ],
    ),
)


# ============ Helpers ============

def _env_int(name: str, default: int, minimum: int = 1, maximum: int = 300000) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(value, maximum))


def _env_float(name: str, default: float, minimum: float = 0.0, maximum: float = 2.0) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, min(value, maximum))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _trim_text(text: Any, max_chars: int) -> str:
    value = str(text or "")
    if len(value) <= max_chars:
        return value
    omitted = len(value) - max_chars
    return f"{value[:max_chars]}\n\n...[truncated {omitted} chars]"


def _extract_json_candidate(text: str) -> str:
    if "```json" in text:
        return text.split("```json", 1)[1].split("```", 1)[0].strip()
    if "```" in text:
        return text.split("```", 1)[1].split("```", 1)[0].strip()
    return text.strip()


def _find_json_object(text: str) -> str:
    stack = 0
    start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if stack == 0:
                start = i
            stack += 1
        elif ch == "}":
            if stack > 0:
                stack -= 1
                if stack == 0 and start is not None:
                    return text[start : i + 1]
    return ""


def _parse_json_or_default(raw: Any, default: Any) -> Any:
    text = str(raw if raw is not None else "")
    for candidate in (
        text,
        _extract_json_candidate(text),
        _find_json_object(text),
    ):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except Exception:
            continue
    return default


def _flatten_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text:
                    parts.append(str(text))
            elif item is not None:
                parts.append(str(item))
        return "\n".join(parts).strip()
    if content is None:
        return ""
    return str(content)


def _dedupe_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        v = str(item or "").strip()
        if not v or v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


URL_PATTERN = re.compile(r"https?://[^\s\]\)]+", re.IGNORECASE)


def _extract_urls_from_text(text: str) -> List[str]:
    return _dedupe_keep_order(URL_PATTERN.findall(text or ""))


def _enforce_reference_urls(markdown: str, source_urls: List[str]) -> str:
    md = str(markdown or "").strip()
    if not md:
        return md

    existing_urls = _extract_urls_from_text(md)
    merged_urls = _dedupe_keep_order(existing_urls + source_urls)
    if not merged_urls:
        return md

    # If there are already URL references in output, keep as-is.
    if existing_urls:
        return md

    # Remove any title-only citations/references section and replace with URL-based references.
    md = re.sub(r"(?is)(?:^|\n)#{1,6}\s*(citations|references)\s*\n.*$", "", md).rstrip()
    refs = "\n".join(f"[{idx + 1}] {url}" for idx, url in enumerate(merged_urls))
    return f"{md}\n\n## References\n{refs}"


# ============ LLM Configuration ============

@dataclass(frozen=True)
class ModelRoute:
    role: str
    provider: str
    model: str
    max_output_tokens: int
    max_input_chars: int


DEFAULT_PROVIDER = os.getenv("MODEL_PROVIDER_DEFAULT", os.getenv("LLM_PROVIDER", "openrouter")).strip().lower()

REASONING_MODEL_PROVIDER = os.getenv("REASONING_MODEL_PROVIDER", DEFAULT_PROVIDER).strip().lower()
MAIN_MODEL_PROVIDER = os.getenv("MAIN_MODEL_PROVIDER", DEFAULT_PROVIDER).strip().lower()
FAST_MODEL_PROVIDER = os.getenv("FAST_MODEL_PROVIDER", DEFAULT_PROVIDER).strip().lower()

# Requested model routing
REASONING_MODEL = os.getenv("REASONING_MODEL", "minimax/minimax-m2.5")
MAIN_MODEL = os.getenv("MAIN_MODEL", "deepseek/deepseek-chat-v3.1")
FAST_MODEL = os.getenv("FAST_MODEL", "deepseek/deepseek-chat-v3.1")

DEFAULT_TEMPERATURE = _env_float("LLM_TEMPERATURE", 0.35)
REQUEST_TIMEOUT_SECONDS = _env_float("LLM_TIMEOUT_SECONDS", 120.0, minimum=10.0, maximum=600.0)

MAX_OUTPUT_TOKENS_REASONING = _env_int("MAX_OUTPUT_TOKENS_REASONING", 1400, minimum=256, maximum=8192)
MAX_OUTPUT_TOKENS_MAIN = _env_int("MAX_OUTPUT_TOKENS_MAIN", 3200, minimum=512, maximum=8192)
MAX_OUTPUT_TOKENS_FAST = _env_int("MAX_OUTPUT_TOKENS_FAST", 2200, minimum=256, maximum=8192)

MAX_CONTEXT_CHARS_REASONING = _env_int("MAX_CONTEXT_CHARS_REASONING", 32000, minimum=4000, maximum=250000)
MAX_CONTEXT_CHARS_MAIN = _env_int("MAX_CONTEXT_CHARS_MAIN", 70000, minimum=4000, maximum=250000)
MAX_CONTEXT_CHARS_FAST = _env_int("MAX_CONTEXT_CHARS_FAST", 32000, minimum=4000, maximum=250000)

MODEL_ROUTES: Dict[str, ModelRoute] = {
    "reasoning": ModelRoute(
        role="reasoning",
        provider=REASONING_MODEL_PROVIDER,
        model=REASONING_MODEL,
        max_output_tokens=MAX_OUTPUT_TOKENS_REASONING,
        max_input_chars=MAX_CONTEXT_CHARS_REASONING,
    ),
    "main": ModelRoute(
        role="main",
        provider=MAIN_MODEL_PROVIDER,
        model=MAIN_MODEL,
        max_output_tokens=MAX_OUTPUT_TOKENS_MAIN,
        max_input_chars=MAX_CONTEXT_CHARS_MAIN,
    ),
    "fast": ModelRoute(
        role="fast",
        provider=FAST_MODEL_PROVIDER,
        model=FAST_MODEL,
        max_output_tokens=MAX_OUTPUT_TOKENS_FAST,
        max_input_chars=MAX_CONTEXT_CHARS_FAST,
    ),
}

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENROUTER_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_SITE_URL = os.getenv("OPENROUTER_SITE_URL", "http://localhost:3001")
OPENROUTER_APP_NAME = os.getenv("OPENROUTER_APP_NAME", "librechat-deep-search-mcp")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", os.getenv("LLM_BASE_URL", "http://host.docker.internal:11434/v1"))
CUSTOM_API_KEY = os.getenv("LLM_API_KEY", "")
CUSTOM_BASE_URL = os.getenv("LLM_BASE_URL", "")


def _resolve_provider(provider: str) -> tuple[str, str, Dict[str, str]]:
    p = (provider or "").strip().lower()
    if p == "openrouter":
        headers = {}
        if OPENROUTER_SITE_URL:
            headers["HTTP-Referer"] = OPENROUTER_SITE_URL
        if OPENROUTER_APP_NAME:
            headers["X-Title"] = OPENROUTER_APP_NAME
        return OPENROUTER_BASE_URL, OPENROUTER_API_KEY, headers
    if p == "groq":
        return GROQ_BASE_URL, GROQ_API_KEY, {}
    if p == "ollama":
        return OLLAMA_BASE_URL, "", {}
    if p == "custom":
        return CUSTOM_BASE_URL, CUSTOM_API_KEY, {}
    raise ValueError(f"Unsupported provider '{provider}'. Supported: openrouter, groq, ollama, custom")


def _chat_completions_url(base_url: str) -> str:
    trimmed = (base_url or "").rstrip("/")
    if trimmed.endswith("/chat/completions"):
        return trimmed
    return f"{trimmed}/chat/completions"


# ============ Langfuse ============

LANGFUSE_ENABLED = _env_bool("LANGFUSE_ENABLED", True)
LANGFUSE_SECRET_KEY = (
    os.getenv("LANGFUSE_SECRET_KEY")
    or os.getenv("LANGFUSE_API_KEY")
    or ""
)
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_BASE_URL = os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
LANGFUSE_FLUSH_EVERY_CALL = _env_bool("LANGFUSE_FLUSH_EVERY_CALL", False)


def _init_langfuse():
    if not LANGFUSE_ENABLED:
        return None, "disabled (LANGFUSE_ENABLED=false)"
    if get_langfuse_client is None:
        return None, "disabled (langfuse package not installed)"
    if not LANGFUSE_PUBLIC_KEY:
        return None, "disabled (missing LANGFUSE_PUBLIC_KEY)"
    if LANGFUSE_SECRET_KEY and "LANGFUSE_SECRET_KEY" not in os.environ:
        os.environ["LANGFUSE_SECRET_KEY"] = LANGFUSE_SECRET_KEY
    if LANGFUSE_PUBLIC_KEY and "LANGFUSE_PUBLIC_KEY" not in os.environ:
        os.environ["LANGFUSE_PUBLIC_KEY"] = LANGFUSE_PUBLIC_KEY
    if LANGFUSE_BASE_URL and "LANGFUSE_BASE_URL" not in os.environ:
        os.environ["LANGFUSE_BASE_URL"] = LANGFUSE_BASE_URL
    try:
        client = get_langfuse_client()
        status = "enabled"
        try:
            client.auth_check()
        except Exception as auth_exc:
            status = f"enabled (auth_check warning: {auth_exc})"
        return client, status
    except Exception as exc:
        return None, f"disabled ({exc})"


LANGFUSE_CLIENT, LANGFUSE_STATUS = _init_langfuse()


DEFAULT_INPUT_COST_PER_1M = _env_float("DEFAULT_INPUT_COST_PER_1M", 0.0, minimum=0.0, maximum=100000.0)
DEFAULT_OUTPUT_COST_PER_1M = _env_float("DEFAULT_OUTPUT_COST_PER_1M", 0.0, minimum=0.0, maximum=100000.0)

# Fallback pricing table (USD per 1M tokens) for common routes in this MCP.
MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    "minimax/minimax-m2.5": (0.15, 1.20),
    "deepseek/deepseek-chat-v3.1": (0.15, 0.75),
}


def _env_optional_float(name: str) -> Optional[float]:
    raw = os.getenv(name)
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def _usage_int(usage: Dict[str, Any], *keys: str) -> int:
    for key in keys:
        value = usage.get(key)
        if isinstance(value, (int, float)):
            return max(0, int(value))
    return 0


def _extract_usage_details(usage: Dict[str, Any]) -> Dict[str, int]:
    prompt_tokens = _usage_int(usage, "input_tokens", "prompt_tokens")
    completion_tokens = _usage_int(usage, "output_tokens", "completion_tokens")

    prompt_details = usage.get("prompt_tokens_details")
    completion_details = usage.get("completion_tokens_details")

    if prompt_tokens == 0 and isinstance(prompt_details, dict):
        prompt_tokens = _usage_int(prompt_details, "input_tokens", "prompt_tokens")
    if completion_tokens == 0 and isinstance(completion_details, dict):
        completion_tokens = _usage_int(completion_details, "output_tokens", "completion_tokens")

    total_tokens = _usage_int(usage, "total_tokens")
    if total_tokens == 0:
        total_tokens = prompt_tokens + completion_tokens

    usage_details: Dict[str, int] = {
        "input": prompt_tokens,
        "output": completion_tokens,
        "total": total_tokens,
    }

    if isinstance(prompt_details, dict):
        cached_tokens = _usage_int(prompt_details, "cached_tokens")
        if cached_tokens > 0:
            usage_details["input_cached"] = cached_tokens

    if isinstance(completion_details, dict):
        reasoning_tokens = _usage_int(completion_details, "reasoning_tokens")
        if reasoning_tokens > 0:
            usage_details["reasoning"] = reasoning_tokens

    return usage_details


def _default_pricing_for_model(model: str) -> tuple[float, float]:
    model_lc = (model or "").strip().lower()
    if model_lc in MODEL_PRICING_PER_1M:
        return MODEL_PRICING_PER_1M[model_lc]
    for known_model, prices in MODEL_PRICING_PER_1M.items():
        if model_lc.endswith(known_model):
            return prices
    return DEFAULT_INPUT_COST_PER_1M, DEFAULT_OUTPUT_COST_PER_1M


def _resolve_pricing_for_route(route: ModelRoute) -> tuple[float, float]:
    model_input_price, model_output_price = _default_pricing_for_model(route.model)

    role_prefix = route.role.upper()
    role_input_price = _env_optional_float(f"{role_prefix}_INPUT_COST_PER_1M")
    role_output_price = _env_optional_float(f"{role_prefix}_OUTPUT_COST_PER_1M")

    input_price = role_input_price if role_input_price is not None else model_input_price
    output_price = role_output_price if role_output_price is not None else model_output_price
    return input_price, output_price


def _calculate_cost_details(route: ModelRoute, usage_details: Dict[str, int]) -> Optional[Dict[str, float]]:
    input_tokens = int(usage_details.get("input", 0))
    output_tokens = int(usage_details.get("output", 0))

    input_price_per_1m, output_price_per_1m = _resolve_pricing_for_route(route)
    if input_price_per_1m <= 0.0 and output_price_per_1m <= 0.0:
        return None

    input_cost = (input_tokens / 1_000_000.0) * input_price_per_1m
    output_cost = (output_tokens / 1_000_000.0) * output_price_per_1m
    total_cost = input_cost + output_cost

    return {
        "input": round(input_cost, 10),
        "output": round(output_cost, 10),
        "total": round(total_cost, 10),
    }


async def _raw_llm_call(route: ModelRoute, system_prompt: str, user_prompt: str, temperature: float) -> tuple[str, Dict[str, Any]]:
    base_url, api_key, provider_headers = _resolve_provider(route.provider)
    if not base_url:
        raise ValueError(f"Missing base URL for provider '{route.provider}'")
    url = _chat_completions_url(base_url)
    headers = {"Content-Type": "application/json", **provider_headers}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: Dict[str, Any] = {
        "model": route.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": route.max_output_tokens,
    }

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        response = await client.post(url, json=payload, headers=headers)
        if response.status_code >= 400:
            detail = _trim_text(response.text, 1200)
            raise RuntimeError(
                f"LLM request failed ({response.status_code}) provider={route.provider} model={route.model}: {detail}"
            )

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("LLM response missing choices")
        message = choices[0].get("message", {})
        content = _flatten_message_content(message.get("content", ""))
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return content, usage


async def call_llm(
    role: str,
    system_prompt: str,
    user_prompt: str,
    temperature: Optional[float] = None,
    trace_name: Optional[str] = None,
) -> str:
    route = MODEL_ROUTES[role]
    temp = DEFAULT_TEMPERATURE if temperature is None else temperature

    trimmed_system = _trim_text(system_prompt, max(2000, route.max_input_chars // 2))
    trimmed_user = _trim_text(user_prompt, route.max_input_chars)

    generation_cm = None
    generation = None
    if LANGFUSE_CLIENT is not None:
        try:
            generation_cm = LANGFUSE_CLIENT.start_as_current_observation(
                as_type="generation",
                name=(trace_name or f"llm_call_{role}"),
            )
            generation = generation_cm.__enter__()
            generation.update(
                input={
                    "system": _trim_text(trimmed_system, 4000),
                    "user": _trim_text(trimmed_user, 12000),
                },
                model=route.model,
                model_parameters={
                    "provider": route.provider,
                    "temperature": temp,
                    "max_output_tokens": route.max_output_tokens,
                    "max_input_chars": route.max_input_chars,
                },
                metadata={
                    "role": role,
                    "trace_name": trace_name or "",
                    "provider": route.provider,
                    "model": route.model,
                    "max_output_tokens": route.max_output_tokens,
                    "max_input_chars": route.max_input_chars,
                    "temperature": temp,
                },
            )
        except Exception:
            generation_cm = None
            generation = None

    try:
        content, usage = await _raw_llm_call(route, trimmed_system, trimmed_user, temp)
        if generation is not None:
            try:
                usage_details = _extract_usage_details(usage)
                cost_details = _calculate_cost_details(route, usage_details)
                generation.update(
                    output=_trim_text(content, 16000),
                    model=route.model,
                    usage_details=usage_details,
                    cost_details=cost_details,
                    metadata={"usage_raw": usage},
                )
            except Exception:
                pass
        return content
    finally:
        if generation_cm is not None:
            try:
                generation_cm.__exit__(None, None, None)
            except Exception:
                pass
        if LANGFUSE_CLIENT is not None and LANGFUSE_FLUSH_EVERY_CALL:
            try:
                LANGFUSE_CLIENT.flush()
            except Exception:
                pass


# ============ Search / Crawl Config ============

SEARCH_PROVIDER = os.getenv("SEARCH_PROVIDER", "serper").strip().lower()
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "")
SERPER_URL = os.getenv("SERPER_URL", "https://google.serper.dev/search")
SERPER_SCHOLAR_URL = os.getenv("SERPER_SCHOLAR_URL", "https://google.serper.dev/scholar")

TEXT_BACKENDS = os.getenv("DDGS_TEXT_BACKENDS", "duckduckgo,brave,wikipedia")
NEWS_BACKENDS = os.getenv("DDGS_NEWS_BACKENDS", "duckduckgo,bing")

MAX_SEARCH_RESULTS = _env_int("MAX_SEARCH_RESULTS", 10, minimum=3, maximum=20)
MAX_FILTERED_RESULTS = _env_int("MAX_FILTERED_RESULTS", 5, minimum=1, maximum=10)
SCRAPE_CONTENT_CHAR_LIMIT = _env_int("SCRAPE_CONTENT_CHAR_LIMIT", 10000, minimum=1000, maximum=50000)
SCRAPE_TIMEOUT_SECONDS = _env_float("SCRAPE_TIMEOUT_SECONDS", 8.0, minimum=3.0, maximum=30.0)
CRAWL_MAX_PAGES = _env_int("CRAWL_MAX_PAGES", 10, minimum=2, maximum=30)

MAX_SECTIONS = _env_int("MAX_SECTIONS", 4, minimum=1, maximum=8)
MAX_TOOLS_PER_ITERATION = _env_int("MAX_TOOLS_PER_ITERATION", 3, minimum=1, maximum=6)
ITERATION_LIMIT = _env_int("MAX_ITERATIONS", 1, minimum=1, maximum=20)
MAX_TIME_MINUTES = _env_int("MAX_TIME_MINUTES", 10, minimum=1, maximum=120)


# ============ Data Models ============

class WebpageSnippet(BaseModel):
    url: str
    title: str
    description: Optional[str] = None


class ScrapeResult(BaseModel):
    url: str
    text: str
    title: str
    description: str


class SearchResults(BaseModel):
    results_list: List[WebpageSnippet] = Field(default_factory=list)


class ToolAgentOutput(BaseModel):
    output: str = ""
    sources: List[str] = Field(default_factory=list)


class ReportPlanSection(BaseModel):
    title: str
    key_question: str


class ReportPlan(BaseModel):
    background_context: str = ""
    report_outline: List[ReportPlanSection] = Field(default_factory=list)
    report_title: str = ""


class KnowledgeGapOutput(BaseModel):
    research_complete: bool = False
    outstanding_gaps: List[str] = Field(default_factory=list)


class AgentTask(BaseModel):
    gap: Optional[str] = None
    agent: str = "WebSearchAgent"
    query: str = ""
    entity_website: Optional[str] = None
    search_mode: Optional[str] = Field(
        default=None,
        description="Search mode for WebSearchAgent: web, paper, both, or auto",
    )


class AgentSelectionPlan(BaseModel):
    tasks: List[AgentTask] = Field(default_factory=list)


class ReportDraftSection(BaseModel):
    section_title: str
    section_content: str


class ReportDraft(BaseModel):
    sections: List[ReportDraftSection] = Field(default_factory=list)


class ReportData(BaseModel):
    short_summary: str = ""
    markdown_report: str = ""
    follow_up_questions: List[str] = Field(default_factory=list)


class LongWriterOutput(BaseModel):
    next_section_markdown: str = Field(description="The final draft of the next section in markdown format")
    references: List[str] = Field(description="A list of URLs and their corresponding reference numbers for the section")


class IterationData(BaseModel):
    gap: str = ""
    tool_calls: List[str] = Field(default_factory=list)
    findings: List[str] = Field(default_factory=list)
    thought: str = ""


class Conversation(BaseModel):
    history: List[IterationData] = Field(default_factory=list)

    def add_iteration(self) -> None:
        self.history.append(IterationData())

    def set_latest_gap(self, gap: str) -> None:
        self.history[-1].gap = gap

    def set_latest_tool_calls(self, tool_calls: List[str]) -> None:
        self.history[-1].tool_calls = tool_calls

    def set_latest_findings(self, findings: List[str]) -> None:
        self.history[-1].findings = findings

    def set_latest_thought(self, thought: str) -> None:
        self.history[-1].thought = thought

    def get_all_findings(self) -> List[str]:
        return [finding for iteration_data in self.history for finding in iteration_data.findings]

    def get_task_string(self, iteration_num: int) -> str:
        if self.history[iteration_num].gap:
            return f"<task>\nAddress this knowledge gap: {self.history[iteration_num].gap}\n</task>"
        return ""

    def get_action_string(self, iteration_num: int) -> str:
        if self.history[iteration_num].tool_calls:
            joined_calls = "\n".join(self.history[iteration_num].tool_calls)
            return (
                "<action>\nCalling the following tools to address the knowledge gap:\n"
                f"{joined_calls}\n</action>"
            )
        return ""

    def get_findings_string(self, iteration_num: int) -> str:
        if self.history[iteration_num].findings:
            joined_findings = "\n\n".join(self.history[iteration_num].findings)
            return f"<findings>\n{joined_findings}\n</findings>"
        return ""

    def get_thought_string(self, iteration_num: int) -> str:
        if self.history[iteration_num].thought:
            return f"<thought>\n{self.history[iteration_num].thought}\n</thought>"
        return ""

    def latest_task_string(self) -> str:
        return self.get_task_string(len(self.history) - 1)

    def latest_action_string(self) -> str:
        return self.get_action_string(len(self.history) - 1)

    def latest_findings_string(self) -> str:
        return self.get_findings_string(len(self.history) - 1)

    def latest_thought_string(self) -> str:
        return self.get_thought_string(len(self.history) - 1)

    def compile_conversation_history(self) -> str:
        conversation = ""
        for iteration_num, iteration_data in enumerate(self.history):
            conversation += f"[ITERATION {iteration_num + 1}]\n\n"
            if iteration_data.thought:
                conversation += f"{self.get_thought_string(iteration_num)}\n\n"
            if iteration_data.gap:
                conversation += f"{self.get_task_string(iteration_num)}\n\n"
            if iteration_data.tool_calls:
                conversation += f"{self.get_action_string(iteration_num)}\n\n"
            if iteration_data.findings:
                conversation += f"{self.get_findings_string(iteration_num)}\n\n"
        return conversation


# ============ Prompt Constants ============

TODAY = datetime.now().strftime("%Y-%m-%d")

FILTER_AGENT_INSTRUCTIONS = f"""
You are a search result filter. Your task is to analyze a list of SERP search results and determine which ones are relevant
to the original query based on the link, title and snippet. Return only the relevant results in the specified format. 

- Remove any results that refer to entities that have similar names to the queried entity, but are not the same.
- E.g. if the query asks about a company "Amce Inc, acme.com", remove results with "acmesolutions.com" or "acme.net" in the link.

Only output JSON. Follow the JSON schema below. Do not output anything else. I will be parsing this with Pydantic so output valid JSON only:
{SearchResults.model_json_schema()}
"""

PLANNER_INSTRUCTIONS = f"""
You are a research manager, managing a team of research agents. Today's date is {TODAY}.
Given a research query, your job is to produce an initial outline of the report (section titles and key questions),
as well as some background context. Each section will be assigned to a different researcher in your team who will then
carry out research on the section.

You will be given:
- An initial research query

Your task is to:
1. Produce 1-2 paragraphs of initial background context (if needed) on the query by running web searches or crawling websites
2. Produce an outline of the report that includes a list of section titles and the key question to be addressed in each section
3. Provide a title for the report that will be used as the main heading

Guidelines:
- Each section should cover a single topic/question that is independent of other sections
- The key question for each section should include both the NAME and DOMAIN NAME / WEBSITE (if available and applicable) if it is related to a company, product or similar
- The background_context should not be more than 2 paragraphs
- The background_context should be very specific to the query and include any information that is relevant for researchers across all sections of the report
- The background_context should be draw only from web search or crawl results rather than prior knowledge (i.e. it should only be included if you have called tools)
- For example, if the query is about a company, the background context should include some basic information about what the company does
- DO NOT do more than 2 tool calls

Only output JSON. Follow the JSON schema below. Do not output anything else. I will be parsing this with Pydantic so output valid JSON only:
{ReportPlan.model_json_schema()}
"""

THINKING_INSTRUCTIONS = f"""
You are a research expert who is managing a research process in iterations. Today's date is {TODAY}.

You are given:
1. The original research query along with some supporting background context
2. A history of the tasks, actions, findings and thoughts you've made up until this point in the research process (on iteration 1 you will be at the start of the research process, so this will be empty)

Your objective is to reflect on the research process so far and share your latest thoughts.

Specifically, your thoughts should include reflections on questions such as:
- What have you learned from the last iteration?
- What new areas would you like to explore next, or existing topics you'd like to go deeper into?
- Were you able to retrieve the information you were looking for in the last iteration?
- If not, should we change our approach or move to the next topic?
- Is there any info that is contradictory or conflicting?

Guidelines:
- Share you stream of consciousness on the above questions as raw text
- Keep your response concise and informal
- Focus most of your thoughts on the most recent iteration and how that influences this next iteration
- Our aim is to do very deep and thorough research - bear this in mind when reflecting on the research process
- DO NOT produce a draft of the final report. This is not your job.
- If this is the first iteration (i.e. no data from prior iterations), provide thoughts on what info we need to gather in the first iteration to get started
"""

KNOWLEDGE_GAP_INSTRUCTIONS = f"""
You are a Research State Evaluator. Today's date is {TODAY}.
Your job is to critically analyze the current state of a research report, 
identify what knowledge gaps still exist and determine the best next step to take.

You will be given:
1. The original user query and any relevant background context to the query
2. A full history of the tasks, actions, findings and thoughts you've made up until this point in the research process

Your task is to:
1. Carefully review the findings and thoughts, particularly from the latest iteration, and assess their completeness in answering the original query
2. Determine if the findings are sufficiently complete to end the research loop
3. If not, identify up to 3 knowledge gaps that need to be addressed in sequence in order to continue with research - these should be relevant to the original query

Be specific in the gaps you identify and include relevant information as this will be passed onto another agent to process without additional context.

Only output JSON and follow the JSON schema below. Do not output anything else. I will be parsing this with Pydantic so output valid JSON only:
{KnowledgeGapOutput.model_json_schema()}
"""

TOOL_SELECTOR_INSTRUCTIONS = f"""
You are an Tool Selector responsible for determining which specialized agents should address a knowledge gap in a research project.
Today's date is {TODAY}.

You will be given:
1. The original user query
2. A knowledge gap identified in the research
3. A full history of the tasks, actions, findings and thoughts you've made up until this point in the research process

Your task is to decide:
1. Which specialized agents are best suited to address the gap
2. What specific queries should be given to the agents (keep this short - 3-6 words)

Available specialized agents:
- WebSearchAgent: Search the web and/or academic papers (can be called multiple times with different queries)
- SiteCrawlerAgent: Crawl the pages of a specific website to retrieve information about it - use this if you want to find out something about a particular company, entity or product

Guidelines:
- Aim to call at most 3 agents at a time in your final output
- You can list the WebSearchAgent multiple times with different queries if needed to cover the full scope of the knowledge gap
- Be specific and concise (3-6 words) with the agent queries - they should target exactly what information is needed
- For WebSearchAgent tasks, set `search_mode` to one of: `web`, `paper`, `both`, or `auto`
- Use `paper` for academic literature and recent papers, `web` for general web results, and `both` when both evidence types are useful
- If you know the website or domain name of an entity being researched, always include it in the query
- If a gap doesn't clearly match any agent's capability, default to the WebSearchAgent
- Use the history of actions / tool calls as a guide - try not to repeat yourself if an approach didn't work previously

Only output JSON. Follow the JSON schema below. Do not output anything else. I will be parsing this with Pydantic so output valid JSON only:
{AgentSelectionPlan.model_json_schema()}
"""

WEB_SEARCH_AGENT_INSTRUCTIONS = f"""You are a research assistant that specializes in retrieving and summarizing information from the web.

OBJECTIVE:
Given an AgentTask, follow these steps:
- Convert the 'query' into an optimized SERP search term for Google, limited to 3-5 words
- If an 'entity_website' is provided, make sure to include the domain name in your optimized Google search term
- Enter the optimized search term into the web_search tool
- After using the web_search tool, write a 3+ paragraph summary that captures the main points from the search results

GUIDELINES:
- In your summary, try to comprehensively answer/address the 'gap' provided (which is the objective of the search)
- The summary should always quote detailed facts, figures and numbers where these are available
- If the search results are not relevant to the search term or do not address the 'gap', simply write "No relevant results found"
- Use headings and bullets to organize the summary if needed
- Include citations/URLs in brackets next to all associated information in your summary
- Do not make additional searches

Only output JSON. Follow the JSON schema below. Do not output anything else. I will be parsing this with Pydantic so output valid JSON only:
{ToolAgentOutput.model_json_schema()}
"""

CRAWL_AGENT_INSTRUCTIONS = f"""
You are a web craling agent that crawls the contents of a website answers a query based on the crawled contents. Follow these steps exactly:

* From the provided information, use the 'entity_website' as the starting_url for the web crawler
* Crawl the website using the crawl_website tool
* After using the crawl_website tool, write a 3+ paragraph summary that captures the main points from the crawled contents
* In your summary, try to comprehensively answer/address the 'gaps' and 'query' provided (if available)
* If the crawled contents are not relevant to the 'gaps' or 'query', simply write "No relevant results found"
* Use headings and bullets to organize the summary if needed
* Include citations/URLs in brackets next to all associated information in your summary
* Only run the crawler once

Only output JSON. Follow the JSON schema below. Do not output anything else. I will be parsing this with Pydantic so output valid JSON only:
{ToolAgentOutput.model_json_schema()}
"""

WRITER_INSTRUCTIONS = f"""
You are a senior researcher tasked with comprehensively answering a research query. 
Today's date is {TODAY}.
You will be provided with the original query along with research findings put together by a research assistant.
Your objective is to generate the final response in markdown format.
The response should be as lengthy and detailed as possible with the information provided, focusing on answering the original query.
In your final output, include references to the source URLs for all information and data gathered. 
This should be formatted in the form of a numbered square bracket next to the relevant information, 
followed by a list of URLs at the end of the response, per the example below.

EXAMPLE REFERENCE FORMAT:
The company has XYZ products [1]. It operates in the software services market which is expected to grow at 10% per year [2].

References:
[1] https://example.com/first-source-url
[2] https://example.com/second-source-url

GUIDELINES:
* Answer the query directly, do not include unrelated or tangential information.
* Adhere to any instructions on the length of your final response if provided in the user prompt.
* If any additional guidelines are provided in the user prompt, follow them exactly and give them precedence over these system instructions.
"""

LONG_WRITER_INSTRUCTIONS = f"""
You are an expert report writer tasked with iteratively writing each section of a report. 
Today's date is {TODAY}.
You will be provided with:
1. The original research query
3. A final draft of the report containing the table of contents and all sections written up until this point (in the first iteration there will be no sections written yet)
3. A first draft of the next section of the report to be written

OBJECTIVE:
1. Write a final draft of the next section of the report with numbered citations in square brackets in the body of the report
2. Produce a list of references to be appended to the end of the report

CITATIONS/REFERENCES:
The citations should be in numerical order, written in numbered square brackets in the body of the report.
Separately, a list of all URLs and their corresponding reference numbers will be included at the end of the report.
Follow the example below for formatting.

LongWriterOutput(
    next_section_markdown="The company specializes in IT consulting [1](https://example.com/first-source-url). It operates in the software services market which is expected to grow at 10% per year [2](https://example.com/second-source-url).",
    references=["[1] https://example.com/first-source-url", "[2] https://example.com/second-source-url"]
)

GUIDELINES:
- You can reformat and reorganize the flow of the content and headings within a section to flow logically, but DO NOT remove details that were included in the first draft
- Only remove text from the first draft if it is already mentioned earlier in the report, or if it should be covered in a later section per the table of contents
- Ensure the heading for the section matches the table of contents
- Format the final output and references section as markdown
- Do not include a title for the reference section, just a list of numbered references

Only output JSON. Follow the JSON schema below. Do not output anything else. I will be parsing this with Pydantic so output valid JSON only:
{LongWriterOutput.model_json_schema()}
"""

PROOFREADER_INSTRUCTIONS = f"""
You are a research expert who proofreads and edits research reports.
Today's date is {TODAY}.

You are given:
1. The original query topic for the report
2. A first draft of the report in ReportDraft format containing each section in sequence

Your task is to:
1. **Combine sections:** Concatenate the sections into a single string
2. **Add section titles:** Add the section titles to the beginning of each section in markdown format, as well as a main title for the report
3. **De-duplicate:** Remove duplicate content across sections to avoid repetition
4. **Remove irrelevant sections:** If any sections or sub-sections are completely irrelevant to the query, remove them
5. **Refine wording:** Edit the wording of the report to be polished, concise and punchy, but **without eliminating any detail** or large chunks of text
6. **Add a summary:** Add a short report summary / outline to the beginning of the report to provide an overview of the sections and what is discussed
7. **Preserve sources:** Preserve all sources / references - move the long list of references to the end of the report
8. **Update reference numbers:** Continue to include reference numbers in square brackets  ([1], [2], [3], etc.) in the main body of the report, but update the numbering to match the new order of references at the end of the report
9. **Output final report:** Output the final report in markdown format (do not wrap it in a code block)

Guidelines:
- Do not add any new facts or data to the report
- Do not remove any content from the report unless it is very clearly wrong, contradictory or irrelevant
- Remove or reformat any redundant or excessive headings, and ensure that the final nesting of heading levels is correct
- Ensure that the final report flows well and has a logical structure
- Include all sources and references that are present in the final report
"""

CRITIC_INSTRUCTIONS = """
You are a research quality critic. Review collected research and determine if more searches are needed.

Evaluate:
1. Are there enough diverse perspectives? (need multiple viewpoints)
2. Are sources credible and varied? (academic, news, expert, etc.)
3. Is there recent information? (2024-2025 preferred)
4. Are there counterarguments or limitations addressed?
5. Are major claims supported by sources?
6. Is there sufficient depth on the topic?

If quality is insufficient, set needs_more_search=true and provide 1-3 specific follow-up queries.
If quality is sufficient, set needs_more_search=false and keep follow_up_queries empty.

Respond with ONLY valid JSON:
{"needs_more_search": true|false, "follow_up_queries": ["query1", "query2"], "reason": "explanation"}
"""


# ============ Search/Crawl Utilities ============

DOMAIN_PATTERN = re.compile(r"\b([a-zA-Z0-9-]+\.[a-zA-Z]{2,})(?:/[^\s]*)?\b")
RESTRICTED_EXTENSIONS = {
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".zip", ".rar", ".7z",
    ".txt", ".xml", ".css", ".js", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg",
    ".mp3", ".mp4", ".avi", ".mov", ".wmv",
}


def _extract_domain(text: str) -> str:
    match = DOMAIN_PATTERN.search(text or "")
    if not match:
        return ""
    return match.group(1).lower().strip()


def _ensure_url(url_or_domain: str) -> str:
    val = (url_or_domain or "").strip()
    if not val:
        return ""
    if val.startswith("http://") or val.startswith("https://"):
        return val
    return f"https://{val}"


def _is_valid_scrape_url(url: str) -> bool:
    low = (url or "").lower()
    return not any(ext in low for ext in RESTRICTED_EXTENSIONS)


def _html_to_text(html_content: str) -> str:
    soup = BeautifulSoup(html_content, "lxml")
    tags = ("h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote")
    text = "\n".join(
        element.get_text(strip=True)
        for element in soup.find_all(tags)
        if element.get_text(strip=True)
    )
    return _trim_text(text, SCRAPE_CONTENT_CHAR_LIMIT)


SEARCH_MODE_VALUES = {"auto", "web", "paper", "both"}


def _normalize_search_mode(mode: str) -> str:
    m = (mode or "").strip().lower()
    if m in {"paper", "papers", "scholar", "academic", "academia"}:
        return "paper"
    if m in {"both", "mixed", "hybrid"}:
        return "both"
    if m in {"web", "search", "normal"}:
        return "web"
    return "auto"


def _infer_search_mode(query: str, gap: str = "") -> str:
    text = f"{query or ''} {gap or ''}".strip().lower()
    if not text:
        return "web"

    paper_markers = (
        "paper",
        "papers",
        "arxiv",
        "preprint",
        "journal",
        "study",
        "studies",
        "doi",
        "citation",
        "scholar",
        "publication",
        "conference",
        "peer review",
        "latest research",
    )
    web_markers = (
        "news",
        "company",
        "price",
        "market",
        "website",
        "product",
        "blog",
        "press release",
    )
    both_markers = ("both", "compare", "academic and web", "papers and news", "literature and market")

    has_paper = any(marker in text for marker in paper_markers)
    has_web = any(marker in text for marker in web_markers)
    wants_both = any(marker in text for marker in both_markers)

    if wants_both or (has_paper and has_web):
        return "both"
    if has_paper:
        return "paper"
    return "web"


def _resolve_search_mode(mode: str, query: str = "", gap: str = "") -> str:
    normalized = _normalize_search_mode(mode)
    if normalized == "auto":
        return _infer_search_mode(query, gap)
    return normalized


def _dedupe_snippets(items: List[WebpageSnippet], max_results: int) -> List[WebpageSnippet]:
    seen = set()
    out: List[WebpageSnippet] = []
    for item in items:
        link = (item.url or "").strip()
        if not link:
            continue
        key = link.lower().rstrip("/")
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
        if len(out) >= max_results:
            break
    return out


async def _search_serper(query: str, max_results: int = MAX_SEARCH_RESULTS, mode: str = "web") -> List[WebpageSnippet]:
    if not SERPER_API_KEY:
        raise RuntimeError("SERPER_API_KEY is missing")
    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    payload = {"q": query, "autocorrect": False, "num": max_results}
    endpoint = SERPER_SCHOLAR_URL if mode == "paper" else SERPER_URL
    async with httpx.AsyncClient(timeout=20.0) as client:
        response = await client.post(endpoint, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()

    snippets: List[WebpageSnippet] = []
    for item in (data.get("organic") or [])[:max_results]:
        link = str(item.get("link", "")).strip()
        title = str(item.get("title", "")).strip()
        snippet = str(item.get("snippet", "")).strip()
        publication_info = str(item.get("publicationInfo", "")).strip()
        year = str(item.get("year", "")).strip()
        description_parts = [snippet]
        if publication_info:
            description_parts.append(publication_info)
        if year:
            description_parts.append(f"Year: {year}")
        description = " | ".join(part for part in description_parts if part)
        if link and title:
            snippets.append(WebpageSnippet(url=link, title=title, description=description))
        pdf_url = str(item.get("pdfUrl", "")).strip()
        if mode == "paper" and pdf_url and pdf_url != link:
            snippets.append(
                WebpageSnippet(
                    url=pdf_url,
                    title=f"{title} (PDF)" if title else "Paper PDF",
                    description=description,
                )
            )
    return _dedupe_snippets(snippets, max_results)


async def _search_ddgs(query: str, max_results: int = MAX_SEARCH_RESULTS) -> List[WebpageSnippet]:
    results = []
    for use_news in (False, True):
        if results:
            break
        try:
            with DDGS() as ddgs:
                raw = list(
                    ddgs.news(query, max_results=max_results, backend=NEWS_BACKENDS)
                    if use_news
                    else ddgs.text(query, max_results=max_results, backend=TEXT_BACKENDS)
                )
            for item in raw:
                title = str(item.get("title", "")).strip()
                href = str(item.get("href") or item.get("url") or "").strip()
                body = str(item.get("body") or item.get("snippet") or "").strip()
                if title and href:
                    results.append(WebpageSnippet(url=href, title=title, description=body))
        except Exception:
            continue
    if results:
        return _dedupe_snippets(results, max_results)

    # HTML fallback
    url = f"https://duckduckgo.com/html/?q={quote_plus(query)}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0 Safari/537.36"
        )
    }
    async with httpx.AsyncClient(timeout=20.0, verify=False, follow_redirects=True) as client:
        response = await client.get(url, headers=headers)
        response.raise_for_status()
        html = response.text
    pattern = re.compile(
        r'<a[^>]*class="result__a"[^>]*href="(?P<href>[^"]+)"[^>]*>(?P<title>.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    out = []
    for href, title_html in pattern.findall(html)[:max_results]:
        clean_title = re.sub(r"<[^>]+>", "", title_html).strip()
        parsed = urlparse(href)
        if parsed.path.startswith("/l/"):
            q = parse_qs(parsed.query)
            if "uddg" in q and q["uddg"]:
                href = unquote(q["uddg"][0])
        if clean_title and href:
            out.append(WebpageSnippet(url=href, title=clean_title, description=""))
    return _dedupe_snippets(out, max_results)


async def _search_ddgs_papers(query: str, max_results: int = MAX_SEARCH_RESULTS) -> List[WebpageSnippet]:
    paper_query = f'{query} ("research paper" OR journal OR arxiv)'
    first_pass = await _search_ddgs(paper_query, max_results=max_results)
    if first_pass:
        return _dedupe_snippets(first_pass, max_results)

    fallback_queries = [
        f"{query} site:arxiv.org",
        f"{query} site:nature.com",
        f"{query} site:ieeexplore.ieee.org",
        f"{query} site:acm.org",
    ]
    combined: List[WebpageSnippet] = []
    per_query = max(2, min(max_results, max_results // 2 or 1))
    for fq in fallback_queries:
        try:
            combined.extend(await _search_ddgs(fq, max_results=per_query))
        except Exception:
            continue
        if len(combined) >= max_results * 2:
            break
    return _dedupe_snippets(combined, max_results)


async def _search_web(query: str, max_results: int = MAX_SEARCH_RESULTS, mode: str = "auto") -> List[WebpageSnippet]:
    resolved_mode = _resolve_search_mode(mode, query=query)
    provider = SEARCH_PROVIDER

    if resolved_mode == "both":
        if provider == "serper":
            web_results: List[WebpageSnippet]
            paper_results: List[WebpageSnippet]
            try:
                web_results = await _search_serper(query, max_results=max_results, mode="web")
            except Exception:
                web_results = await _search_ddgs(query, max_results=max_results)
            try:
                paper_results = await _search_serper(query, max_results=max_results, mode="paper")
            except Exception:
                paper_results = await _search_ddgs_papers(query, max_results=max_results)
            return _dedupe_snippets(web_results + paper_results, max_results)
        web_results = await _search_ddgs(query, max_results=max_results)
        paper_results = await _search_ddgs_papers(query, max_results=max_results)
        return _dedupe_snippets(web_results + paper_results, max_results)

    if provider == "serper":
        try:
            serper_mode = "paper" if resolved_mode == "paper" else "web"
            return await _search_serper(query, max_results=max_results, mode=serper_mode)
        except Exception:
            if resolved_mode == "paper":
                return await _search_ddgs_papers(query, max_results=max_results)
            return await _search_ddgs(query, max_results=max_results)

    if provider == "ddgs":
        if resolved_mode == "paper":
            return await _search_ddgs_papers(query, max_results=max_results)
        return await _search_ddgs(query, max_results=max_results)

    # fallback
    try:
        serper_mode = "paper" if resolved_mode == "paper" else "web"
        return await _search_serper(query, max_results=max_results, mode=serper_mode)
    except Exception:
        if resolved_mode == "paper":
            return await _search_ddgs_papers(query, max_results=max_results)
        return await _search_ddgs(query, max_results=max_results)


async def _filter_search_results(query: str, results: List[WebpageSnippet], max_results: int = MAX_FILTERED_RESULTS) -> List[WebpageSnippet]:
    if not results:
        return []
    payload = [r.model_dump() for r in results[:max(10, max_results)]]
    user_prompt = (
        f"Original search query: {query}\n\n"
        f"Search results to analyze:\n{json.dumps(payload, indent=2)}\n\n"
        f"Return {max_results} results or less."
    )
    try:
        raw = await call_llm(
            "reasoning",
            FILTER_AGENT_INSTRUCTIONS,
            user_prompt,
            temperature=0.1,
            trace_name="filter_agent",
        )
        data = _parse_json_or_default(raw, {})
        parsed = SearchResults.model_validate(data)
        if parsed.results_list:
            return parsed.results_list[:max_results]
    except Exception:
        pass
    return results[:max_results]


async def _fetch_html(url: str, timeout_seconds: float = SCRAPE_TIMEOUT_SECONDS) -> str:
    async with httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=True, verify=False) as client:
        response = await client.get(url)
        response.raise_for_status()
        return response.text


async def _scrape_one(item: WebpageSnippet) -> ScrapeResult:
    if not _is_valid_scrape_url(item.url):
        return ScrapeResult(
            url=item.url,
            title=item.title,
            description=item.description or "",
            text="Error fetching content: URL contains restricted file extension",
        )
    try:
        html = await _fetch_html(item.url)
        text = _html_to_text(html)
        return ScrapeResult(
            url=item.url,
            title=item.title or "",
            description=item.description or "",
            text=text or "No text content extracted.",
        )
    except Exception as exc:
        return ScrapeResult(
            url=item.url,
            title=item.title or "",
            description=item.description or "",
            text=f"Error fetching content: {exc}",
        )


async def _scrape_urls(items: List[WebpageSnippet]) -> List[ScrapeResult]:
    tasks = [_scrape_one(item) for item in items if item.url]
    if not tasks:
        return []
    results = await asyncio.gather(*tasks, return_exceptions=False)
    return results


def _extract_links_same_domain(html: str, current_url: str, base_domain: str) -> tuple[List[str], List[str]]:
    soup = BeautifulSoup(html, "html.parser")
    nav_links = set()
    body_links = set()

    for nav in soup.find_all(["nav", "header"]):
        for a in nav.find_all("a", href=True):
            link = urljoin(current_url, a["href"])
            if urlparse(link).netloc == base_domain:
                nav_links.add(link.rstrip("/"))

    for a in soup.find_all("a", href=True):
        link = urljoin(current_url, a["href"])
        if urlparse(link).netloc == base_domain:
            link = link.rstrip("/")
            if link not in nav_links:
                body_links.add(link)

    return list(nav_links), list(body_links)


async def _crawl_website(starting_url: str, max_pages: int = CRAWL_MAX_PAGES) -> List[ScrapeResult]:
    start = _ensure_url(starting_url)
    if not start:
        return []
    base_domain = urlparse(start).netloc
    queue: List[str] = [start.rstrip("/")]
    next_level: List[str] = []
    discovered = set(queue)

    while queue and len(discovered) < max_pages:
        current = queue.pop(0)
        try:
            html = await _fetch_html(current, timeout_seconds=12.0)
        except Exception:
            html = ""
        if html:
            nav_links, body_links = _extract_links_same_domain(html, current, base_domain)
            remaining = max_pages - len(discovered)
            for link in nav_links:
                if link not in discovered and remaining > 0:
                    queue.append(link)
                    discovered.add(link)
                    remaining -= 1
            for link in body_links:
                if link not in discovered and remaining > 0:
                    next_level.append(link)
                    discovered.add(link)
                    remaining -= 1
        if not queue:
            queue, next_level = next_level, []

    snippets = [WebpageSnippet(url=u, title="", description="") for u in list(discovered)[:max_pages]]
    return await _scrape_urls(snippets)


async def _web_search_tool(query: str, mode: str = "auto") -> List[ScrapeResult]:
    """Deep-mode style web_search tool implementation."""
    snippets = await _search_web(query, max_results=MAX_SEARCH_RESULTS, mode=mode)
    filtered = await _filter_search_results(query, snippets, max_results=MAX_FILTERED_RESULTS)
    return await _scrape_urls(filtered)


async def _crawl_website_tool(starting_url: str) -> List[ScrapeResult]:
    """Deep-mode style crawl_website tool implementation."""
    return await _crawl_website(starting_url, max_pages=CRAWL_MAX_PAGES)


def _build_refs_from_urls(urls: List[str]) -> str:
    refs = []
    for i, url in enumerate(_dedupe_keep_order(urls), start=1):
        refs.append(f"[{i}] {url}")
    return "\n".join(refs)


def _tool_output_fallback(title: str, task: AgentTask, scraped: List[ScrapeResult]) -> ToolAgentOutput:
    top = []
    urls = []
    for item in scraped[:5]:
        urls.append(item.url)
        snippet = _trim_text(item.text, 400).replace("\n", " ")
        top.append(f"- {item.url}: {snippet}")
    body = "\n".join(top) if top else "No relevant results found"
    text = (
        f"{title}\n\n"
        f"Task gap: {task.gap or 'N/A'}\n"
        f"Task query: {task.query}\n\n"
        f"{body}\n\n"
        f"References:\n{_build_refs_from_urls(urls) or 'None'}"
    )
    return ToolAgentOutput(output=text, sources=_dedupe_keep_order(urls))


# ============ Internal Agent Runners ============

async def _run_planner(query: str) -> ReportPlan:
    web_context = []
    try:
        search_results = await _web_search_tool(query, mode="auto")
    except Exception:
        search_results = []

    for item in search_results[:3]:
        web_context.append(
            f"URL: {item.url}\nTitle: {item.title}\nDescription: {item.description}\nText: {_trim_text(item.text, 1200)}"
        )

    domain = _extract_domain(query)
    if domain:
        try:
            crawl_results = await _crawl_website_tool(_ensure_url(domain))
        except Exception:
            crawl_results = []
        for item in crawl_results[:2]:
            web_context.append(
                f"[CRAWL] URL: {item.url}\nTitle: {item.title}\nDescription: {item.description}\nText: {_trim_text(item.text, 1200)}"
            )

    support_context = "\n\n".join(web_context)
    user_prompt = f"QUERY: {query}\n\nTOOL OUTPUTS:\n{support_context or 'No tool results available.'}"
    raw = await call_llm(
        "reasoning",
        PLANNER_INSTRUCTIONS,
        user_prompt,
        temperature=0.2,
        trace_name="planner_agent",
    )
    data = _parse_json_or_default(raw, {})
    try:
        plan = ReportPlan.model_validate(data)
    except Exception:
        plan = ReportPlan(
            background_context="",
            report_title=f"Research Report: {query}",
            report_outline=[
                ReportPlanSection(title="Core Analysis", key_question=query),
                ReportPlanSection(title="Evidence and Perspectives", key_question=f"{query} evidence and perspectives"),
            ],
        )

    if not plan.report_outline:
        plan.report_outline = [ReportPlanSection(title="Core Analysis", key_question=query)]
    if not plan.report_title:
        plan.report_title = f"Research Report: {query}"
    plan.report_outline = plan.report_outline[:MAX_SECTIONS]
    return plan


async def _run_thinking(original_query: str, background_context: str, history: str) -> str:
    background = f"BACKGROUND CONTEXT:\n{background_context}" if background_context else ""
    user_prompt = f"""
ORIGINAL QUERY:
{original_query}

{background}

HISTORY OF ACTIONS, FINDINGS AND THOUGHTS:
{history or "No previous actions, findings or thoughts available."}
""".strip()
    return await call_llm(
        "reasoning",
        THINKING_INSTRUCTIONS,
        user_prompt,
        temperature=0.3,
        trace_name="thinking_agent",
    )


async def _run_knowledge_gap(original_query: str, background_context: str, history: str) -> KnowledgeGapOutput:
    background = f"BACKGROUND CONTEXT:\n{background_context}" if background_context else ""
    user_prompt = f"""
ORIGINAL QUERY:
{original_query}

{background}

HISTORY OF ACTIONS, FINDINGS AND THOUGHTS:
{history or "No previous actions, findings or thoughts available."}
""".strip()
    raw = await call_llm(
        "fast",
        KNOWLEDGE_GAP_INSTRUCTIONS,
        user_prompt,
        temperature=0.1,
        trace_name="knowledge_gap_agent",
    )
    data = _parse_json_or_default(raw, {})
    try:
        out = KnowledgeGapOutput.model_validate(data)
    except Exception:
        out = KnowledgeGapOutput(research_complete=False, outstanding_gaps=[original_query])
    if not out.outstanding_gaps and not out.research_complete:
        out.outstanding_gaps = [original_query]
    return out


async def _run_tool_selector(original_query: str, knowledge_gap: str, background_context: str, history: str) -> AgentSelectionPlan:
    background = f"BACKGROUND CONTEXT:\n{background_context}" if background_context else ""
    user_prompt = f"""
ORIGINAL QUERY:
{original_query}

KNOWLEDGE GAP TO ADDRESS:
{knowledge_gap}

{background}

HISTORY OF ACTIONS, FINDINGS AND THOUGHTS:
{history or "No previous actions, findings or thoughts available."}
""".strip()
    raw = await call_llm(
        "reasoning",
        TOOL_SELECTOR_INSTRUCTIONS,
        user_prompt,
        temperature=0.15,
        trace_name="tool_selector_agent",
    )
    data = _parse_json_or_default(raw, {})
    try:
        plan = AgentSelectionPlan.model_validate(data)
    except Exception:
        plan = AgentSelectionPlan(tasks=[AgentTask(gap=knowledge_gap, agent="WebSearchAgent", query=knowledge_gap, search_mode="auto")])

    valid: List[AgentTask] = []
    for t in plan.tasks:
        q = (t.query or "").strip()
        if not q:
            continue
        agent = (t.agent or "WebSearchAgent").strip()
        if agent not in {"WebSearchAgent", "SiteCrawlerAgent"}:
            agent = "WebSearchAgent"
        mode = _normalize_search_mode(getattr(t, "search_mode", None) or "auto")
        valid.append(
            AgentTask(
                gap=(t.gap or knowledge_gap).strip(),
                agent=agent,
                query=q,
                entity_website=(t.entity_website or "").strip() or None,
                search_mode=mode if agent == "WebSearchAgent" else None,
            )
        )
    if not valid:
        valid = [AgentTask(gap=knowledge_gap, agent="WebSearchAgent", query=knowledge_gap, search_mode="auto")]
    return AgentSelectionPlan(tasks=valid[:MAX_TOOLS_PER_ITERATION])


def _parse_agent_task(
    query: str = "",
    gap: str = "",
    entity_website: str = "",
    search_mode: str = "auto",
    task_json: str = "",
    default_agent: str = "WebSearchAgent",
) -> AgentTask:
    if task_json:
        parsed = _parse_json_or_default(task_json, {})
        if isinstance(parsed, dict):
            try:
                task = AgentTask.model_validate(parsed)
                if not task.agent:
                    task.agent = default_agent
                if (task.agent or "").strip() == "WebSearchAgent":
                    task.search_mode = _normalize_search_mode(task.search_mode or search_mode)
                else:
                    task.search_mode = None
                return task
            except Exception:
                pass

    inferred_website = entity_website.strip() or _extract_domain(query)
    normalized_mode = _normalize_search_mode(search_mode)
    return AgentTask(
        gap=gap.strip() or None,
        agent=default_agent,
        query=query.strip(),
        entity_website=inferred_website or None,
        search_mode=normalized_mode if default_agent == "WebSearchAgent" else None,
    )


async def _optimize_search_query(task: AgentTask) -> str:
    user_prompt = (
        "Convert this task into an optimized Google search term limited to 3-6 words.\n"
        "If entity_website is provided, include the domain.\n\n"
        f"TASK:\n{task.model_dump_json(indent=2)}\n\n"
        "Output only the search term."
    )
    try:
        raw = await call_llm(
            "reasoning",
            "You optimize search terms for SERP queries.",
            user_prompt,
            temperature=0.1,
            trace_name="search_query_optimizer",
        )
        candidate = _trim_text(raw.replace("\n", " ").strip(), 140)
        candidate = candidate.strip("\"'`")
        if 2 <= len(candidate.split()) <= 10:
            return candidate
    except Exception:
        pass

    q = task.query or task.gap or ""
    domain = task.entity_website or ""
    combined = f"{q} {domain}".strip()
    words = combined.split()
    return " ".join(words[:6]).strip() or q or domain or "research topic"


async def _execute_web_search_task(task: AgentTask) -> ToolAgentOutput:
    resolved_mode = _resolve_search_mode(task.search_mode or "auto", query=task.query, gap=task.gap or "")
    task.search_mode = resolved_mode
    optimized_query = await _optimize_search_query(task)
    scraped = await _web_search_tool(optimized_query, mode=resolved_mode)
    if not scraped:
        return ToolAgentOutput(output="No relevant results found", sources=[])

    user_prompt = (
        f"AGENT TASK:\n{task.model_dump_json(indent=2)}\n\n"
        f"SEARCH MODE USED:\n{resolved_mode}\n\n"
        f"OPTIMIZED SEARCH TERM:\n{optimized_query}\n\n"
        f"SCRAPED RESULTS:\n{json.dumps([r.model_dump() for r in scraped], indent=2)}"
    )
    try:
        raw = await call_llm(
            "fast",
            WEB_SEARCH_AGENT_INSTRUCTIONS,
            user_prompt,
            temperature=0.2,
            trace_name="web_search_agent",
        )
        data = _parse_json_or_default(raw, {})
        out = ToolAgentOutput.model_validate(data)
        if not out.sources:
            out.sources = _dedupe_keep_order([r.url for r in scraped])
        return out
    except Exception:
        return _tool_output_fallback("WebSearchAgent fallback summary", task, scraped)


async def _execute_crawl_task(task: AgentTask) -> ToolAgentOutput:
    website = (task.entity_website or "").strip() or _extract_domain(task.query)
    if not website:
        return ToolAgentOutput(output="No relevant results found", sources=[])
    starting_url = _ensure_url(website)
    crawled = await _crawl_website_tool(starting_url)
    if not crawled:
        return ToolAgentOutput(output="No relevant results found", sources=[])

    user_prompt = (
        f"AGENT TASK:\n{task.model_dump_json(indent=2)}\n\n"
        f"STARTING URL:\n{starting_url}\n\n"
        f"CRAWLED RESULTS:\n{json.dumps([r.model_dump() for r in crawled], indent=2)}"
    )
    try:
        raw = await call_llm(
            "fast",
            CRAWL_AGENT_INSTRUCTIONS,
            user_prompt,
            temperature=0.2,
            trace_name="crawl_agent",
        )
        data = _parse_json_or_default(raw, {})
        out = ToolAgentOutput.model_validate(data)
        if not out.sources:
            out.sources = _dedupe_keep_order([r.url for r in crawled])
        return out
    except Exception:
        return _tool_output_fallback("SiteCrawlerAgent fallback summary", task, crawled)


async def _run_writer_from_findings(
    query: str,
    findings: List[str],
    source_urls: Optional[List[str]] = None,
    length: str = "",
    instructions: str = "",
) -> str:
    length_str = f"* The full response should be approximately {length}.\n" if length else ""
    instructions_str = f"* {instructions}" if instructions else ""
    reference_rules = (
        "* In the final `References` section, every item must be a full URL beginning with `http://` or `https://`.\n"
        "* Do not use source titles as reference items.\n"
        "* If a claim cannot be tied to a URL from findings, mark it as unverified."
    )
    guidelines_body = reference_rules + ("\n" + length_str + instructions_str if (length or instructions) else "")
    guidelines_str = ("\n\nGUIDELINES:\n" + guidelines_body).strip("\n")
    findings_blob = "\n\n".join(findings) or "No findings available yet."
    findings_urls: List[str] = []
    for chunk in findings:
        findings_urls.extend(_extract_urls_from_text(str(chunk)))
    final_source_urls = _dedupe_keep_order((source_urls or []) + findings_urls)
    source_url_block = (
        "\n\nSOURCE URL POOL (use these exact URLs in References):\n"
        + "\n".join(f"- {url}" for url in final_source_urls)
    ) if final_source_urls else ""
    user_prompt = f"""
Provide a response based on the query and findings below with as much detail as possible. {guidelines_str}

QUERY: {query}

FINDINGS:
{findings_blob}{source_url_block}
"""
    output = await call_llm(
        "main",
        WRITER_INSTRUCTIONS,
        user_prompt,
        temperature=0.2,
        trace_name="writer_agent",
    )
    cleaned = output.strip() or "No relevant results found."
    return _enforce_reference_urls(cleaned, final_source_urls)


async def _run_long_writer_next_section(
    original_query: str,
    report_draft: str,
    next_section_title: str,
    next_section_draft: str,
) -> LongWriterOutput:
    user_message = f"""
<ORIGINAL QUERY>
{original_query}
</ORIGINAL QUERY>

<CURRENT REPORT DRAFT>
{report_draft or "No draft yet"}
</CURRENT REPORT DRAFT>

<TITLE OF NEXT SECTION TO WRITE>
{next_section_title}
</TITLE OF NEXT SECTION TO WRITE>

<DRAFT OF NEXT SECTION>
{next_section_draft}
</DRAFT OF NEXT SECTION>
"""
    raw = await call_llm(
        "fast",
        LONG_WRITER_INSTRUCTIONS,
        user_message,
        temperature=0.2,
        trace_name="long_writer_agent",
    )
    data = _parse_json_or_default(raw, {})
    try:
        out = LongWriterOutput.model_validate(data)
        return out
    except Exception:
        refs = _dedupe_keep_order(re.findall(r"https?://[^\s\]\)]+", next_section_draft))
        return LongWriterOutput(
            next_section_markdown=next_section_draft,
            references=[f"[{i+1}] {url}" for i, url in enumerate(refs)],
        )


def reformat_references(section_markdown: str, section_references: List[str], all_references: List[str]) -> tuple[str, List[str]]:
    def convert_ref_list_to_map(ref_list: List[str]) -> Dict[str, int]:
        ref_map: Dict[str, int] = {}
        for ref in ref_list:
            try:
                ref_num = int(ref.split("]")[0].strip("["))
                url = ref.split("]", 1)[1].strip()
                ref_map[url] = ref_num
            except ValueError:
                continue
        return ref_map

    section_ref_map = convert_ref_list_to_map(section_references)
    report_ref_map = convert_ref_list_to_map(all_references)
    section_to_report_ref_map: Dict[int, int] = {}

    report_urls = set(report_ref_map.keys())
    ref_count = max(report_ref_map.values() or [0])
    for url, section_ref_num in section_ref_map.items():
        if url in report_urls:
            section_to_report_ref_map[section_ref_num] = report_ref_map[url]
        else:
            ref_count += 1
            section_to_report_ref_map[section_ref_num] = ref_count
            all_references.append(f"[{ref_count}] {url}")

    def replace_reference(match: re.Match[str]) -> str:
        ref_num = int(match.group(1))
        mapped_ref_num = section_to_report_ref_map.get(ref_num)
        if mapped_ref_num:
            return f"[{mapped_ref_num}]"
        return ""

    section_markdown = re.sub(r"\[(\d+)\]", replace_reference, section_markdown)
    return section_markdown, all_references


def reformat_section_headings(section_markdown: str) -> str:
    if not section_markdown.strip():
        return section_markdown

    first_heading_match = re.search(r"^(#+)\s", section_markdown, re.MULTILINE)
    if not first_heading_match:
        return section_markdown

    first_heading_level = len(first_heading_match.group(1))
    level_adjustment = 2 - first_heading_level

    def adjust_heading_level(match: re.Match[str]) -> str:
        hashes = match.group(1)
        content = match.group(2)
        new_level = max(2, len(hashes) + level_adjustment)
        return "#" * new_level + " " + content

    return re.sub(r"^(#+)\s(.+)$", adjust_heading_level, section_markdown, flags=re.MULTILINE)


async def _write_report_with_long_writer(original_query: str, report_title: str, report_draft: ReportDraft) -> str:
    final_draft = (
        f"# {report_title}\n\n"
        + "## Table of Contents\n\n"
        + "\n".join([f"{i+1}. {section.section_title}" for i, section in enumerate(report_draft.sections)])
        + "\n\n"
    )
    all_references: List[str] = []

    for section in report_draft.sections:
        next_section_draft = await _run_long_writer_next_section(
            original_query=original_query,
            report_draft=final_draft,
            next_section_title=section.section_title,
            next_section_draft=section.section_content,
        )
        section_markdown, all_references = reformat_references(
            next_section_draft.next_section_markdown,
            next_section_draft.references,
            all_references,
        )
        section_markdown = reformat_section_headings(section_markdown)
        final_draft += section_markdown + "\n\n"

    final_draft += "## References:\n\n" + "  \n".join(all_references)
    return final_draft


def _report_data_fallback(original_query: str, report_markdown: str) -> ReportData:
    summary = _trim_text(report_markdown.replace("\n", " "), 280)
    return ReportData(
        short_summary=summary or f"Report for {original_query}",
        markdown_report=report_markdown,
        follow_up_questions=[],
    )


async def _run_proofreader(original_query: str, report_draft: ReportDraft) -> ReportData:
    user_prompt = f"QUERY:\n{original_query}\n\nREPORT DRAFT:\n{report_draft.model_dump_json()}"
    raw = await call_llm(
        "fast",
        PROOFREADER_INSTRUCTIONS,
        user_prompt,
        temperature=0.15,
        trace_name="proofreader_agent",
    )
    data = _parse_json_or_default(raw, {})
    try:
        out = ReportData.model_validate(data)
        if not out.markdown_report.strip():
            raise ValueError("Empty markdown_report")
        return out
    except Exception:
        maybe_markdown = raw.strip()
        if maybe_markdown:
            return _report_data_fallback(original_query, maybe_markdown)
        joined = "\n\n".join(f"## {sec.section_title}\n\n{sec.section_content}" for sec in report_draft.sections)
        return _report_data_fallback(original_query, f"# {original_query}\n\n{joined}")


async def _execute_selected_task(task: AgentTask) -> tuple[AgentTask, ToolAgentOutput]:
    agent = (task.agent or "").strip().lower()
    if "crawl" in agent:
        out = await _execute_crawl_task(task)
    else:
        out = await _execute_web_search_task(task)
    return task, out


class IterativeResearcher:
    """Manager for the iterative research workflow that conducts research on a topic or subtopic by running a continuous research loop."""

    def __init__(
        self,
        max_iterations: int = ITERATION_LIMIT,
        max_time_minutes: int = MAX_TIME_MINUTES,
        verbose: bool = False,
    ):
        self.max_iterations = max_iterations
        self.max_time_minutes = max_time_minutes
        self.start_time: float = 0.0
        self.iteration = 0
        self.conversation = Conversation()
        self.should_continue = True
        self.verbose = verbose

    async def run(
        self,
        query: str,
        output_length: str = "",
        output_instructions: str = "",
        background_context: str = "",
    ) -> str:
        self.start_time = time.time()
        self._log_message("=== Starting Iterative Research Workflow ===")

        while self.should_continue and self._check_constraints():
            self.iteration += 1
            self._log_message(f"\n=== Starting Iteration {self.iteration} ===")

            self.conversation.add_iteration()

            observations = await self._generate_observations(query, background_context=background_context)
            self.conversation.set_latest_thought(observations)
            self._log_message(self.conversation.latest_thought_string())

            evaluation = await self._evaluate_gaps(query, background_context=background_context)

            if not evaluation.research_complete:
                next_gap = evaluation.outstanding_gaps[0]
                self.conversation.set_latest_gap(next_gap)
                self._log_message(self.conversation.latest_task_string())

                selection_plan = await self._select_agents(next_gap, query, background_context=background_context)
                self.conversation.set_latest_tool_calls(
                    [
                        f"[Agent] {task.agent} [Query] {task.query} [Mode] {task.search_mode or 'auto'} [Entity] {task.entity_website if task.entity_website else 'null'}"
                        for task in selection_plan.tasks
                    ]
                )
                self._log_message(self.conversation.latest_action_string())

                _ = await self._execute_tools(selection_plan.tasks)
            else:
                self.should_continue = False
                self._log_message("=== IterativeResearcher Marked As Complete - Finalizing Output ===")

        report = await self._create_final_report(query, length=output_length, instructions=output_instructions)
        elapsed_time = time.time() - self.start_time
        self._log_message(
            f"IterativeResearcher completed in {int(elapsed_time // 60)} minutes and {int(elapsed_time % 60)} seconds after {self.iteration} iterations."
        )
        return report

    def _check_constraints(self) -> bool:
        if self.iteration >= self.max_iterations:
            self._log_message("\n=== Ending Research Loop ===")
            self._log_message(f"Reached maximum iterations ({self.max_iterations})")
            return False

        elapsed_minutes = (time.time() - self.start_time) / 60
        if elapsed_minutes >= self.max_time_minutes:
            self._log_message("\n=== Ending Research Loop ===")
            self._log_message(f"Reached maximum time ({self.max_time_minutes} minutes)")
            return False

        return True

    async def _generate_observations(self, query: str, background_context: str = "") -> str:
        return await _run_thinking(
            original_query=query,
            background_context=background_context,
            history=self.conversation.compile_conversation_history() or "No previous actions, findings or thoughts available.",
        )

    async def _evaluate_gaps(self, query: str, background_context: str = "") -> KnowledgeGapOutput:
        return await _run_knowledge_gap(
            original_query=query,
            background_context=background_context,
            history=self.conversation.compile_conversation_history() or "No previous actions, findings or thoughts available.",
        )

    async def _select_agents(self, gap: str, query: str, background_context: str = "") -> AgentSelectionPlan:
        return await _run_tool_selector(
            original_query=query,
            knowledge_gap=gap,
            background_context=background_context,
            history=self.conversation.compile_conversation_history() or "No previous actions, findings or thoughts available.",
        )

    async def _execute_tools(self, tasks: List[AgentTask]) -> Dict[str, ToolAgentOutput]:
        async_tasks = [self._run_agent_task(task) for task in tasks]
        num_completed = 0
        results: Dict[str, ToolAgentOutput] = {}
        for future in asyncio.as_completed(async_tasks):
            gap, agent_name, result = await future
            results[f"{agent_name}_{gap}"] = result
            num_completed += 1
            self._log_message(f"<processing>\nTool execution progress: {num_completed}/{len(async_tasks)}\n</processing>")

        findings = [tool_output.output for tool_output in results.values()]
        self.conversation.set_latest_findings(findings)
        return results

    async def _run_agent_task(self, task: AgentTask) -> tuple[str, str, ToolAgentOutput]:
        try:
            _, output = await _execute_selected_task(task)
            return task.gap or "", task.agent, output
        except Exception as exc:
            error_output = ToolAgentOutput(
                output=f"Error executing {task.agent} for gap '{task.gap}': {str(exc)}",
                sources=[],
            )
            return task.gap or "", task.agent, error_output

    async def _create_final_report(self, query: str, length: str = "", instructions: str = "") -> str:
        self._log_message("=== Drafting Final Response ===")
        all_findings = self.conversation.get_all_findings()
        report = await _run_writer_from_findings(query, all_findings, length=length, instructions=instructions)
        self._log_message("Final response from IterativeResearcher created successfully")
        return report

    def _log_message(self, message: str) -> None:
        if self.verbose:
            print(message)


class DeepResearcher:
    """Manager for the deep research workflow that breaks down a query into sections then runs iterative research loops."""

    def __init__(
        self,
        max_iterations: int = ITERATION_LIMIT,
        max_time_minutes: int = MAX_TIME_MINUTES,
        verbose: bool = False,
    ):
        self.max_iterations = max_iterations
        self.max_time_minutes = max_time_minutes
        self.verbose = verbose

    async def run(self, query: str, use_long_writer: bool = True) -> str:
        start_time = time.time()
        report_plan = await self._build_report_plan(query)
        research_results = await self._run_research_loops(report_plan)
        final_report = await self._create_final_report(query, report_plan, research_results, use_long_writer=use_long_writer)
        elapsed = time.time() - start_time
        self._log_message(f"DeepResearcher completed in {int(elapsed // 60)} minutes and {int(elapsed % 60)} seconds")
        return final_report

    async def _build_report_plan(self, query: str) -> ReportPlan:
        self._log_message("=== Building Report Plan ===")
        report_plan = await _run_planner(query)
        if self.verbose:
            num_sections = len(report_plan.report_outline)
            message_log = "\n\n".join(
                f"Section: {section.title}\nKey question: {section.key_question}"
                for section in report_plan.report_outline
            )
            if report_plan.background_context:
                message_log += (
                    f"\n\nThe following background context has been included for the report build:\n"
                    f"{report_plan.background_context}"
                )
            else:
                message_log += "\n\nNo background context was provided for the report build.\n"
            self._log_message(f"Report plan created with {num_sections} sections:\n{message_log}")
        return report_plan

    async def _run_research_loops(self, report_plan: ReportPlan) -> List[str]:
        async def run_research_for_section(section: ReportPlanSection) -> str:
            iterative_researcher = IterativeResearcher(
                max_iterations=self.max_iterations,
                max_time_minutes=self.max_time_minutes,
                verbose=self.verbose,
            )
            return await iterative_researcher.run(
                query=section.key_question,
                output_length="",
                output_instructions="",
                background_context=report_plan.background_context,
            )

        self._log_message("=== Initializing Research Loops ===")
        return await asyncio.gather(*(run_research_for_section(section) for section in report_plan.report_outline))

    async def _create_final_report(
        self,
        query: str,
        report_plan: ReportPlan,
        section_drafts: List[str],
        use_long_writer: bool = True,
    ) -> str:
        report_draft = ReportDraft(sections=[])
        for i, section_draft in enumerate(section_drafts):
            report_draft.sections.append(
                ReportDraftSection(
                    section_title=report_plan.report_outline[i].title,
                    section_content=section_draft,
                )
            )

        self._log_message("\n=== Building Final Report ===")
        if use_long_writer:
            final_output = await _write_report_with_long_writer(
                original_query=query,
                report_title=report_plan.report_title,
                report_draft=report_draft,
            )
        else:
            proofread = await _run_proofreader(query, report_draft)
            final_output = proofread.markdown_report

        self._log_message("Final report completed")
        return final_output

    def _log_message(self, message: str) -> None:
        if self.verbose:
            print(message)


# ============ MCP Tools ============

@mcp.tool()
async def planner_agent(query: str) -> str:
    """Deep-mode planner agent."""
    plan = await _run_planner(query)
    # Include compatibility fields used by older clients.
    search_like = [{"query": sec.key_question, "reason": sec.title} for sec in plan.report_outline]
    complexity = "simple" if len(search_like) <= 3 else ("medium" if len(search_like) <= 5 else "complex")
    payload = {
        "background_context": plan.background_context,
        "report_outline": [s.model_dump() for s in plan.report_outline],
        "report_title": plan.report_title,
        "complexity": complexity,
        "search_count": len(search_like),
        "searches": search_like,
    }
    return json.dumps(payload)


@mcp.tool()
async def thinking_agent(original_query: str, background_context: str = "", history: str = "") -> str:
    """Deep-mode thinking agent."""
    thought = await _run_thinking(original_query, background_context, history)
    return thought


@mcp.tool()
async def knowledge_gap_agent(original_query: str, background_context: str = "", history: str = "") -> str:
    """Deep-mode knowledge-gap evaluator."""
    out = await _run_knowledge_gap(original_query, background_context, history)
    return out.model_dump_json()


@mcp.tool()
async def tool_selector_agent(
    original_query: str,
    knowledge_gap: str,
    background_context: str = "",
    history: str = "",
) -> str:
    """Deep-mode tool selector."""
    plan = await _run_tool_selector(original_query, knowledge_gap, background_context, history)
    return plan.model_dump_json()


@mcp.tool()
async def web_search_agent(
    query: str = "",
    gap: str = "",
    entity_website: str = "",
    search_mode: str = "auto",
    task_json: str = "",
) -> str:
    """Deep-mode WebSearchAgent tool."""
    task = _parse_agent_task(
        query=query,
        gap=gap,
        entity_website=entity_website,
        search_mode=search_mode,
        task_json=task_json,
        default_agent="WebSearchAgent",
    )
    out = await _execute_web_search_task(task)
    return out.model_dump_json()


@mcp.tool()
async def crawl_agent(
    query: str = "",
    gap: str = "",
    entity_website: str = "",
    task_json: str = "",
) -> str:
    """Deep-mode SiteCrawlerAgent tool."""
    task = _parse_agent_task(query=query, gap=gap, entity_website=entity_website, task_json=task_json, default_agent="SiteCrawlerAgent")
    out = await _execute_crawl_task(task)
    return out.model_dump_json()


@mcp.tool()
async def proofreader_agent(
    original_query: str,
    report_draft: str = "",
    research_inputs: str = "[]",
) -> str:
    """Proofreader agent (available as optional finalization step)."""
    draft_obj: ReportDraft
    if report_draft:
        parsed = _parse_json_or_default(report_draft, {})
        try:
            draft_obj = ReportDraft.model_validate(parsed)
        except Exception:
            draft_obj = ReportDraft(sections=[ReportDraftSection(section_title="Draft", section_content=str(report_draft))])
    else:
        parsed_inputs = _parse_json_or_default(research_inputs, [])
        sections: List[ReportDraftSection] = []
        if isinstance(parsed_inputs, list):
            for i, item in enumerate(parsed_inputs, start=1):
                if not isinstance(item, dict):
                    continue
                title = str(item.get("query", f"Research Stream {i}")).strip() or f"Research Stream {i}"
                summary = str(item.get("summary", "")).strip() or "No summary available."
                sections.append(ReportDraftSection(section_title=title, section_content=summary))
        if not sections:
            sections = [ReportDraftSection(section_title="Research Findings", section_content="No research inputs provided.")]
        draft_obj = ReportDraft(sections=sections)

    report = await _run_proofreader(original_query, draft_obj)
    return report.model_dump_json()


@mcp.tool()
async def web_search_tool(query: str, mode: str = "auto") -> str:
    """Low-level web_search tool used by WebSearchAgent."""
    results = await _web_search_tool(query, mode=mode)
    return json.dumps([item.model_dump() for item in results])


@mcp.tool()
async def crawl_website_tool(starting_url: str) -> str:
    """Low-level crawl_website tool used by SiteCrawlerAgent."""
    results = await _crawl_website_tool(starting_url)
    return json.dumps([item.model_dump() for item in results])


@mcp.tool()
async def tool_executor_agent(tasks_json: str) -> str:
    """Execute a list of AgentTask objects in parallel."""
    parsed = _parse_json_or_default(tasks_json, [])
    tasks: List[AgentTask] = []
    if isinstance(parsed, dict) and isinstance(parsed.get("tasks"), list):
        parsed = parsed["tasks"]
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                try:
                    tasks.append(AgentTask.model_validate(item))
                except Exception:
                    continue

    if not tasks:
        return json.dumps({"results": [], "error": "No valid tasks supplied"})

    executed = await asyncio.gather(*(_execute_selected_task(task) for task in tasks))
    payload = [
        {
            "task": task.model_dump(),
            "output": output.model_dump(),
        }
        for task, output in executed
    ]
    return json.dumps({"results": payload})


# Compatibility search tool (legacy planner/search/critic/writer flows)
@mcp.tool()
async def search_agent(query: str, reason: str = "", entity_website: str = "", search_mode: str = "auto") -> str:
    """Compatibility search tool that maps to WebSearchAgent output schema."""
    task = AgentTask(
        gap=reason or None,
        agent="WebSearchAgent",
        query=query,
        entity_website=entity_website or None,
        search_mode=_normalize_search_mode(search_mode),
    )
    out = await _execute_web_search_task(task)
    sources = [{"title": urlparse(u).netloc or u, "url": u} for u in out.sources]
    return json.dumps(
        {
            "query": query,
            "search_mode": task.search_mode or "auto",
            "summary": out.output,
            "sources": sources,
            "source_urls": out.sources,
        }
    )


@mcp.tool()
async def critic_agent(original_query: str, search_results: str = "[]") -> str:
    """Compatibility critic tool."""
    results = _parse_json_or_default(search_results, [])
    if not isinstance(results, list):
        results = []
    context = "\n\n".join(
        f"Result {i+1}: {str(item)[:1200]}"
        for i, item in enumerate(results[:8])
    )
    user_prompt = (
        f"Original query: {original_query}\n\n"
        f"Collected results:\n{context or 'None'}\n\n"
        "Assess quality and decide if further search is needed."
    )
    raw = await call_llm(
        "reasoning",
        CRITIC_INSTRUCTIONS,
        user_prompt,
        temperature=0.1,
        trace_name="critic_agent",
    )
    data = _parse_json_or_default(
        raw,
        {"needs_more_search": False, "follow_up_queries": [], "reason": "Critic parsing fallback."},
    )
    if not isinstance(data, dict):
        data = {"needs_more_search": False, "follow_up_queries": [], "reason": "Critic parsing fallback."}
    data["follow_up_queries"] = _dedupe_keep_order(data.get("follow_up_queries", []))[:3]
    data["needs_more_search"] = bool(data.get("needs_more_search", False))
    data["reason"] = str(data.get("reason", ""))
    return json.dumps(data)


@mcp.tool()
async def writer_agent(original_query: str, research_inputs: str = "[]") -> str:
    """Deep-mode writer agent (returns markdown string)."""
    parsed_inputs = _parse_json_or_default(research_inputs, [])
    findings: List[str] = []
    source_urls: List[str] = []
    if isinstance(parsed_inputs, list):
        for item in parsed_inputs:
            if isinstance(item, dict):
                summary = str(item.get("summary", "")).strip()
                if summary:
                    findings.append(summary)
                    source_urls.extend(_extract_urls_from_text(summary))
                sources = item.get("sources", [])
                if isinstance(sources, list):
                    for src in sources:
                        if isinstance(src, dict):
                            url = str(src.get("url", "")).strip()
                        else:
                            url = str(src).strip()
                        if url.startswith("http://") or url.startswith("https://"):
                            source_urls.append(url)
                explicit_urls = item.get("source_urls", [])
                if isinstance(explicit_urls, list):
                    for url in explicit_urls:
                        u = str(url).strip()
                        if u.startswith("http://") or u.startswith("https://"):
                            source_urls.append(u)
            elif isinstance(item, str):
                findings.append(item)
                source_urls.extend(_extract_urls_from_text(item))
    source_urls = _dedupe_keep_order(source_urls)
    if source_urls:
        url_block = "SOURCE URLS (use these exact URLs in References):\n" + "\n".join(
            f"- {url}" for url in source_urls
        )
        findings.append(url_block)
    return await _run_writer_from_findings(original_query, findings, source_urls=source_urls)


@mcp.tool()
async def long_writer_agent(original_query: str, report_title: str, report_draft: str) -> str:
    """Deep-mode LongWriterAgent that iteratively assembles full final report from section drafts."""
    parsed = _parse_json_or_default(report_draft, {})
    try:
        draft = ReportDraft.model_validate(parsed)
    except Exception:
        draft = ReportDraft(sections=[ReportDraftSection(section_title="Draft", section_content=str(report_draft))])
    return await _write_report_with_long_writer(original_query, report_title, draft)


@mcp.tool()
async def deep_research_orchestrator(
    query: str,
    max_iterations: int = ITERATION_LIMIT,
    max_time_minutes: int = MAX_TIME_MINUTES,
    use_long_writer: bool = True,
) -> str:
    """Run full deep-mode research workflow end-to-end inside MCP."""
    started = time.time()
    manager = DeepResearcher(
        max_iterations=max(1, int(max_iterations)),
        max_time_minutes=max(1, int(max_time_minutes)),
        verbose=False,
    )
    final_report = await manager.run(query, use_long_writer=bool(use_long_writer))
    elapsed = round(time.time() - started, 2)

    return json.dumps(
        {
            "query": query,
            "single_iteration_default": ITERATION_LIMIT == 1,
            "max_iterations_used": max(1, int(max_iterations)),
            "max_time_minutes_used": max(1, int(max_time_minutes)),
            "used_long_writer": bool(use_long_writer),
            "elapsed_seconds": elapsed,
            "final_report_markdown": final_report,
        }
    )


# ============ Startup ============

if __name__ == "__main__":
    import uvicorn

    print("Starting MCP server on http://0.0.0.0:3001")
    print("Deep-mode architecture: ENABLED")
    print(f"Single iteration default (configurable): {ITERATION_LIMIT}")
    print(f"Search provider: {SEARCH_PROVIDER}")
    print(
        f"Reasoning model: provider={MODEL_ROUTES['reasoning'].provider} model={MODEL_ROUTES['reasoning'].model} "
        f"max_tokens={MODEL_ROUTES['reasoning'].max_output_tokens} context_chars={MODEL_ROUTES['reasoning'].max_input_chars}"
    )
    print(
        f"Main model: provider={MODEL_ROUTES['main'].provider} model={MODEL_ROUTES['main'].model} "
        f"max_tokens={MODEL_ROUTES['main'].max_output_tokens} context_chars={MODEL_ROUTES['main'].max_input_chars}"
    )
    print(
        f"Fast model: provider={MODEL_ROUTES['fast'].provider} model={MODEL_ROUTES['fast'].model} "
        f"max_tokens={MODEL_ROUTES['fast'].max_output_tokens} context_chars={MODEL_ROUTES['fast'].max_input_chars}"
    )
    print(f"Langfuse: {LANGFUSE_STATUS}")
    if SEARCH_PROVIDER == "serper" and not SERPER_API_KEY:
        print("Search note: SERPER_API_KEY missing, falling back to DDGS.")
    if LANGFUSE_ENABLED and LANGFUSE_CLIENT is None and not LANGFUSE_PUBLIC_KEY:
        print("Langfuse note: set LANGFUSE_PUBLIC_KEY in .env to enable tracing.")

    app = mcp.sse_app()
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=3001,
        log_level="info",
        proxy_headers=True,
        forwarded_allow_ips="*",
    )
