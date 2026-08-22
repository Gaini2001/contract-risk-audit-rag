"""Tool registry: JSON schemas + dispatcher (§5.7, §6)."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from legal_rag.logging import get_logger

log = get_logger(__name__)


@dataclass
class ToolResult:
    """Result from a tool call."""

    ok: bool
    data: Any = None
    source_url: str = ""
    fetched_at: str = ""
    cached: bool = False
    error: str = ""


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for current information about a company, regulation, or recent event.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_sec_filer",
            "description": "Look up a company in SEC EDGAR: CIK, SIC code, state of incorporation, recent filings.",
            "parameters": {
                "type": "object",
                "properties": {"company_name": {"type": "string", "description": "Company name"}},
                "required": ["company_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_us_code",
            "description": "Look up a US statute (e.g., 17 U.S.C. § 101).",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "integer", "description": "US Code title (e.g., 17)"},
                    "section": {"type": "string", "description": "Section (e.g., '101')"},
                },
                "required": ["title", "section"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_notice_deadline",
            "description": "Compute a calendar or business-day deadline from a notice period.",
            "parameters": {
                "type": "object",
                "properties": {
                    "anchor_date": {"type": "string", "format": "date"},
                    "days": {"type": "integer"},
                    "direction": {"type": "string", "enum": ["before", "after"]},
                    "day_type": {"type": "string", "enum": ["calendar", "business"]},
                    "country_code": {"type": "string", "description": "ISO 3166-1 alpha-2"},
                },
                "required": ["anchor_date", "days", "direction", "day_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert a currency amount using historical ECB rates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                    "date": {"type": "string", "format": "date"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_jurisdiction",
            "description": "Look up jurisdiction metadata (currency, region, ISO codes).",
            "parameters": {
                "type": "object",
                "properties": {"country_name": {"type": "string", "description": "Country name"}},
                "required": ["country_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_case",
            "description": "Verify a case citation (e.g., '123 F.3d 456').",
            "parameters": {
                "type": "object",
                "properties": {"citation": {"type": "string"}},
                "required": ["citation"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "define_term",
            "description": "Get a neutral definition of a legal term.",
            "parameters": {
                "type": "object",
                "properties": {"term": {"type": "string"}},
                "required": ["term"],
            },
        },
    },
]


class ToolRegistry:
    """Dispatch tool calls to implementations."""

    def __init__(self) -> None:
        """Initialize registry."""
        self.tools: Dict[str, Callable] = {}
        self._register_tools()

    def _register_tools(self) -> None:
        """Register all tool implementations."""
        # Placeholder: in production, import and register actual implementations
        # self.tools["search_web"] = search_web
        # self.tools["lookup_sec_filer"] = lookup_sec_filer
        # etc.
        pass

    def dispatch(self, tool_name: str, arguments: Dict[str, Any]) -> ToolResult:
        """
        Dispatch a tool call.

        Returns: ToolResult (never raises into pipeline)
        """
        log.msg("tool_call", tool=tool_name, args=arguments)

        if tool_name not in self.tools:
            return ToolResult(ok=False, error=f"Unknown tool: {tool_name}")

        try:
            tool_func = self.tools[tool_name]
            result_data = tool_func(**arguments)

            return ToolResult(ok=True, data=result_data, source_url="", fetched_at="", cached=False)

        except Exception as e:
            log.exception("tool_call_failed", tool=tool_name, error=str(e))
            return ToolResult(ok=False, error=str(e))

    def get_schemas(self) -> List[dict]:
        """Get OpenAI tool schemas."""
        return TOOL_SCHEMAS
