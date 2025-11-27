import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError

from mcp_servers.multiMCP import MultiMCP


class Retriever:
    """Prompt-guided retrieval that orchestrates MCP tools for additional context."""

    def __init__(
        self,
        retriever_prompt_path: str,
        multi_mcp: MultiMCP,
        api_key: Optional[str] = None,
        model: str = "gemini-2.0-flash",
        max_web_results: int = 5,
        max_document_results: int = 5,
    ) -> None:
        load_dotenv()
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in environment or explicitly provided.")

        self.client = genai.Client(api_key=self.api_key)
        self.prompt_template = Path(retriever_prompt_path).read_text(encoding="utf-8")
        self.multi_mcp = multi_mcp
        self.model = model
        self.max_web_results = max_web_results
        self.max_document_results = max_document_results
        self._tool_names: Optional[List[str]] = None

    async def run(
        self,
        query: str,
        perception_snapshot: Dict[str, Any],
        *,
        return_plan: bool = False,
    ) -> Any:
        """Generate a retrieval plan and execute it across accessible tools."""
        retriever_input = self._build_retriever_input(query, perception_snapshot)
        plan = self._generate_plan(retriever_input)
        contexts = await self._collect_context(plan, fallback_query=query)
        meta = {
            "plan": plan,
            "skipped": not plan.get("queries"),
        }
        if return_plan:
            return contexts, meta
        return contexts

    def _build_retriever_input(self, query: str, perception_snapshot: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "query": query,
            "entities": perception_snapshot.get("entities", []),
            "result_requirement": perception_snapshot.get("result_requirement", ""),
            "solution_summary": perception_snapshot.get("solution_summary", ""),
        }

    def _generate_plan(self, retriever_input: Dict[str, Any]) -> Dict[str, Any]:
        full_prompt = f"{self.prompt_template.strip()}\n\n```json\n{json.dumps(retriever_input, indent=2)}\n```"
        try:
            response = self.client.models.generate_content(model=self.model, contents=full_prompt)
        except ServerError as exc:
            return {
                "queries": [
                    {
                        "tool": "duckduckgo_search_results",
                        "query": retriever_input["query"],
                        "top_k": self.max_web_results,
                        "reason": f"Fallback after ServerError: {exc}",
                    }
                ]
            }

        raw_text = getattr(response, "text", "") or self._safe_candidate_text(response)
        plan = self._parse_plan(raw_text)
        plan.setdefault("queries", [])
        return plan

    def _safe_candidate_text(self, response: Any) -> str:
        try:
            first_candidate = response.candidates[0]
            first_part = first_candidate.content.parts[0]
            return getattr(first_part, "text", "")
        except Exception:
            return ""

    def _parse_plan(self, raw_text: str) -> Dict[str, Any]:
        if not raw_text:
            return {"queries": [], "notes": "LLM returned empty response; skipping retrieval."}
        try:
            if "```json" in raw_text:
                json_block = raw_text.split("```json", 1)[1].split("```", 1)[0]
            else:
                json_block = raw_text
            plan = json.loads(json_block)
            if not isinstance(plan, dict):
                raise ValueError("Plan is not a JSON object")
            plan.setdefault("queries", [])
            return plan
        except Exception:
            return {"queries": [], "notes": "Failed to parse retriever LLM output; skipping retrieval."}

    async def _collect_context(self, plan: Dict[str, Any], fallback_query: str) -> List[Dict[str, Any]]:
        tool_names = await self._get_tool_names()
        tasks = []
        for query_cfg in plan.get("queries", []):
            tool = query_cfg.get("tool")
            if tool not in tool_names:
                continue
            search_query = query_cfg.get("query") or fallback_query
            top_k = int(query_cfg.get("top_k") or self._default_top_k(tool))
            tasks.append(self._gather(tool, search_query, top_k))

        contexts: List[Dict[str, Any]] = []
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    contexts.append({"source": "retriever", "error": str(result)})
                else:
                    contexts.extend(result)
        return contexts

    async def _get_tool_names(self) -> List[str]:
        if self._tool_names is None:
            try:
                self._tool_names = await self.multi_mcp.list_all_tools()
            except Exception:
                self._tool_names = []
        return self._tool_names

    def _default_top_k(self, tool: str) -> int:
        if tool == "duckduckgo_search_results":
            return self.max_web_results
        if tool == "search_stored_documents_rag":
            return self.max_document_results
        return 3

    async def _gather(self, tool_name: str, query: str, top_k: int) -> List[Dict[str, Any]]:
        try:
            raw_result = await self.multi_mcp.function_wrapper(tool_name, query, top_k)
        except Exception as exc:
            return [{"source": tool_name, "error": str(exc)}]
        return self._normalize_results(raw_result, tool_name)

    def _normalize_results(self, raw: Any, source: str) -> List[Dict[str, Any]]:
        snippets: List[Dict[str, Any]] = []
        if isinstance(raw, list):
            for item in raw:
                snippets.append(self._normalize_item(item, source))
        elif isinstance(raw, dict):
            snippets.append(self._normalize_item(raw, source))
        else:
            snippets.append({"source": source, "content": str(raw)})
        return snippets

    def _normalize_item(self, item: Any, source: str) -> Dict[str, Any]:
        if isinstance(item, dict):
            return {
                "source": source,
                "title": item.get("title") or item.get("summary") or item.get("heading"),
                "url": item.get("url") or item.get("link"),
                "content": item.get("summary") or item.get("text") or item.get("content") or str(item),
            }
        return {"source": source, "content": str(item)}
