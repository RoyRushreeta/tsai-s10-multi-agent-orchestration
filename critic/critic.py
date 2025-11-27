import os
import json
import datetime
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError

class Critic:
    def __init__(self, critic_prompt_path: str, api_key: str | None = None, model: str = "gemini-2.0-flash"):
        load_dotenv()
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in environment or explicitly provided.")
        self.client = genai.Client(api_key=self.api_key)
        self.critic_prompt_path = critic_prompt_path


        self._prompt = None
        if critic_prompt_path:
            try:
                with open(critic_prompt_path, "r", encoding="utf-8") as f:
                    self._prompt = f.read()
            except Exception:
                self._prompt = None

    async def run(
        self,
        *,
        query: str,
        result_requirement: str,
        step_output: Dict[str, Any],
        retrieved_context: Optional[Any],
        plan_text: Optional[Any],
        tools_summary: Optional[str],
    ) -> Dict[str, Any]:
        """Evaluate a step result, preferring semantic LLM assessment with heuristic fallback."""

        payload = {
            "query": query,
            "result_requirement": result_requirement,
            "step_output": step_output,
            "retrieved_context": retrieved_context,
            "current_plan": plan_text,
            "tools_summary": tools_summary,
        }

        if self._prompt:
            llm_eval = self._try_llm_eval(payload)
            if llm_eval:
                return llm_eval

        return self._heuristic_eval(result_requirement, step_output, tools_summary)

    def _try_llm_eval(self, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            serialized = json.dumps(payload, indent=2, default=self._coerce)
            full_prompt = f"{self._prompt.strip()}\n\n```json\n{serialized}\n```"
            response = self.client.models.generate_content(
                model="gemini-2.0-flash",
                contents=full_prompt,
            )
        except ServerError:
            return None
        except Exception:
            return None

        raw_text = getattr(response, "text", "") or self._safe_candidate_text(response)
        parsed = self._parse_json_block(raw_text)
        if not parsed:
            return None

        return self._normalize_llm_output(parsed, payload.get("tools_summary"))

    def _heuristic_eval(self, result_requirement: str, step_output: Dict[str, Any], tools_summary: Optional[str]) -> Dict[str, Any]:
        status = step_output.get("status")
        result = step_output.get("result")
        error = step_output.get("error")

        local = False
        original = False
        conf = 0.5
        reasoning: list[str] = []
        last_tooluse_summary = (
            step_output.get("last_tooluse_summary")
            or step_output.get("tool_summary")
            or tools_summary
            or "Reviewed step output"
        )
        solution_summary = ""

        if error:
            reasoning.append(f"Step error: {error}")
            conf = 0.2
        elif status == "success" and result:
            req_tokens = [t.strip().lower() for t in result_requirement.split()[:5]]
            res_text = str(result).lower()
            matches = sum(1 for t in req_tokens if t and t in res_text)
            local = matches >= 2
            conf = 0.6 if local else 0.5
            reasoning.append(f"Result analyzed; token matches={matches}.")
            solution_summary = summarize_result_text(res_text)

        original = local and is_requirement_satisfied(result_requirement, result)

        return {
            "original_goal_achieved": bool(original),
            "local_goal_achieved": bool(local),
            "confidence": float(conf),
            "reasoning": "; ".join(reasoning) or "Evaluated step result.",
            "local_reasoning": "; ".join(reasoning) or "Evaluated step result.",
            "solution_summary": solution_summary or "Not ready yet",
            "last_tooluse_summary": last_tooluse_summary,
            "evaluated_at": datetime.datetime.utcnow().isoformat() + "Z",
        }

    def _normalize_llm_output(self, raw: Dict[str, Any], tools_summary: Optional[str]) -> Dict[str, Any]:
        defaults = {
            "original_goal_achieved": False,
            "local_goal_achieved": False,
            "confidence": 0.5,
            "reasoning": "Evaluated step result.",
            "local_reasoning": "Evaluated step result.",
            "last_tooluse_summary": tools_summary or "Reviewed step output",
            "solution_summary": "Not ready yet",
        }
        normalized = {**defaults, **raw}

        normalized["original_goal_achieved"] = bool(normalized.get("original_goal_achieved"))
        normalized["local_goal_achieved"] = bool(normalized.get("local_goal_achieved"))

        confidence = normalized.get("confidence")
        try:
            normalized["confidence"] = float(confidence)
        except (TypeError, ValueError):
            normalized["confidence"] = float(defaults["confidence"])

        if not normalized["last_tooluse_summary"]:
            normalized["last_tooluse_summary"] = tools_summary or "Reviewed step output"

        if not normalized["original_goal_achieved"]:
            normalized["solution_summary"] = "Not ready yet"

        normalized["evaluated_at"] = datetime.datetime.utcnow().isoformat() + "Z"
        return normalized

    def _parse_json_block(self, raw_text: str) -> Optional[Dict[str, Any]]:
        if not raw_text:
            return None
        try:
            if "```json" in raw_text:
                json_block = raw_text.split("```json", 1)[1].split("```", 1)[0]
            else:
                json_block = raw_text
            data = json.loads(json_block)
            if not isinstance(data, dict):
                return None
            return data
        except Exception:
            return None

    def _safe_candidate_text(self, response: Any) -> str:
        try:
            first_candidate = response.candidates[0]
            first_part = first_candidate.content.parts[0]
            return getattr(first_part, "text", "")
        except Exception:
            return ""

    def _coerce(self, value: Any) -> Any:
        try:
            json.dumps(value)
            return value
        except TypeError:
            return str(value)

def summarize_result_text(text: str) -> str:
    # Trim noisy listings; keep concise summary
    return text[:800]

def is_requirement_satisfied(requirement: str, result: Any) -> bool:
    # Simple placeholder; replace with stricter checks per task type
    if result is None:
        return False
    txt = str(result).lower()
    req = requirement.lower()
    return all(tok in txt for tok in req.split()[:3])