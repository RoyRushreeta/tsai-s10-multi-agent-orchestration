# Agentic Query Assistant

This project orchestrates a multi-agent loop that answers user queries using Google Gemini models, MCP tool servers, and a retrieval pipeline. The core flow:

1. **Perception**: Understand the query, grounding it with prior session memory.
2. **Retriever**: Optional retrieval planner that decides whether additional context is required and fetches it from MCP tools such as DuckDuckGo search or local RAG.
3. **Decision**: Plans and executes tool/code steps while reusing retrieved context and session data.
4. **Action**: Executes sandboxed Python via `action/executor.py`, safely invoking MCP tools.
5. **Critic**: Evaluates each step semantically to determine progress, using the Gemini prompt for robust assessments.
6. **Memory & Logging**: `AgentSession` records perception snapshots, plans, step evaluations, and retriever plans for full traceability.

## Key Components

- `main.py`: CLI entrypoint wiring MCP servers and running `AgentLoop`.
- `agent/agent_loop2.py`: Asynchronous orchestration of perception → retrieval → decision → action → critic cycle.
- `retriever/retriever.py`: Prompt-driven planner that returns context snippets and emits plan metadata.
- `decision/decision.py`: Gemini-powered planner that ingests perception, retrieved context, and critic feedback.
- `critic/critic.py`: Combines semantic LLM evaluation with heuristic fallback for step scoring.
- `memory/session_log.py`: Persist session traces (`session_logs/YYYY/MM/DD/*.json`).

## Running the Assistant

```powershell
python main.py
```

You will see the MCP tool discovery output, then be prompted for queries. Each session produces a JSON log in `memory/session_logs/` capturing perception, retrieval plans, decision steps, code execution results, and critic evaluations.

## Configuration

- Edit `config/mcp_server_config.yaml` to add/remove MCP servers.
- Prompts for perception, decision, and critic agents live in `prompts/` (UTF-8 text).
- Environment variables: set `GEMINI_API_KEY` for Gemini access.

## Development Notes

- `action/executor.py` injects `retrieved_context`/`retrieved_context_text` so generated code can immediately use fetched snippets.
- The retriever prompt avoids redundant web calls when perception/memory already answer the question, and logs when it skips retrieval.
- Critic prompt leverages Gemini to prevent false negatives like generic token mismatches, ensuring semantic evaluations.

## Logs & Diagnostics

- Session logs now include `retriever.plan` (raw plan JSON) and `retriever.skipped` flags.
- Memory search results print during run start for transparency.
- LLM rate limits (e.g., Gemini 429) are trapped in `decision.py` and reported as NOP steps instead of crashing.

Happy experimenting! For new features, update prompts and session logging to keep the agent’s behavior explainable.
