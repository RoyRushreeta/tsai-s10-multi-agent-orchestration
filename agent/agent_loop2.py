import uuid
import json
from perception.perception import Perception
from decision.decision import Decision
from action.executor import run_user_code
from agent.agentSession import AgentSession, PerceptionSnapshot, Step, ToolCode, CriticSnapshot
from memory.session_log import live_update_session
from memory.memory_search import MemorySearch
from critic.critic import Critic
from mcp_servers.multiMCP import MultiMCP
from retriever.retriever import Retriever


GLOBAL_PREVIOUS_FAILURE_STEPS = 3

class AgentLoop:
    def __init__(
        self,
        perception_prompt_path: str,
        decision_prompt_path: str,
        retriever_prompt_path: str,
        multi_mcp: MultiMCP,
        critic_prompt_path: str,
        strategy: str = "exploratory",
    ) -> None:
        self.perception = Perception(perception_prompt_path)
        self.decision = Decision(decision_prompt_path, multi_mcp)
        self.critic = Critic(critic_prompt_path)
        self.multi_mcp = multi_mcp
        self.strategy = strategy
        self.retriever = Retriever(retriever_prompt_path, multi_mcp)

    async def run(self, query: str):
        session = AgentSession(session_id=str(uuid.uuid4()), original_query=query)
        session_memory = []
        self.log_session_start(session, query)
        session.record_event("system", "session_started", {"query": query})

        memory_results = self.search_memory(query)
        session.record_event("memory", "search_completed", {"matches": memory_results})
        perception_result = self.run_perception(query, memory_results, memory_results)
        initial_snapshot = PerceptionSnapshot(**perception_result)
        session.add_perception(initial_snapshot)
        session.record_event("perception", "initial_analysis", perception_result)

        retrieved_context, retriever_meta = await self.retriever.run(query, perception_result, return_plan=True)
        session.retrieved_context = retrieved_context
        session.record_event("retriever", "context_assembled", {
            "items": retrieved_context,
            "plan": retriever_meta.get("plan"),
            "skipped": retriever_meta.get("skipped", False)
        })

        if retrieved_context:
            print("\n[Retriever Context]:")
            print(json.dumps(retrieved_context, indent=2, ensure_ascii=False))
        else:
            print("\n[Retriever Context]: None available")

        if perception_result.get("original_goal_achieved"):
            self.handle_perception_completion(session, perception_result)
            return session

        decision_output = self.make_initial_decision(query, perception_result, retrieved_context)
        step = session.add_plan_version(decision_output["plan_text"], [self.create_step(decision_output)])
        session.record_event("decision", "initial_plan", {
            "plan_text": decision_output.get("plan_text", []),
            "step": {
                "index": decision_output.get("step_index"),
                "description": decision_output.get("description"),
                "type": decision_output.get("type")
            }
        })
        live_update_session(session)
        print(f"\n[Decision Plan Text: V{len(session.plan_versions)}]:")
        for line in session.plan_versions[-1]["plan_text"]:
            print(f"  {line}")

        while step:
            step_result = await self.execute_step(step, session, session_memory)
            if step_result is None:
                break  # 🔐 protect against CONCLUDE/NOP cases
            step = self.evaluate_step(step_result, session, query)

        return session

    def log_session_start(self, session, query):
        print("\n=== LIVE AGENT SESSION TRACE ===")
        print(f"Session ID: {session.session_id}")
        print(f"Query: {query}")

    def search_memory(self, query):
        print("Searching Recent Conversation History")
        searcher = MemorySearch()
        results = searcher.search_memory(query)
        if not results:
            print("❌ No matching memory entries found.\n")
        else:
            print("\n🎯 Top Matches:\n")
            for i, res in enumerate(results, 1):
                print(f"[{i}] File: {res['file']}\nQuery: {res['query']}\nResult Requirement: {res['result_requirement']}\nSummary: {res['solution_summary']}\n")
        return results

    def run_perception(self, query, memory_results, session_memory=None, snapshot_type="user_query", current_plan=None):
        combined_memory = (memory_results or []) + (session_memory or [])
        perception_input = self.perception.build_perception_input(
            raw_input=query, 
            memory=combined_memory, 
            current_plan=current_plan, 
            snapshot_type=snapshot_type
        )
        perception_result = self.perception.run(perception_input)
        print("\n[Perception Result]:")
        print(json.dumps(perception_result, indent=2, ensure_ascii=False))
        return perception_result

    def handle_perception_completion(self, session, perception_result):
        session.mark_complete(PerceptionSnapshot(**perception_result), final_answer=perception_result.get("solution_summary"))
        live_update_session(session)

    def make_initial_decision(self, query, perception_result, retrieved_context):
        return self.decision.run({
            "plan_mode": "initial",
            "planning_strategy": self.strategy,
            "original_query": query,
            "current_plan_version": 0,
            "current_plan": [],
            "completed_steps": [],
            "perception": perception_result,
            "retrieved_context": retrieved_context,
            "retrieved_context_text": json.dumps(retrieved_context, ensure_ascii=False, indent=2),
            "retrieved_context_available": bool(retrieved_context),
            "tools_catalog": self.multi_mcp.tool_description_wrapper(),
        })

    def create_step(self, decision_output):
        return Step(
            index=decision_output["step_index"],
            description=decision_output["description"],
            type=decision_output["type"],
            code=ToolCode(tool_name="raw_code_block", tool_arguments={"code": decision_output["code"]}) if decision_output["type"] == "CODE" else None,
            conclusion=decision_output.get("conclusion"),
        )

    async def execute_step(self, step, session, session_memory):
        print(f"\n[Step {step.index}] {step.description}")
        session.record_event("decision", "step_started", {
            "index": step.index,
            "description": step.description,
            "type": step.type
        })

        if step.type == "CODE":
            print("-" * 50, "\n[EXECUTING CODE]\n", step.code.tool_arguments["code"])
            executor_response = await run_user_code(
                step.code.tool_arguments["code"],
                self.multi_mcp,
                context={
                    "retrieved_context": session.retrieved_context,
                    "retrieved_context_text": json.dumps(session.retrieved_context, ensure_ascii=False, indent=2),
                }
            )
            step.execution_result = executor_response
            step.status = "completed"
            session.record_event("action", "code_executed", {
                "index": step.index,
                "status": executor_response.get("status"),
                "error": executor_response.get("error"),
                "duration": executor_response.get("total_time")
            })

            critic_eval = await self.critic.run(
                query=session.original_query,
                result_requirement=session.perception.result_requirement if session.perception else "",
                step_output=executor_response,
                retrieved_context=getattr(session, "retrieved_context", None),
                plan_text=session.plan_versions[-1]["plan_text"],
                tools_summary=executor_response.get("last_tooluse_summary")
            )
            session.record_event("critic", "evaluation_completed", {
                "index": step.index,
                "evaluation": critic_eval
            })
            step.critic = CriticSnapshot(
                entities=session.perception.entities if session.perception else [],
                result_requirement=session.perception.result_requirement if session.perception else "",
                original_goal_achieved=critic_eval["original_goal_achieved"],
                reasoning=critic_eval["reasoning"],
                local_goal_achieved=critic_eval["local_goal_achieved"],
                local_reasoning=critic_eval.get("local_reasoning", critic_eval["reasoning"]),
                last_tooluse_summary=critic_eval["last_tooluse_summary"],
                solution_summary=critic_eval["solution_summary"],
                confidence=str(critic_eval["confidence"]),
            )
            if not step.critic or not step.critic.local_goal_achieved:
                failure_memory = {
                    "query": step.description,
                    "result_requirement": "Tool failed" if executor_response.get("error") else "Unhelpful result",
                    "solution_summary": str(step.execution_result)[:300]
                }
                session_memory.append(failure_memory)

                if len(session_memory) > GLOBAL_PREVIOUS_FAILURE_STEPS:
                    session_memory.pop(0)

            live_update_session(session)
            return step

        elif step.type == "CONCLUDE":
            print(f"\n💡 Conclusion: {step.conclusion}")
            step.execution_result = step.conclusion
            step.status = "completed"
            session.record_event("decision", "conclusion_proposed", {
                "index": step.index,
                "conclusion": step.conclusion
            })

            critic_eval = await self.critic.run(
                query=session.original_query,
                result_requirement=session.perception.result_requirement if session.perception else "",
                step_output={"status": "success", "result": step.conclusion},
                retrieved_context=getattr(session, "retrieved_context", None),
                plan_text=session.plan_versions[-1]["plan_text"],
                tools_summary="CONCLUDE"
            )
            session.record_event("critic", "evaluation_completed", {
                "index": step.index,
                "evaluation": critic_eval
            })
            step.critic = CriticSnapshot(
                entities=session.perception.entities if session.perception else [],
                result_requirement=session.perception.result_requirement if session.perception else "",
                original_goal_achieved=critic_eval["original_goal_achieved"],
                reasoning=critic_eval["reasoning"],
                local_goal_achieved=critic_eval["local_goal_achieved"],
                local_reasoning=critic_eval.get("local_reasoning", critic_eval["reasoning"]),
                last_tooluse_summary=critic_eval["last_tooluse_summary"],
                solution_summary=critic_eval["solution_summary"],
                confidence=str(critic_eval["confidence"]),
            )
            session.mark_complete(step.critic, final_answer=step.conclusion)
            session.record_event("system", "session_completed", {
                "final_answer": step.conclusion,
                "confidence": critic_eval["confidence"]
            })
            live_update_session(session)
            return None

        elif step.type == "NOP":
            print(f"\n❓ Clarification needed: {step.description}")
            step.status = "clarification_needed"
            session.record_event("decision", "clarification_requested", {
                "index": step.index,
                "description": step.description
            })
            live_update_session(session)
            return None

    def evaluate_step(self, step, session, query):
        if step.critic and step.critic.original_goal_achieved:
            print("\n✅ Goal achieved.")
            session.mark_complete(step.critic)
            live_update_session(session)
            return None
        elif step.critic and step.critic.local_goal_achieved:
            return self.get_next_step(session, query, step)
        else:
            print("\n🔁 Step unhelpful. Replanning.")
            decision_output = self.decision.run({
                "plan_mode": "mid_session",
                "planning_strategy": self.strategy,
                "original_query": query,
                "current_plan_version": len(session.plan_versions),
                "current_plan": session.plan_versions[-1]["plan_text"],
                "completed_steps": [s.to_dict() for s in session.plan_versions[-1]["steps"] if s.status == "completed"],
                "current_step": step.to_dict(),
                "last_step_eval": self._build_last_step_eval(step),
                "retrieved_context": session.retrieved_context,
                "retrieved_context_text": json.dumps(session.retrieved_context, ensure_ascii=False, indent=2),
                "retrieved_context_available": bool(session.retrieved_context),
            })
            step = session.add_plan_version(decision_output["plan_text"], [self.create_step(decision_output)])
            session.record_event("decision", "plan_revised", {
                "plan_text": decision_output.get("plan_text", []),
                "step": {
                    "index": decision_output.get("step_index"),
                    "description": decision_output.get("description"),
                    "type": decision_output.get("type")
                }
            })

            print(f"\n[Decision Plan Text: V{len(session.plan_versions)}]:")
            for line in session.plan_versions[-1]["plan_text"]:
                print(f"  {line}")

            live_update_session(session)

            return step

    def get_next_step(self, session, query, step):
        next_index = step.index + 1
        total_steps = len(session.plan_versions[-1]["plan_text"])
        if next_index < total_steps:
            decision_output = self.decision.run({
                "plan_mode": "mid_session",
                "planning_strategy": self.strategy,
                "original_query": query,
                "current_plan_version": len(session.plan_versions),
                "current_plan": session.plan_versions[-1]["plan_text"],
                "completed_steps": [s.to_dict() for s in session.plan_versions[-1]["steps"] if s.status == "completed"],
                "current_step": step.to_dict(),
                "last_step_eval": self._build_last_step_eval(step),
                "retrieved_context": session.retrieved_context,
                "retrieved_context_text": json.dumps(session.retrieved_context, ensure_ascii=False, indent=2),
                "retrieved_context_available": bool(session.retrieved_context),
            })
            step = session.add_plan_version(decision_output["plan_text"], [self.create_step(decision_output)])
            session.record_event("decision", "next_step_scheduled", {
                "plan_text": decision_output.get("plan_text", []),
                "step": {
                    "index": decision_output.get("step_index"),
                    "description": decision_output.get("description"),
                    "type": decision_output.get("type")
                }
            })

            print(f"\n[Decision Plan Text: V{len(session.plan_versions)}]:")
            for line in session.plan_versions[-1]["plan_text"]:
                print(f"  {line}")

            live_update_session(session)

            return step

        else:
            print("\n✅ No more steps.")
            return None

    def _build_last_step_eval(self, step: Step) -> dict:
        if not step.critic:
            return {
                "original_goal_achieved": False,
                "local_goal_achieved": False,
                "confidence": 0.0,
                "reasoning": "No critic evaluation recorded.",
                "solution_summary": "Not ready yet",
                "last_tooluse_summary": "",
            }

        confidence_value = step.critic.confidence if step.critic.confidence is not None else "0"
        try:
            confidence = float(confidence_value)
        except (TypeError, ValueError):
            confidence = 0.0

        return {
            "original_goal_achieved": step.critic.original_goal_achieved,
            "local_goal_achieved": step.critic.local_goal_achieved,
            "confidence": confidence,
            "reasoning": step.critic.reasoning,
            "solution_summary": step.critic.solution_summary,
            "last_tooluse_summary": step.critic.last_tooluse_summary,
        }