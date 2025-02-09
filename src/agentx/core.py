"""
agentx.core
~~~~~~~~~~~

Core Agent class and autonomous decision loop.

The Agent perceives its environment via tools, reasons using an LLM,
and takes actions in a ReAct-style (Reason → Act → Observe) loop.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agentx.utils import get_logger, call_llm_api, format_tool_results

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Message:
    role: str          # "system" | "user" | "assistant" | "tool"
    content: str
    tool_call_id: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class AgentResult:
    """Structured output returned by Agent.run()."""
    output: str
    iterations: int
    tool_calls: list[dict]
    success: bool
    error: Optional[str] = None
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

class Tool:
    """Wraps a Python callable as an AgentX tool."""

    def __init__(self, func: Callable, name: str = "", description: str = ""):
        self.func = func
        self.name = name or func.__name__
        self.description = description or (func.__doc__ or "").strip()

    def __call__(self, **kwargs: Any) -> Any:
        logger.info("tool_call", tool=self.name, kwargs=kwargs)
        try:
            result = self.func(**kwargs)
            logger.info("tool_result", tool=self.name, result=str(result)[:200])
            return result
        except Exception as exc:
            logger.error("tool_error", tool=self.name, error=str(exc))
            return f"ERROR: {exc}"

    def schema(self) -> dict:
        """Return OpenAI-compatible function schema."""
        import inspect
        sig = inspect.signature(self.func)
        properties: dict = {}
        required: list[str] = []
        for param_name, param in sig.parameters.items():
            properties[param_name] = {"type": "string", "description": ""}
            if param.default is inspect.Parameter.empty:
                required.append(param_name)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }


def tool(name: str = "", description: str = "") -> Callable:
    """Decorator to register a function as an AgentX tool."""
    def decorator(func: Callable) -> Tool:
        return Tool(func, name=name, description=description)
    return decorator


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

class ShortTermMemory:
    """Simple in-process conversation buffer."""

    def __init__(self, max_tokens: int = 8192):
        self.max_tokens = max_tokens
        self._messages: list[Message] = []

    def add(self, message: Message) -> None:
        self._messages.append(message)
        self._trim()

    def get_history(self) -> list[Message]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()

    def _trim(self) -> None:
        # Rough trim: drop oldest non-system messages if too long
        # (production would use tiktoken for accurate counts)
        total_chars = sum(len(m.content) for m in self._messages)
        approx_tokens = total_chars // 4
        while approx_tokens > self.max_tokens and len(self._messages) > 2:
            removed = self._messages.pop(1)          # keep [0] = system prompt
            approx_tokens -= len(removed.content) // 4


# ---------------------------------------------------------------------------
# Main Agent class
# ---------------------------------------------------------------------------

class Agent:
    """
    Autonomous AI agent with a ReAct decision loop.

    Parameters
    ----------
    name : str
        Human-readable identifier for this agent.
    model : str
        LLM model identifier (e.g. "gpt-4o", "claude-3-5-sonnet-20241022").
    tools : list[Tool]
        Callable tools the agent can use.
    system_prompt : str
        Instructions that define the agent's persona and objectives.
    memory : ShortTermMemory | None
        Conversation buffer; defaults to ShortTermMemory(max_tokens=4096).
    max_iterations : int
        Hard cap on ReAct loop iterations to prevent infinite loops.
    runtime : object | None
        Optional Solana runtime for on-chain actions.
    verbose : bool
        If True, prints each iteration step to stdout.
    """

    DEFAULT_SYSTEM_PROMPT = (
        "You are an autonomous AI agent operating within the AgentX Protocol. "
        "Your goal is to complete tasks accurately and efficiently. "
        "You have access to tools — use them when needed. "
        "Think step-by-step before acting. When your task is complete, "
        "respond with a clear final answer prefixed with FINAL ANSWER:"
    )

    def __init__(
        self,
        name: str = "agentx-agent",
        model: str = "gpt-4o",
        tools: Optional[list[Tool]] = None,
        system_prompt: str = "",
        memory: Optional[ShortTermMemory] = None,
        max_iterations: int = 15,
        runtime: Any = None,
        verbose: bool = False,
    ):
        self.name = name
        self.model = model
        self.tools: list[Tool] = tools or []
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.memory = memory or ShortTermMemory()
        self.max_iterations = max_iterations
        self.runtime = runtime
        self.verbose = verbose
        self.agent_id = str(uuid.uuid4())[:8]
        self._on_chain_address: Optional[str] = None

        logger.info(
            "agent_initialized",
            name=self.name,
            model=self.model,
            tools=[t.name for t in self.tools],
            agent_id=self.agent_id,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self, task: str) -> AgentResult:
        """
        Run the agent on a single task.

        The agent will reason and use tools in a ReAct loop until it
        either produces a FINAL ANSWER or hits max_iterations.

        Returns
        -------
        AgentResult with the agent's final output.
        """
        logger.info("agent_run_start", agent=self.name, task=task[:100])
        self.memory.clear()

        # Seed the memory with system prompt and user task
        self.memory.add(Message(role="system", content=self.system_prompt))
        self.memory.add(Message(role="user", content=task))

        tool_calls_log: list[dict] = []
        iterations = 0

        for iteration in range(self.max_iterations):
            iterations += 1
            if self.verbose:
                print(f"\n[AgentX:{self.name}] Iteration {iteration + 1}")

            # ---- Ask the LLM for next action ----
            messages = [
                {"role": m.role, "content": m.content}
                for m in self.memory.get_history()
            ]
            tool_schemas = [t.schema() for t in self.tools]

            response = call_llm_api(
                model=self.model,
                messages=messages,
                tools=tool_schemas or None,
            )

            if response.get("error"):
                return AgentResult(
                    output="",
                    iterations=iterations,
                    tool_calls=tool_calls_log,
                    success=False,
                    error=response["error"],
                )

            assistant_content = response.get("content", "")
            raw_tool_calls = response.get("tool_calls", [])

            # Record assistant message
            self.memory.add(Message(role="assistant", content=assistant_content or ""))

            if self.verbose and assistant_content:
                print(f"  [Thought] {assistant_content[:300]}")

            # ---- Check for final answer ----
            if assistant_content and "FINAL ANSWER:" in assistant_content:
                final = assistant_content.split("FINAL ANSWER:", 1)[1].strip()
                logger.info(
                    "agent_done",
                    agent=self.name,
                    iterations=iterations,
                    success=True,
                )
                return AgentResult(
                    output=final,
                    iterations=iterations,
                    tool_calls=tool_calls_log,
                    success=True,
                )

            # ---- Execute tool calls ----
            if raw_tool_calls:
                tool_results = self._execute_tool_calls(raw_tool_calls)
                tool_calls_log.extend(tool_results)

                formatted = format_tool_results(tool_results)
                self.memory.add(
                    Message(role="user", content=f"Tool results:\n{formatted}")
                )
                if self.verbose:
                    print(f"  [Tools] {[r['tool'] for r in tool_results]}")
            elif not assistant_content:
                # No content and no tool calls — something went wrong
                break

        # Max iterations reached
        last_content = (
            self.memory.get_history()[-1].content
            if self.memory.get_history()
            else "No output generated."
        )
        logger.warning(
            "agent_max_iterations",
            agent=self.name,
            iterations=iterations,
        )
        return AgentResult(
            output=last_content,
            iterations=iterations,
            tool_calls=tool_calls_log,
            success=False,
            error=f"Reached max_iterations ({self.max_iterations}) without final answer.",
        )

    def run_until_done(self, task: str, timeout_seconds: float = 120.0) -> AgentResult:
        """
        Like run(), but retries on transient errors until timeout.
        """
        deadline = time.time() + timeout_seconds
        attempts = 0
        while time.time() < deadline:
            attempts += 1
            result = self.run(task)
            if result.success:
                result.metadata["attempts"] = attempts
                return result
            if "RateLimitError" not in (result.error or ""):
                # Non-retryable error
                result.metadata["attempts"] = attempts
                return result
            logger.warning("rate_limit_retry", attempt=attempts)
            time.sleep(min(2 ** attempts, 30))  # exponential back-off

        return AgentResult(
            output="",
            iterations=0,
            tool_calls=[],
            success=False,
            error=f"Timed out after {timeout_seconds}s ({attempts} attempts).",
            metadata={"attempts": attempts},
        )

    def deploy(self) -> str:
        """
        Register this agent on the AgentX Solana program.

        Requires self.runtime to be set to a SolanaRuntime instance.
        Returns the on-chain program-derived address for the agent.
        """
        if self.runtime is None:
            raise RuntimeError(
                "No Solana runtime configured. Pass runtime=SolanaRuntime(...) to Agent()."
            )
        self._on_chain_address = self.runtime.register_agent(
            agent_id=self.agent_id,
            name=self.name,
            model=self.model,
        )
        logger.info(
            "agent_deployed",
            agent=self.name,
            address=self._on_chain_address,
        )
        return self._on_chain_address

    @property
    def on_chain_address(self) -> Optional[str]:
        return self._on_chain_address

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _execute_tool_calls(self, raw_calls: list[dict]) -> list[dict]:
        """Dispatch LLM-requested tool calls and collect results."""
        tool_map = {t.name: t for t in self.tools}
        results = []
        for call in raw_calls:
            name = call.get("function", {}).get("name", "")
            args = call.get("function", {}).get("arguments", {})
            if isinstance(args, str):
                import json
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}

            if name not in tool_map:
                results.append({"tool": name, "result": f"Unknown tool: {name}"})
                continue

            result = tool_map[name](**args)
            results.append({"tool": name, "args": args, "result": result})
        return results

    def __repr__(self) -> str:
        return (
            f"Agent(name={self.name!r}, model={self.model!r}, "
            f"tools={[t.name for t in self.tools]}, id={self.agent_id})"
        )
