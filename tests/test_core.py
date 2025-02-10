"""
Unit tests for agentx.core — Agent class and decision loop.
Run with: pytest tests/ -v
"""

import pytest
from unittest.mock import patch, MagicMock

from agentx.core import Agent, AgentResult, Tool, ShortTermMemory, Message


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_echo_tool():
    def echo(text: str) -> str:
        """Echo back the input text."""
        return f"ECHO: {text}"
    return Tool(echo, name="echo", description="Echo text back.")


def make_agent(**kwargs) -> Agent:
    defaults = dict(name="test-agent", model="gpt-4o", verbose=False)
    defaults.update(kwargs)
    return Agent(**defaults)


# ---------------------------------------------------------------------------
# Tool tests
# ---------------------------------------------------------------------------

class TestTool:
    def test_tool_name_inferred_from_function(self):
        def my_func(x: str) -> str:
            """Does something."""
            return x
        t = Tool(my_func)
        assert t.name == "my_func"

    def test_tool_call_returns_result(self):
        t = make_echo_tool()
        assert t(text="hello") == "ECHO: hello"

    def test_tool_schema_structure(self):
        t = make_echo_tool()
        schema = t.schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "echo"
        assert "text" in schema["function"]["parameters"]["properties"]

    def test_tool_error_is_caught(self):
        def bad_tool(x: str) -> str:
            raise ValueError("Boom!")
        t = Tool(bad_tool)
        result = t(x="test")
        assert "ERROR" in result


# ---------------------------------------------------------------------------
# ShortTermMemory tests
# ---------------------------------------------------------------------------

class TestShortTermMemory:
    def test_add_and_retrieve(self):
        mem = ShortTermMemory()
        mem.add(Message(role="user", content="Hello"))
        assert len(mem.get_history()) == 1
        assert mem.get_history()[0].content == "Hello"

    def test_clear_empties_memory(self):
        mem = ShortTermMemory()
        mem.add(Message(role="user", content="Hi"))
        mem.clear()
        assert mem.get_history() == []

    def test_trim_on_overflow(self):
        # max_tokens=10 means ~40 chars before trim
        mem = ShortTermMemory(max_tokens=10)
        mem.add(Message(role="system", content="sys"))  # always kept
        for i in range(20):
            mem.add(Message(role="user", content=f"message_{i}" * 5))
        # Should have trimmed; system message should still be first
        history = mem.get_history()
        assert history[0].role == "system"
        assert len(history) < 21  # trimmed at least some


# ---------------------------------------------------------------------------
# Agent initialization tests
# ---------------------------------------------------------------------------

class TestAgentInit:
    def test_default_name(self):
        agent = make_agent()
        assert agent.name == "test-agent"

    def test_agent_has_uuid(self):
        agent = make_agent()
        assert len(agent.agent_id) == 8

    def test_tools_registered(self):
        t = make_echo_tool()
        agent = make_agent(tools=[t])
        assert len(agent.tools) == 1
        assert agent.tools[0].name == "echo"

    def test_repr(self):
        agent = make_agent()
        r = repr(agent)
        assert "test-agent" in r


# ---------------------------------------------------------------------------
# Agent.run() tests (LLM mocked)
# ---------------------------------------------------------------------------

MOCK_FINAL_RESPONSE = {
    "content": "FINAL ANSWER: The capital of France is Paris.",
    "tool_calls": [],
    "error": None,
}

MOCK_TOOL_THEN_FINAL = [
    {
        "content": "Let me use the echo tool.",
        "tool_calls": [
            {
                "id": "call_abc",
                "type": "function",
                "function": {"name": "echo", "arguments": '{"text": "hello"}'},
            }
        ],
        "error": None,
    },
    {
        "content": "FINAL ANSWER: Got ECHO: hello",
        "tool_calls": [],
        "error": None,
    },
]


class TestAgentRun:
    @patch("agentx.utils.call_llm_api", return_value=MOCK_FINAL_RESPONSE)
    def test_run_returns_agent_result(self, mock_llm):
        agent = make_agent()
        result = agent.run("What is the capital of France?")
        assert isinstance(result, AgentResult)

    @patch("agentx.utils.call_llm_api", return_value=MOCK_FINAL_RESPONSE)
    def test_run_success_on_final_answer(self, mock_llm):
        agent = make_agent()
        result = agent.run("What is the capital of France?")
        assert result.success is True
        assert "Paris" in result.output

    @patch("agentx.utils.call_llm_api", side_effect=MOCK_TOOL_THEN_FINAL)
    def test_run_executes_tool_calls(self, mock_llm):
        agent = make_agent(tools=[make_echo_tool()])
        result = agent.run("Echo hello then tell me the result.")
        assert result.success is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["tool"] == "echo"

    @patch("agentx.utils.call_llm_api", return_value={"content": "", "tool_calls": [], "error": "API down"})
    def test_run_returns_error_on_api_failure(self, mock_llm):
        agent = make_agent()
        result = agent.run("Do something.")
        assert result.success is False
        assert result.error is not None

    @patch("agentx.utils.call_llm_api", return_value={"content": "Thinking...", "tool_calls": [], "error": None})
    def test_run_hits_max_iterations(self, mock_llm):
        agent = make_agent(max_iterations=3)
        result = agent.run("Loop forever.")
        assert result.success is False
        assert result.iterations == 3


# ---------------------------------------------------------------------------
# Agent.deploy() tests
# ---------------------------------------------------------------------------

class TestAgentDeploy:
    def test_deploy_without_runtime_raises(self):
        agent = make_agent()
        with pytest.raises(RuntimeError, match="No Solana runtime"):
            agent.deploy()

    def test_deploy_with_mock_runtime(self):
        mock_runtime = MagicMock()
        mock_runtime.register_agent.return_value = "AxPDA1234abcd"
        agent = make_agent(runtime=mock_runtime)
        address = agent.deploy()
        assert address == "AxPDA1234abcd"
        assert agent.on_chain_address == "AxPDA1234abcd"
        mock_runtime.register_agent.assert_called_once_with(
            agent_id=agent.agent_id,
            name="test-agent",
            model="gpt-4o",
        )
