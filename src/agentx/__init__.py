"""
AgentX-Core — Autonomous AI Agent Framework for the Solana ecosystem.

Public API:
    Agent       — main agent class
    AgentResult — structured output from agent.run()
    Tool        — decorator for registering agent tools
"""

from agentx.core import Agent, AgentResult
from agentx.tools import Tool

__version__ = "0.2.1"
__all__ = ["Agent", "AgentResult", "Tool", "__version__"]
