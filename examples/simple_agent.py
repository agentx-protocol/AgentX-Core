"""
examples/simple_agent.py
Run: python examples/simple_agent.py
"""

import os
from agentx import Agent, Tool


# --- Define a custom tool ---
def get_sol_price(token: str = "SOL") -> str:
    """Fetch mock token price (replace with real API in production)."""
    prices = {"SOL": "145.20", "USDC": "1.00", "BONK": "0.000025"}
    return f"{token}: ${prices.get(token.upper(), 'unknown')}"


price_tool = Tool(get_sol_price, name="get_price", description="Get current token price.")


# --- Create and run the agent ---
agent = Agent(
    name="price-checker",
    model="gpt-4o",
    tools=[price_tool],
    verbose=True,
)

if __name__ == "__main__":
    result = agent.run("What is the current price of SOL and BONK?")
    print("\n=== RESULT ===")
    print(result.output)
    print(f"Iterations: {result.iterations}, Tool calls: {len(result.tool_calls)}")
