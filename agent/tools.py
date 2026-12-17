"""
Tools available to the research agent.

Each tool is a plain Python function plus a JSON schema (TOOL_SCHEMAS) that
tells the LLM what the tool does and what arguments it takes. This is the
"function calling" contract: the LLM never runs code itself, it only asks us
to run a tool by name with arguments, and we feed the result back.
"""

import os
import re
import ast
import operator

import requests


def web_search(query: str, max_results: int = 4) -> list[dict]:
    """
    Search the web via the Tavily API (free tier: 1,000 searches/month, no card).
    Returns a short list of {title, url, snippet}. Snippets are truncated so the
    agent's context (and token usage on the free LLM tier) stays small.
    """
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is not set. Add it to your .env file.")

    response = requests.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"query": query, "max_results": max_results, "search_depth": "basic"},
        timeout=20,
    )
    response.raise_for_status()
    data = response.json()

    return [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": (r.get("content", "") or "")[:500],
        }
        for r in data.get("results", [])
    ]


# --- Safe calculator -------------------------------------------------------
# We parse the expression into an AST and only allow arithmetic nodes, instead
# of calling eval(). This blocks code injection like __import__('os').system().

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _ALLOWED_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression like '12 * 4 + 7'."""
    expression = expression.strip()
    if not re.fullmatch(r"[0-9\.\+\-\*\/\%\(\)\s]+", expression):
        return "Error: expression contains disallowed characters."
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return str(result)
    except ZeroDivisionError:
        return "Error: division by zero."
    except Exception as e:
        return f"Error evaluating expression: {e}"


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information. Returns titles, URLs and snippets.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a basic arithmetic expression, e.g. '12 * 4 + 7'. Use for any math.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "The arithmetic expression."},
                },
                "required": ["expression"],
            },
        },
    },
]

TOOL_FUNCTIONS = {
    "web_search": web_search,
    "calculator": calculator,
}
