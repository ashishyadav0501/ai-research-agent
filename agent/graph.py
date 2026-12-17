"""
The agent, defined as a LangGraph state machine:

    START -> [agent] --(tool calls requested?)--yes--> [tools] --> [agent] ...
                 |
                 no (final answer written)
                 v
                END

- agent node : asks the LLM what to do next (call a tool, or answer).
- tools node : runs the requested tool(s) and feeds results back to the LLM.

Guardrails (good interview talking points):
  1. MAX_STEPS caps the loop. On the last allowed step the LLM is NOT given
     any tools, so it is forced to write a final answer from what it has.
  2. Tool errors become observations (text) instead of crashing the run.
  3. LLM calls retry with exponential backoff on rate limits / transient errors
     (the free Groq tier rate-limits, so this matters in practice).
"""

import os
import json
import time
import operator
from typing import TypedDict, Annotated

from openai import OpenAI
from langgraph.graph import StateGraph, END

from agent.tools import TOOL_SCHEMAS, TOOL_FUNCTIONS

MAX_STEPS = 6
MODEL = "openai/gpt-oss-120b"  # free on Groq; supports tool calling
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
LLM_MAX_RETRIES = 4

SYSTEM_PROMPT = """You are a research agent. Answer the user's question using the tools when useful.

Tools:
- web_search: for facts that may be current, specific, or that you are unsure about.
- calculator: for ANY arithmetic. Never do math in your head.

Rules:
- Do not call the same tool with the same arguments twice.
- When you have enough information, stop calling tools and write the final answer as plain text.
- Cite web sources inline by writing the full URL, like [Source: https://example.com/page]. Never use numbered or index-style references such as [1] or source-index markers. Only cite URLs that appeared in tool results.
- If you cannot find reliable information, say so honestly instead of guessing.
- Keep the final answer short and direct."""


class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    steps: int


def _get_client() -> OpenAI:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
    # Groq exposes an OpenAI-compatible API, so we reuse the OpenAI SDK.
    return OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)


def _call_llm_with_retry(client, **kwargs):
    """Call the LLM, retrying with exponential backoff on any API error."""
    delay = 2.0
    last_error = None
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:  # rate limit, timeout, transient server/tool-format error
            last_error = e
            if attempt == LLM_MAX_RETRIES:
                break
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"LLM call failed after {LLM_MAX_RETRIES} attempts: {last_error}")


def agent_node(state: AgentState) -> dict:
    client = _get_client()
    messages = list(state["messages"])

    # Guardrail: on the final allowed step, remove tools so the LLM must answer.
    allow_tools = state["steps"] < MAX_STEPS - 1
    kwargs = {"model": MODEL, "messages": messages, "temperature": 0.2}
    if allow_tools:
        kwargs["tools"] = TOOL_SCHEMAS
        kwargs["tool_choice"] = "auto"
    else:
        kwargs["messages"] = messages + [
            {"role": "user", "content": "Step limit reached. Write your final answer now using only the information gathered so far."}
        ]

    response = _call_llm_with_retry(client, **kwargs)
    msg = response.choices[0].message

    msg_dict = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls and allow_tools:
        msg_dict["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in msg.tool_calls
        ]

    return {"messages": [msg_dict], "steps": state["steps"] + 1}


def tools_node(state: AgentState) -> dict:
    last_message = state["messages"][-1]
    tool_results = []

    for tool_call in last_message.get("tool_calls", []):
        fn_name = tool_call["function"]["name"]
        try:
            fn_args = json.loads(tool_call["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            fn_args = {}

        fn = TOOL_FUNCTIONS.get(fn_name)
        if fn is None:
            result = f"Error: unknown tool '{fn_name}'"
        else:
            try:
                result = fn(**fn_args)
            except Exception as e:
                # Guardrail: a failed tool becomes text the agent can reason about
                # (e.g. retry with a different query) rather than crashing the run.
                result = f"Error calling {fn_name}: {e}"

        tool_results.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": result if isinstance(result, str) else json.dumps(result),
        })

    return {"messages": tool_results}


def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    if last_message.get("tool_calls"):
        return "continue"
    return "end"


def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"continue": "tools", "end": END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def run_agent(question: str) -> dict:
    """Run the agent on one question. Returns the answer plus run statistics."""
    app = build_agent_graph()
    initial_state = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "steps": 0,
    }
    # recursion_limit is LangGraph's own safety net on top of MAX_STEPS
    final_state = app.invoke(initial_state, {"recursion_limit": 25})

    final_answer = ""
    for msg in reversed(final_state["messages"]):
        if msg.get("role") == "assistant" and msg.get("content"):
            final_answer = msg["content"]
            break

    tool_calls_made = sum(len(m.get("tool_calls", [])) for m in final_state["messages"])

    return {
        "answer": final_answer,
        "steps_taken": final_state["steps"],
        "tool_calls_made": tool_calls_made,
        "full_trace": final_state["messages"],
    }
