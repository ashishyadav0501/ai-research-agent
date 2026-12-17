# Autonomous AI Research Agent

A tool-using LLM agent built with LangGraph. Given a question, it decides on its
own whether to search the web, do arithmetic, or answer directly, loops until it
has enough information, and returns a short cited answer. Runs on a zero-cost
stack (Groq free tier + Tavily free tier).

## How it works

```
                +---------+   tool calls requested?   +---------+
 question --->  |  agent  | ------------ yes -------> |  tools  |
                |  (LLM)  | <------- results -------- |         |
                +---------+                           +---------+
                     | no
                     v
               final answer
```

- **agent node**: sends the conversation + tool definitions to the LLM. The LLM
  either answers or asks for a tool (function calling).
- **tools node**: runs the requested tool(s) (`web_search`, `calculator`) and
  returns results to the LLM as new messages.
- The loop repeats until the LLM answers without requesting a tool.

## Guardrails (the part that makes it an engineering project, not a demo)

| Risk | Guardrail |
|------|-----------|
| Agent loops forever / burns API quota | `MAX_STEPS = 6`. On the last allowed step the LLM is given **no tools**, forcing a final answer from what it has gathered. LangGraph's `recursion_limit` is a second safety net. |
| A tool fails (search timeout, bad args) | The error is returned to the LLM as text, so it can adapt, instead of crashing the run. |
| Free-tier rate limits / transient API errors | LLM calls retry with exponential backoff (2s, 4s, 8s). |
| Prompt-injected or malformed math | `calculator` parses an AST and allows only arithmetic nodes. No `eval()`. Rejects huge exponents and division by zero. |
| Hallucinated sources | The prompt only allows citing URLs that appeared in tool results. |

## Stack

- Orchestration: LangGraph
- LLM: `openai/gpt-oss-120b` on Groq (OpenAI-compatible API, free tier)
- Web search: Tavily (free: 1,000 searches/month, no credit card)
- Python 3.10+

## Setup (Windows PowerShell)

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
notepad .env          # paste your GROQ_API_KEY and TAVILY_API_KEY
```

## Run

```
python agent/main.py "How many years passed between the Eiffel Tower's completion and the first iPhone's release?"
```

The output shows the **agent trace** (each tool call and result) and then the
final answer. Reading the trace is the best way to understand what the agent did.

## Evaluate

```
python eval/run_eval.py
```

Runs 15 tasks (plain search, math, multi-step search+math, and one
"unanswerable" honesty test) and reports task completion rate overall and per
type, average steps, tool calls and latency. Results are saved to
`eval/eval_results.json`.

**Read every FAIL in that file before trusting the headline number.** Scoring is
keyword matching, which is transparent but blunt: it can mark a correct answer
wrong if it is phrased differently.

## Known limitations (be honest about these in interviews)

- Scoring uses keyword matching, not semantic or LLM-as-judge grading.
- Only two tools. A stronger research agent would add "fetch and read a page",
  since search snippets alone can be shallow.
- No memory between runs; every question starts fresh.
- Free-tier rate limits make latency variable.
- Search results are only as good as the search provider; the agent does not
  cross-check sources against each other.
