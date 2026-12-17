"""
Evaluation harness for the research agent.

Runs each test question through the agent and scores it with keyword matching
on a normalized copy of the answer (special unicode spaces/hyphens cleaned,
commas removed from numbers, case-insensitive).

IMPORTANT (limitation worth knowing): keyword matching is a blunt tool. It can
miss correct answers that are phrased differently. Always read the failures in
eval_results.json before trusting the headline number.

Reported metrics:
  - task completion rate (overall and per question type)
  - average steps and tool calls per task
  - average latency per task

Run from the project root:
    python eval/run_eval.py
"""

import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from agent.graph import run_agent  # noqa: E402
from agent.textutil import clean_text  # noqa: E402

EVAL_FILE = Path(__file__).parent / "eval_questions.json"
PAUSE_BETWEEN_TASKS = 4  # seconds; keeps us under the free tier's rate limits


def normalize_for_match(text: str) -> str:
    return clean_text(text).lower().replace(",", "")


def run_evaluation():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    with open(EVAL_FILE, encoding="utf-8") as f:
        eval_set = json.load(f)

    passed = 0
    by_type = {}
    steps_list, tools_list, latencies = [], [], []
    log = []

    for i, item in enumerate(eval_set, 1):
        question = item["question"]
        qtype = item.get("type", "other")
        keywords = [k.lower() for k in item["answer_should_contain"]]

        start = time.time()
        error = None
        try:
            result = run_agent(question)
        except Exception as e:
            result = {"answer": "", "steps_taken": 0, "tool_calls_made": 0}
            error = str(e)
        latency = time.time() - start

        answer_norm = normalize_for_match(result["answer"])
        ok = (error is None) and any(k in answer_norm for k in keywords)

        passed += ok
        stats = by_type.setdefault(qtype, [0, 0])
        stats[0] += ok
        stats[1] += 1
        steps_list.append(result["steps_taken"])
        tools_list.append(result["tool_calls_made"])
        latencies.append(latency)

        print(f"[{i:02d}/{len(eval_set)}] {'PASS' if ok else 'FAIL'} | {qtype:<10} | "
              f"steps={result['steps_taken']} tools={result['tool_calls_made']} | {latency:.1f}s | {question}")
        if error:
            print(f"         ERROR: {error}")

        log.append({
            "question": question, "type": qtype, "passed": ok,
            "answer": clean_text(result["answer"]),
            "steps_taken": result["steps_taken"],
            "tool_calls_made": result["tool_calls_made"],
            "latency_seconds": round(latency, 2), "error": error,
        })
        time.sleep(PAUSE_BETWEEN_TASKS)

    n = len(eval_set)
    summary = {
        "tasks": n,
        "task_completion_rate_pct": round(passed / n * 100, 1),
        "by_type": {t: f"{p}/{c}" for t, (p, c) in by_type.items()},
        "avg_steps_per_task": round(sum(steps_list) / n, 1),
        "avg_tool_calls_per_task": round(sum(tools_list) / n, 1),
        "avg_latency_seconds": round(sum(latencies) / n, 1),
    }

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Tasks evaluated:        {summary['tasks']}")
    print(f"Task completion rate:   {summary['task_completion_rate_pct']}%  ({passed}/{n})")
    for t, v in summary["by_type"].items():
        print(f"   - {t:<11} {v}")
    print(f"Avg steps per task:     {summary['avg_steps_per_task']}")
    print(f"Avg tool calls/task:    {summary['avg_tool_calls_per_task']}")
    print(f"Avg latency per task:   {summary['avg_latency_seconds']}s")
    print("=" * 60)
    print("Open eval/eval_results.json and READ every FAIL before trusting these numbers.")

    out = Path(__file__).parent / "eval_results.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": log}, f, indent=2, ensure_ascii=False)
    print(f"Full results saved to {out}")


if __name__ == "__main__":
    run_evaluation()
