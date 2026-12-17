"""
CLI entry point.

Usage (from the project root):
    python agent/main.py "What is the capital of Australia, and what is 47 * 83?"
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from agent.graph import run_agent  # noqa: E402
from agent.textutil import clean_text  # noqa: E402


def main():
    # Windows consoles default to a legacy encoding; force UTF-8 so output never crashes.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if len(sys.argv) < 2:
        print('Usage: python agent/main.py "<your research question>"')
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    print(f"Question: {question}\n")
    print("Running agent (this can take 10-30 seconds)...\n")

    result = run_agent(question)

    # Show what the agent actually did: this is the interesting part to understand.
    print("--- AGENT TRACE ---")
    for msg in result["full_trace"]:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                print(f"[tool call] {tc['function']['name']}({tc['function']['arguments']})")
        elif msg.get("role") == "tool":
            preview = clean_text(msg["content"])[:160].replace("\n", " ")
            print(f"[tool result] {preview}...")

    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(clean_text(result["answer"]))
    print("\n" + "-" * 60)
    print(f"Steps taken: {result['steps_taken']} | Tool calls made: {result['tool_calls_made']}")


if __name__ == "__main__":
    main()
