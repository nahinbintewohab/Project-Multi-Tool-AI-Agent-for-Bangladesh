from __future__ import annotations

from pathlib import Path

from src.agent_factory import build_main_agent


def main() -> None:
    agent = build_main_agent()

    print("Multi-Tool AI Agent for Bangladesh")
    print("Type 'exit' or 'quit' to stop.")
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not user_input:
            continue

        try:
            result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
        except Exception as e:
            print(f"[Error invoking agent] {e}")
            continue

        # create_agent + AgentExecutor typically returns a dict with "output" key
        output = result.get("output", result)
        print(f"Agent: {output}")
        print()


if __name__ == "__main__":
    main()

