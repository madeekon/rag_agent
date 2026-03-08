import json
import os
import agent
import config


def load_history() -> list[dict]:
    if os.path.exists(config.HISTORY_FILE):
        with open(config.HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_history(history: list[dict]):
    with open(config.HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def trim_history(history: list[dict]) -> list[dict]:
    max_turns = config.MAX_HISTORY_TURNS
    # each turn is 2 entries: user + assistant
    return history[-(max_turns * 2):]


def main():
    print("RAG Agent started. Type 'exit' to quit, 'clear' to reset history.\n")

    history = load_history()

    if history:
        print(f"Loaded {len(history) // 2} previous turn(s) from history.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except KeyboardInterrupt:
            print("\nExiting.")
            break

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print("Goodbye.")
            break

        if user_input.lower() == "clear":
            history = []
            save_history(history)
            print("History cleared.\n")
            continue

        result = agent.run(user_input, history)

        print(f"\nAgent [{result['mode']}]: {result['answer']}")

        if result["sources"]:
            print(f"Sources: {', '.join(result['sources'])}")

        print()

        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": result["answer"]})

        history = trim_history(history)
        save_history(history)


if __name__ == "__main__":
    main()