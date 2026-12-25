"""Chat with the bot in a terminal: python -m apps.cli"""
import logging
import sys

from estate_lead_agent.chat import create_service


def main() -> None:
    logging.basicConfig(level=logging.ERROR)
    sys.stdout.reconfigure(encoding="utf-8")
    service = create_service()
    session_id, greeting = service.start()
    print(f"(type 'quit' to leave)\n\nBot: {greeting}\n")
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if message.lower() == "quit":
            break
        print(f"\nBot: {service.send(session_id, message).text}\n")


if __name__ == "__main__":
    main()
