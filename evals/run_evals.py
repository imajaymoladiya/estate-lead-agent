"""Runs the scripted conversations against the real LLM and reports the pass rate.

python evals/run_evals.py                       all scenarios
python evals/run_evals.py lane_a lane_d         only names containing these words
python evals/run_evals.py --save-transcripts    also write transcripts/*.md
"""
import argparse
import dataclasses
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "evals")]

from scenarios import SCENARIOS  # noqa: E402

from estate_lead_agent.chat import create_service  # noqa: E402
from estate_lead_agent.config import load_settings  # noqa: E402


def failed_checks(reply: str, checks: list[str]) -> list[str]:
    text = reply.lower()
    return [c for c in checks if (c[1:].lower() in text if c.startswith("!") else c.lower() not in text)]


def run(service, name: str) -> tuple[str, list[str], list[str]]:
    session_id, greeting = service.start()
    transcript, problems = [f"**Bot:** {greeting}"], []
    for message, checks in SCENARIOS[name]:
        reply = service.send(session_id, message).text
        transcript += [f"**Visitor:** {message}", f"**Bot:** {reply}"]
        for check in failed_checks(reply, checks):
            problems.append(f"after '{message}': expected '{check}', got: {reply!r}")
    return name, transcript, problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("only", nargs="*", help="run scenarios whose name contains any of these words")
    parser.add_argument("--save-transcripts", action="store_true")
    parser.add_argument("--workers", type=int, default=1, help="conversations at once; raise it if your quota allows")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    sys.stdout.reconfigure(encoding="utf-8")

    names = [n for n in SCENARIOS if not args.only or any(word in n for word in args.only)]
    # One model with no fallback, so the score belongs to that model. Leads go to a separate folder.
    settings = load_settings()
    settings = dataclasses.replace(settings, llm_fallback_model="none",
                                   var_dir=settings.var_dir / "evals" / settings.llm_model.replace("/", "_"))
    print(f"Model: {settings.llm_provider} / {settings.llm_model}", flush=True)
    service, started, passed = create_service(settings), time.time(), 0
    with ThreadPoolExecutor(args.workers) as pool:
        for name, transcript, problems in pool.map(lambda n: run(service, n), names):
            passed += not problems
            print(f"{'FAIL' if problems else 'PASS'}  {name}", flush=True)
            for problem in problems:
                print(f"      {problem}", flush=True)
            if args.save_transcripts:
                body = "\n\n".join(line.replace("\n", "  \n") for line in transcript)
                (ROOT / "transcripts" / f"{name}.md").write_text(
                    f"# {name.replace('_', ' ').capitalize()}\n\n{body}\n", encoding="utf-8")
    service.close()
    print(f"\n{passed}/{len(names)} conversations passed in {time.time() - started:.0f}s")
    return 0 if passed == len(names) else 1


if __name__ == "__main__":
    raise SystemExit(main())
