"""Measures accuracy on labelled messages.

python evals/accuracy.py             backup rules and FAQ search, no API calls
python evals/accuracy.py --llm       also the configured LLM (about 40 requests)
"""
import argparse
import csv
import dataclasses
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "evals")]

from accuracy_cases import FAQS, MESSAGES  # noqa: E402

from estate_lead_agent.agents.assistant import SideQuestionAgent  # noqa: E402
from estate_lead_agent.agents.llm import create_models  # noqa: E402
from estate_lead_agent.agents.understanding import Reader  # noqa: E402
from estate_lead_agent.chat import ChatService  # noqa: E402
from estate_lead_agent.config import load_settings  # noqa: E402
from estate_lead_agent.messages import NOT_IN_DATA  # noqa: E402
from estate_lead_agent.stores.data import PropertyStore, load_seller_postcodes  # noqa: E402
from estate_lead_agent.stores.faq import FaqStore  # noqa: E402
from estate_lead_agent.stores.leads import LeadStore  # noqa: E402


def score_messages(settings, faq, properties, models) -> None:
    service = ChatService(Reader(models), SideQuestionAgent([], faq, properties), properties,
                          load_seller_postcodes(settings.data_dir / "seller_coverage.csv"),
                          LeadStore(settings.var_dir / "leads.sqlite"), settings)
    failures = []
    logging.getLogger("estate_lead_agent.agents.understanding").addHandler(handler := ErrorCounter())
    skipped = correct = 0
    for step, known, message, expected in MESSAGES:
        session, _ = service.start()
        service._graph.update_state(service._config(session), {**known, "step": step}, as_node="finish")
        handler.errors = 0
        service.send(session, message)
        if models and handler.errors:
            skipped += 1
            continue
        state = service.state(session)
        actual = {**state, "side": bool(state["read"]["side_question"]), "off_topic": bool(state["read"]["off_topic"])}
        wrong = {k: actual[k] for k, v in expected.items() if actual[k] != v}
        correct += not wrong
        if wrong:
            failures.append(f"  [{step}] {message!r}: expected {expected}, got {wrong}")
    service.close()
    total = len(MESSAGES) - skipped
    name = settings.llm_model if models else "backup rules (no LLM)"
    print(f"\nUnderstanding, {name}: {correct}/{total}" + (f" = {correct / total:.0%}" if total else "")
          + (f"  ({skipped} not scored: provider error)" if skipped else ""))
    print("\n".join(failures))


class ErrorCounter(logging.Handler):
    errors = 0

    def emit(self, record):
        self.errors += 1


def score_faqs(faq, properties) -> None:
    with (ROOT / "data" / "faq.csv").open(encoding="utf-8-sig", newline="") as f:
        ids = {r["question"]: r["faq_id"] for r in csv.DictReader(f)}
        f.seek(0)
        answers = {r["answer"]: r["faq_id"] for r in csv.DictReader(f)}
    quote = SideQuestionAgent([], faq, properties).answer
    known = [(q, ok) for q, ok in FAQS if ok]
    unknown = [q for q, ok in FAQS if not ok]
    found = {q: [ids[h.question] for h in faq.search(q)] for q, _ in known}
    missed = [q for q, ok in known if not ok & set(found[q])]
    quoted = {q: answers.get(quote(q, []), None) for q, _ in FAQS}
    print(f"\nFAQ search: right FAQ in the results given to the LLM {len(known) - len(missed)}/{len(known)}, "
          f"ranked first {sum(bool(found[q]) and found[q][0] in ok for q, ok in known)}/{len(known)}")
    print("\n".join(f"  missed: {q}" for q in missed))
    print(f"FAQ without an LLM: right {sum(quoted[q] in ok for q, ok in known)}/{len(known)}, "
          f"wrong answers {sum(quoted[q] is not None and quoted[q] not in ok for q, ok in FAQS)}/{len(FAQS)}, "
          f"unknown questions refused {sum(quote(q, []) == NOT_IN_DATA for q in unknown)}/{len(unknown)}")
    print("\n".join(f"  wrong: {q} -> {quoted[q]}" for q, ok in FAQS if quoted[q] and quoted[q] not in ok))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="also score the configured LLM")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)
    sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settings()
    settings = dataclasses.replace(settings, var_dir=settings.var_dir / "accuracy", llm_fallback_model="none")
    faq = FaqStore(settings)
    properties = PropertyStore(settings.data_dir / "properties_for_buyers.csv")
    score_faqs(faq, properties)
    score_messages(settings, faq, properties, [])
    if args.llm:
        score_messages(settings, faq, properties, create_models(settings))


if __name__ == "__main__":
    main()
