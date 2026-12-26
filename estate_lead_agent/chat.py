"""ChatService: the single entry point used by the CLI, API, tests and evaluation."""
import json
import logging
import sqlite3
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.checkpoint.sqlite import SqliteSaver

from .agents.assistant import SideQuestionAgent
from .agents.llm import check_access, check_backup, create_models
from .agents.understanding import Reader
from .config import Settings, load_settings
from .flow.graph import INITIAL_STATE, build_graph
from .flow.parsing import mask_contacts, parse_email, parse_phone
from .messages import GREETING, OFFICE_NUMBER, Step
from .stores.data import PropertyStore, load_seller_postcodes
from .stores.faq import FaqStore
from .stores.leads import LeadStore

log = logging.getLogger(__name__)
MAX_MESSAGE_LENGTH = 1_000


@dataclass(frozen=True)
class Reply:
    text: str
    step: str
    ended: bool


class ChatService:
    def __init__(self, reader: Reader, assistant: SideQuestionAgent, properties: PropertyStore,
                 seller_postcodes: frozenset[str], leads: LeadStore, settings: Settings):
        settings.var_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(settings.var_dir / "sessions.sqlite", check_same_thread=False)
        self._memory = SqliteSaver(self._db)
        self._graph = build_graph(reader, assistant, properties, seller_postcodes, leads, self._memory)
        self._settings = settings
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self.leads = leads

    def start(self) -> tuple[str, str]:
        """Create a session. Returns its id and the greeting."""
        session_id = str(uuid.uuid4())
        self._graph.update_state(self._config(session_id), {**INITIAL_STATE, "session_id": session_id},
                                 as_node="finish")
        return session_id, GREETING

    def exists(self, session_id: str) -> bool:
        return bool(self.state(session_id))

    def state(self, session_id: str) -> dict:
        return self._graph.get_state(self._config(session_id)).values

    def delete(self, session_id: str) -> None:
        self._memory.delete_thread(session_id)
        self._locks.pop(session_id, None)

    def close(self) -> None:
        self._db.close()

    def send(self, session_id: str, message: str) -> Reply:
        message = message.strip()[:MAX_MESSAGE_LENGTH]
        with self._locks[session_id]:  # one turn at a time per visitor
            before = self.state(session_id)
            if not before:
                raise KeyError(session_id)
            if not message:
                return self._reply(before, before["history"][-1]["text"])
            # Contact details are read here, only from qualified visitors. The LLM, the saved
            # session and the logs only ever see [PHONE] and [EMAIL].
            contact = {}
            if before["qualified"]:
                contact = {"phone": parse_phone(message), "email": parse_email(message)}
            masked = mask_contacts(message, asked_for_contact=before["step"] in (Step.PHONE, Step.EMAIL))
            usage = UsageMetadataCallbackHandler()
            started = time.perf_counter()
            try:
                after = self._graph.invoke({"message": masked, "contact": contact},
                                           {**self._config(session_id), "callbacks": [usage]})
            except Exception:
                log.exception("Turn failed")
                return self._reply(before, "Sorry, something went wrong on our side. Please try again, or call "
                                           f"our office on {OFFICE_NUMBER}.")
            self._log_turn(session_id, before, after, usage, time.perf_counter() - started)
            return self._reply(after, "\n\n".join(after["replies"]))

    @staticmethod
    def _config(session_id: str) -> dict:
        return {"configurable": {"thread_id": session_id}}

    @staticmethod
    def _reply(state: dict, text: str) -> Reply:
        return Reply(text, state["step"], state["step"] == Step.ENDED)

    def _log_turn(self, session_id, before, after, usage, seconds) -> None:
        """One JSON line per turn: latency, tokens and cost, without message text."""
        tokens_in = sum(u["input_tokens"] for u in usage.usage_metadata.values())
        tokens_out = sum(u["output_tokens"] for u in usage.usage_metadata.values())
        cost = (tokens_in * self._settings.price_input_per_m + tokens_out * self._settings.price_output_per_m) / 1e6
        record = {"time": round(time.time(), 3), "session": session_id, "from": before["step"], "to": after["step"],
                  "seconds": round(seconds, 2), "models": list(usage.usage_metadata), "tokens_in": tokens_in,
                  "tokens_out": tokens_out, "cost_usd": round(cost, 6)}
        with (self._settings.var_dir / "turns.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def create_service(settings: Settings | None = None) -> ChatService:
    settings = settings or load_settings()
    models = create_models(settings)
    check_access(settings)
    check_backup(settings)
    properties = PropertyStore(settings.data_dir / "properties_for_buyers.csv")
    return ChatService(
        reader=Reader(models),
        assistant=SideQuestionAgent(models, FaqStore(settings), properties),
        properties=properties,
        seller_postcodes=load_seller_postcodes(settings.data_dir / "seller_coverage.csv"),
        leads=LeadStore(settings.var_dir / "leads.sqlite"),
        settings=settings,
    )
