"""Tests need no API key or network: a scripted reader stands in for the LLM."""
import dataclasses

import pytest

from estate_lead_agent.agents.understanding import (
    Understanding,
    read_simple_answer,
    read_with_keywords,
)
from estate_lead_agent.chat import ChatService
from estate_lead_agent.config import ROOT, load_settings
from estate_lead_agent.stores.data import PropertyStore, load_seller_postcodes
from estate_lead_agent.stores.leads import LeadStore

DATA = ROOT / "data"


@pytest.fixture(scope="session")
def properties():
    return PropertyStore(DATA / "properties_for_buyers.csv")


@pytest.fixture(scope="session")
def seller_postcodes():
    return load_seller_postcodes(DATA / "seller_coverage.csv")


class ScriptedReader:
    """Uses the scripted reading when a test gives one, otherwise the no-LLM rules."""

    def __init__(self):
        self.next = None
        self.seen = []

    def read(self, message, step, history):
        self.seen.append(message)
        reading, self.next = self.next, None
        return reading or read_simple_answer(message, step) or read_with_keywords(message, step)


class FakeAssistant:
    def answer(self, question, history):
        return f"[answer to: {question}]"


class Chat:
    def __init__(self, service, reader):
        self.service, self.reader = service, reader
        self.id, self.greeting = service.start()

    def say(self, message, **reading):
        """Send a message. Keyword arguments are what the LLM would have understood."""
        self.reader.next = Understanding(**reading) if reading else None
        return self.service.send(self.id, message).text

    @property
    def state(self):
        return self.service.state(self.id)

    @property
    def leads(self):
        return self.service.leads.all()


@pytest.fixture
def chat(tmp_path, properties, seller_postcodes):
    settings = dataclasses.replace(load_settings(), var_dir=tmp_path, backup_provider=None)
    reader = ScriptedReader()
    service = ChatService(reader, FakeAssistant(), properties, seller_postcodes,
                          LeadStore(tmp_path / "leads.sqlite"), settings)
    yield Chat(service, reader)
    service.close()


@pytest.fixture
def buyer(chat):
    """A buyer named Priya who has just been asked: specific property?"""
    chat.say("I want to buy a home")
    chat.say("Priya")
    return chat
