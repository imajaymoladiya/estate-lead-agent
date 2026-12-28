"""The parts around the LLM: provider failures and the checks on generated answers."""
import pytest
from langchain_core.messages import AIMessage

from estate_lead_agent.agents.assistant import SideQuestionAgent, is_grounded, split_question
from estate_lead_agent.agents.understanding import Reader, Understanding
from estate_lead_agent.messages import MORE_DETAIL, NOT_IN_DATA, PARTLY_IN_DATA, Step
from estate_lead_agent.stores.faq import FaqHit

FEE = "Our standard sole-agency fee is 1.5% of the agreed sale price plus VAT."


class FakeFaq:
    min_score = 0.35

    def __init__(self, score=0.8):
        self.score = score

    def search(self, query, k=4):
        return [FaqHit("What are your selling fees?", FEE, self.score)] if self.score else []


class FakeModel:
    """Replays replies in order. An exception in the list is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, *args, **kwargs):
        return self

    def invoke(self, messages):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name="search_faq", **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args or {"query": "fees"}, "id": "1"}])


def ask(properties, *replies, score=0.8):
    return SideQuestionAgent([FakeModel(*replies)], FakeFaq(score), properties).answer("What are your fees?", [])


def test_grounded_answer_is_used(properties):
    assert ask(properties, call(), AIMessage("We charge 1.5% plus VAT.")) == "We charge 1.5% plus VAT."


def test_invented_figures_are_replaced_by_the_faq_text(properties):
    assert ask(properties, call(), AIMessage("We charge just 1% plus VAT.")) == FEE


def test_an_answer_without_tools_is_not_trusted(properties):
    assert ask(properties, AIMessage("We charge nothing at all!")) == FEE


@pytest.mark.parametrize("replies, score", [
    ([call()], 0), ([call(), AIMessage("NOT_IN_DATA")], 0.8),
    ([call("lookup_property", name_or_address="Hogwarts Castle")], 0.8), ([RuntimeError("rate limit")], 0.4),
])
def test_unknown_answers_give_the_office_number(properties, replies, score):
    assert ask(properties, *replies, score=score) == NOT_IN_DATA


def test_property_tool(properties):
    reply = ask(properties, call("lookup_property", name_or_address="Willow Cottage"),
                AIMessage("Willow Cottage is priced at £6,960,000."))
    assert "£6,960,000" in reply


@pytest.mark.parametrize("question, expected", [
    ("What is the price of Apartment 5, Aldermoor Place?",
     "Apartment 5, Aldermoor Place is priced at £2,860,000 and is currently under offer."),
    ("How many bathrooms does it have?", "Apartment 5, Aldermoor Place has 4 bathrooms and is currently under offer."),
    ("Is Apartment 5, Aldermoor Place still available?", "Apartment 5, Aldermoor Place is currently under offer."),
    ("How much is the council tax for Apartment 5, Aldermoor Place?", NOT_IN_DATA),
    ("Has the price of Apartment 5, Aldermoor Place been reduced?", NOT_IN_DATA),
    ("Does Apartment 5, Aldermoor Place allow pets?", NOT_IN_DATA),
])
def test_listing_facts_are_given_when_the_model_gives_up(properties, question, expected):
    # Gemini sometimes says NOT_IN_DATA with the listing in front of it.
    model = FakeModel(call("lookup_property", name_or_address="Apartment 5, Aldermoor Place"), AIMessage("NOT_IN_DATA"))
    assert SideQuestionAgent([model], FakeFaq(), properties).answer(question, []) == expected


def test_available_homes_tool(properties):
    reply = ask(properties, call("available_homes"), AIMessage("We have cottages, terraced houses and apartments."))
    assert "cottages" in reply
    text = properties.overview()
    assert "Penthouse: 21 available" in text and "Cottage: 12 available" in text


def test_stock_question_without_an_llm(properties):
    agent = SideQuestionAgent([], FakeFaq(0), properties)
    assert agent.answer("What types of properties do you have?", []) == (
        "We currently have 95 new-build homes from £1,010,000 to £7,350,000 and 77 resale homes from "
        "£265,000 to £6,960,000, across London, Surrey and Oxford.")


@pytest.mark.parametrize("best, second, quoted", [(0.63, 0.57, False), (0.55, 0.34, True), (0.75, 0.74, True)])
def test_a_close_race_between_faqs_is_not_quoted(properties, best, second, quoted):
    faq = FakeFaq()
    faq.search = lambda query, k: [FaqHit("a", "A", best), FaqHit("b", "B", second)]
    reply = SideQuestionAgent([], faq, properties).answer("What do you charge?", [])
    assert reply == ("A" if quoted else NOT_IN_DATA)


def test_which_postcodes_question(properties):
    reply = SideQuestionAgent([], FakeFaq(0), properties).answer("which postcodes you have?", [])
    assert "Chelsea: SW10, SW3, SW7" in reply and "Oxford: OX1" in reply
    assert "SW10" in ask(properties, call("postcodes_in_area", area=""), AIMessage("We have homes in SW10 and OX1."))


def test_a_vague_no_answer_becomes_the_office_number(properties):
    vague = "The available information does not specify the types of properties currently listed."
    assert ask(properties, call(), AIMessage(vague)) == NOT_IN_DATA


@pytest.mark.parametrize("text, parts", [
    ("which is the nearest tube station to your Chelsea office, and what are its hours?",
     ["which is the nearest tube station to your Chelsea office?", "what are its hours?"]),
    ("What are your fees? Do you accept bitcoin?", ["What are your fees?", "Do you accept bitcoin?"]),
    ("what are your fees and do you accept bitcoin", ["what are your fees?", "do you accept bitcoin?"]),
    ("What are your fees?", ["What are your fees?"]), ("Where and when do you open?", ["Where and when do you open?"]),
    ("Do you cover Kew and Richmond?", ["Do you cover Kew and Richmond?"]),
    ("I'm selling a flat and what are your fees?", ["I'm selling a flat and what are your fees?"]),
])
def test_splitting_a_message_into_questions(text, parts):
    assert split_question(text) == parts


TWO_PARTS = "What are your fees and do you accept bitcoin?"


@pytest.mark.parametrize("replies", [
    [call(), AIMessage("We charge 1.5% plus VAT. NOT_IN_DATA")],
    [call(), AIMessage("We charge 1.5% plus VAT. We do not have information regarding bitcoin payments.")],
    [call(), AIMessage("NOT_IN_DATA"),  # gives up on the whole message, so each part is asked separately
     call(), AIMessage("We charge 1.5% plus VAT."), call(), AIMessage("NOT_IN_DATA")],
    [call(), AIMessage("NOT_IN_DATA"),  # Gemini adds the marker even when asked for the known part only
     call(), AIMessage("We charge 1.5% plus VAT. NOT_IN_DATA"), call(), AIMessage("NOT_IN_DATA")],
])
def test_the_known_part_of_a_two_part_question_is_answered(properties, replies):
    agent = SideQuestionAgent([FakeModel(*replies)], FakeFaq(), properties)
    assert agent.answer(TWO_PARTS, []) == f"We charge 1.5% plus VAT. {PARTLY_IN_DATA}"


def test_a_needless_marker_does_not_discard_a_complete_answer(properties):
    # gpt-oss-120b adds NOT_IN_DATA even after answering a single question in full.
    reply = ask(properties, call(), AIMessage("We charge 1.5% plus VAT. NOT_IN_DATA"))
    assert reply == f"We charge 1.5% plus VAT. {MORE_DETAIL}"
    assert ask(properties, call(), AIMessage("We charge 9% plus VAT. NOT_IN_DATA")) == NOT_IN_DATA


def test_a_partial_answer_with_an_invented_figure_is_not_used(properties):
    model = FakeModel(call(), AIMessage("We charge 9% plus VAT. NOT_IN_DATA"),
                      call(), AIMessage("NOT_IN_DATA"), call(), AIMessage("NOT_IN_DATA"))
    assert SideQuestionAgent([model], FakeFaq(), properties).answer(TWO_PARTS, []) == NOT_IN_DATA


def test_a_two_part_question_without_an_llm(properties):
    faq = FakeFaq()
    faq.search = lambda query, k: [FaqHit("fees", FEE, 0.8)] if query == "What are your fees?" else []
    agent = SideQuestionAgent([], faq, properties)
    assert agent.answer(TWO_PARTS, []) == f"{FEE} {PARTLY_IN_DATA}"
    assert agent.answer("Do you accept bitcoin and do you sell boats?", []) == NOT_IN_DATA


def test_a_follow_up_part_is_not_guessed_without_an_llm(properties):
    faq = FakeFaq()  # would match anything, for example another branch's hours
    reply = SideQuestionAgent([], faq, properties).answer("What are your fees and what are its hours?", [])
    assert reply == f"{FEE} {PARTLY_IN_DATA}"


def test_provider_failure_falls_back_to_the_faq_text(properties):
    assert ask(properties, RuntimeError("rate limit")) == FEE


@pytest.mark.parametrize("answer, ok", [
    ("Call 020 7946 0430.", True), ("Call 020 7946 0431.", False), ("Open 9:30 am to 4:30 pm.", True),
    ("Open until 5:30 pm.", False), ("It is £1,230,000.", True), ("It is £1.23 million.", False),
])
def test_grounding(answer, ok):
    assert is_grounded(answer, "Phone 020 7946 0430. Hours 9:30 am - 4:30 pm. Price: £1,230,000.") is ok


def test_reader_uses_keyword_rules_when_the_model_returns_nothing():
    reader = Reader([FakeModel(Understanding())])
    assert reader.read("forget that, I'd rather sell my place", Step.BUDGET, []).intent == "sell"


def test_reader_uses_keyword_rules_when_every_model_fails():
    reader = Reader([FakeModel(RuntimeError("down")), FakeModel(RuntimeError("down"))])
    assert reader.read("I would like to sell my house", Step.HOME, []).intent == "sell"


@pytest.mark.parametrize("question, about_stock", [
    ("what is price for resale homes>", True), ("What's the price range of your new-build homes?", True),
    ("resale prices?", True), ("Will house prices fall next year?", False),
    ("What is the average house price in London?", False), ("How much do you charge to sell homes?", False),
])
def test_price_questions_are_answered_from_the_listings(properties, question, about_stock):
    gives_up = FakeModel(call("available_homes"), AIMessage("NOT_IN_DATA"))
    for models in ([gives_up], []):  # the model misses the answer, or there is no model
        reply = SideQuestionAgent(models, FakeFaq(0), properties).answer(question, [])
        assert reply == NOT_IN_DATA if not about_stock else "£265,000 to £6,960,000" in reply


@pytest.mark.parametrize("question, reply", [
    ("what type of properties you have ?", "NOT_IN_DATA"),
    ("what is price for resale homes", "Resale homes are priced across a wide range."),
])
def test_a_weak_answer_about_our_homes_is_replaced_by_the_listings(properties, question, reply):
    agent = SideQuestionAgent([FakeModel(AIMessage(reply))], FakeFaq(0), properties)
    assert "£265,000 to £6,960,000" in agent.answer(question, [])


def test_the_homes_tool_gives_price_ranges(properties):
    assert "resale homes: 77 available, priced from £265,000 to £6,960,000" in properties.overview()
