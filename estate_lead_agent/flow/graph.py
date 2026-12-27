"""The conversation flow as a LangGraph state machine.

One graph run handles one visitor message:

    understand -> update -> [assist] -> lane nodes -> END

Lane nodes look at what is already known, then either ask the next question (which ends
the turn) or decide and pass on to the next lane. Step codes such as A2 or C5 refer to
docs/flowchart.png.
"""
import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .. import messages as msg
from ..agents.assistant import SideQuestionAgent, split_question
from ..agents.understanding import Reader, Understanding
from ..messages import QUESTIONS, RETRIES, Step
from ..stores.data import NEW_BUILD, RESALE, Property, PropertyStore
from ..stores.leads import LeadStore
from .parsing import (
    clean_name,
    clean_wish,
    is_filler,
    is_manipulation,
    is_wish,
    only_asks,
    parse_budget,
    parse_postcode,
    postcode_answer,
    stated_intent,
)
from .rules import new_build_budget_ok, qualify_buyer, qualify_seller

HISTORY_LIMIT = 8
MAX_SUGGESTIONS = 5
MAX_OPTIONS = 8  # how many same-name homes to list when asking which one


class ChatState(TypedDict, total=False):
    # This turn only
    message: str  # contact details already masked
    contact: dict  # phone/email, only passed in once the visitor is qualified
    read: dict
    replies: list[str]
    failed_step: str | None  # the question whose answer was unusable
    done: bool

    # Whole conversation
    session_id: str
    step: str
    history: list[dict]
    name: str | None
    name_asked: bool
    phone: str | None
    email: str | None
    budget: int | None
    budget_skipped: bool
    outcomes: list[str]
    journey_no: int

    # Current journey
    intent: str | None
    category: str | None
    specific: bool | None
    property_query: str | None
    property_misses: int
    candidates: list[str]
    property_id: str | None
    postcode: str | None
    qualified: bool
    shown: list[str]
    wishes: list[str]  # "3 BHK", "bungalow": passed to the sales team, never a filter
    lead_saved: bool


NEW_JOURNEY = {
    "intent": None, "category": None, "specific": None, "property_query": None, "property_misses": 0,
    "candidates": [], "property_id": None, "postcode": None, "qualified": False,
    "shown": [], "wishes": [], "lead_saved": False, "budget_skipped": False,
}
INITIAL_STATE = {
    **NEW_JOURNEY, "step": Step.HOME.value, "name": None, "name_asked": False, "phone": None,
    "email": None, "budget": None, "outcomes": [], "journey_no": 1,
    "history": [{"role": "bot", "text": msg.GREETING}],
}
# At these steps a property the visitor names is the one they want to buy (lane C).
_CHOOSING_STEPS = {Step.HOME, Step.NAME, Step.BUY_OR_SELL, Step.SPECIFIC, Step.NEW_OR_RESALE,
                   Step.WHICH_PROPERTY, Step.CHOOSE_PROPERTY, Step.ANYTHING_ELSE, Step.ENDED}
_ORDINALS = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3,
             "fifth": 4, "5th": 4, "last": -1}


def build_graph(reader: Reader, assistant: SideQuestionAgent, properties: PropertyStore,
                seller_postcodes: frozenset[str], leads: LeadStore, checkpointer):

    # ---------- helpers ----------

    def say(state: ChatState, *texts: str) -> list[str]:
        return [*state["replies"], *texts]

    def ask(state: ChatState, step: Step, text: str | None = None, **changes) -> dict:
        """Ask a question and wait. Uses the retry wording if this step's answer was unusable."""
        question = text or (RETRIES[step] if state["failed_step"] == step and step in RETRIES else QUESTIONS[step])
        return {**changes, "step": step.value, "replies": say(state, question), "done": True}

    def close(state: ChatState, code: str) -> dict:
        """M1, M2 or M3. Details are kept, so a new budget or postcode simply re-runs the checks."""
        return {"step": Step.ENDED.value, "done": True, "outcomes": [*state["outcomes"], code],
                "replies": say(state, msg.CLOSINGS[code])}

    def with_name(state: ChatState, text: str) -> str:
        return f"{text}, {state['name']}" if state["name"] else text

    def show(state: ChatState, matches: list[Property]) -> str:
        lines = "\n".join(f"- {p.property_name}: {p.beds}, {p.price}" for p in matches)
        return f"{with_name(state, 'Good news')}! We have {'this home' if len(matches) == 1 else 'these homes'} available:\n{lines}"

    def wants_both(state: ChatState) -> bool:
        return state["step"] in (Step.HOME, Step.NAME, Step.BUY_OR_SELL) and bool(re.search(
            r"^\W*both\b|\bbuy(ing)? and (also )?sell(ing)?\b|\bsell(ing)? and (also )?buy(ing)?\b",
            state["message"], re.I))

    # ---------- reading the message ----------

    def understand(state: ChatState) -> dict:
        step = Step(state["step"])
        if is_manipulation(state["message"]):  # nothing in it is used, whichever model is running
            return {"read": Understanding(off_topic=True).model_dump(), "replies": [], "failed_step": None, "done": False}
        u = reader.read(state["message"], step, state["history"])
        # Safety nets for details a smaller model may miss.
        named = properties.named_in(state["message"]) if step in _CHOOSING_STEPS else None
        if named and (u.property_query or not u.side_question):
            u.property_query = named  # cleaner than an LLM copy such as "Willow Cottage garden"
            same_name = [p for p in properties.all if p.property_name == named]
            if len(same_name) > 1 and (one := properties.at_place(state["message"], same_name)):
                u.property_query = one[0].label  # the visitor already said which one
            if not u.side_question and re.search(r"\b(does|has|have|how|what|which|when)\b.*\?", state["message"], re.I):
                u.side_question = state["message"]
        # In the middle of a journey, asking about a listing is a side question. Models often read it as
        # wanting to buy that listing, which would take the visitor away from their step.
        if step not in _CHOOSING_STEPS and only_asks(state["message"]) \
                and (u.property_query or properties.named_in(state["message"])):
            u.side_question = u.side_question or state["message"]
            u.property_query = u.wants_property = u.has_specific_property = None
        if re.search(r"\b(no|nothing|not? any(thing)?) (particular|specific)\b", state["message"], re.I):
            u.has_specific_property, u.property_query = False, None
        says_new_build = re.search(r"\b(off[- ]?plan|brand[- ]?new|new(ly)?[- ]?buil[dt]s?)\b", state["message"], re.I)
        if says_new_build and not u.listing_category and not u.side_question:
            u.listing_category = NEW_BUILD
        elif u.listing_category == NEW_BUILD and not says_new_build and not state["category"] \
                and step != Step.NEW_OR_RESALE:
            u.listing_category = None  # "a new home" may be any home, so the bot still asks
        # "3 BHK" or "like a bungalow" describes a home. It is not the name of one.
        if not named and not u.side_question and is_wish(state["message"]):
            u.wish = u.wish or state["message"]
        if is_wish(u.property_query) or is_filler(u.property_query):
            u.property_query = None
        if state["intent"] and not u.intent:  # a change of mind the LLM missed
            u.intent = stated_intent(state["message"])
        if u.side_question:  # models sometimes keep only one of the questions in a message
            asked = split_question(state["message"])
            if len(asked) > len(split_question(u.side_question)):
                u.side_question = " ".join(asked)
        if wants_both(state):
            u.intent = None  # let the visitor choose which journey comes first
        return {"read": u.model_dump(), "replies": [], "failed_step": None, "done": False}

    def update(state: ChatState) -> dict:
        """Validate what was understood and store it. Replies are written here only to close or reassist."""
        u = Understanding(**state["read"])
        step = Step(state["step"])
        new: dict = {}
        budget = parse_budget(u.budget_text) if u.budget_text else None
        postcode = parse_postcode(u.postcode_text) if u.postcode_text else None
        # Never trust a value the visitor did not type.
        typed = re.sub(r"\s", "", state["message"]).upper()
        if postcode and postcode.replace(" ", "") not in typed:
            postcode = None
        if budget and not set(re.findall(r"\d+", u.budget_text)) <= set(re.findall(r"\d+", state["message"])):
            budget = None
        if u.off_topic:  # nothing in a manipulation attempt may change the journey
            return {"failed_step": None}
        if not postcode and step in (Step.BUYER_POSTCODE, Step.SELLER_POSTCODE):
            postcode = postcode_answer(state["message"], asks_something=bool(u.side_question))
        wants_named = bool(u.property_query) and u.intent != "sell" and (
            u.wants_property or (step in _CHOOSING_STEPS and state["intent"] != "sell"))
        if wants_named and u.listing_category and not properties.search(u.property_query):
            wants_named = False  # "something brand new" is a kind of home, not a property name
        journey_info = bool(u.intent or u.listing_category or budget or postcode or wants_named
                            or u.has_specific_property)

        # Conversation already closed, or about to be.
        if step == Step.ENDED and not journey_info:
            return {} if u.side_question else {"replies": [msg.GOODBYE], "done": True}
        if u.wants_to_end and not journey_info and not u.side_question:
            return {"step": Step.ENDED.value, "replies": [msg.GOODBYE], "done": True}
        if step == Step.ANYTHING_ELSE and not journey_info:
            if u.yes_no == "no" and not u.side_question:
                return {"step": Step.ENDED.value, "replies": [msg.GOODBYE], "done": True}
            if u.yes_no == "yes" and not u.side_question:
                return {**NEW_JOURNEY, "journey_no": state["journey_no"] + 1, "step": Step.BUY_OR_SELL.value,
                        "replies": [msg.REASSIST], "done": True}
        if step in (Step.ANYTHING_ELSE, Step.ENDED) and journey_info:
            # A new budget or postcode alone re-runs the same journey. Anything else starts another one.
            wants_new = u.intent or u.listing_category or wants_named or u.has_specific_property
            if (state["qualified"] and wants_new) or (u.intent and not (budget or postcode or u.listing_category)):
                new.update(NEW_JOURNEY, journey_no=state["journey_no"] + 1)

        def current(key):
            return new.get(key, state[key])

        # Contact details: only ever passed in for qualified visitors.
        new.update({k: v for k, v in state["contact"].items() if v})

        name = clean_name(u.name)
        if name and name.replace(" ", "").upper() not in typed:
            name = None
        # A name given after the bot moved on. "Chelsea" is then more likely to be a place.
        late_name = bool(name) and not state["name"] and state["name_asked"] and step != Step.NAME
        if late_name and properties.in_area(name):
            name, late_name = None, False
        if name and (not state["name"] or re.search(r"\bname\b", state["message"], re.I)):
            new["name"] = name
            if late_name:
                new["lead_saved"] = False  # the sales team should get the name too

        wish = clean_wish(u.wish)
        if wish and (u.intent == "sell" or wish.lower() not in state["message"].lower()):
            wish = None
        implies_buying = wants_named or (
            not current("intent") and (u.listing_category or u.has_specific_property or wish))
        intent = u.intent or ("buy" if implies_buying else None)
        if intent and intent != current("intent"):
            if current("intent"):  # changed their mind: start the other journey, keep name and contact details
                new.update(NEW_JOURNEY)
            new["intent"] = intent
        if u.listing_category and current("intent") == "buy" and u.listing_category != current("category"):
            new.update(category=u.listing_category, qualified=False)
            if step not in (Step.WHICH_PROPERTY, Step.CHOOSE_PROPERTY) and current("property_id"):
                new.update(property_id=None, property_query=None, specific=False)
        if budget and budget != current("budget"):
            new.update(budget=budget, lead_saved=False)
            if not current("property_id"):
                new["qualified"] = False
        if postcode and postcode != current("postcode"):
            new.update(postcode=postcode, lead_saved=False)
            if not current("property_id"):
                new["qualified"] = False

        # Which property (start of lane C).
        if wish and current("intent") == "buy" and wish not in current("wishes"):
            new.update(wishes=[*current("wishes"), wish][-5:], replies=[msg.WISH_NOTED])
        describes_home = bool(wish) or is_wish(state["message"])
        if step == Step.SPECIFIC and current("intent") == "buy":
            if describes_home and not wants_named:  # "yes, a 3 BHK" is not a specific listing
                new["specific"] = False
            elif u.yes_no:
                new["specific"] = u.yes_no == "yes"
            elif u.has_specific_property is not None:
                new["specific"] = u.has_specific_property
            elif u.declined:  # "I don't know, you suggest"
                new["specific"] = False
            elif u.listing_category or budget or postcode:
                new["specific"] = False
        elif u.has_specific_property and current("intent") == "buy" and current("specific") is None:
            new["specific"] = True
        elif u.has_specific_property is False and current("specific") is None \
                and re.search(r"\b(no|not|none|nothing|any|don't|don’t|haven't)\b", state["message"], re.I):
            new["specific"] = False  # said outright, e.g. "no particular one in mind"
        if wants_named:
            new.update(specific=True, property_query=u.property_query, property_id=None, qualified=False)
        elif step in (Step.WHICH_PROPERTY, Step.CHOOSE_PROPERTY) and not u.side_question:
            # Giving search details instead of a property means they want a general search.
            if u.yes_no == "no" or u.declined or u.listing_category or budget or postcode or describes_home:
                new.update(specific=False, property_query=None, candidates=[])
            elif not journey_info and not is_filler(state["message"]) and not late_name:
                new["property_query"] = state["message"]

        if step == Step.NAME and not name and not u.side_question:
            new["name_asked"] = True
        if step == Step.BUDGET and not budget and u.declined and current("category") == RESALE:
            new["budget_skipped"] = True  # a resale budget is only recorded, so not having one is fine

        answered = {
            Step.BUY_OR_SELL: current("intent"), Step.SPECIFIC: current("specific") is not None,
            Step.NEW_OR_RESALE: current("category"), Step.BUDGET: budget or new.get("budget_skipped"),
            Step.BUYER_POSTCODE: postcode, Step.SELLER_POSTCODE: postcode,
            Step.PHONE: new.get("phone"), Step.EMAIL: new.get("email"),
        }
        # Repeating a known detail ("sell" again) is not progress, so an invalid answer still gets explained.
        progress = any(current(key) != state[key] for key in
                       ("intent", "category", "specific", "property_query", "budget", "postcode"))
        if late_name and not progress and not answered.get(step):
            new["replies"] = [f"Thanks, {name}.", *new.get("replies", [])]
        elif step in answered and not answered[step] and not u.side_question and not progress:
            new["failed_step"] = step.value
        return new

    def assist(state: ChatState) -> dict:
        """Side questions and off-topic messages, at any step. The flow then resumes where it was."""
        if state["read"]["off_topic"]:
            return {"replies": say(state, msg.OFF_TOPIC)}
        if state["step"] in (Step.PHONE, Step.EMAIL) and re.search(r"\bwhy\b", state["message"], re.I):
            return {"replies": say(state, msg.CONTACT_REASON)}
        return {"replies": say(state, assistant.answer(state["read"]["side_question"], state["history"]))}

    # ---------- lanes ----------

    def opening(state: ChatState) -> dict:
        if not state["name"] and not state["name_asked"]:
            return ask(state, Step.NAME)
        if state["name"] and state["step"] == Step.NAME:
            state = {**state, "replies": say(state, f"Thanks, {state['name']}.")}
        if not state["intent"]:
            return ask(state, Step.BUY_OR_SELL, msg.BUY_AND_SELL if wants_both(state) else None)
        if state["specific"] is None:
            return ask(state, Step.SPECIFIC)
        return ask(state, Step.NEW_OR_RESALE)

    def suggest_postcodes(state: ChatState, category: str) -> str | None:
        """For visitors who name an area instead of a postcode: real postcodes that would qualify."""
        if state["failed_step"] != Step.BUYER_POSTCODE:
            return None
        nearby = {p.postcode for p in properties.in_area(state["message"]) if p.listing_category == category}
        good = [c for c in sorted(nearby) if qualify_buyer(properties, category, c, state["budget"]).qualified]
        if not good:
            return None
        return (f"I search by full postcode. Around there we have homes at {', '.join(good[:MAX_SUGGESTIONS])}. "
                "Which postcode would you like?")

    def buyer(state: ChatState, category: str) -> dict:
        """Lanes A and B share their steps; the differences live in rules.py."""
        budget = state["budget"]
        if not budget and (category == NEW_BUILD or not state["budget_skipped"]):
            return ask(state, Step.BUDGET)  # A1, B1
        if category == NEW_BUILD and not new_build_budget_ok(budget):
            return close(state, "M1")  # A2
        if not state["postcode"]:
            return ask(state, Step.BUYER_POSTCODE, suggest_postcodes(state, category))  # A3, B2
        decision = qualify_buyer(properties, category, state["postcode"], budget)  # A4-A5, B3-B4
        if not decision.qualified:
            return close(state, decision.closing)
        return {"qualified": True, "shown": [p.property_id for p in decision.matches],
                "replies": say(state, show(state, decision.matches))}  # A6, B5

    def new_build(state: ChatState) -> dict:
        return buyer(state, NEW_BUILD)

    def resale(state: ChatState) -> dict:
        return buyer(state, RESALE)

    def which_one(state: ChatState, options: list[Property]) -> dict:
        if len(options) > MAX_OPTIONS:
            text = f"I found {len(options)} homes matching that. Could you give me the full name or address?"
        else:
            lines = "\n".join(f"{n}. {p.label}" for n, p in enumerate(options, 1))
            text = f"I found a few homes matching that:\n{lines}\n{QUESTIONS[Step.CHOOSE_PROPERTY]}"
        return ask(state, Step.CHOOSE_PROPERTY, text, property_query=None,
                   candidates=[p.property_id for p in options])

    def specific_property(state: ChatState) -> dict:
        query = state["property_query"]
        listed = [properties.get(i) for i in state["candidates"]]
        if not query:
            return which_one(state, listed) if listed else ask(state, Step.WHICH_PROPERTY)  # C1
        found = (_pick(state["message"], listed) or properties.closest(state["message"], listed)
                 or properties.search(query, listed or None) or properties.search(query))
        if not found:  # C2: ask once more, then continue as a general buyer
            misses = state["property_misses"] + 1
            if misses < 2:
                return ask(state, Step.WHICH_PROPERTY, msg.PROPERTY_NOT_FOUND, property_misses=misses,
                           property_query=None, candidates=[])
            return {"specific": False, "property_query": None, "property_misses": 0, "candidates": [],
                    "replies": say(state, msg.PROPERTY_STILL_NOT_FOUND)}
        if len(found) > 1:
            return which_one(state, found)
        home = found[0]
        if home.available:  # C3, C4
            kind = f"{home.listing_category.replace('_', '-')} {home.property_type.lower()}"
            return {"property_id": home.property_id, "category": home.listing_category, "candidates": [],
                    "qualified": True, "shown": [home.property_id],
                    "replies": say(state, f"{home.property_name} is available. It's a {kind} with {home.beds}, "
                                          f"priced at {home.price}.")}
        # C5, C6: sold or under offer. Lane A or B takes over and does not repeat a known budget.
        moved_on = {"specific": False, "category": home.listing_category, "property_query": None,
                    "candidates": [], "postcode": None}
        if state["budget"]:
            return {**moved_on, "replies": say(state, msg.PROPERTY_GONE)}
        return ask(state, Step.BUDGET, f"{msg.PROPERTY_GONE} What's your budget?", **moved_on)

    def seller(state: ChatState) -> dict:
        if not state["postcode"]:
            return ask(state, Step.SELLER_POSTCODE)  # D1
        decision = qualify_seller(seller_postcodes, state["postcode"])  # D2
        if not decision.qualified:
            return close(state, decision.closing)
        return {"qualified": True, "replies": say(state, f"{with_name(state, 'Good news')}! We cover your postcode.")}

    def contact(state: ChatState) -> dict:
        declined = state["read"]["declined"] and state["failed_step"] in (Step.PHONE, Step.EMAIL)
        for key, step in (("phone", Step.PHONE), ("email", Step.EMAIL)):  # E1, E2
            if not state[key]:
                if declined:
                    return ask(state, step, f"{msg.CONTACT_DECLINED} {QUESTIONS[step]}")
                return ask(state, step)
        if state["lead_saved"] and not any(state["contact"].values()):
            return ask(state, Step.ANYTHING_ELSE)  # nothing new for the sales team
        leads.save(
            lead_key=f"{state['session_id']}:{state['journey_no']}", name=state["name"], phone=state["phone"],
            email=state["email"], budget_gbp=state["budget"], postcode=state["postcode"],
            journey="seller" if state["intent"] == "sell" else
                    f"{state['category']}_buyer" + ("_specific_property" if state["property_id"] else ""),
            property_ids=",".join(state["shown"]),
            notes="; ".join(filter(None, [
                f"Wants: {', '.join(state['wishes'])}" if state["wishes"] else "",
                f"Earlier in chat: {', '.join(state['outcomes'])}" if state["outcomes"] else "",
            ])) or None,
        )
        return ask(state, Step.ANYTHING_ELSE,
                   f"{with_name(state, 'Thank you')}. {msg.CALL_BACK} {QUESTIONS[Step.ANYTHING_ELSE]}",
                   lead_saved=True)  # E3

    def finish(state: ChatState) -> dict:
        history = [*state["history"], {"role": "visitor", "text": state["message"]},
                   {"role": "bot", "text": "\n\n".join(state["replies"])}]
        return {"history": history[-HISTORY_LIMIT:], "message": "", "contact": {}}

    # ---------- routing ----------

    def next_lane(state: ChatState) -> str:
        if state["done"]:
            return "finish"
        if state["qualified"]:
            return "contact"
        if (not state["name"] and not state["name_asked"]) or not state["intent"]:
            return "opening"
        if state["intent"] == "sell":
            return "seller"
        if state["specific"]:
            return "specific_property"
        if state["specific"] is None or not state["category"]:
            return "opening"
        return state["category"]

    def after_update(state: ChatState) -> str:
        if state["done"]:
            return "finish"
        if state["read"]["off_topic"] or state["read"]["side_question"]:
            return "assist"
        return next_lane(state)

    def after_assist(state: ChatState) -> str:
        # A closed chat stays closed after a side question, unless the message reopened a journey.
        reopened = any(state["read"][k] for k in ("intent", "listing_category", "budget_text", "postcode_text"))
        return "finish" if state["step"] == Step.ENDED and not reopened else next_lane(state)

    graph = StateGraph(ChatState)
    lanes = {"opening": opening, NEW_BUILD: new_build, RESALE: resale, "specific_property": specific_property,
             "seller": seller, "contact": contact}
    for node_name, node in {"understand": understand, "update": update, "assist": assist, **lanes,
                            "finish": finish}.items():
        graph.add_node(node_name, node)
    targets = [*lanes, "finish"]
    graph.add_edge(START, "understand")
    graph.add_edge("understand", "update")
    graph.add_conditional_edges("update", after_update, [*targets, "assist"])
    graph.add_conditional_edges("assist", after_assist, targets)
    for lane in lanes:
        graph.add_conditional_edges(lane, next_lane, targets)
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)


def _pick(message: str, options: list[Property]) -> list[Property]:
    """Read 'the second one' or '2' against the numbered list shown to the visitor."""
    if not options or len(options) > MAX_OPTIONS:
        return []
    text = message.lower().strip(" .!")
    number = re.fullmatch(r"(?:number |option |no\.? ?)?(\d)", text)
    if number and 1 <= int(number[1]) <= len(options):
        return [options[int(number[1]) - 1]]
    for word, index in _ORDINALS.items():
        if re.search(rf"\b{word}\b", text) and index < len(options):
            return [options[index]]
    return []
