"""Every fixed sentence the bot says. Wording follows docs/flowchart.png."""
from enum import StrEnum

OFFICE_NUMBER = "020 7946 0100"


class Step(StrEnum):
    """The question the visitor is currently being asked."""

    HOME = "home"
    NAME = "name"
    BUY_OR_SELL = "buy_or_sell"
    SPECIFIC = "specific_property"
    NEW_OR_RESALE = "new_build_or_resale"
    BUDGET = "budget"  # A1, B1 and C5
    BUYER_POSTCODE = "buyer_postcode"  # A3 and B2
    WHICH_PROPERTY = "which_property"  # C1
    CHOOSE_PROPERTY = "choose_property"  # C2, several matches
    SELLER_POSTCODE = "seller_postcode"  # D1
    PHONE = "phone"  # E1
    EMAIL = "email"  # E2
    ANYTHING_ELSE = "anything_else"  # E3
    ENDED = "ended"


GREETING = "Hello, and welcome to Ashcombe & Rowe Estates. How may I help you?"
REASSIST = "How can I help you?"
GOODBYE = "Thank you for chatting with us. Goodbye."
CALL_BACK = "Someone will get in touch within 24 hours via phone or email."
PROPERTY_GONE = "Sorry, that one's gone. I can help you find a similar home."

QUESTIONS = {
    Step.HOME: "How may I help you?",
    Step.NAME: "Can I get your name?",
    Step.BUY_OR_SELL: "Are you looking to buy or sell a home?",
    Step.SPECIFIC: "Do you have a specific property in mind?",
    Step.NEW_OR_RESALE: "Are you looking for a new-build or a resale home?",
    Step.BUDGET: "What is your budget?",
    Step.BUYER_POSTCODE: "What is the postcode of your location of interest?",
    Step.WHICH_PROPERTY: "Which property is it?",
    Step.CHOOSE_PROPERTY: "Which one do you mean?",
    Step.SELLER_POSTCODE: "What is your postcode?",
    Step.PHONE: "Can I get your phone number?",
    Step.EMAIL: "Can I get your email address?",
    Step.ANYTHING_ELSE: "Is there anything else I can help you with?",
}

# Used when the last answer could not be understood or was invalid.
RETRIES = {
    Step.BUY_OR_SELL: "Sorry, I didn't catch that. Are you looking to buy or sell a home? "
                      "If it's both, which would you like to start with?",
    Step.SPECIFIC: "Sorry, I didn't catch that. Do you have a specific property in mind? A yes or no is fine.",
    Step.NEW_OR_RESALE: "I need to pick one to search for you. Are you looking for a new-build or a resale home?",
    Step.BUDGET: "Sorry, I couldn't read that as a budget. What is your budget in pounds? For example, £1.5m or 950k.",
    Step.BUYER_POSTCODE: "Sorry, I need a full UK postcode, such as GU5 7AQ. If you don't know one, tell me an area, "
                         "such as Chelsea or Oxford, and I'll suggest some. What is the postcode of your location of interest?",
    Step.WHICH_PROPERTY: "Which property is it? Please give me its name or address.",
    Step.CHOOSE_PROPERTY: "Sorry, I'm not sure which one you mean. Could you give me its full name or address?",
    Step.SELLER_POSTCODE: "Sorry, I need a full UK postcode, such as GU5 7AQ. What is your postcode?",
    Step.PHONE: "Sorry, that doesn't look like a valid phone number. Can I get your phone number, including the area code?",
    Step.EMAIL: "Sorry, that doesn't look like a valid email address. Can I get your email address, such as name@example.com?",
    Step.ANYTHING_ELSE: "Is there anything else I can help you with?",
}

BUY_AND_SELL = "We can help with both, one at a time. Would you like to start with buying or selling?"
CONTACT_REASON = (
    "We only use your details to respond to your enquiry, and our team needs them "
    f"to call you back. If you'd rather call us, the office number is {OFFICE_NUMBER}."
)
CONTACT_DECLINED = f"I understand. {CONTACT_REASON}"
WISH_NOTED = "I've noted that for our team."
PROPERTY_NOT_FOUND = "Sorry, I couldn't find that property. Could you give me its name or address once more?"
PROPERTY_STILL_NOT_FOUND = "Sorry, I still couldn't find it, but I can search for homes for you."
OFF_TOPIC = (
    "Sorry, I can only help with buying or selling a home and with questions about Ashcombe & Rowe Estates."
)
NOT_IN_DATA = f"Sorry, I don't have that information. Please call our office on {OFFICE_NUMBER} and the team can help."
PARTLY_IN_DATA = f"I don't have the rest of that information, but our office can help on {OFFICE_NUMBER}."
MORE_DETAIL = f"If you need more detail, our office can help on {OFFICE_NUMBER}."

_CLOSING = f"You can reach our office on {OFFICE_NUMBER}. Goodbye."
CLOSINGS = {
    "M1": f"Sorry, we don't cater to new-build properties under £1 million. {_CLOSING}",
    "M2": f"Sorry, we don't cater to the postcode you provided. {_CLOSING}",
    "M3": f"Sorry, we have no available homes matching your requirements right now. {_CLOSING}",
}
