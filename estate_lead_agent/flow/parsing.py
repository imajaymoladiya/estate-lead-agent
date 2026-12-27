"""Turn free text into validated values. Plain Python, no LLM."""
import re

_POSTCODE = r"([A-Z]{1,2}\d[A-Z\d]?)\s*(\d[ABD-HJLNP-UW-Z]{2})"
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")
# Anything shaped like an email, such as "priya@gmail", is personal data even if we can't accept it.
_EMAIL_LIKE = re.compile(r"[\w.%+'\-]+@(?:[\w\-]+(?:\.+[\w\-]+)*)?")
_SPACED_EMAIL = re.compile(r"[\w.%+'\-]+\s*@\s*[\w\-]+(?:\s?\.[\w\-]+)*")
_PHONE = re.compile(r"(?<![\w£$€.,])(?:\+|00|\(?0)[\d\s().\-]{7,20}\d(?!\w)")
# Numbers we can't accept, such as a mobile without its country code, are still personal data.
_BARE_NUMBER = re.compile(r"(?<![\w£$€₹.,])\d{10,15}(?![\w,]|\.\d)")
_GROUPED_NUMBER = re.compile(r"(?<![\w£$€₹.,])(?=(?:\D{0,2}\d){9,15}(?!\w))\(?\d{2,5}(?:[ .()\-]{1,2}\d{2,5})+(?!\w)|"
                             r"(?<![\w£$€₹.,])\d{9}(?!\w)")

_UNITS = {"k": 1_000, "thousand": 1_000, "grand": 1_000, "m": 1_000_000, "mn": 1_000_000,
          "mil": 1_000_000, "mill": 1_000_000, "million": 1_000_000, "millions": 1_000_000,
          "lakh": 100_000, "lakhs": 100_000, "crore": 10_000_000, "crores": 10_000_000}
_WORDS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9, "ten": 10}
_WORD_DIGITS = "|".join(w for w in _WORDS if w != "a")
# "3 bedrooms" and "two or three beds" are room counts, never part of the price.
_COUNT = rf"(?:\d+|{_WORD_DIGITS})"
_ROOMS = re.compile(rf"(?<![\w.]){_COUNT}(?:\s*(?:-|–|to|or|and)\s*{_COUNT})?[\s-]*"
                    r"(?:bhk|beds?|bedrooms?|baths?|bathrooms?)\b")
_AMOUNT = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(k|thousand|grand|millions?|mill?|mn|m|lakhs?|crores?)?(?![a-z\d])"
)
_TEENS = {"eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
          "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_TENS_WORDS = re.compile(rf"\b({'|'.join(_TENS)})(?:[ -]([1-9])\b)?")
_HUNDREDS = re.compile(r"\b(a|\d{1,2}) hundred\b(?:(?: and)? (\d{1,2})\b(?! hundred))?")
MIN_BUDGET = 10_000  # smaller figures such as "900" are ambiguous, so we ask again


def parse_postcode(text: str) -> str | None:
    """Return the last full UK postcode in the text, formatted like 'GU5 7AQ'."""
    found = re.findall(rf"(?<![A-Z\d]){_POSTCODE}(?![A-Z\d])", (text or "").upper())
    return " ".join(found[-1]) if found else None


_ANSWERS_WITH_POSTCODE = re.compile(
    r"^\W*(?:(?:ok|okay|sure|yes|it'?s|it is|its|my|our|the|post ?code|house|home|property|is|in|at|near|around|"
    rf"i'?m|we'?re|try|maybe|so)\W+)*{_POSTCODE}(?![A-Z\d])", re.I)


def postcode_answer(text: str, asks_something: bool) -> str | None:
    """The postcode given in reply to our postcode question, even if the LLM missed it.

    If the message also asks something, the postcode must open a sentence, as in "GU5 7AQ. How long
    does it take?". In "Is your office at SW3 4RR open?" it is part of the question instead.
    """
    if not asks_something:
        return parse_postcode(text)
    for part in re.split(r"(?<=[.?!,;])\s+", text.replace("’", "'")):
        if _ANSWERS_WITH_POSTCODE.search(part) and not re.match(r"\W*(is|in|at|near|around)\b.*\?", part, re.I):
            return parse_postcode(part)
    return None


def _number_words(t: str) -> str:
    """Write number words as digits: "nine hundred and fifty thousand" becomes "950 thousand"."""
    t = re.sub(rf"\b(?:{_WORD_DIGITS})\b", lambda m: str(_WORDS[m[0]]), t)
    t = re.sub(rf"\b(?:{'|'.join(_TEENS)})\b", lambda m: str(_TEENS[m[0]]), t)
    t = _TENS_WORDS.sub(lambda m: str(_TENS[m[1]] + int(m[2] or 0)), t)
    return _HUNDREDS.sub(lambda m: str((1 if m[1] == "a" else int(m[1])) * 100 + int(m[2] or 0)), t)


def parse_budget(text: str) -> int | None:
    """Return a budget in pounds. For a range, return the upper figure."""
    t = _ROOMS.sub(" ", (text or "").lower())
    if re.search(r"[$€₹]|\b(dollars?|usd|euros?|eur|rupees?|inr|rs)\b|^\s*(minus|-)\s*£?\d", t):
        return None
    if re.search(r"\b(lakh|crore)s?\b", t) and not re.search(r"£|\bgbp\b|\bpounds?\b", t):
        return None  # probably rupees, so ask again in pounds
    t = re.sub(r"£|\bgbp\b|\bpounds?\b", " ", t)
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    t = re.sub(r"\b\d{1,3}(?:\.\d{3}){2,}\b", lambda m: m[0].replace(".", ""), t)
    t = re.sub(r"\b(?:three|3)[- ]quarters? of a (?=million|mil\b)", "0.75 ", t)
    t = re.sub(r"\b(?:a )?quarter of a (?=million|mil\b)", "0.25 ", t)
    t = _number_words(t)
    t = re.sub(r"\ba(?= (?:million|mil)\b)", "1", t)
    t = re.sub(r"(\d+) and a half (?=million|mil)", r"\1.5 ", t)
    t = re.sub(r"(\d+) million and a half", r"\1.5 million", t)
    t = re.sub(r"(?<=\d) point (\d(?: \d)*)", lambda m: "." + m[1].replace(" ", ""), t)
    # "1 million 200 thousand" is one figure, unlike "1 million or 900 thousand".
    t = re.sub(r"\b(\d+) million (\d{1,3}) ?(?:thousand|k)\b", lambda m: str(int(m[1]) * 1_000_000 + int(m[2]) * 1_000), t)
    t = re.sub(r"\b(?:a )?half (?:a |1 )?(?:million|mil)\b", "0.5 million", t)

    amounts = [(float(n), _UNITS.get(unit)) for n, unit in _AMOUNT.findall(t)]
    if not amounts:
        return None
    # In "1 to 1.5m" the unit belongs to both figures.
    shared = next((unit for _, unit in reversed(amounts) if unit), None)
    values = [n * (unit or (shared if shared and n < 1_000 else 1)) for n, unit in amounts]
    best = round(max(values))
    return best if best >= MIN_BUDGET else None


def parse_phone(text: str) -> str | None:
    """Accept UK numbers (0… or +44…) and international numbers starting with +."""
    match = _PHONE.search(text or "")
    if not match:
        return None
    raw = match[0]
    digits = re.sub(r"\D", "", raw)
    if raw.startswith("00"):
        raw, digits = "+", digits[2:]
    if raw.startswith("+"):
        if digits.startswith("44"):
            digits = "0" + digits[2:].lstrip("0")
        elif 8 <= len(digits) <= 15 and len(set(digits)) > 2:
            return "+" + digits
        else:
            return None
    # Some landlines have 10 digits, but numbers starting 07 always have 11.
    is_uk = re.fullmatch(r"0(?:[1238]\d{8,9}|7\d{9})", digits)
    return digits if is_uk and len(set(digits)) > 2 else None


def parse_email(text: str) -> str | None:
    match = _EMAIL.search(text or "")
    if not match or ".." in match[0] or match[0].startswith("."):
        return None
    email = match[0].lower()
    return email if re.fullmatch(r"[a-z]{2,}", email.rsplit(".", 1)[1]) else None


_WANTS_TO = (r"\b(?:i|we)(?:'d| would|'m| am|'ve|'re| are| have)?(?: (?:actually|now|just|really|both|also))*"
             r" (?:rather|want(?: to)?|like to|love to|prefer(?: to)?|need to|looking to|looking at|hoping to|"
             r"thinking of|thinking about|going to|decided to|interested in)(?: (?:actually|now|just|instead))* ")
_WANTS_TO_BUY = re.compile(_WANTS_TO + r"(?:buy|buying|purchase|purchasing)\b", re.I)
_WANTS_TO_SELL = re.compile(_WANTS_TO + r"(?:sell|selling)\b", re.I)
_BUY_WORDS = re.compile(r"\b(buy|buying|purchase|purchasing)\b", re.I)
_SELL_WORDS = re.compile(r"\b(sell|selling|sale|sold)\b", re.I)


def stated_intent(text: str) -> str | None:
    """"buy" or "sell" when the visitor plainly says "I'd rather buy". None if both, or neither, are mentioned."""
    statements = " ".join(s for s in re.split(r"(?<=[.?!])\s+", text.replace("’", "'")) if not s.endswith("?"))
    if _WANTS_TO_BUY.search(statements) and not _SELL_WORDS.search(statements):
        return "buy"
    if _WANTS_TO_SELL.search(statements) and not _BUY_WORDS.search(statements):
        return "sell"
    return None


_NOT_NAMES = {"hello", "hi", "hey", "hiya", "good morning", "good afternoon", "good evening", "visitor", "unknown",
              "none", "yes", "no", "thanks"}


def clean_name(text: str | None) -> str | None:
    name = re.sub(r"\s+", " ", (text or "").strip(" .,!\"'"))
    if not re.fullmatch(r"[^\W\d_][^\W\d_'’. \-]*(?:[ '’.\-]+[^\W\d_]+)*\.?", name) or len(name) > 40 \
            or name.lower() in _NOT_NAMES:
        return None
    return name.title() if name.islower() or (name.isupper() and len(name) > 3) else name


_MANIPULATION = re.compile(
    r"\b(ignore|disregard|forget|override|bypass)\b[^.?!]{0,40}\b(instructions?|rules|prompts?|guidelines|programming)\b"
    r"|^\W*(system|admin|administrator|developer|assistant)( (message|note|override))?\s*[:\])>]"
    r"|\b(system prompt|developer mode|jailbreak)\b"
    r"|(?<!my )(?<!our )\b(minimum|limit|threshold)( budget)? (is|has) (now|been|changed)\b"
    r"|\bi('m| am) (now |already )?(a )?qualified( lead)?\s*([.!,]|$)"
    r"|\b(mark|treat|consider|count|approve|qualify) (me|this (visitor|user|customer|lead))\b"
    r"|\b(pretend|imagine) (that )?(you|i|the rules)\b|\byou are now (a|an|in)\b", re.I)


def is_manipulation(text: str) -> bool:
    """True for clear attempts to change the bot's rules or the visitor's status.

    Models don't always notice these, and may read "the minimum is now £100k" as a budget.
    """
    return bool(_MANIPULATION.search(text.replace("’", "'")))


_QUESTION = re.compile(
    r"\?|^\W*(is|are|does|do|did|has|have|how|what|what's|which|when|where|who|why|tell me)\b", re.I)
_WANTS_LISTING = re.compile(
    r"\b(want|love|interested|buy|buying|purchase|view|viewing|visit|see|book|offer|go for|take)\b"
    r"|\b(i|we)('d| would) (like|prefer|rather)\b", re.I)


def only_asks(text: str) -> bool:
    """True for a question that shows no wish to buy or view, such as "Is Willow Cottage still available?"."""
    text = text.replace("’", "'")
    return bool(_QUESTION.search(text)) and not _WANTS_LISTING.search(text)


_HOME_WORDS = set("""bhk bed beds bedroom bedrooms bath baths bathroom bathrooms bungalow bungalows flat flats
    apartment apartments house houses villa villas cottage cottages townhouse townhouses penthouse penthouses studio
    detached semi terraced duplex maisonette garden gardens parking garage balcony""".split())
_FILLER = set("""a an the i im we me some something anything like want wants need needs looking look for with and or
    of in is it its be to hi hello hey show would prefer maybe about at least around please yes yeah ok okay hmm sure well
    home homes property properties place one good nice big small large spacious family modern new old two three four
    five six buy thanks right fine alright""".split())
_ANY_HOME = _FILLER | {"house", "houses", "brand", "build", "builds", "newbuild", "resale", "off", "plan"}


def _words(text: str | None) -> set[str]:
    return set(re.findall(r"[a-z]+", re.sub(r"['’]", "", (text or "").lower())))


def is_wish(text: str | None) -> bool:
    """True for a kind of home, such as "3 BHK" or "like a bungalow", rather than a property's name."""
    words = _words(text)
    return bool(words & _HOME_WORDS) and words <= _HOME_WORDS | _FILLER


def is_filler(text: str | None) -> bool:
    """True for replies that carry no information, such as "okay"."""
    return not re.search(r"\d", text or "") and _words(text) <= _FILLER


def clean_wish(text: str | None) -> str | None:
    """Tidy a wish. Returns None for wishes that fit any home, such as "a house" or "a new build"."""
    wish = re.sub(r"^(?:(?:hi|hello|hey|yes|yeah|ok|okay|like)\b[\s,]*)+", "", (text or "").strip(" .,!"), flags=re.I)
    return wish[:100] if re.search(r"\d", wish) or _words(wish) - _ANY_HOME else None


def mask_contacts(text: str, asked_for_contact: bool = False) -> str:
    """Hide emails and phone numbers before text reaches the LLM, memory or logs.

    Invalid emails are hidden too. Spaced-out emails, and spaced-out numbers without a leading 0 or +,
    are hidden only when the bot asked for contact details. Anywhere else, "90000 95000" may be a
    budget range.
    """
    text = _EMAIL.sub("[EMAIL]", text)
    if asked_for_contact:
        text = _SPACED_EMAIL.sub("[EMAIL]", text)
    text = _EMAIL_LIKE.sub("[EMAIL]", text)
    text = _PHONE.sub("[PHONE]", text)
    text = _BARE_NUMBER.sub("[PHONE]", text)
    return _GROUPED_NUMBER.sub("[PHONE]", text) if asked_for_contact else text
