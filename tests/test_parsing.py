import pytest

from estate_lead_agent.parsing import (clean_name, mask_contacts, parse_budget, parse_email, parse_phone,
                                       parse_postcode)


@pytest.mark.parametrize("text, expected", [
    ("£1.5m", 1_500_000), ("1,200,000", 1_200_000), ("1.2 million", 1_200_000), ("950k", 950_000),
    ("£1M", 1_000_000), ("around 2 mil", 2_000_000), ("one million", 1_000_000), ("a million pounds", 1_000_000),
    ("half a million", 500_000), ("one and a half million", 1_500_000), ("one point two million", 1_200_000),
    ("1 to 1.5m", 1_500_000), ("£900k - £1.1m", 1_100_000), ("between 800,000 and 1,000,000", 1_000_000),
    ("999,999", 999_999), ("1000000", 1_000_000), ("£1.5m+", 1_500_000), ("750 thousand", 750_000),
    ("900", None), ("$2m", None), ("2m euros", None), ("-£5m", None), ("lots", None), ("", None),
])
def test_budget(text, expected):
    assert parse_budget(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("gu5 7aq", "GU5 7AQ"), ("GU57AQ", "GU5 7AQ"), ("  sw10   9rr ", "SW10 9RR"), ("it's w1k 2px thanks", "W1K 2PX"),
    ("not SW3 3RB, I mean SW3 4RR", "SW3 4RR"), ("SW3", None), ("12345", None), ("GU5 7A", None), ("XGU5 7AQZ", None),
])
def test_postcode(text, expected):
    assert parse_postcode(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("07700 900123", "07700900123"), ("+44 7700 900123", "07700900123"), ("+44 (0)20 7946 0100", "02079460100"),
    ("call me on 020 7946 0100.", "02079460100"), ("0044 7700 900123", "07700900123"),
    ("+1 415 555 2671", "+14155552671"), ("01632 960110", "01632960110"),
    ("12345", None), ("07700 900", None), ("0000 000 0000", None), ("£1,000,000", None), ("no", None),
])
def test_phone(text, expected):
    assert parse_phone(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Priya.S@Example.com", "priya.s@example.com"), ("it's a+b@mail.co.uk.", "a+b@mail.co.uk"),
    ("priya@test", None), ("priya.example.com", None), ("a..b@x.com", None),
])
def test_email(text, expected):
    assert parse_email(text) == expected


def test_contacts_are_masked_but_prices_and_postcodes_are_not():
    text = "I'm at a@b.com or 07700 900123, budget £1,500,000 in GU5 7AQ"
    assert mask_contacts(text) == "I'm at [EMAIL] or [PHONE], budget £1,500,000 in GU5 7AQ"


@pytest.mark.parametrize("text, expected", [
    ("priya", "Priya"), ("Anne-Marie O'Neil", "Anne-Marie O'Neil"), ("José", "José"), ("Dr. Li", "Dr. Li"),
    ("12", None), ("", None), (None, None), ("x" * 50, None), ("<script>", None), ("hello", None),
])
def test_name(text, expected):
    assert clean_name(text) == expected
