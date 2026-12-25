import pytest

from estate_lead_agent.flow.rules import qualify_buyer, qualify_seller
from estate_lead_agent.stores.data import NEW_BUILD, RESALE


def test_files_have_the_expected_size(properties, seller_postcodes):
    assert len(properties.all) == 247
    assert len(seller_postcodes) == 100


@pytest.mark.parametrize("category, postcode, budget, closing", [
    (NEW_BUILD, "SW3 3RB", 999_999, "M1"),  # just under the minimum
    (NEW_BUILD, "ZZ1 1ZZ", 500_000, "M1"),  # budget is checked before postcode
    (NEW_BUILD, "ZZ1 1ZZ", 2_000_000, "M2"),
    (NEW_BUILD, "SW10 9RR", 2_000_000, "M2"),  # listed, but only as resale
    (NEW_BUILD, "GU5 5EG", 9_000_000, "M3"),  # new-builds exist, none available
    (NEW_BUILD, "SW3 3RB", 1_000_000, "M3"),  # cheapest there is £1.23m
    (NEW_BUILD, "SW3 3RB", 1_230_000, None),  # exactly the asking price
    (RESALE, "SW3 3RB", 2_000_000, "M2"),  # listed, but only as new-build
    (RESALE, "GU1 9QZ", 9_000_000, "M3"),
    (RESALE, "SW10 9RR", 1, None),  # a resale budget is never a filter
    (RESALE, "SW10 9RR", None, None),
])
def test_buyer_rules(properties, category, postcode, budget, closing):
    assert qualify_buyer(properties, category, postcode, budget).closing == closing


def test_every_match_shown_is_available_and_within_the_rules(properties):
    budget = 2_000_000
    for postcode in {p.postcode for p in properties.all}:
        for category in (NEW_BUILD, RESALE):
            matches = qualify_buyer(properties, category, postcode, budget).matches
            assert len(matches) <= 5
            for p in matches:
                assert p.available and p.postcode == postcode and p.listing_category == category
                assert category == RESALE or p.price_gbp <= budget


def test_sellers_use_the_coverage_list_only(properties, seller_postcodes):
    assert qualify_seller(seller_postcodes, "GU5 7AQ").qualified
    assert properties.at_postcode("SW7 8QF", RESALE)  # buyers can search here…
    assert qualify_seller(seller_postcodes, "SW7 8QF").closing == "M2"  # …but sellers aren't covered


@pytest.mark.parametrize("query, ids", [
    ("Willow Cottage", {"AR-0013"}),
    ("willow cotage", {"AR-0013"}),  # typo
    ("the property at 89 Bramerton Street", {"AR-0009"}),
    ("Apartment 3, Aldermoor Place", {"AR-0003"}),
    ("Aldermoor Place", {"AR-0001", "AR-0002", "AR-0003", "AR-0004", "AR-0005"}),
    ("Flat 8, 54 Markham Square", {"AR-0015"}),  # there is also a Flat 8 at number 125
    ("Hogwarts Castle", set()), ("the property", set()), ("", set()),
])
def test_property_search(properties, query, ids):
    assert {p.property_id for p in properties.search(query)} == ids


def test_two_homes_share_the_name_old_rectory(properties):
    assert len(properties.search("The Old Rectory")) == 2
