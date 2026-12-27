"""Exact and fuzzy lookups over the agency's CSV files."""
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

NEW_BUILD, RESALE, AVAILABLE = "new_build", "resale", "available"
_STOPWORDS = {"the", "a", "an", "in", "on", "at", "of", "near", "property", "home", "called", "house"}
_FUZZY_MIN = 86


@dataclass(frozen=True)
class Property:
    property_id: str
    property_name: str
    address: str
    town: str
    postcode: str
    listing_category: str
    property_type: str
    bedrooms: int
    bathrooms: int
    price_gbp: int
    status: str
    description: str
    branch: str
    listed_date: str

    @property
    def available(self) -> bool:
        return self.status == AVAILABLE

    @property
    def price(self) -> str:
        return f"£{self.price_gbp:,}"

    @property
    def beds(self) -> str:
        return f"{self.bedrooms} bedroom{'' if self.bedrooms == 1 else 's'}"

    @property
    def label(self) -> str:
        return f"{self.address}, {self.town} {self.postcode}"

    def facts(self) -> str:
        """All known facts, as given to the LLM."""
        status = "available" if self.available else f"{self.status.replace('_', ' ')} (not available)"
        return (
            f"Name: {self.property_name}. Address: {self.label}. "
            f"Category: {self.listing_category.replace('_', '-')}. Type: {self.property_type}. "
            f"Bedrooms: {self.bedrooms}. Bathrooms: {self.bathrooms}. Price: {self.price}. "
            f"Status: {status}. Handled by: {self.branch} branch. Listed on: {self.listed_date}. "
            f"Description: {self.description}"
        )


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", re.sub(r"['’]", "", text.lower()))


class PropertyStore:
    def __init__(self, csv_path: Path):
        rows = pd.read_csv(csv_path, encoding="utf-8-sig").to_dict("records")
        self.all = [Property(**row) for row in rows]
        self._by_id = {p.property_id: p for p in self.all}

    def get(self, property_id: str) -> Property:
        return self._by_id[property_id]

    def at_postcode(self, postcode: str, category: str) -> list[Property]:
        return [p for p in self.all if p.postcode == postcode and p.listing_category == category]

    def in_area(self, text: str) -> list[Property]:
        """Available homes in a town, branch area or postcode district named in a text."""
        words = set(_tokens(text))
        return [p for p in self.all if p.available
                and words & {p.town.lower(), p.branch.lower(), p.postcode.split()[0].lower()}]

    def districts(self) -> str:
        """Postcode districts with homes available now, by branch area."""
        areas: dict[str, set[str]] = {}
        for p in self.all:
            if p.available:
                areas.setdefault(p.branch, set()).add(p.postcode.split()[0])
        return "; ".join(f"{area}: {', '.join(sorted(codes))}" for area, codes in sorted(areas.items()))

    def summary(self) -> str:
        """One sentence about current stock, used when no LLM is available."""
        parts = []
        for category in (NEW_BUILD, RESALE):
            prices = [p.price_gbp for p in self.all if p.available and p.listing_category == category]
            parts.append(f"{len(prices)} {category.replace('_', '-')} homes from £{min(prices):,} to £{max(prices):,}")
        return f"We currently have {' and '.join(parts)}, across London, Surrey and Oxford."

    def overview(self) -> str:
        """What is available now, by category and type. Counts and ranges only."""
        lines = []
        for category in (NEW_BUILD, RESALE):
            homes = [p for p in self.all if p.available and p.listing_category == category]
            parts = []
            for kind in sorted({p.property_type for p in homes}):
                group = [p for p in homes if p.property_type == kind]
                beds = sorted({p.bedrooms for p in group})
                parts.append(f"{kind}: {len(group)} available, {beds[0]} to {beds[-1]} bedrooms, "
                             f"£{min(p.price_gbp for p in group):,} to £{max(p.price_gbp for p in group):,}")
            lines.append(f"{category.replace('_', '-')} homes: {len(homes)} available, priced from "
                         f"£{min(p.price_gbp for p in homes):,} to £{max(p.price_gbp for p in homes):,}. "
                         f"By type: {'; '.join(parts)}")
        areas = ", ".join(sorted({p.branch for p in self.all if p.available}))
        return "\n".join(lines) + f"\nBranch areas with available homes: {areas}"

    def named_in(self, message: str) -> str | None:
        """The longest property name written out in full in a message, if any."""
        text = f" {' '.join(_tokens(message))} "
        names = {p.property_name for p in self.all if f" {' '.join(_tokens(p.property_name))} " in text}
        return max(names, key=len, default=None)

    def at_place(self, message: str, options: list[Property]) -> list[Property]:
        """The one option whose street, town or postcode is written in a message. Empty if none, or several."""
        text = f" {' '.join(_tokens(message))} "
        found = []
        for p in options:
            street = [part for part in p.address.split(",") if part.strip() != p.property_name]
            places = [*street, p.town, p.postcode, p.postcode.replace(" ", ""), p.postcode.split()[0]]
            if any(f" {' '.join(_tokens(place))} " in text for place in places):
                found.append(p)
        return found if len(found) == 1 else []

    def closest(self, message: str, options: list[Property]) -> list[Property]:
        """The one option that shares the most words with a message, such as 'the one on Hill Road'."""
        words = set(_tokens(message)) - _STOPWORDS
        scores = [len(words & set(_tokens(p.label))) for p in options]
        best = max(scores, default=0)
        return [options[scores.index(best)]] if best and scores.count(best) == 1 else []

    def search(self, query: str, within: list[Property] | None = None) -> list[Property]:
        """Find listings by name or address: exact name, then all words, then fuzzy."""
        pool = self.all if within is None else within
        words = _tokens(query)
        key = [w for w in words if w not in _STOPWORDS]
        if not key:
            return []
        exact = [p for p in pool if _tokens(p.property_name) == words]
        if exact:
            return exact
        contained = [p for p in pool if set(key) <= set(_tokens(p.label + " " + p.property_name))]
        if contained:
            return contained

        # Typos. Numbers must still match: "Flat 6" is never "Flat 8".
        numbers = {w for w in key if any(c.isdigit() for c in w)}
        text = " ".join(key)
        if len(text) < 5:
            return []
        scored = []
        for p in pool:
            if not numbers <= set(_tokens(p.label)):
                continue
            targets = (p.property_name, p.address)
            score = max(fuzz.token_sort_ratio(text, " ".join(w for w in _tokens(part) if w not in _STOPWORDS))
                        for target in targets for part in (target, *target.split(",")))
            if score >= _FUZZY_MIN:
                scored.append((score, p))
        best = max((s for s, _ in scored), default=0)
        return [p for s, p in scored if s >= best - 1]


def load_seller_postcodes(csv_path: Path) -> frozenset[str]:
    column = pd.read_csv(csv_path, encoding="utf-8-sig")["postcode"]
    return frozenset(column.str.strip().str.upper())
