"""Lead qualification rules. The LLM has no part in these decisions."""
from dataclasses import dataclass, field

from ..stores.data import NEW_BUILD, Property, PropertyStore

NEW_BUILD_MIN_BUDGET = 1_000_000
MAX_MATCHES = 5


@dataclass(frozen=True)
class Decision:
    closing: str | None = None  # M1, M2 or M3 when not qualified
    matches: list[Property] = field(default_factory=list)

    @property
    def qualified(self) -> bool:
        return self.closing is None


def new_build_budget_ok(budget: int) -> bool:
    """A2."""
    return budget >= NEW_BUILD_MIN_BUDGET


def qualify_buyer(store: PropertyStore, category: str, postcode: str, budget: int | None) -> Decision:
    """A2-A6 for new-builds, B3-B5 for resale homes. Resale budgets are never a filter."""
    is_new_build = category == NEW_BUILD
    if is_new_build and (budget is None or not new_build_budget_ok(budget)):
        return Decision("M1")
    listed = store.at_postcode(postcode, category)
    if not listed:
        return Decision("M2")
    matches = [p for p in listed if p.available and (not is_new_build or p.price_gbp <= budget)]
    if not matches:
        return Decision("M3")
    return Decision(matches=sorted(matches, key=lambda p: p.price_gbp)[:MAX_MATCHES])


def qualify_seller(covered: frozenset[str], postcode: str) -> Decision:
    """D2."""
    return Decision() if postcode in covered else Decision("M2")
