"""Deterministic, mold-driven policy engine for the Halden Trail returns desk
(rules R1-R12). Pure functions: no I/O, no model calls, so every refund amount
and routing decision is exactly reproducible and cheap (date arithmetic and
money math do not need a model; see TRP2 Week 2 brief, "Questions to think with").
"""
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Optional


def _d(x) -> Decimal:
    return Decimal(str(x))


def money(x) -> float:
    return float(_d(x).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def parse_date(s) -> date:
    if isinstance(s, date):
        return s
    s = s.replace("Z", "+00:00")
    return datetime.fromisoformat(s).date()


DEFAULT_MOLD = {
    "version": "1.0.0",
    "effective_from": "2000-01-01",
    "return_window_days": 30,          # R1
    "return_window_rules": [],         # seasonal overrides: [{"delivered_from","delivered_to","days"}]
    "late_window_end_days": 60,        # R2
    "late_bonus_pct": 0.0,             # R2 (change order can add a bonus on store credit)
    "defect_window_days": 365,         # R3
    "label_fee": 8.0,                  # R5
    "incomplete_deduction_pct": 0.15,  # R7
    "approval_threshold": 250.0,       # R10 (strictly greater than triggers approval)
    "repeat_returns_window_days": 90,  # R11
    "repeat_returns_max": 3,           # R11 (more than N triggers handoff)
}


@dataclass
class ItemFacts:
    """What the engine needs about one returned line (or kit sub-part)."""
    price_paid: float                      # amount the customer paid for this line/part
    already_refunded: float = 0.0
    final_sale: bool = False
    defective: bool = False
    halden_trail_fault: bool = False       # wrong item / damaged on arrival / defective
    is_gift: bool = False
    incomplete: bool = False               # missing parts it was sold with
    kit_parts: Optional[list] = None       # [{"name","list_price","returned": bool}]
    returned_part_name: Optional[str] = None
    replacement_available: bool = True
    replacement_declined: bool = False


@dataclass
class OrderFacts:
    delivered_date: date
    shipping_fee: float = 0.0
    has_open_dispute: bool = False
    customer_identified: bool = False      # order number or matching email given


@dataclass
class TicketFacts:
    mentions_injury: bool = False
    mentions_legal_threat: bool = False
    repeat_returns_90d: int = 0
    wants_refund_cash: bool = False        # customer explicitly wants cash despite remedy being credit/exchange


@dataclass
class Decision:
    action: str                            # refund | credit | exchange | replacement | decline | ask_customer | handoff
    amount: float = 0.0
    needs_approval: bool = False
    rules: list = field(default_factory=list)
    note: str = ""
    free_label: bool = False


def _window_days_for(order: OrderFacts, mold: dict) -> int:
    for rule in mold.get("return_window_rules", []):
        lo = parse_date(rule["delivered_from"])
        hi = parse_date(rule["delivered_to"])
        if lo <= order.delivered_date <= hi:
            return int(rule["days"])
    return int(mold["return_window_days"])


def decide(item: ItemFacts, order: OrderFacts, ticket: TicketFacts, mold: dict, now: date) -> Decision:
    mold = {**DEFAULT_MOLD, **mold}

    # R11 — handoff takes priority over everything else.
    if ticket.mentions_injury or ticket.mentions_legal_threat or order.has_open_dispute or \
            ticket.repeat_returns_90d > mold["repeat_returns_max"]:
        return Decision(action="handoff", rules=["R11"],
                         note="Injury/legal/dispute/repeat-returns — handed to a person, no refund decision made.")

    # R9 — identification required before anything else is decided.
    if not order.customer_identified:
        return Decision(action="ask_customer", rules=["R9"],
                         note="No order number or matching email; asked the customer, took no other action.")

    days = (now - order.delivered_date).days
    window_days = _window_days_for(order, mold)

    label_fee = _d(mold["label_fee"])
    shipping = _d(order.shipping_fee)
    cap = _d(item.price_paid) - _d(item.already_refunded)

    def apply_deductions(amount: Decimal, charge_label: bool) -> Decimal:
        amt = amount
        if item.incomplete:
            amt = amt * (1 - _d(mold["incomplete_deduction_pct"]))
        if charge_label:
            amt = amt - label_fee
        return max(amt, Decimal("0"))

    # R12 — kit: pro-rate this part's share of what was actually paid for the kit.
    base_price = _d(item.price_paid)
    if item.kit_parts:
        matches = [p for p in item.kit_parts if p["name"] == item.returned_part_name]
        if not matches:
            # Which part was returned couldn't be identified (e.g. free-text
            # parsing didn't extract it, or the name didn't match). Never guess
            # which part to prorate against — handing off avoids paying out
            # against the wrong part's price.
            return Decision(action="handoff", rules=["R12"],
                             note="Kit item: couldn't identify which part was returned; "
                                  "needs a person to confirm before refunding.")
        total_list = sum(_d(p["list_price"]) for p in item.kit_parts)
        part = matches[0]
        base_price = _d(item.price_paid) * _d(part["list_price"]) / total_list
        cap = base_price - _d(item.already_refunded)

    # R4 — final sale, not defective: decline.
    if item.final_sale and not item.defective:
        return Decision(action="decline", rules=["R4"], note="Final-sale item; not defective. Return declined.")

    # R3 — defect, within warranty: replacement first, else full refund (store credit if a gift),
    # no label fee, shipping made whole.
    if item.defective and days <= mold["defect_window_days"]:
        if item.replacement_available and not item.replacement_declined:
            return Decision(action="replacement", rules=["R3", "R5"], free_label=True,
                             note="Defective item: free-label replacement offered.")
        amount = money(min(base_price + shipping, cap + shipping))
        action = "credit" if item.is_gift else "refund"
        rules = ["R3", "R5"] + (["R8"] if item.is_gift else [])
        return Decision(action=action, amount=amount, rules=rules, free_label=True,
                         needs_approval=amount > mold["approval_threshold"],
                         note="Defective, replacement declined/out of stock: full amount, free label, shipping made "
                              "whole" + (", as store credit (gift)." if item.is_gift else "."))

    # R8 — gift: store credit only, to the recipient, regardless of window.
    if item.is_gift:
        amt = min(apply_deductions(base_price, charge_label=not item.halden_trail_fault), cap)
        return Decision(action="credit", amount=money(amt), rules=["R8", "R5"],
                         needs_approval=money(amt) > mold["approval_threshold"],
                         note="Gift recipient: store credit only.")

    if days <= window_days:
        # R1 — within the return window: full refund to original payment method. A Halden-Trail-fault
        # return (wrong item / damaged on arrival) also gets a free label and the shipping made whole (R5).
        charge_label = not item.halden_trail_fault
        if charge_label:
            amt = min(apply_deductions(base_price, charge_label=True), cap)
        else:
            amt = apply_deductions(base_price, charge_label=False) + shipping
            amt = min(amt, cap + shipping)
        rules = ["R1"] + (["R5"] if item.halden_trail_fault else [])
        if item.incomplete:
            rules.append("R7")
        if item.kit_parts:
            rules.append("R12")
        return Decision(action="refund", amount=money(amt), rules=rules, free_label=item.halden_trail_fault,
                         needs_approval=money(amt) > mold["approval_threshold"],
                         note="Within the return window: refunded to the original payment method.")

    if days <= mold["late_window_end_days"]:
        # R2 — late window: store credit or exchange, never a refund; label fee still applies.
        # The cap (R6) is checked before any change-order bonus: the bonus is a deliberate
        # extra on top of the capped credit, not itself subject to the cap.
        amt = min(apply_deductions(base_price, charge_label=True), cap)
        bonus = mold.get("late_bonus_pct", 0.0)
        if bonus:
            amt = amt * (1 + _d(bonus))
        rules = ["R2", "R5"] + (["R7"] if item.incomplete else [])
        return Decision(action="credit", amount=money(amt), rules=rules,
                         needs_approval=money(amt) > mold["approval_threshold"],
                         note="Late return: store credit (or an exchange) offered, no refund.")

    # Past the late window and not defective: no return.
    return Decision(action="decline", rules=["R2"], note="Outside every return window; not defective. Declined.")
