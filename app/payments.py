"""Demo payments: an order book and a refund ledger the agents can act on.

No real money moves. It lets a run show what *actually happened* (refund issued, refused by policy,
order not found) instead of the model only describing what it would do. Swap these functions for a
real payment API (Stripe, Razorpay…) later; the human-approval gate on `issue_refund` stays.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, update

from app.config import settings
from app.db import Order, Refund, SessionLocal

DEMO_ORDERS = [
    {"id": "A1001", "customer": "maria@example.com", "item": "Ceramic teapot", "amount": 89.99, "days_ago": 5},
    {"id": "A1002", "customer": "li@example.com", "item": "Standing desk", "amount": 240.00, "days_ago": 75},
    {"id": "A1003", "customer": "sam@example.com", "item": "Wireless headphones", "amount": 129.50, "days_ago": 12},
    {"id": "1234", "customer": "alex@example.com", "item": "Running shoes", "amount": 64.00, "days_ago": 9},
]


def _aware(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def seed_orders(orders: list[dict]) -> None:
    now = datetime.now(timezone.utc)
    with SessionLocal.begin() as s:
        for o in orders:
            if s.get(Order, o["id"]) is None:
                s.add(Order(id=o["id"], customer=o["customer"], item=o.get("item", ""), amount=float(o["amount"]),
                            created_at=now - timedelta(days=o.get("days_ago", 0))))


def seed_demo_orders() -> None:
    """Fill an empty order book with a few demo orders so the refund tools have something to act on."""
    try:
        with SessionLocal() as s:
            if s.scalar(select(func.count()).select_from(Order)):
                return
        seed_orders(DEMO_ORDERS)
    except Exception:  # noqa: BLE001  (never block start-up over demo data)
        pass


def _refunded(s, order_id: str) -> float:
    return float(s.scalar(select(func.coalesce(func.sum(Refund.amount), 0.0)).where(Refund.order_id == order_id)))


def _lookup(s, order_id: str) -> dict | None:
    o = s.get(Order, order_id.strip().lstrip("#"))
    if o is None:
        return None
    d = o.to_dict()
    age = (datetime.now(timezone.utc) - _aware(datetime.fromisoformat(d["created_at"]))).days
    d.update(age_days=age, refunded=_refunded(s, d["id"]), refundable=age <= settings.refund_window_days)
    return d


def _check(o: dict | None, order_id: str, amount: float) -> str | None:
    if o is None:
        return f"Order {order_id} does not exist."
    if not amount > 0 or amount == float("inf"):  # "not >" also refuses NaN
        return "The refund amount must be positive."
    if o["age_days"] > settings.refund_window_days:
        return (f"Refund refused by policy: order {o['id']} is {o['age_days']} days old and refunds are only "
                f"allowed within {settings.refund_window_days} days of purchase.")
    left = round(o["amount"] - o["refunded"], 2)
    if amount - left > 0.005:
        return f"Refund refused: only {left:.2f} of order {o['id']} ({o['amount']:.2f}) can still be refunded."
    return None


def lookup(order_id: str) -> dict | None:
    with SessionLocal() as s:
        return _lookup(s, order_id)


def _already_by(s, run_id: str | None, oid: str, amount: float) -> bool:
    """A run that continues after a crash may repeat its last step: this run already paid exactly this refund."""
    return bool(run_id) and s.scalar(select(Refund.id).where(
        Refund.run_id == run_id, Refund.order_id == oid, func.abs(Refund.amount - amount) < 0.005).limit(1)) is not None


def check_refund(order_id: str, amount: float, run_id: str | None = None) -> tuple[dict | None, str | None]:
    """(order, problem). problem is None when the refund is allowed by policy, or when this run already paid it."""
    with SessionLocal() as s:
        o = _lookup(s, order_id)
        if o and _already_by(s, run_id, o["id"], amount):
            return o, None
        return o, _check(o, order_id, amount)


def refund(order_id: str, amount: float, reason: str, run_id: str | None) -> str:
    oid = order_id.strip().lstrip("#")
    with SessionLocal.begin() as s:
        # Writing to the order first locks it (the row in Postgres, the file in SQLite) until this refund is saved. Two refunds
        # at the same moment then run one after the other, and the second one sees what the first already paid back.
        s.execute(update(Order).where(Order.id == oid).values(status=Order.status))
        o = _lookup(s, oid)
        if not (o and _already_by(s, run_id, oid, amount)):  # a repeated step must not pay twice
            if problem := _check(o, order_id, amount):
                return problem
            s.add(Refund(run_id=run_id, order_id=oid, amount=round(amount, 2), reason=reason))
    return (f"Refund issued: {amount:.2f} to {o['customer']} for order {oid} (demo ledger, no real money moved). "
            "It is done; do not issue it again.")
