"""The nine complaint queues, their volume priors and regulatory response deadlines."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Queue:
    name: str
    prior: float
    deadline_days: int


QUEUES: tuple[Queue, ...] = (
    Queue("card_disputes", 0.22, 10),
    Queue("fees", 0.16, 15),
    Queue("account_access", 0.14, 5),
    Queue("payments_transfers", 0.12, 3),
    Queue("loans", 0.10, 15),
    Queue("mortgage_servicing", 0.08, 15),
    Queue("credit_reporting", 0.08, 30),
    Queue("customer_service", 0.06, 15),
    Queue("fraud", 0.04, 2),
)

LABELS: tuple[str, ...] = tuple(q.name for q in QUEUES)
FRAUD = "fraud"
DEADLINES: dict[str, int] = {q.name: q.deadline_days for q in QUEUES}
PRIORS: dict[str, float] = {q.name: q.prior for q in QUEUES}

assert abs(sum(PRIORS.values()) - 1.0) < 1e-12
