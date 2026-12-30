"""Synthetic multi-tenant fintech support ticket benchmark for local hybrid search evaluation.

6-dimensional semantic vectors represent domain intent axes:
  [refund, billing_invoice, auth_access, wire_transfer, card_chargeback, kyc_compliance]

Using controlled synthetic vectors keeps the benchmark 100% deterministic and runnable
without Docker, GPU, or external API keys.
"""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Ticket:
    id: int
    tenant: str
    text: str
    vector: list[float]
    payload_extra: dict[str, Any]


@dataclass(frozen=True)
class EvalQuery:
    name: str
    category: str  # "semantic" | "exact_id" | "hybrid"
    tenant: str
    query_text: str
    query_vector: list[float]
    relevant_ids: frozenset[int]


# Domain axes: [refund, billing, auth, wire, card, kyc]
TICKETS: list[Ticket] = [
    # --- Refund cluster (acme) ---
    Ticket(
        id=1,
        tenant="acme",
        text="money back has not arrived for cancelled annual plan",
        vector=[0.95, 0.20, 0.02, 0.05, 0.05, 0.01],
        payload_extra={"tags": ["urgent", "vip"], "created_at": "2026-01-10T09:00:00Z"},
    ),
    Ticket(
        id=2,
        tenant="acme",
        text="refund failed for TXN-99812 duplicate charge",
        vector=[0.84, 0.30, 0.02, 0.03, 0.28, 0.01],
        payload_extra={"tags": [], "created_at": "2026-01-12T10:30:00Z"},
    ),
    Ticket(
        id=3,
        tenant="acme",
        text="customer requested reversal REF-2044 after accidental checkout",
        vector=[0.88, 0.18, 0.01, 0.02, 0.15, 0.02],
        payload_extra={"tags": None, "created_at": "2026-01-14T14:00:00Z"},
    ),
    # --- Billing / invoice cluster (acme) ---
    Ticket(
        id=4,
        tenant="acme",
        text="invoice PDF missing reference TXN-99812 in footer",
        vector=[0.18, 0.92, 0.02, 0.05, 0.04, 0.05],
        payload_extra={"tags": ["billing"], "created_at": "2026-01-16T08:15:00Z"},
    ),
    Ticket(
        id=5,
        tenant="acme",
        text="monthly statement shows unexpected tax line item",
        vector=[0.15, 0.95, 0.02, 0.03, 0.06, 0.04],
        payload_extra={"tags": ["billing"], "created_at": "2026-01-18T11:45:00Z"},
    ),
    Ticket(
        id=6,
        tenant="acme",
        text="unable to download receipt for REF-2044 credit note",
        vector=[0.35, 0.88, 0.01, 0.02, 0.03, 0.02],
        payload_extra={"created_at": "2026-01-20T16:20:00Z"},  # missing "tags" key
    ),
    # --- Auth cluster (acme) ---
    Ticket(
        id=7,
        tenant="acme",
        text="cannot sign in because password reset link expired",
        vector=[0.02, 0.02, 0.96, 0.01, 0.02, 0.08],
        payload_extra={"tags": ["auth"], "created_at": "2026-01-22T07:00:00Z"},
    ),
    Ticket(
        id=8,
        tenant="acme",
        text="two-factor SMS OTP never delivered after device swap ERR-AUTH-19",
        vector=[0.01, 0.02, 0.91, 0.01, 0.01, 0.14],
        payload_extra={"tags": ["auth", "urgent"], "created_at": "2026-01-24T13:10:00Z"},
    ),
    Ticket(
        id=9,
        tenant="acme",
        text="user locked out of dashboard following SSO rotation",
        vector=[0.02, 0.03, 0.94, 0.01, 0.01, 0.10],
        payload_extra={"tags": ["auth"], "created_at": "2026-01-25T15:00:00Z"},
    ),
    # --- Wire transfer cluster (acme) ---
    Ticket(
        id=10,
        tenant="acme",
        text="international payout stuck in clearing SWIFT-7731",
        vector=[0.08, 0.10, 0.01, 0.95, 0.03, 0.12],
        payload_extra={"tags": ["wire"], "created_at": "2026-01-27T09:40:00Z"},
    ),
    Ticket(
        id=11,
        tenant="acme",
        text="beneficiary bank has not received cross border funds",
        vector=[0.12, 0.08, 0.01, 0.96, 0.02, 0.06],
        payload_extra={"tags": ["wire", "vip"], "created_at": "2026-01-28T12:00:00Z"},
    ),
    Ticket(
        id=12,
        tenant="acme",
        text="correspondent fee deducted unexpectedly from SWIFT-7731 settlement",
        vector=[0.20, 0.32, 0.01, 0.88, 0.04, 0.05],
        payload_extra={"tags": ["wire", "billing"], "created_at": "2026-01-29T18:00:00Z"},
    ),
    # --- Card chargeback cluster (acme) ---
    Ticket(
        id=13,
        tenant="acme",
        text="card issuer declined transaction with code ERR-CARD-402",
        vector=[0.10, 0.12, 0.03, 0.02, 0.94, 0.05],
        payload_extra={"tags": ["card"], "created_at": "2026-02-01T10:00:00Z"},
    ),
    Ticket(
        id=14,
        tenant="acme",
        text="double billed on credit card statement need dispute opened",
        vector=[0.42, 0.25, 0.01, 0.02, 0.92, 0.02],
        payload_extra={"tags": ["card", "urgent"], "created_at": "2026-02-02T11:30:00Z"},
    ),
    Ticket(
        id=15,
        tenant="acme",
        text="chargeback evidence upload rejected for ERR-CARD-402 case",
        vector=[0.18, 0.10, 0.02, 0.02, 0.90, 0.08],
        payload_extra={"tags": ["card"], "created_at": "2026-02-03T15:45:00Z"},
    ),
    # --- KYC compliance cluster (acme) ---
    Ticket(
        id=16,
        tenant="acme",
        text="identity document verification stalled under review KYC-881",
        vector=[0.02, 0.04, 0.14, 0.08, 0.03, 0.95],
        payload_extra={"tags": ["kyc"], "created_at": "2026-02-04T09:15:00Z"},
    ),
    Ticket(
        id=17,
        tenant="acme",
        text="passport scan blurry unable to pass onboarding checks",
        vector=[0.01, 0.03, 0.12, 0.05, 0.02, 0.97],
        payload_extra={"tags": ["kyc"], "created_at": "2026-02-05T14:20:00Z"},
    ),
    Ticket(
        id=18,
        tenant="acme",
        text="compliance team requested proof of address for KYC-881 renewal",
        vector=[0.02, 0.05, 0.08, 0.10, 0.02, 0.92],
        payload_extra={"tags": ["kyc", "vip"], "created_at": "2026-02-06T17:10:00Z"},
    ),
    # --- Cross-tenant distractors (globex) — higher similarity, MUST be excluded for tenant=acme ---
    Ticket(
        id=101,
        tenant="globex",
        text="refund failed for TXN-99812 duplicate charge",
        vector=[0.99, 0.25, 0.01, 0.01, 0.20, 0.01],
        payload_extra={"tags": ["urgent"], "created_at": "2026-02-07T08:00:00Z"},
    ),
    Ticket(
        id=102,
        tenant="globex",
        text="money back has not arrived for cancelled annual plan",
        vector=[0.98, 0.20, 0.01, 0.01, 0.02, 0.01],
        payload_extra={"tags": ["vip"], "created_at": "2026-02-08T09:00:00Z"},
    ),
    Ticket(
        id=103,
        tenant="globex",
        text="card issuer declined transaction with code ERR-CARD-402",
        vector=[0.10, 0.10, 0.01, 0.01, 0.99, 0.01],
        payload_extra={"tags": ["card"], "created_at": "2026-02-09T10:00:00Z"},
    ),
    Ticket(
        id=104,
        tenant="globex",
        text="international payout stuck in clearing SWIFT-7731",
        vector=[0.05, 0.05, 0.01, 0.99, 0.01, 0.05],
        payload_extra={"tags": ["wire"], "created_at": "2026-02-10T11:00:00Z"},
    ),
    Ticket(
        id=105,
        tenant="globex",
        text="identity document verification stalled under review KYC-881",
        vector=[0.01, 0.02, 0.10, 0.04, 0.01, 0.99],
        payload_extra={"tags": ["kyc"], "created_at": "2026-02-11T12:00:00Z"},
    ),
    Ticket(
        id=106,
        tenant="globex",
        text="cannot sign in because password reset link expired",
        vector=[0.01, 0.01, 0.99, 0.01, 0.01, 0.05],
        payload_extra={"tags": ["auth"], "created_at": "2026-02-12T13:00:00Z"},
    ),
]


EVAL_QUERIES: list[EvalQuery] = [
    # Semantic / paraphrase queries (no exact word overlap with target)
    EvalQuery(
        name="paraphrase_refund",
        category="semantic",
        tenant="acme",
        query_text="reimbursement delay",
        query_vector=[0.96, 0.18, 0.01, 0.03, 0.04, 0.01],
        relevant_ids=frozenset({1}),
    ),
    EvalQuery(
        name="paraphrase_lockout",
        category="semantic",
        tenant="acme",
        query_text="account access issue",
        query_vector=[0.01, 0.02, 0.97, 0.01, 0.01, 0.08],
        relevant_ids=frozenset({7, 9}),
    ),
    EvalQuery(
        name="paraphrase_wire",
        category="semantic",
        tenant="acme",
        query_text="overseas remittance missing",
        query_vector=[0.10, 0.08, 0.01, 0.97, 0.02, 0.06],
        relevant_ids=frozenset({11}),
    ),
    # Exact ID queries where embeddings sit close to broader sibling docs
    EvalQuery(
        name="exact_txn_in_invoice",
        category="exact_id",
        tenant="acme",
        query_text="TXN-99812 footer",
        query_vector=[0.50, 0.50, 0.01, 0.02, 0.05, 0.02],
        relevant_ids=frozenset({4}),
    ),
    EvalQuery(
        name="exact_auth_error_code",
        category="exact_id",
        tenant="acme",
        query_text="ERR-AUTH-19",
        query_vector=[0.01, 0.02, 0.95, 0.01, 0.01, 0.08],
        relevant_ids=frozenset({8}),
    ),
    EvalQuery(
        name="exact_ref_credit_note",
        category="exact_id",
        tenant="acme",
        query_text="REF-2044 receipt",
        query_vector=[0.60, 0.55, 0.01, 0.02, 0.04, 0.02],
        relevant_ids=frozenset({6}),
    ),
    # Hybrid queries combining semantic intent AND exact reference code
    EvalQuery(
        name="hybrid_refund_txn",
        category="hybrid",
        tenant="acme",
        query_text="refund TXN-99812",
        query_vector=[0.90, 0.22, 0.01, 0.02, 0.15, 0.01],
        relevant_ids=frozenset({2}),
    ),
    EvalQuery(
        name="hybrid_swift_fee",
        category="hybrid",
        tenant="acme",
        query_text="fee deduction SWIFT-7731",
        query_vector=[0.18, 0.30, 0.01, 0.90, 0.03, 0.04],
        relevant_ids=frozenset({12}),
    ),
    EvalQuery(
        name="hybrid_card_evidence",
        category="hybrid",
        tenant="acme",
        query_text="dispute rejected ERR-CARD-402",
        query_vector=[0.20, 0.12, 0.02, 0.02, 0.92, 0.06],
        relevant_ids=frozenset({15}),
    ),
    EvalQuery(
        name="hybrid_kyc_address",
        category="hybrid",
        tenant="acme",
        query_text="address renewal KYC-881",
        query_vector=[0.02, 0.05, 0.08, 0.09, 0.02, 0.94],
        relevant_ids=frozenset({18}),
    ),
]
