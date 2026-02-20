from __future__ import annotations

import argparse
import random
from pathlib import Path
from string import Formatter

import pandas as pd

TEMPLATES = {
    "billing": [
        "why is my premium {issue}",
        "i was charged {amount} for {month}",
        "how can i update payment method to {payment}",
        "need invoice copy for {month}",
        "autopay failed and my payment is {status}",
        "can i switch billing cycle to {cycle}",
        "refund status for overpayment of {amount}",
        "when is my next premium due date",
        "did my payment go through yesterday",
        "billing statement not received by email",
    ],
    "claims_status": [
        "what is status of claim {claim_id}",
        "my claim is still {status} after {days} days",
        "track my dental claim from {month}",
        "why was claim {claim_id} denied",
        "need timeline for claim adjudication",
        "can i reopen closed claim {claim_id}",
        "reimbursement for visit on {date} not received",
        "how to appeal denied claim",
        "is document uploaded for claim {claim_id}",
        "claim payment amount looks incorrect",
    ],
    "provider_search": [
        "find in-network {specialist} near {city}",
        "is dr {name} in network for my plan",
        "show hospitals in {city} that accept my plan",
        "need female {specialist} with evening hours",
        "closest in-network lab around {city}",
        "which clinics are accepting new patients",
        "need urgent care center in network",
        "search specialist directory for {specialist}",
        "find telehealth provider for {specialist}",
        "provider list for zip code {zip}",
    ],
    "benefits_coverage": [
        "does my plan cover {service}",
        "coverage details for {service} in {month}",
        "what is copay for {service}",
        "is prior authorization needed for {service}",
        "what is out of pocket max remaining",
        "does policy include preventive {service}",
        "check deductible balance",
        "difference between in-network and out-of-network coverage",
        "is {service} covered for dependents",
        "send my benefit summary",
    ],
    "prior_authorization": [
        "need prior auth for {service}",
        "status of prior authorization request {auth_id}",
        "where to submit prior authorization documents",
        "how long does pre auth approval take",
        "doctor asked for prior authorization for {service}",
        "pre auth denied what can i do",
        "resubmit prior auth with new clinical notes",
        "does this medication need pre auth",
        "urgent pre auth for procedure on {date}",
        "who can check pre auth status",
    ],
    "member_id_card": [
        "i lost my member id card",
        "how to download digital id card",
        "need replacement id card sent to my address",
        "my dependent id card has wrong name",
        "id card not visible in app",
        "can i print temporary id card",
        "how long for new id card delivery",
        "member id number not readable",
        "update mailing address for id card",
        "share id card by email",
    ],
    "pharmacy_rx": [
        "is {drug} covered in formulary",
        "need refill for prescription {rx}",
        "pharmacy says prior auth needed for {drug}",
        "copay for {drug} is too high",
        "find in-network pharmacy near {city}",
        "status of mail order prescription",
        "can i switch to generic for {drug}",
        "prescription claim rejected at pharmacy",
        "90 day refill eligibility for {drug}",
        "how to transfer prescription to another pharmacy",
    ],
    "login_auth": [
        "unable to login to member portal",
        "otp not received on my phone",
        "reset my password please",
        "account locked after failed attempts",
        "two factor code not working",
        "how to update registered mobile number",
        "email verification link expired",
        "session timed out repeatedly",
        "portal page keeps loading",
        "forgot username for account",
    ],
    "care_management": [
        "need a care manager for {condition}",
        "how to enroll in chronic care program",
        "need nurse callback for medication plan",
        "support for post discharge care",
        "request care coordination for specialist referrals",
        "program for diabetes management",
        "help with hypertension care plan",
        "how often can care manager call",
        "can family member join care plan call",
        "need resources for behavioral health support",
    ],
    "eligibility_enrollment": [
        "am i eligible for this plan in {state}",
        "how to add dependent during enrollment",
        "special enrollment period details",
        "effective date for new coverage",
        "why is my enrollment application pending",
        "documents needed for enrollment verification",
        "can i change plan tier after enrollment",
        "termination date for my old policy",
        "reenroll after missed payment",
        "coverage start date for dependent",
    ],
}

VALUES = {
    "issue": ["higher this month", "different than last month", "unexpectedly high", "more than expected"],
    "amount": ["$45", "$60", "$89", "$120", "$210"],
    "month": ["january", "february", "march", "april", "may"],
    "payment": ["credit card", "bank account", "debit card"],
    "status": ["pending", "failed", "delayed", "under review"],
    "cycle": ["monthly", "quarterly", "annual"],
    "claim_id": ["CLM1029", "CLM4431", "CLM7780", "CLM6654", "CLM9002"],
    "days": ["7", "12", "18", "24", "30"],
    "date": ["2026-01-10", "2026-01-21", "2026-02-02", "2026-02-09", "2026-02-13"],
    "specialist": ["cardiologist", "dermatologist", "orthopedic", "neurologist", "pediatrician"],
    "city": ["austin", "miami", "chicago", "atlanta", "dallas"],
    "name": ["patel", "johnson", "miller", "lee", "garcia"],
    "zip": ["60611", "73301", "33101", "30301", "75201"],
    "service": ["mri", "ct scan", "physical therapy", "mental health visit", "telehealth"],
    "auth_id": ["PA1001", "PA1049", "PA2250", "PA3303", "PA9920"],
    "drug": ["ozempic", "metformin", "atorvastatin", "humira", "lisinopril"],
    "rx": ["RX1009", "RX2311", "RX8890", "RX7210", "RX5418"],
    "condition": ["diabetes", "heart failure", "asthma", "hypertension", "arthritis"],
    "state": ["texas", "florida", "illinois", "ohio", "georgia"],
}


def fill_template(template: str, rng: random.Random) -> str:
    values = {}
    for _, field_name, _, _ in Formatter().parse(template):
        if field_name and field_name in VALUES:
            values[field_name] = rng.choice(VALUES[field_name])
    return template.format(**values)


def build_rows(total_rows: int, seed: int = 42) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    tags = list(TEMPLATES.keys())
    per_tag = total_rows // len(tags)
    remainder = total_rows % len(tags)

    rows: list[tuple[str, str]] = []
    for index, tag in enumerate(tags):
        count = per_tag + (1 if index < remainder else 0)
        templates = TEMPLATES[tag]
        for _ in range(count):
            text = fill_template(rng.choice(templates), rng)
            if rng.random() < 0.22:
                text = text + rng.choice([" please", " asap", " today", " urgently", ""])
            rows.append((text, tag))

    rng.shuffle(rows)
    return rows


def write_sample(output: Path, rows: int, seed: int) -> pd.DataFrame:
    data = build_rows(total_rows=rows, seed=seed)
    df = pd.DataFrame(data, columns=["utterance", "semantic_tag"])
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False, encoding="utf-8")
    return df


def build_parser(default_output: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a realistic insurance-style intent dataset.")
    parser.add_argument("--rows", type=int, default=1000, help="Number of rows to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", default=default_output, help="Output CSV path")
    return parser


def main(argv: list[str] | None = None, default_output: str = "sample_1000.csv") -> int:
    args = build_parser(default_output).parse_args(argv)
    output = Path(args.output).resolve()
    df = write_sample(output=output, rows=args.rows, seed=args.seed)
    print(str(output))
    print(f"rows={len(df)} tags={df['semantic_tag'].nunique()}")
    return 0
