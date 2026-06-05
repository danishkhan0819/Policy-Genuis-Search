from __future__ import annotations

import textwrap
from pathlib import Path

import fitz

from src.config import SYNTHETIC_SAMPLES_DIR, ensure_directories


SAMPLE_DOCUMENTS = [
    {
        "file_name": "synthetic-whole-life-policy-specimen-demo.pdf",
        "title": "Synthetic Whole Life Policy Specimen",
        "subtitle": "Policy Genius Search demo document",
        "form": "DEMO-WL-2015",
        "pages": [
            """
            IMPORTANT SYNTHETIC DOCUMENT NOTICE

            This specimen policy was created only for a local RAG demonstration.
            It is not a real Penn Mutual policy, contract, endorsement, or rider.
            It does not describe any actual customer's coverage and should not be
            used for legal, financial, underwriting, tax, or insurance advice.

            Policy Schedule

            Insured: Jordan Example
            Policy Owner: Morgan Example
            Issue Age: 42
            Policy Date: January 15, 2015
            Plan: Participating Whole Life Insurance
            Initial Face Amount: $250,000
            Premium Mode: Annual

            Definitions

            Cash Value means the amount available under the policy before any
            surrender charge, loan balance, or unpaid premium adjustment. Policy
            Loan means an advance made by the company that is secured by the
            policy's cash value.
            """,
            """
            Policy Loans

            After the policy has enough cash value, the owner may request a policy
            loan by written, electronic, or other company-approved request. The
            maximum loan available is the cash value less any existing loan balance,
            accrued loan interest, and required reserve for future charges.

            Loan interest accrues daily and is billed annually. If interest is not
            paid when due, it is added to the loan balance and will also accrue
            interest. A policy loan does not have a fixed repayment schedule, but
            any unpaid loan balance will reduce the amount payable at surrender,
            maturity, or death.

            If the loan balance plus accrued interest grows too large, the policy
            may enter a grace period and may lapse unless sufficient payment is
            made before the end of that period.
            """,
            """
            Dividends And Paid-Up Additions

            This policy may be eligible for dividends if declared by the company.
            Dividends are not guaranteed. The owner may choose a dividend option
            then available under the policy, including cash payment, premium
            reduction, accumulation at interest, loan repayment, or purchase of
            paid-up additional insurance.

            Paid-up additions are additional permanent insurance purchased with
            dividends. They may increase cash value and death benefit, subject to
            the policy terms. The owner may change the dividend option by a company
            approved request before the next policy anniversary.

            Grace Period And Reinstatement

            If a required premium is not paid when due, a 31-day grace period
            applies. Coverage continues during the grace period. A lapsed policy
            may be reinstated only if the company receives required evidence of
            insurability and all required payments within the reinstatement period.
            """,
        ],
    },
    {
        "file_name": "synthetic-flexible-premium-universal-life-demo.pdf",
        "title": "Synthetic Flexible Premium Universal Life Specimen",
        "subtitle": "Policy Genius Search demo document",
        "form": "DEMO-UL-2020",
        "pages": [
            """
            IMPORTANT SYNTHETIC DOCUMENT NOTICE

            This is a fictional universal life specimen prepared for RAG testing.
            It is not a real Penn Mutual policy or public filing. Values, rates,
            charges, and features are invented for demonstration only.

            Policy Data

            Insured: Avery Example
            Policy Owner: Taylor Example
            Policy Date: June 1, 2020
            Specified Amount: $500,000
            Death Benefit Option: Option A - Level Amount
            Planned Premium: $6,000 annually

            Account Value

            The account value is the sum of premium payments, interest credited,
            and other additions, less monthly deductions, withdrawals, surrender
            charges, and any other policy charges. The account value is not
            guaranteed to increase.
            """,
            """
            Flexible Premiums And Monthly Deductions

            Premium payments may be made at any time before the maturity date,
            subject to company rules and tax law limits. Payment of the planned
            premium does not guarantee that the policy will remain in force.

            Each monthly processing date, the company deducts the cost of insurance,
            administrative charges, rider charges, and other policy charges from
            the account value. If the account value less any loan balance is not
            enough to cover monthly deductions, the policy may enter the grace
            period.

            Interest Crediting

            Interest is credited to the fixed account at a rate declared by the
            company, but not less than the guaranteed minimum annual effective rate
            shown in the policy data pages.
            """,
            """
            Withdrawals, Loans, And Surrender

            The owner may request a partial withdrawal after the first policy year
            if the remaining specified amount and account value satisfy company
            limits. A withdrawal may reduce the account value, cash surrender value,
            and death benefit.

            Policy loans may be available when the policy has loan value. Loan
            interest accrues as described in the policy. Outstanding loans and
            accrued interest reduce the cash surrender value and death benefit.

            The owner may surrender the policy for its cash surrender value by
            submitting a company-approved request. The cash surrender value equals
            the account value less applicable surrender charges, loan balance, and
            accrued loan interest.
            """,
        ],
    },
    {
        "file_name": "synthetic-dividend-options-and-values-demo.pdf",
        "title": "Synthetic Dividend Options And Values Notice",
        "subtitle": "Policy Genius Search demo document",
        "form": "DEMO-DIV-2019",
        "pages": [
            """
            IMPORTANT SYNTHETIC DOCUMENT NOTICE

            This notice is fictional and was created only to support a RAG demo.
            It is not a real Penn Mutual notice, annual statement, or policy
            communication.

            Purpose Of This Notice

            This document explains common dividend options that may be available
            on a participating whole life policy. Dividends are not guaranteed and
            may change each year. The company may declare no dividend for a policy
            year.

            Dividend options may include taking dividends in cash, using dividends
            to reduce premiums, leaving dividends to accumulate with interest, or
            using dividends to purchase paid-up additional insurance.
            """,
            """
            Dividend Option Details

            Cash: The dividend is paid directly to the owner.

            Premium Reduction: The dividend is applied toward the next premium due.

            Accumulation At Interest: The dividend is left with the company and
            earns interest at a rate declared by the company. Accumulated dividends
            may be withdrawn by request.

            Paid-Up Additional Insurance: The dividend purchases additional
            permanent life insurance. Paid-up additions may build additional cash
            value and may be surrendered or used in loan value calculations.

            Loan Repayment: The dividend is applied to reduce an outstanding policy
            loan and any accrued loan interest.
            """,
            """
            Example Annual Values

            The following values are fictional sample values for demonstration:

            Policy Year 10 Cash Value: $38,420
            Policy Year 10 Loan Balance: $0
            Policy Year 10 Dividend: $1,145
            Dividend Option On File: Paid-Up Additional Insurance

            If the owner changes the dividend option, the request must be received
            before the policy anniversary on which the next dividend is payable.
            Changes do not affect dividends already paid or applied.
            """,
        ],
    },
    {
        "file_name": "synthetic-accelerated-benefit-rider-demo.pdf",
        "title": "Synthetic Accelerated Benefit Rider Specimen",
        "subtitle": "Policy Genius Search demo document",
        "form": "DEMO-ABR-2021",
        "pages": [
            """
            IMPORTANT SYNTHETIC DOCUMENT NOTICE

            This fictional rider was created for local demonstration only. It is
            not a real Penn Mutual rider and does not describe benefits available
            under any actual policy.

            Rider Overview

            An accelerated benefit rider may allow the owner to request an advance
            of a portion of the policy death benefit if the insured has a qualifying
            terminal illness diagnosis. The rider is subject to state availability,
            policy eligibility, claim requirements, and company approval.

            Qualifying Event

            For this synthetic rider, a qualifying event means a physician certifies
            that the insured has a terminal illness expected to result in death
            within 12 months. The company may require medical records and a second
            medical opinion at its expense.
            """,
            """
            Benefit Amount And Effect On Policy

            The maximum accelerated benefit is the lesser of 50 percent of the
            eligible death benefit or $250,000. The company may discount the
            accelerated benefit to reflect interest, mortality, administrative
            expense, and any outstanding policy loan.

            Payment of an accelerated benefit reduces the policy death benefit,
            cash value, and loan value. If the policy has an outstanding loan, part
            of the accelerated benefit may be used to reduce the loan balance.

            Exclusions And Limitations

            The rider does not provide long-term care insurance, disability income,
            or health insurance. Receipt of benefits may affect eligibility for
            public assistance and may have tax consequences.
            """,
        ],
    },
    {
        "file_name": "synthetic-underwriting-requirements-guide-demo.pdf",
        "title": "Synthetic Underwriting Requirements Guide",
        "subtitle": "Policy Genius Search demo document",
        "form": "DEMO-UW-2024",
        "pages": [
            """
            IMPORTANT SYNTHETIC DOCUMENT NOTICE

            This underwriting guide is fictional and intended only for RAG demo
            testing. It is not a Penn Mutual underwriting manual and must not be
            used for actual case placement.

            General Requirements

            Underwriting requirements may include an application, health questions,
            prescription history review, motor vehicle report, financial information,
            inspection report, medical records, paramedical exam, blood profile,
            urine specimen, and attending physician statement.

            Requirements vary by age, face amount, product, underwriting class,
            health history, occupation, avocation, and replacement activity.
            """,
            """
            Example Requirement Grid

            Ages 18-40 and face amounts up to $500,000 may require an application,
            health questionnaire, prescription history review, and motor vehicle
            report.

            Ages 41-60 and face amounts from $500,001 to $1,000,000 may require a
            paramedical exam, blood profile, urine specimen, and financial
            questionnaire in addition to standard requirements.

            Ages 61 and older or face amounts above $1,000,000 may require an
            attending physician statement, inspection report, and additional
            financial documentation.

            The underwriter may order additional requirements based on information
            received during review.
            """,
        ],
    },
    {
        "file_name": "synthetic-term-rider-conversion-demo.pdf",
        "title": "Synthetic Term Insurance Rider And Conversion Notice",
        "subtitle": "Policy Genius Search demo document",
        "form": "DEMO-TERM-2018",
        "pages": [
            """
            IMPORTANT SYNTHETIC DOCUMENT NOTICE

            This fictional notice was created for RAG testing. It is not a real
            Penn Mutual rider, policy, notice, or conversion offer.

            Term Rider Benefit

            The term rider provides temporary additional death benefit while the
            rider is in force. Rider premiums are payable with the base policy
            premium. The rider terminates at the earliest of the rider expiry date,
            surrender of the base policy, lapse of the policy, or written request
            from the owner.

            Conversion Right

            The owner may convert all or part of the rider amount to a permanent
            life insurance policy then made available by the company for conversion.
            """,
            """
            Conversion Rules

            A conversion request must be received before the earlier of the rider
            expiry date or the policy anniversary nearest the insured's age 70. No
            new evidence of insurability is required for a timely conversion.

            The new policy's premium is based on the insured's age on the new policy
            date, the converted amount, product, premium class, and rates then in
            effect. Riders on the original policy do not automatically continue on
            the new policy.

            If only part of the rider is converted, the remaining rider amount must
            meet company minimums or the remaining rider will terminate.
            """,
        ],
    },
]


def _normalize_text(text: str) -> str:
    paragraphs = []
    for paragraph in text.strip().split("\n\n"):
        lines = " ".join(line.strip() for line in paragraph.splitlines())
        if ":" in lines and len(lines) < 90:
            paragraphs.append(lines)
        else:
            paragraphs.append("\n".join(textwrap.wrap(lines, width=82)))
    return "\n\n".join(paragraphs)


def create_synthetic_demo_pdfs(force: bool = False) -> list[Path]:
    ensure_directories()
    created: list[Path] = []

    for sample in SAMPLE_DOCUMENTS:
        output_path = SYNTHETIC_SAMPLES_DIR / sample["file_name"]
        if output_path.exists() and not force:
            continue

        document = fitz.open()
        page_count = len(sample["pages"])
        for page_number, page_text in enumerate(sample["pages"], start=1):
            page = document.new_page(width=612, height=792)
            text = (
                f"{sample['title']}\n"
                f"{sample['subtitle']}\n"
                f"Form: {sample['form']}\n\n"
                f"{_normalize_text(page_text)}"
            )
            page.insert_textbox(
                fitz.Rect(72, 72, 540, 720),
                text,
                fontsize=10.5,
                fontname="helv",
                align=fitz.TEXT_ALIGN_LEFT,
            )
            footer = (
                "Synthetic demo document - not a real Penn Mutual document "
                f"| Page {page_number} of {page_count}"
            )
            page.insert_textbox(
                fitz.Rect(72, 738, 540, 760),
                footer,
                fontsize=8,
                fontname="helv",
                align=fitz.TEXT_ALIGN_CENTER,
            )

        document.save(output_path)
        document.close()
        created.append(output_path)

    return created
