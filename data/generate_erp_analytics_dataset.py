"""Build a curated, schema-grounded AI Business Analytics fine-tuning dataset
for Softsasi ERP (Laravel MySQL + Next.js/Prisma PostgreSQL).

Outputs JSONL in standard ChatML `messages` format compatible with Unsloth Studio
and Qwen3-4B-Instruct-2507.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

SEED = 20261129
RNG = random.Random(SEED)

OUT_DIR = Path(r"c:\Users\softs\Documents\Unsloth")
TRAIN_PATH = OUT_DIR / "softsasi_erp_analytics_train.jsonl"
EVAL_PATH = OUT_DIR / "softsasi_erp_analytics_eval.jsonl"

SYSTEM_EXEC = (
    "You are Softsasi ERP AI Business Analyst, an elite financial strategist, "
    "operational controller, and BI advisor. Analyze structured ERP telemetry "
    "accurately, reference exact figures without inventing data, and deliver "
    "direct, high-impact executive guidance."
)

SYSTEM_CHAT = (
    "You are Softsasi ERP AI Assistant, an expert business intelligence analyst "
    "grounded in the company's live ERP financials, CRM pipeline, projects, "
    "inventory, and HR metrics. Give concise, quantitative, actionable answers."
)

SYSTEM_SQL = (
    "You are an expert ERP Analytics SQL & Data Engineer for Softsasi ERP "
    "(MySQL Laravel ERP schema and PostgreSQL/Prisma next-erp schema). Write "
    "accurate, multi-tenant-safe, production-ready analytical queries using exact "
    "schema tables and columns."
)

SYSTEM_JSON = (
    "You are a structured Business Intelligence API engine for Softsasi ERP. "
    "Respond strictly with valid JSON matching the requested analytics schema, "
    "with accurate calculations and no surrounding markdown."
)

SYSTEM_QUANT = (
    "You are a quantitative financial & operations analyst. Compute business "
    "metrics, unit economics, forecasts, and inventory/working-capital formulas "
    "accurately step by step, then state a clear management takeaway."
)

COMPANIES = [
    ("Softsasi Cloud Solutions", "B2B SaaS", "$"),
    ("Dhaka Apparel Exports Ltd.", "Garments Manufacturing", "$"),
    ("Padma FMCG Distributors", "Wholesale Distribution", "$"),
    ("Apex Retail & Mart", "Multi-Branch Retail POS", "$"),
    ("Bengal Digital Craft", "Digital Agency & IT Services", "$"),
    ("Meghna Builders & Infra", "Construction & Engineering", "$"),
    ("Chittagong Freightways", "Logistics & Supply Chain", "$"),
    ("CarePlus Pharma Supply", "Healthcare & Medical Distribution", "$"),
    ("Desh Agro Processing", "Food & Beverage Manufacturing", "$"),
    ("TechBazaar Electronics", "Electronics Retail & B2B", "$"),
    ("Horizon EdTech Ltd.", "Subscription EdTech", "$"),
    ("Sylhet Tea & Estates", "Agro Exports", "$"),
    ("Metro Hardware & Tools", "Industrial Supply", "$"),
    ("Orion Packaging Co.", "Packaging & Print Manufacturing", "$"),
    ("Urban Dine Hospitality", "Multi-Unit F&B", "$"),
]

REGIMES = [
    "healthy_growth",
    "profit_cash_trap",
    "critical_runway",
    "high_volatility",
    "fraud_benford_alert",
    "stockout_supply_crunch",
    "delivery_talent_risk",
    "distressed_turnaround",
]


def fmt_money(val: float, sym: str = "$") -> str:
    return f"{sym}{val:,.2f}"


def build_company_snapshot(regime: str) -> dict[str, Any]:
    company, industry, sym = RNG.choice(COMPANIES)
    headcount = RNG.randint(8, 120)

    if regime == "healthy_growth":
        rev = round(RNG.uniform(280_000, 1_800_000), 2)
        exp = round(rev * RNG.uniform(0.62, 0.78), 2)
        ar = round(rev * RNG.uniform(0.06, 0.14), 2)
        overdue_ar = round(ar * RNG.uniform(0.05, 0.18), 2)
        ap = round(exp * RNG.uniform(0.06, 0.14), 2)
        bank = round(exp / 12 * RNG.uniform(3.5, 8.0), 2)
        jitter = round(RNG.uniform(6.0, 14.5), 1)
        growth = round(RNG.uniform(8.5, 28.0), 1)
        conv = round(RNG.uniform(28.0, 46.0), 1)
        ontime = round(RNG.uniform(84.0, 96.0), 1)
        benford_risk = "Low"
        stockouts = RNG.randint(0, 1)
        flight_risks = RNG.randint(0, 1)
        bottlenecks = 0
    elif regime == "profit_cash_trap":
        rev = round(RNG.uniform(350_000, 1_400_000), 2)
        exp = round(rev * RNG.uniform(0.72, 0.84), 2)
        ar = round(rev * RNG.uniform(0.30, 0.52), 2)
        overdue_ar = round(ar * RNG.uniform(0.55, 0.82), 2)
        ap = round(exp * RNG.uniform(0.22, 0.36), 2)
        bank = round(ap * RNG.uniform(0.35, 0.78), 2)
        jitter = round(RNG.uniform(18.0, 32.0), 1)
        growth = round(RNG.uniform(3.0, 14.0), 1)
        conv = round(RNG.uniform(20.0, 33.0), 1)
        ontime = round(RNG.uniform(72.0, 88.0), 1)
        benford_risk = "Low"
        stockouts = RNG.randint(1, 2)
        flight_risks = RNG.randint(0, 2)
        bottlenecks = RNG.randint(0, 1)
    elif regime == "critical_runway":
        rev = round(RNG.uniform(120_000, 650_000), 2)
        exp = round(rev * RNG.uniform(1.18, 1.55), 2)
        ar = round(rev * RNG.uniform(0.18, 0.34), 2)
        overdue_ar = round(ar * RNG.uniform(0.45, 0.75), 2)
        ap = round(exp * RNG.uniform(0.20, 0.38), 2)
        monthly_burn = (exp - rev) / 12.0
        bank = round(monthly_burn * RNG.uniform(1.1, 2.7), 2)
        jitter = round(RNG.uniform(26.0, 48.0), 1)
        growth = round(RNG.uniform(-16.0, -2.0), 1)
        conv = round(RNG.uniform(9.0, 18.0), 1)
        ontime = round(RNG.uniform(60.0, 78.0), 1)
        benford_risk = RNG.choice(["Low", "Medium"])
        stockouts = RNG.randint(0, 2)
        flight_risks = RNG.randint(1, 4)
        bottlenecks = RNG.randint(0, 2)
    elif regime == "high_volatility":
        rev = round(RNG.uniform(220_000, 1_100_000), 2)
        exp = round(rev * RNG.uniform(0.84, 0.96), 2)
        ar = round(rev * RNG.uniform(0.16, 0.28), 2)
        overdue_ar = round(ar * RNG.uniform(0.25, 0.45), 2)
        ap = round(exp * RNG.uniform(0.14, 0.25), 2)
        bank = round(exp / 12 * RNG.uniform(1.8, 3.6), 2)
        jitter = round(RNG.uniform(38.0, 68.0), 1)
        growth = round(RNG.uniform(-4.5, 9.5), 1)
        conv = round(RNG.uniform(16.0, 28.0), 1)
        ontime = round(RNG.uniform(70.0, 86.0), 1)
        benford_risk = "Low"
        stockouts = RNG.randint(1, 3)
        flight_risks = RNG.randint(0, 2)
        bottlenecks = RNG.randint(1, 2)
    elif regime == "fraud_benford_alert":
        rev = round(RNG.uniform(300_000, 1_500_000), 2)
        exp = round(rev * RNG.uniform(0.78, 0.93), 2)
        ar = round(rev * RNG.uniform(0.15, 0.29), 2)
        overdue_ar = round(ar * RNG.uniform(0.30, 0.55), 2)
        ap = round(exp * RNG.uniform(0.14, 0.26), 2)
        bank = round(exp / 12 * RNG.uniform(2.2, 4.8), 2)
        jitter = round(RNG.uniform(17.0, 34.0), 1)
        growth = round(RNG.uniform(1.0, 12.0), 1)
        conv = round(RNG.uniform(18.0, 32.0), 1)
        ontime = round(RNG.uniform(75.0, 90.0), 1)
        benford_risk = RNG.choice(["Medium", "High"])
        stockouts = RNG.randint(0, 2)
        flight_risks = RNG.randint(0, 2)
        bottlenecks = RNG.randint(0, 1)
    elif regime == "stockout_supply_crunch":
        rev = round(RNG.uniform(260_000, 1_300_000), 2)
        exp = round(rev * RNG.uniform(0.75, 0.89), 2)
        ar = round(rev * RNG.uniform(0.12, 0.24), 2)
        overdue_ar = round(ar * RNG.uniform(0.20, 0.40), 2)
        ap = round(exp * RNG.uniform(0.16, 0.30), 2)
        bank = round(exp / 12 * RNG.uniform(2.0, 4.5), 2)
        jitter = round(RNG.uniform(18.0, 34.0), 1)
        growth = round(RNG.uniform(4.0, 18.0), 1)
        conv = round(RNG.uniform(22.0, 36.0), 1)
        ontime = round(RNG.uniform(65.0, 82.0), 1)
        benford_risk = "Low"
        stockouts = RNG.randint(3, 5)
        flight_risks = RNG.randint(0, 2)
        bottlenecks = RNG.randint(2, 4)
    elif regime == "delivery_talent_risk":
        rev = round(RNG.uniform(240_000, 950_000), 2)
        exp = round(rev * RNG.uniform(0.80, 0.94), 2)
        ar = round(rev * RNG.uniform(0.14, 0.26), 2)
        overdue_ar = round(ar * RNG.uniform(0.25, 0.50), 2)
        ap = round(exp * RNG.uniform(0.12, 0.22), 2)
        bank = round(exp / 12 * RNG.uniform(2.5, 5.0), 2)
        jitter = round(RNG.uniform(14.0, 28.0), 1)
        growth = round(RNG.uniform(0.0, 9.0), 1)
        conv = round(RNG.uniform(18.0, 30.0), 1)
        ontime = round(RNG.uniform(45.0, 68.0), 1)
        benford_risk = "Low"
        stockouts = RNG.randint(0, 1)
        flight_risks = RNG.randint(3, 7)
        bottlenecks = RNG.randint(0, 1)
    else:  # distressed_turnaround
        rev = round(RNG.uniform(150_000, 800_000), 2)
        exp = round(rev * RNG.uniform(1.06, 1.32), 2)
        ar = round(rev * RNG.uniform(0.24, 0.42), 2)
        overdue_ar = round(ar * RNG.uniform(0.55, 0.85), 2)
        ap = round(exp * RNG.uniform(0.24, 0.40), 2)
        bank = round(ap * RNG.uniform(0.25, 0.70), 2)
        jitter = round(RNG.uniform(32.0, 56.0), 1)
        growth = round(RNG.uniform(-22.0, -4.0), 1)
        conv = round(RNG.uniform(7.0, 16.0), 1)
        ontime = round(RNG.uniform(50.0, 72.0), 1)
        benford_risk = RNG.choice(["Medium", "High"])
        stockouts = RNG.randint(2, 4)
        flight_risks = RNG.randint(2, 5)
        bottlenecks = RNG.randint(1, 3)

    net_profit = round(rev - exp, 2)
    profit_margin = round((net_profit / rev) * 100, 1)
    current_ratio = round(bank / max(ap, 1.0), 2)
    avg_monthly_rev = rev / 12.0
    avg_monthly_exp = exp / 12.0
    monthly_burn = round(avg_monthly_exp - avg_monthly_rev, 2)
    if monthly_burn > 0:
        runway_num = round(bank / monthly_burn, 1)
        runway_str = f"{runway_num} months"
        runway_status = (
            "Critical" if runway_num < 3 else ("Warning" if runway_num < 6 else "Moderate")
        )
    else:
        runway_num = 999.0
        runway_str = "Unlimited (Profitable) months"
        runway_status = "Healthy"

    vol_level = (
        "High (Unstable)" if jitter > 35 else ("Medium (Variable)" if jitter > 15 else "Low (Stable)")
    )

    flagged_digit = RNG.choice([4, 5, 8, 9])
    expected_pct = {4: 9.7, 5: 7.9, 8: 5.1, 9: 4.6}[flagged_digit]
    observed_pct = round(expected_pct + RNG.uniform(16.0, 26.0), 1)
    benford_msg = (
        "Your invoice distribution matches expected natural patterns."
        if benford_risk == "Low"
        else f"Detected unnatural patterns in invoice amounts: leading digit {flagged_digit} appears {observed_pct}% vs expected {expected_pct}%."
    )

    uncat_count = RNG.choice([0, 0, RNG.randint(3, 14)])
    uncat_amount = round(uncat_count * RNG.uniform(350, 2400), 2) if uncat_count else 0.0

    total_leads = RNG.randint(45, 420)
    new_leads = RNG.randint(4, max(6, total_leads // 4))
    pipeline_val = round(rev * RNG.uniform(0.18, 0.65), 2)

    champions = RNG.randint(3, 24)
    loyal = RNG.randint(6, 40)
    new_potential = RNG.randint(2, 16)
    at_risk = RNG.randint(2, 18) if regime in {"profit_cash_trap", "distressed_turnaround", "critical_runway"} else RNG.randint(0, 6)
    cant_lose = RNG.randint(1, 7) if at_risk > 3 else RNG.randint(0, 2)
    hibernating = RNG.randint(3, 25)
    rfm_insight = (
        f"{at_risk} high-value customers are at risk (haven't bought recently). Contact them ASAP."
        if at_risk > 0
        else "Customer base looks healthy. Focus on upselling 'Loyal Customers'."
    )

    forecast_3m = round((rev / 12.0) * 3.0 * (1.0 + growth / 100.0), 2)

    risk_score = 0
    if net_profit < 0:
        risk_score += 30
    if overdue_ar > rev * 0.2:
        risk_score += 25
    if ap > bank:
        risk_score += 20
    if conv < 20:
        risk_score += 15
    if growth < -5:
        risk_score += 10
    risk_score = min(risk_score, 100)
    risk_level = "High" if risk_score >= 60 else ("Medium" if risk_score >= 30 else "Low")
    rev_per_emp = round(rev / headcount, 2)
    dso = round(ar / max(rev / 365.0, 1.0), 0)

    return {
        "regime": regime,
        "company": company,
        "industry": industry,
        "sym": sym,
        "date": f"2026-{RNG.randint(1,11):02d}-{RNG.randint(1,28):02d} {RNG.randint(8,19):02d}:15:00",
        "headcount": headcount,
        "rev": rev,
        "exp": exp,
        "net_profit": net_profit,
        "ar": ar,
        "overdue_ar": overdue_ar,
        "ap": ap,
        "bank": bank,
        "monthly_burn": monthly_burn,
        "runway_num": runway_num,
        "runway_str": runway_str,
        "runway_status": runway_status,
        "jitter": jitter,
        "vol_level": vol_level,
        "benford_risk": benford_risk,
        "benford_msg": benford_msg,
        "flagged_digit": flagged_digit,
        "observed_pct": observed_pct,
        "expected_pct": expected_pct,
        "uncat_count": uncat_count,
        "uncat_amount": uncat_amount,
        "total_leads": total_leads,
        "new_leads": new_leads,
        "pipeline_val": pipeline_val,
        "conv": conv,
        "champions": champions,
        "loyal": loyal,
        "new_potential": new_potential,
        "at_risk": at_risk,
        "cant_lose": cant_lose,
        "hibernating": hibernating,
        "rfm_insight": rfm_insight,
        "forecast_3m": forecast_3m,
        "growth": growth,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "stockouts": stockouts,
        "flight_risks": flight_risks,
        "bottlenecks": bottlenecks,
        "profit_margin": profit_margin,
        "current_ratio": current_ratio,
        "ontime": ontime,
        "rev_per_emp": rev_per_emp,
        "dso": int(dso),
    }


def format_controller_prompt(d: dict[str, Any], lang: str = "English") -> str:
    p = (
        f"You are an expert Business Analyst and Strategic Consultant. Analyze the following "
        f"comprehensive company data and provide strategic insights.\n\n"
        f"COMPANY: {d['company']} ({d['industry']})\n"
        f"ANALYSIS DATE: {d['date']}\n\n"
        f"=== FINANCIAL OVERVIEW ===\n"
        f"• Total Revenue: ${d['rev']:,.2f}\n"
        f"• Total Expenses: ${d['exp']:,.2f}\n"
        f"• Net Profit: ${d['net_profit']:,.2f}\n"
        f"• Outstanding Receivables: ${d['ar']:,.2f} (Overdue: ${d['overdue_ar']:,.2f})\n"
        f"• Outstanding Payables: ${d['ap']:,.2f}\n"
        f"• Bank Balance: ${d['bank']:,.2f}\n"
        f"• Cash Runway: {d['runway_str']} (Status: {d['runway_status']})\n"
        f"• Monthly Burn Rate: ${d['monthly_burn']:,.2f}\n"
        f"• Cash Flow Volatility (Jitter): {d['jitter']}% (Level: {d['vol_level']})\n"
        f"• Financial Forensics (Benford's Law): Risk Level {d['benford_risk']}. {d['benford_msg']}\n"
    )
    if d["uncat_count"] > 0:
        p += (
            f"• Expense Optimization: Found {d['uncat_count']} uncategorized items "
            f"totaling ${d['uncat_amount']:,.2f}.\n"
        )
    p += (
        f"\n=== SALES & CUSTOMER INTELLIGENCE ===\n"
        f"• Total Leads: {d['total_leads']} (New: {d['new_leads']})\n"
        f"• Pipeline Value: ${d['pipeline_val']:,.2f}\n"
        f"• Conversion Rate: {d['conv']}%\n"
        f"• Customer Segments (RFM):\n"
        f"  - Champion: {d['champions']} customers\n"
        f"  - Loyal Customer: {d['loyal']} customers\n"
        f"  - New Potential: {d['new_potential']} customers\n"
        f"  - At Risk: {d['at_risk']} customers\n"
        f"  - Cant Lose Them: {d['cant_lose']} customers\n"
        f"  - Hibernating: {d['hibernating']} customers\n"
        f"• RFM Insight: {d['rfm_insight']}\n"
        f"\n=== OPERATIONAL RISKS & FORECASTS ===\n"
        f"• Revenue Forecast (3mo): ${d['forecast_3m']:,.2f}\n"
        f"• Predicted Growth: {d['growth']}%\n"
        f"• Overall Risk Score: {d['risk_score']}/100 ({d['risk_level']})\n"
    )
    if d["stockouts"] > 0:
        p += f"• Inventory Risks: {d['stockouts']} items arriving at stockout levels soon.\n"
    if d["flight_risks"] > 0:
        p += f"• Employee Retention: {d['flight_risks']} employees flagged as flight risks.\n"
    if d["bottlenecks"] > 0:
        p += f"• Supply Chain: {d['bottlenecks']} bottleneck issues detected.\n"
    p += (
        f"\n=== KEY PERFORMANCE INDICATORS ===\n"
        f"• Profit Margin: {d['profit_margin']}%\n"
        f"• Current Ratio: {d['current_ratio']}\n"
        f"• On-Time Delivery: {d['ontime']}%\n"
        f"• Revenue Per Employee: ${d['rev_per_emp']:,.2f}\n"
        f"\n---\n\n"
        f"Based on this expanded data, provide a comprehensive strategic analysis.\n"
        f"IMPORTANT: Specifically address the Cash Runway, Fraud Risks (Benford), and "
        f"Customer Segmentation (RFM) in your insights if they show concerning values.\n"
        f"Provide:\n"
        f"1. **Executive Summary** (Holistic health check)\n"
        f"2. **Critical Alerts** (Immediate attention items)\n"
        f"3. **Strategic Opportunities** (Growth & Optimization)\n"
        f"4. **Risk Mitigation** (Financial, Operational, & Talent)\n"
        f"5. **30-60-90 Day Plan**\n"
        f"Use markdown. Be sharp, direct, and professional."
    )
    if lang == "Bangla":
        p += (
            "\n\nIMPORTANT: Write your ENTIRE response in Bangla. All headings, "
            "analysis, recommendations, and text must be in Bangla."
        )
    return p


def build_english_exec_response(d: dict[str, Any]) -> str:
    overdue_share = round((d["overdue_ar"] / max(d["ar"], 1.0)) * 100, 1)
    recover_50 = round(d["overdue_ar"] * 0.5, 2)
    pipeline_expected = round(d["pipeline_val"] * (d["conv"] / 100.0), 2)
    headcount_est = max(1, round(d["rev"] / max(d["rev_per_emp"], 1.0)))

    # Dynamic verdict
    if d["net_profit"] > 0 and d["current_ratio"] >= 1.2 and d["runway_status"] == "Healthy":
        health_desc = (
            f"{d['company']} is operating from a position of healthy profitability "
            f"(${d['net_profit']:,.2f} net profit; {d['profit_margin']}% margin) and strong short-term liquidity "
            f"(Current Ratio {d['current_ratio']}x, ${d['bank']:,.2f} cash vs. ${d['ap']:,.2f} payables)."
        )
    elif d["net_profit"] > 0 and d["current_ratio"] < 1.0:
        health_desc = (
            f"{d['company']} shows accounting profitability (${d['net_profit']:,.2f}, {d['profit_margin']}% margin) "
            f"but faces a **working-capital squeeze**: bank cash (${d['bank']:,.2f}) does not cover outstanding payables "
            f"(${d['ap']:,.2f}, Current Ratio {d['current_ratio']}x) because ${d['ar']:,.2f} is tied up in receivables "
            f"(~{d['dso']} DSO)."
        )
    else:
        health_desc = (
            f"{d['company']} is under acute financial pressure, posting a net loss of "
            f"${abs(d['net_profit']):,.2f} ({d['profit_margin']}% margin), {d['growth']}% growth trajectory, "
            f"and a {d['risk_level']} overall risk score ({d['risk_score']}/100)."
        )

    alerts = []
    if d["runway_status"] in {"Critical", "Warning"}:
        alerts.append(
            f"- **Cash Runway ({d['runway_status']} — {d['runway_str']}):** At a net monthly burn of "
            f"${d['monthly_burn']:,.2f}, ${d['bank']:,.2f} in bank balances provides narrow margin for error. "
            f"Immediate spend freeze on non-revenue items and accelerated collections are mandatory."
        )
    if d["ap"] > d["bank"]:
        gap = d["ap"] - d["bank"]
        alerts.append(
            f"- **Payables Coverage Gap (${gap:,.2f}):** Outstanding payables (${d['ap']:,.2f}) exceed cash on hand "
            f"(${d['bank']:,.2f}), pushing Current Ratio to {d['current_ratio']}x."
        )
    if overdue_share >= 35 or d["overdue_ar"] > d["rev"] * 0.12:
        alerts.append(
            f"- **Receivables Delinquency ({overdue_share}% Overdue):** ${d['overdue_ar']:,.2f} of ${d['ar']:,.2f} "
            f"total AR is past due. Collecting just 50% unlocks **${recover_50:,.2f}** in immediate liquidity."
        )
    if d["benford_risk"] in {"Medium", "High"}:
        alerts.append(
            f"- **Benford's Law Forensic Alert ({d['benford_risk']} Risk):** Invoices beginning with digit "
            f"**{d['flagged_digit']}** occur at **{d['observed_pct']}%** vs. Benford baseline **{d['expected_pct']}%**. "
            f"Audit invoices starting with {d['flagged_digit']} for threshold-splitting, round-number estimates, or duplicate entries."
        )
    if d["jitter"] > 35:
        alerts.append(
            f"- **Cash Flow Volatility ({d['jitter']}% Jitter — {d['vol_level']}):** High revenue dispersion strains "
            f"payroll and vendor commitments; maintain a minimum 3-month liquidity buffer."
        )
    if d["stockouts"] >= 2:
        alerts.append(
            f"- **Imminent Inventory Stockouts ({d['stockouts']} SKUs):** Replenishment orders must be triggered immediately "
            f"to avoid lost invoiced revenue."
        )
    if d["ontime"] < 75 or d["flight_risks"] >= 3:
        alerts.append(
            f"- **Delivery & Talent Strain:** On-Time Delivery sits at {d['ontime']}% with {d['flight_risks']} employees "
            f"flagged for retention risk across the {headcount_est}-person team."
        )
    if not alerts:
        alerts.append(
            f"- **No Critical Solvency Breaches:** Cash runway ({d['runway_status']}) and Benford forensics "
            f"({d['benford_risk']} risk) are within normal bounds; primary focus should be protecting the "
            f"{d['at_risk'] + d['cant_lose']} at-risk/must-keep RFM accounts and converting the {d['total_leads']} leads."
        )

    opps = [
        f"- **Pipeline Conversion Capture:** Closing active pipeline (${d['pipeline_val']:,.2f}) at your current "
        f"{d['conv']}% rate yields ~**${pipeline_expected:,.2f}**; lifting conversion by 5 percentage points adds "
        f"**${d['pipeline_val'] * 0.05:,.2f}** without extra marketing spend.",
        f"- **RFM Revenue Expansion & Retention:** Mobilize {d['champions']} Champions and {d['loyal']} Loyal accounts "
        f"for annual/bundled upsells while deploying executive outreach to {d['cant_lose']} 'Cant Lose Them' and "
        f"{d['at_risk']} 'At Risk' customers.",
    ]
    if d["uncat_count"] > 0:
        opps.append(
            f"- **Smart Expense & Tax Recovery:** Classifying the {d['uncat_count']} uncategorized bills "
            f"(${d['uncat_amount']:,.2f}) sharpens cost-center visibility and prevents missed tax deductions."
        )
    if d["hibernating"] > 5:
        opps.append(
            f"- **Hibernating Reactivation:** Target {d['hibernating']} hibernating accounts with a time-boxed "
            f"win-back offer tied to your highest-margin SKUs."
        )

    mitigations = [
        f"- **Financial & Working Capital:** Enforce automated dunning at +7/+15/+30 days overdue, offer 1.5–2% early-settlement "
        f"discounts on invoices >30 days old, and align vendor payment schedules with receivables inflows.",
        f"- **Controls & Forensics:** {'Require dual sign-off on all invoices/bills starting with digit ' + str(d['flagged_digit']) + ' and freeze manual round-sum overrides pending audit.' if d['benford_risk'] != 'Low' else 'Maintain monthly Benford leading-digit checks and quarterly chart-of-accounts expense reviews.'}",
        f"- **Operations & Talent:** {'Pre-position safety stock on the ' + str(d['stockouts']) + ' stockout-risk SKUs and qualify backup suppliers for the ' + str(d['bottlenecks']) + ' bottleneck vendors.' if d['stockouts'] + d['bottlenecks'] > 0 else 'Track project milestone slippage weekly to push On-Time Delivery above 90%.'} "
        f"{'Conduct stay-interviews and workload rebalancing for the ' + str(d['flight_risks']) + ' flight-risk staff.' if d['flight_risks'] > 0 else ''}",
    ]

    plan_30 = (
        f"Collect ≥40% of ${d['overdue_ar']:,.2f} overdue AR (${d['overdue_ar'] * 0.4:,.2f}), "
        + (f"audit digit-{d['flagged_digit']} invoices for Benford anomalies, " if d["benford_risk"] != "Low" else "")
        + (f"issue POs for {d['stockouts']} stockout-risk items, " if d["stockouts"] > 0 else "")
        + f"and contact all {d['cant_lose'] + d['at_risk']} At-Risk / Can't-Lose customers."
    )
    plan_60 = (
        f"Lift lead-to-deal and closing velocity on ${d['pipeline_val']:,.2f} active pipeline, "
        + (f"categorize all ${d['uncat_amount']:,.2f} uncategorized expenses, " if d["uncat_count"] > 0 else "")
        + f"renegotiate payment terms with top vendors to improve Current Ratio above 1.5x, and stabilize cash jitter below 20%."
    )
    plan_90 = (
        f"Hit 3-month revenue forecast (${d['forecast_3m']:,.2f}) or better, raise On-Time Delivery from {d['ontime']}% to ≥88%, "
        f"and formalize quarterly rolling cash-flow & RFM retention scorecards across Finance, Sales, Operations, and HR."
    )

    return (
        f"## 1. Executive Summary\n"
        f"{health_desc} Over the trailing window, revenue stands at **${d['rev']:,.2f}** against expenses of "
        f"**${d['exp']:,.2f}** (${d['rev_per_emp']:,.2f}/employee across ~{headcount_est} staff), while 3-month revenue is "
        f"projected at **${d['forecast_3m']:,.2f}** ({d['growth']}% growth trend).\n\n"
        f"## 2. Critical Alerts\n" + "\n".join(alerts) + "\n\n"
        f"## 3. Strategic Opportunities\n" + "\n".join(opps) + "\n\n"
        f"## 4. Risk Mitigation\n" + "\n".join(mitigations) + "\n\n"
        f"## 5. 30-60-90 Day Plan\n"
        f"- **Days 1–30 (Stabilize & Recover):** {plan_30}\n"
        f"- **Days 31–60 (Optimize & Convert):** {plan_60}\n"
        f"- **Days 61–90 (Scale & Institutionalize):** {plan_90}"
    )


def build_bangla_exec_response(d: dict[str, Any]) -> str:
    recover_50 = round(d["overdue_ar"] * 0.5, 2)
    pipeline_exp = round(d["pipeline_val"] * (d["conv"] / 100.0), 2)
    status_line = (
        f"কোম্পানিটি বর্তমানে **লাভজনক** অবস্থায় রয়েছে (নিট মুনাফা **${d['net_profit']:,.2f}**, প্রফিট মার্জিন **{d['profit_margin']}%**)"
        if d["net_profit"] > 0
        else f"কোম্পানিটি বর্তমানে **${abs(d['net_profit']):,.2f} নিট লোকসানে** (মার্জিন {d['profit_margin']}%) পরিচালিত হচ্ছে"
    )
    benford_bn = (
        f"বেনফোর্ডের সূত্র (Benford's Law) অনুযায়ী ইনভয়েস অঙ্কে **{d['benford_risk']} ঝুঁকি** শনাক্ত হয়েছে: "
        f"**{d['flagged_digit']}** অঙ্ক দিয়ে শুরু হওয়া ইনভয়েস **{d['observed_pct']}%** (প্রত্যাশিত {d['expected_pct']}%)। "
        f"ভুয়া বিল, স্প্লিট ইনভয়েস বা রাউন্ড-ফিগার এন্ট্রি যাচাই করতে অবিলম্বে অডিট করুন।"
        if d["benford_risk"] != "Low"
        else f"বেনফোর্ডের সূত্র অনুযায়ী আর্থিক লেনদেনের প্যাটার্ন **স্বাভাবিক (Low Risk)** রয়েছে।"
    )
    return (
        f"## ১. নির্বাহী সারসংক্ষেপ (Executive Summary)\n"
        f"**{d['company']}**-এর সামগ্রিক বিশ্লেষণে দেখা যাচ্ছে, মোট আয় **${d['rev']:,.2f}** এবং ব্যয় **${d['exp']:,.2f}**; {status_line}। "
        f"ব্যাংক ব্যালেন্স **${d['bank']:,.2f}**, যেখানে কারেন্ট রেশিও **{d['current_ratio']}x** এবং ঝুঁকি স্কোর **{d['risk_score']}/100 ({d['risk_level']})**। "
        f"আগামী ৩ মাসের প্রক্ষেপিত আয় **${d['forecast_3m']:,.2f}** (প্রবৃদ্ধি **{d['growth']}%**)।\n\n"
        f"## ২. জরুরি সতর্কবার্তা (Critical Alerts)\n"
        f"- **ক্যাশ রানওয়ে ও তারল্য:** বর্তমান অবস্থা **{d['runway_status']}** ({d['runway_str']}, মাসিক বার্ন ${d['monthly_burn']:,.2f})। "
        f"বকেয়া প্রাপ্য (Receivables) **${d['ar']:,.2f}**, যার মধ্যে **${d['overdue_ar']:,.2f}** মেয়াদোত্তীর্ণ। ৫০% বকেয়া আদায় করলে তাৎক্ষণিক **${recover_50:,.2f}** নগদ প্রবাহ বাড়বে।\n"
        f"- **আর্থিক ফরেনসিক (Benford's Law):** {benford_bn}\n"
        f"- **ক্যাশ ফ্লো অস্থিরতা (Jitter):** অস্থিরতা সূচক **{d['jitter']}% ({d['vol_level']})**।\n"
        + (f"- **ইনভেন্টরি ও সাপ্লাই চেইন:** {d['stockouts']}টি পণ্যে স্টক শেষ হওয়ার ঝুঁকি এবং {d['bottlenecks']}টি সরবরাহ চেইন জটিলতা রয়েছে।\n" if d["stockouts"] + d["bottlenecks"] > 0 else "")
        + f"\n## ৩. কৌশলগত সুযোগ (Strategic Opportunities)\n"
        f"- **সেলস পাইপলাইন রূপান্তর:** সক্রিয় পাইপলাইন **${d['pipeline_val']:,.2f}** (কনভার্সন রেট **{d['conv']}%**, প্রত্যাশিত আয় ~**${pipeline_exp:,.2f}**) এবং **{d['total_leads']}**টি লিড ফলো-আপ করে বিক্রয় বাড়ানো সম্ভব।\n"
        f"- **RFM গ্রাহক ধরে রাখা:** **{d['champions']}** জন চ্যাম্পিয়ন ও **{d['loyal']}** জন বিশ্বস্ত গ্রাহককে আপসেল করুন এবং ঝুঁকিতে থাকা **{d['at_risk'] + d['cant_lose']}** জন গুরুত্বপূর্ণ গ্রাহকের সাথে সরাসরি যোগাযোগ করুন।\n\n"
        f"## ৪. ঝুঁকি প্রশমন (Risk Mitigation)\n"
        f"- **অর্থ ও বকেয়া ব্যবস্থাপনা:** মেয়াদোত্তীর্ণ ইনভয়েসে ৭/১৫/৩০ দিনের স্বয়ংক্রিয় রিমাইন্ডার চালু করুন এবং প্রদেয় বিলের (Payables: ${d['ap']:,.2f}) সাথে নগদ আদায়ের সময়সূচি সমন্বয় করুন।\n"
        f"- **অপারেশন ও কর্মী ব্যবস্থাপনা:** অন-টাইম ডেলিভারি (**{d['ontime']}%**) বাড়াতে বিলম্বিত প্রজেক্টগুলো পুনর্মূল্যায়ন করুন"
        + (f" এবং ঝুঁকিতে থাকা **{d['flight_risks']}** জন কর্মীর সাথে রিটেনশন আলোচনা করুন।" if d["flight_risks"] > 0 else "।")
        + f"\n\n## ৫. ৩০-৬০-৯০ দিনের কর্মপরিকল্পনা\n"
        f"- **প্রথম ৩০ দিন:** মেয়াদোত্তীর্ণ বকেয়ার অন্তত ৪০% আদায় (${d['overdue_ar']*0.4:,.2f}), ঝুঁকিপূর্ণ গ্রাহকদের সাথে যোগাযোগ ও প্রয়োজনীয় অডিট সম্পন্ন করা।\n"
        f"- **৩১–৬০ দিন:** পাইপলাইন ডিল ক্লোজিং গতি বাড়ানো, অশ্রেণিবদ্ধ খরচ সমন্বয় এবং ভেন্ডর পেমেন্ট শর্ত পুনর্নির্ধারণ।\n"
        f"- **৬১–৯০ দিন:** ৩ মাসের আয় লক্ষ্যমাত্রা (**${d['forecast_3m']:,.2f}**) অর্জন এবং মাসিক ক্যাশ-ফ্লো ও RFM ড্যাশবোর্ড পর্যালোচনা স্থায়ী করা।"
    )


def gen_exec_examples(count: int = 200) -> list[dict[str, Any]]:
    rows = []
    for i in range(count):
        regime = REGIMES[i % len(REGIMES)]
        d = build_company_snapshot(regime)
        lang = "Bangla" if i % 7 == 0 else "English"
        prompt = format_controller_prompt(d, lang=lang)
        answer = (
            build_bangla_exec_response(d)
            if lang == "Bangla"
            else build_english_exec_response(d)
        )
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_EXEC},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer},
                ]
            }
        )
    return rows


def gen_chat_examples(count: int = 220) -> list[dict[str, Any]]:
    rows = []
    qa_scenarios = [
        "working_capital",
        "rfm_priority",
        "benford_audit",
        "cash_triage",
        "pipeline_bottleneck",
        "inventory_reorder",
        "hr_productivity",
        "bangla_summary",
    ]
    for i in range(count):
        regime = REGIMES[i % len(REGIMES)]
        d = build_company_snapshot(regime)
        scen = qa_scenarios[i % len(qa_scenarios)]
        ctx = format_controller_prompt(d, lang="Bangla" if scen == "bangla_summary" else "English").split("\n---\n")[0]

        if scen == "working_capital":
            q1 = (
                f"Our profit margin is {d['profit_margin']}%, yet Current Ratio is {d['current_ratio']}x "
                f"and overdue receivables are ${d['overdue_ar']:,.2f}. What is trapping our cash and how much liquidity can we unlock in 30 days?"
            )
            r50 = d["overdue_ar"] * 0.5
            r75 = d["overdue_ar"] * 0.75
            new_cr = round((d["bank"] + r50) / max(d["ap"], 1.0), 2)
            a1 = (
                f"Your liquidity squeeze is driven by **${d['ar']:,.2f} in Accounts Receivable** (~**{d['dso']} DSO**), "
                f"with **${d['overdue_ar']:,.2f}** already past due against **${d['bank']:,.2f}** in bank cash and **${d['ap']:,.2f}** in payables.\n\n"
                f"**30-Day Liquidity Recovery Impact:**\n"
                f"- Collecting **50%** of overdue AR unlocks **${r50:,.2f}**, lifting bank cash to **${d['bank'] + r50:,.2f}** and improving Current Ratio from **{d['current_ratio']}x → {new_cr}x**.\n"
                f"- Collecting **75%** unlocks **${r75:,.2f}**.\n\n"
                f"**Priority Actions:**\n"
                f"1. Segment overdue invoices >60 days for immediate phone/executive escalation.\n"
                f"2. Offer a 1.5% early-settlement credit on 15–45 day receivables.\n"
                f"3. Match vendor bill payments to confirmed collection milestones."
            )
            if i % 3 == 0:
                q2 = "Draft a concise 3-bullet action directive I can send to our Finance & AR Collector today."
                a2 = (
                    f"**Subject: 30-Day AR Collection Sprint — Target ${r50:,.2f} Cash Unlock**\n\n"
                    f"- **Top Overdue Accounts (>30 days):** Call every customer contributing to our ${d['overdue_ar']:,.2f} overdue balance by EOD tomorrow and lock written payment dates.\n"
                    f"- **Settlement Incentive:** Offer a 1.5% prompt-pay discount valid for 10 business days on invoices >$2,500.\n"
                    f"- **Weekly Cash Sync:** Report collected cash vs. our ${d['ap']:,.2f} payables queue every Monday at 9:00 AM until Current Ratio exceeds 1.25x."
                )
                msgs = [
                    {"role": "system", "content": SYSTEM_CHAT + "\n\n--- COMPANY CONTEXT ---\n" + ctx},
                    {"role": "user", "content": q1},
                    {"role": "assistant", "content": a1},
                    {"role": "user", "content": q2},
                    {"role": "assistant", "content": a2},
                ]
            else:
                msgs = [
                    {"role": "system", "content": SYSTEM_CHAT + "\n\n--- COMPANY CONTEXT ---\n" + ctx},
                    {"role": "user", "content": q1},
                    {"role": "assistant", "content": a1},
                ]

        elif scen == "rfm_priority":
            q1 = (
                f"Looking at our RFM breakdown ({d['champions']} Champions, {d['loyal']} Loyal, "
                f"{d['at_risk']} At Risk, {d['cant_lose']} Cant Lose Them, {d['hibernating']} Hibernating), "
                f"how should Sales allocate effort this month?"
            )
            a1 = (
                f"Allocate sales capacity using a **50 / 30 / 20 revenue-protection rule**:\n\n"
                f"1. **Protect Core Revenue (50% effort — {d['cant_lose'] + d['at_risk']} accounts):** Immediately assign account owners to the **{d['cant_lose']} 'Cant Lose Them'** and **{d['at_risk']} 'At Risk'** buyers. Retention is 5x cheaper than replacing lost volume.\n"
                f"2. **Expand Active Base (30% effort — {d['champions'] + d['loyal']} accounts):** Run bundle/annual-contract upsells across your **{d['champions']} Champions** and **{d['loyal']} Loyal** buyers to boost average order value.\n"
                f"3. **Automated Win-Back (20% effort — {d['hibernating']} accounts):** Place the **{d['hibernating']} Hibernating** accounts on an automated email/WhatsApp reactivation campaign rather than manual rep hours."
            )
            msgs = [
                {"role": "system", "content": SYSTEM_CHAT + "\n\n--- COMPANY CONTEXT ---\n" + ctx},
                {"role": "user", "content": q1},
                {"role": "assistant", "content": a1},
            ]

        elif scen == "benford_audit":
            digit = d["flagged_digit"]
            q1 = (
                f"Benford's Law risk is {d['benford_risk']} ({d['benford_msg']}). "
                f"What specific ERP audit checks should our controller run?"
            )
            a1 = (
                f"With **Benford Risk = {d['benford_risk']}**"
                + (
                    f" (leading digit **{digit}** at **{d['observed_pct']}%** vs. expected **{d['expected_pct']}%**)"
                    if d["benford_risk"] != "Low"
                    else ""
                )
                + ", execute this targeted forensic check in Softsasi ERP:\n\n"
                f"1. **Split-Invoice Detection:** Query `invoices` and `bills` grouped by `customer_id` / `vender_id` and `issue_date` within 48-hour windows whose combined sum crosses an approval limit (e.g., multiple ${digit},900 bills instead of one approval).\n"
                f"2. **Duplicate & Round-Number Audit:** Filter `invoice_products` and `bill_products` where line totals start with `{digit}` and end in `.00` or duplicate identical amounts within 14 days.\n"
                f"3. **Manual Override Review:** Cross-check `activity_logs` / `log_activities` for post-issue edits to `price`, `discount`, or `status`."
            )
            msgs = [
                {"role": "system", "content": SYSTEM_CHAT + "\n\n--- COMPANY CONTEXT ---\n" + ctx},
                {"role": "user", "content": q1},
                {"role": "assistant", "content": a1},
            ]

        elif scen == "cash_triage":
            q1 = "Give me a strict 14-day cash survival and payables prioritization plan based on our current numbers."
            gap = round(d["ap"] - d["bank"], 2)
            a1 = (
                f"**Cash Position Snapshot:** Bank **${d['bank']:,.2f}** | Payables **${d['ap']:,.2f}** "
                f"({'Shortfall $' + f'{gap:,.2f}' if gap > 0 else 'Surplus $' + f'{abs(gap):,.2f}'}) | Overdue AR **${d['overdue_ar']:,.2f}** | Runway **{d['runway_str']}**.\n\n"
                f"**Days 1–3 (Freeze & Visibility):**\n"
                f"- Freeze all non-essential discretionary spend and defer unapproved purchases.\n"
                f"- Build a 13-week rolling cash ledger matching daily inflows against payroll and critical suppliers.\n\n"
                f"**Days 4–9 (Accelerate Inflows):**\n"
                f"- Target the top 10 invoices driving **${d['overdue_ar']:,.2f}** overdue AR with daily collection calls and instant payment links.\n"
                f"- Require 30–50% upfront deposits on new pipeline deals (${d['pipeline_val']:,.2f} active).\n\n"
                f"**Days 10–14 (Restructure Outflows):**\n"
                f"- Tier payables into **Tier 1 (Payroll/Tax/Core Inventory)** and **Tier 2 (Negotiable vendors)**—request net-30/45 extensions on Tier 2."
            )
            msgs = [
                {"role": "system", "content": SYSTEM_CHAT + "\n\n--- COMPANY CONTEXT ---\n" + ctx},
                {"role": "user", "content": q1},
                {"role": "assistant", "content": a1},
            ]

        elif scen == "pipeline_bottleneck":
            exp_rev = round(d["pipeline_val"] * (d["conv"] / 100.0), 2)
            upside_5 = round(d["pipeline_val"] * 0.05, 2)
            q1 = (
                f"We have {d['total_leads']} total leads ({d['new_leads']} new this month), "
                f"${d['pipeline_val']:,.2f} in pipeline, and a {d['conv']}% conversion rate. Where is the highest-leverage revenue gain?"
            )
            a1 = (
                f"At **{d['conv']}%** conversion, your **${d['pipeline_val']:,.2f}** active pipeline represents "
                f"~**${exp_rev:,.2f}** in expected bookings.\n\n"
                f"- **Highest-Leverage Lever:** "
                + (
                    f"Conversion rate (**{d['conv']}%**) is sub-optimal (<20%). Improving stage qualification and quote turnaround by +5 percentage points yields **+${upside_5:,.2f}** immediately from existing deals."
                    if d["conv"] < 20
                    else f"Your closing conversion (**{d['conv']}%**) is solid; focus on converting the backlog among **{d['total_leads']}** leads into active `deals` and accelerating average days-to-close."
                )
                + f"\n- **Next Step:** Audit deals idle >14 days in mid-funnel stages and enforce next-action dates in CRM."
            )
            msgs = [
                {"role": "system", "content": SYSTEM_CHAT + "\n\n--- COMPANY CONTEXT ---\n" + ctx},
                {"role": "user", "content": q1},
                {"role": "assistant", "content": a1},
            ]

        elif scen == "inventory_reorder":
            q1 = (
                f"We have {d['stockouts']} stockout-risk SKUs and {d['bottlenecks']} supply-chain bottlenecks. "
                f"How should procurement balance stockout protection against cash preservation?"
            )
            a1 = (
                f"Use **ABC-Velocity Reordering** instead of blanket restocking:\n\n"
                f"1. **Prioritize High-Velocity Margin SKUs:** Fund POs first for the **{d['stockouts']} stockout-risk items** generating active invoice velocity (using 30-day demand + supplier lead-time safety buffer).\n"
                f"2. **De-risk Bottlenecks ({d['bottlenecks']} flagged):** Qualify secondary vendors for single-source, high-spend suppliers and split orders into smaller, higher-frequency batches so cash isn't locked in warehouse deadstock.\n"
                f"3. **Liquidating Slow Stock:** Run bundled promotions on slow-moving warehouse SKUs to convert idle inventory back into bank balance (currently **${d['bank']:,.2f}**)."
            )
            msgs = [
                {"role": "system", "content": SYSTEM_CHAT + "\n\n--- COMPANY CONTEXT ---\n" + ctx},
                {"role": "user", "content": q1},
                {"role": "assistant", "content": a1},
            ]

        elif scen == "hr_productivity":
            q1 = (
                f"Analyze our HR & Delivery efficiency: Revenue/Employee is ${d['rev_per_emp']:,.2f}, "
                f"On-Time Delivery is {d['ontime']}%, and {d['flight_risks']} employees are flagged for retention risk."
            )
            a1 = (
                f"**HR & Delivery Diagnostic:**\n"
                f"- **Revenue/Employee:** **${d['rev_per_emp']:,.2f}** "
                + ("(healthy productivity benchmark >$50k)." if d["rev_per_emp"] >= 50_000 else "(below $50k target; prioritize utilization and automation before adding headcount).")
                + f"\n- **Delivery Health:** **{d['ontime']}%** On-Time Delivery "
                + ("needs urgent milestone triage on overdue tasks." if d["ontime"] < 80 else "is tracking well.")
                + f"\n- **Retention Risk ({d['flight_risks']} flagged):** Conduct 1-on-1 stay interviews within 2 weeks, review compensation bands for key contributors, and redistribute overloaded project tasks before attrition disrupts client delivery."
            )
            msgs = [
                {"role": "system", "content": SYSTEM_CHAT + "\n\n--- COMPANY CONTEXT ---\n" + ctx},
                {"role": "user", "content": q1},
                {"role": "assistant", "content": a1},
            ]

        else:  # bangla_summary
            q1 = "আমাদের কোম্পানির বর্তমান আর্থিক স্বাস্থ্য, নগদ ঝুঁকি এবং আগামী ২ সপ্তাহের প্রধান করণীয় সংক্ষেপে বলুন।"
            a1 = (
                f"**{d['company']} — সংক্ষিপ্ত আর্থিক পর্যালোচনা:**\n\n"
                f"- **আয় বনাম ব্যয়:** মোট আয় **${d['rev']:,.2f}**, ব্যয় **${d['exp']:,.2f}**, নিট ফলাফল **${d['net_profit']:,.2f}** ({d['profit_margin']}% মার্জিন)।\n"
                f"- **নগদ ও তারল্য:** ব্যাংকে আছে **${d['bank']:,.2f}**, কিন্তু মেয়াদোত্তীর্ণ পাওনা **${d['overdue_ar']:,.2f}** এবং পরিশোধযোগ্য বিল **${d['ap']:,.2f}** (রানওয়ে: {d['runway_status']})।\n\n"
                f"**আগামী ২ সপ্তাহের ৩টি প্রধান করণীয়:**\n"
                f"১. **বকেয়া আদায় অভিযান:** মেয়াদোত্তীর্ণ **${d['overdue_ar']:,.2f}** থেকে অন্তত ৪০–৫০% দ্রুত সংগ্রহ করুন।\n"
                f"২. **ঝুঁকিপূর্ণ গ্রাহক রক্ষা:** RFM অনুযায়ী **{d['at_risk'] + d['cant_lose']}** জন গুরুত্বপূর্ণ গ্রাহকের সাথে সরাসরি যোগাযোগ করুন।\n"
                f"৩. **পাইপলাইন ও নিয়ন্ত্রণ:** **${d['pipeline_val']:,.2f}** সেলস পাইপলাইনে ফলো-আপ জোরদার করুন"
                + (f" এবং বেনফোর্ড অডিট ({d['benford_risk']} ঝুঁকি) সম্পন্ন করুন।" if d["benford_risk"] != "Low" else "।")
            )
            msgs = [
                {"role": "system", "content": SYSTEM_CHAT + "\n\n--- COMPANY CONTEXT ---\n" + ctx},
                {"role": "user", "content": q1},
                {"role": "assistant", "content": a1},
            ]

        rows.append({"messages": msgs})
    return rows


SQL_TEMPLATES = [
    (
        "Write a MySQL query on the Softsasi Laravel ERP schema to list the top 10 customers by unpaid overdue invoice balance for tenant `created_by = ?`, including overdue invoice count and oldest due date.",
        """```sql
SELECT
    c.id AS customer_id,
    c.name AS customer_name,
    c.email,
    COUNT(DISTINCT i.id) AS overdue_invoice_count,
    MIN(i.due_date) AS oldest_due_date,
    ROUND(
        SUM(ip_totals.invoice_total) - COALESCE(SUM(pay_totals.paid_amount), 0),
        2
    ) AS overdue_balance
FROM invoices i
JOIN customers c
    ON c.id = i.customer_id
JOIN (
    SELECT
        invoice_id,
        SUM((price * quantity) - COALESCE(discount, 0)) AS invoice_total
    FROM invoice_products
    GROUP BY invoice_id
) ip_totals
    ON ip_totals.invoice_id = i.id
LEFT JOIN (
    SELECT
        invoice_id,
        SUM(amount) AS paid_amount
    FROM invoice_payments
    GROUP BY invoice_id
) pay_totals
    ON pay_totals.invoice_id = i.id
WHERE i.created_by = ?
  AND i.status NOT IN (0, 4)
  AND i.due_date < CURDATE()
GROUP BY c.id, c.name, c.email
HAVING overdue_balance > 0
ORDER BY overdue_balance DESC
LIMIT 10;
```"""
    ),
    (
        "Generate a MySQL query to calculate invoice aging buckets (Current, 1-30, 31-60, 61-90, >90 days overdue) for open invoices in Softsasi ERP for `created_by = ?`.",
        """```sql
SELECT
    CASE
        WHEN i.due_date >= CURDATE() THEN 'Current'
        WHEN DATEDIFF(CURDATE(), i.due_date) BETWEEN 1 AND 30 THEN '1-30 Days'
        WHEN DATEDIFF(CURDATE(), i.due_date) BETWEEN 31 AND 60 THEN '31-60 Days'
        WHEN DATEDIFF(CURDATE(), i.due_date) BETWEEN 61 AND 90 THEN '61-90 Days'
        ELSE 'Over 90 Days'
    END AS aging_bucket,
    COUNT(*) AS invoice_count,
    ROUND(SUM(GREATEST(ip_tot.gross_total - COALESCE(pay_tot.paid, 0), 0)), 2) AS outstanding_amount
FROM invoices i
JOIN (
    SELECT invoice_id, SUM((price * quantity) - COALESCE(discount, 0)) AS gross_total
    FROM invoice_products
    GROUP BY invoice_id
) ip_tot ON ip_tot.invoice_id = i.id
LEFT JOIN (
    SELECT invoice_id, SUM(amount) AS paid
    FROM invoice_payments
    GROUP BY invoice_id
) pay_tot ON pay_tot.invoice_id = i.id
WHERE i.created_by = ?
  AND i.status NOT IN (0, 4)
GROUP BY aging_bucket
ORDER BY FIELD(aging_bucket, 'Current', '1-30 Days', '31-60 Days', '61-90 Days', 'Over 90 Days');
```"""
    ),
    (
        "Write a MySQL query to compute monthly Revenue vs. Paid Bills (Cash Expenses) over the last 12 months for `created_by = ?` in Softsasi ERP.",
        """```sql
WITH months AS (
    SELECT DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL n MONTH), '%Y-%m') AS ym
    FROM (SELECT 0 n UNION ALL SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3
          UNION ALL SELECT 4 UNION ALL SELECT 5 UNION ALL SELECT 6 UNION ALL SELECT 7
          UNION ALL SELECT 8 UNION ALL SELECT 9 UNION ALL SELECT 10 UNION ALL SELECT 11) nums
),
rev AS (
    SELECT DATE_FORMAT(i.issue_date, '%Y-%m') AS ym,
           SUM((ip.price * ip.quantity) - COALESCE(ip.discount, 0)) AS revenue
    FROM invoices i
    JOIN invoice_products ip ON ip.invoice_id = i.id
    WHERE i.created_by = ? AND i.status = 4
      AND i.issue_date >= DATE_SUB(CURDATE(), INTERVAL 12 MONTH)
    GROUP BY ym
),
exp AS (
    SELECT DATE_FORMAT(b.bill_date, '%Y-%m') AS ym,
           SUM((bp.price * bp.quantity) - COALESCE(bp.discount, 0)) AS expenses
    FROM bills b
    JOIN bill_products bp ON bp.bill_id = b.id
    WHERE b.created_by = ? AND b.status = 4
      AND b.bill_date >= DATE_SUB(CURDATE(), INTERVAL 12 MONTH)
    GROUP BY ym
)
SELECT m.ym AS month,
       ROUND(COALESCE(r.revenue, 0), 2) AS revenue,
       ROUND(COALESCE(e.expenses, 0), 2) AS expenses,
       ROUND(COALESCE(r.revenue, 0) - COALESCE(e.expenses, 0), 2) AS net_cash_margin
FROM months m
LEFT JOIN rev r ON r.ym = m.ym
LEFT JOIN exp e ON e.ym = m.ym
ORDER BY m.ym ASC;
```"""
    ),
    (
        "Write a MySQL query to compute Benford's Law first-digit observed percentages vs. expected Benford probabilities across all non-draft invoices for `created_by = ?`.",
        """```sql
WITH inv_totals AS (
    SELECT i.id,
           SUM((ip.price * ip.quantity) - COALESCE(ip.discount, 0)) AS total_amount
    FROM invoices i
    JOIN invoice_products ip ON ip.invoice_id = i.id
    WHERE i.created_by = ? AND i.status != 0
    GROUP BY i.id
    HAVING total_amount >= 1
),
digits AS (
    SELECT CAST(LEFT(REPLACE(CAST(FLOOR(total_amount) AS CHAR), '0', ''), 1) AS UNSIGNED) AS first_digit
    FROM inv_totals
),
counts AS (
    SELECT first_digit, COUNT(*) AS cnt, SUM(COUNT(*)) OVER () AS total_cnt
    FROM digits
    WHERE first_digit BETWEEN 1 AND 9
    GROUP BY first_digit
)
SELECT c.first_digit,
       c.cnt AS invoice_count,
       ROUND(c.cnt * 100.0 / c.total_cnt, 1) AS observed_pct,
       ROUND(LOG10(1 + 1.0 / c.first_digit) * 100.0, 1) AS expected_benford_pct,
       ROUND(ABS((c.cnt * 100.0 / c.total_cnt) - (LOG10(1 + 1.0 / c.first_digit) * 100.0)), 1) AS abs_deviation_pct
FROM counts c
ORDER BY c.first_digit;
```"""
    ),
    (
        "Write a MySQL query to rank the top 15 products/services by gross profit and margin percentage using `invoices`, `invoice_products`, and `product_services` for `created_by = ?`.",
        """```sql
SELECT
    ps.id AS product_id,
    ps.sku,
    ps.name AS product_name,
    ps.type,
    SUM(ip.quantity) AS units_sold,
    ROUND(SUM((ip.price * ip.quantity) - COALESCE(ip.discount, 0)), 2) AS total_revenue,
    ROUND(SUM(ps.purchase_price * ip.quantity), 2) AS estimated_cogs,
    ROUND(SUM((ip.price * ip.quantity) - COALESCE(ip.discount, 0) - (ps.purchase_price * ip.quantity)), 2) AS gross_profit,
    ROUND(
        CASE WHEN SUM((ip.price * ip.quantity) - COALESCE(ip.discount, 0)) > 0
             THEN (SUM((ip.price * ip.quantity) - COALESCE(ip.discount, 0) - (ps.purchase_price * ip.quantity))
                   / SUM((ip.price * ip.quantity) - COALESCE(ip.discount, 0))) * 100
             ELSE 0 END,
        1
    ) AS gross_margin_pct
FROM invoice_products ip
JOIN invoices i ON i.id = ip.invoice_id
JOIN product_services ps ON ps.id = ip.product_id
WHERE i.created_by = ?
  AND i.status = 4
GROUP BY ps.id, ps.sku, ps.name, ps.type
ORDER BY gross_profit DESC
LIMIT 15;
```"""
    ),
    (
        "Write a MySQL query to identify inventory items at risk of stockout within 30 days based on trailing 90-day paid invoice and POS sales velocity for `created_by = ?`.",
        """```sql
WITH inv_sales AS (
    SELECT ip.product_id, SUM(ip.quantity) AS qty_90d
    FROM invoice_products ip
    JOIN invoices i ON i.id = ip.invoice_id
    WHERE i.created_by = ? AND i.status = 4
      AND i.issue_date >= DATE_SUB(CURDATE(), INTERVAL 90 DAY)
    GROUP BY ip.product_id
),
pos_sales AS (
    SELECT pp.product_id, SUM(pp.quantity) AS qty_90d
    FROM pos_products pp
    JOIN pos p ON p.id = pp.pos_id
    WHERE p.created_by = ?
      AND p.pos_date >= DATE_SUB(CURDATE(), INTERVAL 90 DAY)
    GROUP BY pp.product_id
),
warehouse_stock AS (
    SELECT product_id, SUM(quantity) AS wh_qty
    FROM warehouse_products
    WHERE created_by = ?
    GROUP BY product_id
)
SELECT
    ps.id,
    ps.sku,
    ps.name,
    COALESCE(ws.wh_qty, ps.quantity, 0) AS current_stock,
    ROUND((COALESCE(iv.qty_90d, 0) + COALESCE(pv.qty_90d, 0)) / 90.0, 2) AS daily_velocity,
    ROUND(
        COALESCE(ws.wh_qty, ps.quantity, 0) / NULLIF((COALESCE(iv.qty_90d, 0) + COALESCE(pv.qty_90d, 0)) / 90.0, 0),
        1
    ) AS estimated_days_left,
    CEIL(((COALESCE(iv.qty_90d, 0) + COALESCE(pv.qty_90d, 0)) / 90.0 * 30) - COALESCE(ws.wh_qty, ps.quantity, 0)) AS recommended_30d_reorder
FROM product_services ps
LEFT JOIN inv_sales iv ON iv.product_id = ps.id
LEFT JOIN pos_sales pv ON pv.product_id = ps.id
LEFT JOIN warehouse_stock ws ON ws.product_id = ps.id
WHERE ps.created_by = ?
  AND ps.type = 'product'
  AND (COALESCE(iv.qty_90d, 0) + COALESCE(pv.qty_90d, 0)) > 0
HAVING estimated_days_left < 30
ORDER BY estimated_days_left ASC;
```"""
    ),
    (
        "Write a MySQL query to calculate CRM deal funnel conversion rate, win value, loss rate, and average days to close per pipeline and stage for `created_by = ?`.",
        """```sql
SELECT
    p.name AS pipeline_name,
    s.name AS stage_name,
    COUNT(d.id) AS total_deals,
    SUM(CASE WHEN d.status = 'Won' THEN 1 ELSE 0 END) AS won_deals,
    SUM(CASE WHEN d.status = 'Loss' THEN 1 ELSE 0 END) AS lost_deals,
    SUM(CASE WHEN d.status = 'Active' THEN 1 ELSE 0 END) AS active_deals,
    ROUND(SUM(CASE WHEN d.status = 'Active' THEN d.price ELSE 0 END), 2) AS active_pipeline_value,
    ROUND(SUM(CASE WHEN d.status = 'Won' THEN d.price ELSE 0 END), 2) AS won_value,
    ROUND(
        AVG(CASE WHEN d.status = 'Won' THEN DATEDIFF(d.updated_at, d.created_at) END),
        1
    ) AS avg_days_to_win
FROM deals d
LEFT JOIN pipelines p ON p.id = d.pipeline_id
LEFT JOIN stages s ON s.id = d.stage_id
WHERE d.created_by = ?
GROUP BY p.id, p.name, s.id, s.name, s.`order`
ORDER BY p.name, s.`order`;
```"""
    ),
    (
        "Write a MySQL query to evaluate vendor spend concentration and dependency risk across paid bills for `created_by = ?`.",
        """```sql
WITH vendor_spend AS (
    SELECT
        v.id AS vendor_id,
        v.name AS vendor_name,
        COUNT(DISTINCT b.id) AS bill_count,
        ROUND(SUM((bp.price * bp.quantity) - COALESCE(bp.discount, 0)), 2) AS total_spend
    FROM bills b
    JOIN venders v ON v.id = b.vender_id
    JOIN bill_products bp ON bp.bill_id = b.id
    WHERE b.created_by = ? AND b.status = 4
    GROUP BY v.id, v.name
)
SELECT
    vendor_id,
    vendor_name,
    bill_count,
    total_spend,
    ROUND(total_spend * 100.0 / NULLIF(SUM(total_spend) OVER (), 0), 1) AS spend_share_pct,
    CASE
        WHEN (total_spend * 100.0 / NULLIF(SUM(total_spend) OVER (), 0)) > 50 THEN 'High'
        WHEN (total_spend * 100.0 / NULLIF(SUM(total_spend) OVER (), 0)) > 30 THEN 'Medium'
        ELSE 'Low'
    END AS dependency_risk
FROM vendor_spend
ORDER BY total_spend DESC;
```"""
    ),
    (
        "Write a MySQL query to analyze project budget utilization, recorded `project_expenses`, and overdue task ratio per project for `created_by = ?`.",
        """```sql
SELECT
    pr.id AS project_id,
    pr.project_name,
    pr.status,
    pr.budget,
    ROUND(COALESCE(pe.spent, 0), 2) AS total_expenses,
    ROUND(pr.budget - COALESCE(pe.spent, 0), 2) AS remaining_budget,
    COUNT(pt.id) AS total_tasks,
    SUM(CASE WHEN pt.is_complete = 1 THEN 1 ELSE 0 END) AS completed_tasks,
    SUM(CASE WHEN pt.is_complete = 0 AND pt.end_date < CURDATE() THEN 1 ELSE 0 END) AS overdue_tasks
FROM projects pr
LEFT JOIN (
    SELECT project_id, SUM(amount) AS spent
    FROM project_expenses
    GROUP BY project_id
) pe ON pe.project_id = pr.id
LEFT JOIN project_tasks pt ON pt.project_id = pr.id
WHERE pr.created_by = ?
GROUP BY pr.id, pr.project_name, pr.status, pr.budget, pe.spent
ORDER BY overdue_tasks DESC, remaining_budget ASC;
```"""
    ),
    (
        "Write a MySQL query to summarize HR department headcount, monthly payroll cost (`pay_slips`), and late/overtime attendance metrics for a given `salary_month` (e.g. `'2026-10'`) and `created_by = ?`.",
        """```sql
SELECT
    d.id AS department_id,
    d.name AS department_name,
    COUNT(DISTINCT e.id) AS active_employees,
    ROUND(COALESCE(SUM(ps.net_payble), 0), 2) AS total_net_payroll,
    ROUND(COALESCE(AVG(ps.net_payble), 0), 2) AS avg_net_salary,
    COUNT(DISTINCT CASE WHEN ae.late > '00:00:00' THEN ae.id END) AS late_checkins,
    COUNT(DISTINCT CASE WHEN ae.overtime > '00:00:00' THEN ae.id END) AS overtime_entries
FROM departments d
JOIN employees e ON e.department_id = d.id AND e.is_active = 1
LEFT JOIN pay_slips ps
    ON ps.employee_id = e.id AND ps.salary_month = ?
LEFT JOIN attendance_employees ae
    ON ae.employee_id = e.id AND DATE_FORMAT(ae.date, '%Y-%m') = ?
WHERE d.created_by = ?
GROUP BY d.id, d.name
ORDER BY total_net_payroll DESC;
```"""
    ),
    (
        "Write a PostgreSQL query for the `next-erp` Prisma database (`Project`, `ProjectTask`, `User`) to rank projects by completion rate, overdue tasks, and budget exposure.",
        """```sql
SELECT
    p.id,
    p.name AS project_name,
    p.status,
    p.budget,
    u.name AS owner_name,
    COUNT(t.id) AS total_tasks,
    COUNT(t.id) FILTER (WHERE t.status = 'Completed') AS completed_tasks,
    COUNT(t.id) FILTER (WHERE t.status <> 'Completed' AND t."dueDate" < NOW()) AS overdue_tasks,
    ROUND(
        CASE WHEN COUNT(t.id) > 0
             THEN (COUNT(t.id) FILTER (WHERE t.status = 'Completed'))::numeric * 100.0 / COUNT(t.id)
             ELSE 0 END,
        1
    ) AS completion_pct
FROM "Project" p
JOIN "User" u ON u.id = p."createdById"
LEFT JOIN "ProjectTask" t ON t."projectId" = p.id
GROUP BY p.id, p.name, p.status, p.budget, u.name
ORDER BY overdue_tasks DESC, completion_pct ASC;
```"""
    ),
    (
        "Write a TypeScript Prisma query for `next-erp` (`Customer`, `Vendor`, `ProjectTask`) to fetch top customer receivables balances, top vendor payables, and high-priority overdue tasks for an executive BI API route.",
        """```typescript
import { prisma } from "@/lib/db";

export async function getErpAnalyticsSnapshot() {
  const now = new Date();
  const [topCustomers, topVendors, overdueHighTasks, projectSummary] = await Promise.all([
    prisma.customer.findMany({
      where: { balance: { gt: 0 } },
      orderBy: { balance: "desc" },
      take: 10,
      select: { id: true, name: true, email: true, balance: true },
    }),
    prisma.vendor.findMany({
      where: { balance: { gt: 0 } },
      orderBy: { balance: "desc" },
      take: 10,
      select: { id: true, name: true, email: true, balance: true },
    }),
    prisma.projectTask.findMany({
      where: {
        priority: "High",
        status: { not: "Completed" },
        dueDate: { lt: now },
      },
      include: {
        project: { select: { id: true, name: true } },
        assignee: { select: { id: true, name: true } },
      },
      orderBy: { dueDate: "asc" },
    }),
    prisma.project.groupBy({
      by: ["status"],
      _count: { id: true },
      _sum: { budget: true },
    }),
  ]);

  return { topCustomers, topVendors, overdueHighTasks, projectSummary };
}
```"""
    ),
    (
        "Write a MySQL query to calculate multi-warehouse inventory valuation (selling value, cost value, and potential gross profit) per warehouse in Softsasi ERP for `created_by = ?`.",
        """```sql
SELECT
    w.id AS warehouse_id,
    w.name AS warehouse_name,
    w.city,
    COUNT(DISTINCT wp.product_id) AS sku_count,
    COALESCE(SUM(wp.quantity), 0) AS total_units,
    ROUND(COALESCE(SUM(wp.quantity * ps.purchase_price), 0), 2) AS cost_valuation,
    ROUND(COALESCE(SUM(wp.quantity * ps.sale_price), 0), 2) AS retail_valuation,
    ROUND(COALESCE(SUM(wp.quantity * (ps.sale_price - ps.purchase_price)), 0), 2) AS potential_gross_margin
FROM warehouses w
LEFT JOIN warehouse_products wp ON wp.warehouse_id = w.id AND wp.created_by = w.created_by
LEFT JOIN product_services ps ON ps.id = wp.product_id
WHERE w.created_by = ?
GROUP BY w.id, w.name, w.city
ORDER BY cost_valuation DESC;
```"""
    ),
    (
        "Write a MySQL query to analyze POS revenue by warehouse and date over the last 30 days using `pos`, `pos_products`, and `warehouses` for `created_by = ?`.",
        """```sql
SELECT
    p.pos_date,
    w.name AS warehouse_name,
    COUNT(DISTINCT p.id) AS pos_orders,
    SUM(pp.quantity) AS items_sold,
    ROUND(SUM((pp.price * pp.quantity) - COALESCE(pp.discount, 0)), 2) AS pos_gross_sales
FROM pos p
JOIN pos_products pp ON pp.pos_id = p.id
LEFT JOIN warehouses w ON w.id = p.warehouse_id
WHERE p.created_by = ?
  AND p.pos_date >= DATE_SUB(CURDATE(), INTERVAL 30 DAY)
GROUP BY p.pos_date, w.name
ORDER BY p.pos_date DESC, pos_gross_sales DESC;
```"""
    ),
    (
        "Write a MySQL query to compute lead-to-deal conversion and pipeline value attribution by lead source (`leads.sources`, `deals.sources`) for `created_by = ?`.",
        """```sql
WITH lead_src AS (
    SELECT COALESCE(NULLIF(sources, ''), 'Unknown') AS source_id,
           COUNT(*) AS total_leads,
           SUM(CASE WHEN is_converted = 1 THEN 1 ELSE 0 END) AS converted_leads
    FROM leads
    WHERE created_by = ?
    GROUP BY source_id
),
deal_src AS (
    SELECT COALESCE(NULLIF(sources, ''), 'Unknown') AS source_id,
           COUNT(*) AS total_deals,
           SUM(CASE WHEN status = 'Won' THEN 1 ELSE 0 END) AS won_deals,
           ROUND(SUM(CASE WHEN status = 'Won' THEN price ELSE 0 END), 2) AS won_revenue,
           ROUND(SUM(CASE WHEN status = 'Active' THEN price ELSE 0 END), 2) AS active_pipeline
    FROM deals
    WHERE created_by = ?
    GROUP BY source_id
)
SELECT
    COALESCE(l.source_id, d.source_id) AS source_key,
    COALESCE(l.total_leads, 0) AS total_leads,
    COALESCE(l.converted_leads, 0) AS converted_leads,
    COALESCE(d.won_deals, 0) AS won_deals,
    COALESCE(d.won_revenue, 0) AS won_revenue,
    COALESCE(d.active_pipeline, 0) AS active_pipeline,
    ROUND(COALESCE(d.won_deals, 0) * 100.0 / NULLIF(COALESCE(l.total_leads, 0), 0), 1) AS lead_to_win_pct
FROM lead_src l
LEFT JOIN deal_src d ON d.source_id = l.source_id
ORDER BY won_revenue DESC, total_leads DESC;
```"""
    ),
    (
        "Write a MySQL query to summarize current liquidity across `bank_accounts` alongside trailing 90-day direct `revenues` and `invoice_payments` inflows for `created_by = ?`.",
        """```sql
SELECT
    ba.id AS bank_account_id,
    ba.bank_name,
    ba.holder_name,
    ROUND(ba.opening_balance, 2) AS recorded_balance,
    ROUND(COALESCE(ip.inv_inflow, 0), 2) AS invoice_inflows_90d,
    ROUND(COALESCE(r.rev_inflow, 0), 2) AS direct_revenues_90d,
    ROUND(COALESCE(bp.bill_outflow, 0), 2) AS bill_outflows_90d,
    ROUND(COALESCE(ip.inv_inflow, 0) + COALESCE(r.rev_inflow, 0) - COALESCE(bp.bill_outflow, 0), 2) AS net_90d_cashflow
FROM bank_accounts ba
LEFT JOIN (
    SELECT account_id, SUM(amount) AS inv_inflow
    FROM invoice_payments
    WHERE date >= DATE_SUB(CURDATE(), INTERVAL 90 DAY)
    GROUP BY account_id
) ip ON ip.account_id = ba.id
LEFT JOIN (
    SELECT account_id, SUM(amount) AS rev_inflow
    FROM revenues
    WHERE created_by = ? AND date >= DATE_SUB(CURDATE(), INTERVAL 90 DAY)
    GROUP BY account_id
) r ON r.account_id = ba.id
LEFT JOIN (
    SELECT account_id, SUM(amount) AS bill_outflow
    FROM bill_payments
    WHERE date >= DATE_SUB(CURDATE(), INTERVAL 90 DAY)
    GROUP BY account_id
) bp ON bp.account_id = ba.id
WHERE ba.created_by = ?
ORDER BY ba.opening_balance DESC;
```"""
    ),
    (
        "Write a MySQL query to detect potential split-bill / Benford anomalies where the same vendor (`vender_id`) has multiple bills within a 3-day window just below a $5,000 approval threshold for `created_by = ?`.",
        """```sql
WITH bill_totals AS (
    SELECT
        b.id,
        b.bill_id,
        b.vender_id,
        b.bill_date,
        ROUND(SUM((bp.price * bp.quantity) - COALESCE(bp.discount, 0)), 2) AS total_amount
    FROM bills b
    JOIN bill_products bp ON bp.bill_id = b.id
    WHERE b.created_by = ? AND b.status != 0
    GROUP BY b.id, b.bill_id, b.vender_id, b.bill_date
)
SELECT
    v.name AS vendor_name,
    a.bill_id AS bill_1,
    b.bill_id AS bill_2,
    a.bill_date AS date_1,
    b.bill_date AS date_2,
    a.total_amount AS amount_1,
    b.total_amount AS amount_2,
    ROUND(a.total_amount + b.total_amount, 2) AS combined_amount
FROM bill_totals a
JOIN bill_totals b
    ON a.vender_id = b.vender_id
   AND a.id < b.id
   AND ABS(DATEDIFF(b.bill_date, a.bill_date)) <= 3
JOIN venders v ON v.id = a.vender_id
WHERE a.total_amount < 5000
  AND b.total_amount < 5000
  AND (a.total_amount + b.total_amount) >= 5000
ORDER BY combined_amount DESC;
```"""
    ),
]


def gen_sql_examples(count: int = 160) -> list[dict[str, Any]]:
    rows = []
    prompt_variants = [
        "{base}",
        "As an ERP data engineer, {base_lower}",
        "For the Softsasi ERP analytics dashboard: {base}",
        "Provide a clean, production-safe query for this requirement — {base_lower}",
    ]
    for i in range(count):
        q_raw, ans = SQL_TEMPLATES[i % len(SQL_TEMPLATES)]
        tmpl = prompt_variants[(i // len(SQL_TEMPLATES)) % len(prompt_variants)]
        q = tmpl.format(base=q_raw, base_lower=q_raw[0].lower() + q_raw[1:])
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_SQL},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": ans},
                ]
            }
        )
    return rows


EXPENSE_SAMPLES = [
    ("AWS Cloud Hosting - Oct 2026", "Amazon Web Services", "Cloud Infrastructure & Hosting", True, "Normal"),
    ("Meta Ads Campaign Q4", "Meta Platforms", "Marketing & Advertising", True, "Normal"),
    ("Office Diesel Generator Fuel", "Padma Filling Station", "Utilities & Fuel", True, "Normal"),
    ("Bulk Cotton Fabric 4200 Yards", "Narayanganj Textiles", "Raw Materials & COGS", True, "Normal"),
    ("Courier & Last-Mile Delivery", "Steadfast Logistics", "Shipping & Logistics", True, "Normal"),
    ("Cash Misc Round Advance #99", "Unknown Cash Vendor", "Unclassified / Petty Cash Audit", False, "Review: Round-sum cash payout without vendor tax ID"),
    ("Duplicate Consulting Retainer", "Apex Advisory", "Professional Services", True, "Review: Duplicate amount billed within 7 days"),
    ("Staff Lunch & Team Offsite", "Dhaka Catering Co.", "Employee Welfare & Meals", True, "Normal"),
    ("ERP SaaS Annual License", "Softsasi Tech", "Software Subscriptions", True, "Normal"),
    ("Warehouse Forklift Repair", "Bengal Machinery", "Equipment Maintenance", True, "Normal"),
]


def gen_json_examples(count: int = 120) -> list[dict[str, Any]]:
    rows = []
    for i in range(count):
        if i % 3 == 0:
            # Structured Executive KPI JSON card
            d = build_company_snapshot(REGIMES[i % len(REGIMES)])
            health_grade = (
                "A" if d["risk_score"] < 20 and d["net_profit"] > 0 else
                "B" if d["risk_score"] < 35 and d["net_profit"] > 0 else
                "C" if d["risk_score"] < 60 else
                "D"
            )
            cash_risk = (
                "critical" if d["runway_status"] == "Critical" or d["ap"] > d["bank"] * 1.4 else
                "elevated" if d["runway_status"] == "Warning" or d["ap"] > d["bank"] else
                "low"
            )
            payload = {
                "company": d["company"],
                "health_grade": health_grade,
                "cash_risk": cash_risk,
                "kpis": {
                    "profit_margin_pct": d["profit_margin"],
                    "current_ratio": d["current_ratio"],
                    "dso_days": d["dso"],
                    "conversion_rate_pct": d["conv"],
                    "on_time_delivery_pct": d["ontime"],
                    "risk_score": d["risk_score"],
                },
                "top_bottlenecks": [
                    b for b in [
                        f"Overdue receivables (${d['overdue_ar']:,.2f})" if d["overdue_ar"] > 0 else None,
                        f"Payables exceed cash (${d['ap']:,.2f} vs ${d['bank']:,.2f})" if d["ap"] > d["bank"] else None,
                        f"Benford forensic risk ({d['benford_risk']})" if d["benford_risk"] != "Low" else None,
                        f"{d['stockouts']} stockout-risk SKUs" if d["stockouts"] > 0 else None,
                        f"Low delivery rate ({d['ontime']}%)" if d["ontime"] < 75 else None,
                    ] if b is not None
                ][:3],
                "recommended_actions": [
                    {
                        "priority": "P0",
                        "owner": "Finance",
                        "action": f"Collect 50% of overdue AR (${d['overdue_ar']:,.2f})",
                        "expected_cash_impact": round(d["overdue_ar"] * 0.5, 2),
                    },
                    {
                        "priority": "P1",
                        "owner": "Sales",
                        "action": f"Engage {d['cant_lose'] + d['at_risk']} At-Risk/Cant-Lose RFM accounts & close ${d['pipeline_val']:,.2f} pipeline",
                        "expected_revenue_impact": round(d["pipeline_val"] * (d["conv"] / 100.0), 2),
                    },
                ],
            }
            user_prompt = (
                f"Return strict JSON (`company`, `health_grade`, `cash_risk`, `kpis`, `top_bottlenecks`, `recommended_actions`) "
                f"summarizing this ERP snapshot for {d['company']}:\n"
                f"Revenue=${d['rev']:,.2f}, Expenses=${d['exp']:,.2f}, NetProfit=${d['net_profit']:,.2f}, "
                f"AR=${d['ar']:,.2f} (Overdue=${d['overdue_ar']:,.2f}), AP=${d['ap']:,.2f}, Bank=${d['bank']:,.2f}, "
                f"Runway={d['runway_status']}, Benford={d['benford_risk']}, Pipeline=${d['pipeline_val']:,.2f}, "
                f"Conv={d['conv']}%, OnTime={d['ontime']}%, Stockouts={d['stockouts']}, "
                f"AtRiskRFM={d['at_risk']}, CantLoseRFM={d['cant_lose']}, RiskScore={d['risk_score']}."
            )
            ans = json.dumps(payload, ensure_ascii=False)
        elif i % 3 == 1:
            # Smart Expense Categorization JSON
            desc, vend, cat, tax_ded, flag = EXPENSE_SAMPLES[i % len(EXPENSE_SAMPLES)]
            amt = round(RNG.uniform(180, 9500), 2)
            if "Round" in desc:
                amt = float(RNG.choice([1000, 2500, 5000, 10000]))
            payload = {
                "vendor": vend,
                "description": desc,
                "amount": amt,
                "predicted_category": cat,
                "tax_deductible": tax_ded,
                "audit_status": "flagged" if flag != "Normal" else "clean",
                "audit_note": flag,
            }
            user_prompt = (
                f"Categorize this uncategorized ERP bill into JSON (`vendor`, `description`, `amount`, "
                f"`predicted_category`, `tax_deductible`, `audit_status`, `audit_note`): "
                f"Vendor='{vend}', Description='{desc}', Amount={amt:.2f}."
            )
            ans = json.dumps(payload, ensure_ascii=False)
        else:
            # Customer RFM Retention JSON
            cust = f"Client-{RNG.randint(100, 999)}"
            days = RNG.randint(5, 240)
            freq = RNG.randint(1, 16)
            rev = round(RNG.uniform(400, 48000), 2)
            r = 5 if days <= 30 else 4 if days <= 60 else 3 if days <= 90 else 2 if days <= 180 else 1
            f = 5 if freq >= 10 else 4 if freq >= 6 else 3 if freq >= 4 else 2 if freq >= 2 else 1
            m = 5 if rev >= 5000 else 4 if rev >= 2000 else 3 if rev >= 1000 else 2 if rev >= 500 else 1
            if r >= 4 and f >= 4 and m >= 4:
                seg, action = "Champion", "Offer annual loyalty tier & referral incentive"
            elif r >= 4 and f >= 2:
                seg, action = "Loyal Customer", "Pitch cross-sell product bundle"
            elif r >= 4 and f == 1:
                seg, action = "New Potential", "Schedule 30-day onboarding check-in"
            elif r <= 1 and f >= 4:
                seg, action = "Cant Lose Them", "Executive call + custom retention discount within 48h"
            elif r <= 2 and f >= 4:
                seg, action = "At Risk", "Account manager outreach + contract review"
            elif r <= 2 and f <= 2:
                seg, action = "Hibernating", "Automated win-back email campaign"
            else:
                seg, action = "Average", "Quarterly value recap & check-in"
            payload = {
                "customer": cust,
                "rfm_scores": {"R": r, "F": f, "M": m},
                "segment": seg,
                "churn_risk": "high" if seg in {"At Risk", "Cant Lose Them", "Hibernating"} else "low",
                "recommended_action": action,
            }
            user_prompt = (
                f"Score RFM and output JSON (`customer`, `rfm_scores`, `segment`, `churn_risk`, `recommended_action`) "
                f"using Softsasi ERP thresholds: Customer='{cust}', DaysSinceLastPurchase={days}, "
                f"PaidInvoices={freq}, TotalRevenue=${rev:,.2f}."
            )
            ans = json.dumps(payload, ensure_ascii=False)

        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_JSON},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": ans},
                ]
            }
        )
    return rows


def gen_quant_examples(count: int = 100) -> list[dict[str, Any]]:
    rows = []
    for i in range(count):
        kind = i % 5
        if kind == 0:
            # Cash Conversion Cycle (CCC = DIO + DSO - DPO)
            rev = round(RNG.uniform(400_000, 2_000_000), 2)
            cogs = round(rev * RNG.uniform(0.55, 0.72), 2)
            inv = round(cogs * RNG.uniform(0.10, 0.28), 2)
            ar = round(rev * RNG.uniform(0.12, 0.30), 2)
            ap = round(cogs * RNG.uniform(0.08, 0.22), 2)
            dio = round((inv / cogs) * 365, 1)
            dso = round((ar / rev) * 365, 1)
            dpo = round((ap / cogs) * 365, 1)
            ccc = round(dio + dso - dpo, 1)
            q = (
                f"Calculate DIO, DSO, DPO, and the Cash Conversion Cycle (CCC) using 365 days: "
                f"Annual Revenue=${rev:,.2f}, COGS=${cogs:,.2f}, Average Inventory=${inv:,.2f}, "
                f"Accounts Receivable=${ar:,.2f}, Accounts Payable=${ap:,.2f}."
            )
            a = (
                f"**Step-by-Step Working Capital Calculation:**\n"
                f"1. **DIO (Days Inventory Outstanding):** `({inv:,.2f} / {cogs:,.2f}) × 365` = **{dio} days**\n"
                f"2. **DSO (Days Sales Outstanding):** `({ar:,.2f} / {rev:,.2f}) × 365` = **{dso} days**\n"
                f"3. **DPO (Days Payable Outstanding):** `({ap:,.2f} / {cogs:,.2f}) × 365` = **{dpo} days**\n"
                f"4. **Cash Conversion Cycle (CCC):** `{dio} + {dso} - {dpo}` = **{ccc} days**\n\n"
                f"**Management Takeaway:** "
                + (
                    f"Cash is tied up for **{ccc} days** per operating cycle. Every 5-day reduction in DSO releases roughly **${(rev/365)*5:,.2f}** in cash."
                    if ccc > 0
                    else f"Negative CCC (**{ccc} days**) means suppliers finance operations before inventory converts to cash."
                )
            )
        elif kind == 1:
            # Break-even & Contribution Margin
            fixed = round(RNG.uniform(18_000, 95_000), 2)
            price = round(RNG.uniform(45, 320), 2)
            var_cost = round(price * RNG.uniform(0.35, 0.68), 2)
            cm = round(price - var_cost, 2)
            cm_ratio = round((cm / price) * 100, 1)
            be_units = math.ceil(fixed / cm)
            be_rev = round(be_units * price, 2)
            q = (
                f"Compute Unit Contribution Margin, Contribution Margin Ratio, and Monthly Break-Even Units & Revenue: "
                f"Monthly Fixed Costs=${fixed:,.2f}, Selling Price=${price:,.2f}/unit, Variable Cost=${var_cost:,.2f}/unit."
            )
            a = (
                f"**Break-Even Analysis:**\n"
                f"1. **Unit Contribution Margin:** `${price:,.2f} - ${var_cost:,.2f}` = **${cm:,.2f}/unit**\n"
                f"2. **Contribution Margin Ratio:** `({cm:,.2f} / {price:,.2f}) × 100` = **{cm_ratio}%**\n"
                f"3. **Break-Even Volume:** `ceil({fixed:,.2f} / {cm:,.2f})` = **{be_units:,} units/month**\n"
                f"4. **Break-Even Revenue:** `{be_units:,} × ${price:,.2f}` = **${be_rev:,.2f}/month**\n\n"
                f"**Management Takeaway:** Every unit sold above **{be_units:,}** contributes **${cm:,.2f}** directly to operating profit."
            )
        elif kind == 2:
            # LTV, CAC & Payback Period
            arpa = round(RNG.uniform(80, 950), 2)
            gm = round(RNG.uniform(55, 85), 1)
            churn = round(RNG.uniform(1.5, 6.5), 1)
            cac = round(RNG.uniform(350, 3200), 2)
            monthly_gp = arpa * (gm / 100.0)
            ltv = round(monthly_gp / (churn / 100.0), 2)
            ratio = round(ltv / cac, 2)
            payback = round(cac / monthly_gp, 1)
            q = (
                f"Evaluate unit economics: ARPA=${arpa:,.2f}/mo, Gross Margin={gm}%, Monthly Logo Churn={churn}%, "
                f"CAC=${cac:,.2f}. Compute LTV, LTV:CAC ratio, and CAC Payback Period."
            )
            a = (
                f"**SaaS / Recurring Unit Economics:**\n"
                f"1. **Monthly Gross Profit / Account:** `${arpa:,.2f} × {gm}%` = **${monthly_gp:,.2f}/mo**\n"
                f"2. **Customer LTV:** `${monthly_gp:,.2f} / {churn/100:.4f}` = **${ltv:,.2f}**\n"
                f"3. **LTV:CAC Ratio:** `{ltv:,.2f} / {cac:,.2f}` = **{ratio}:1**\n"
                f"4. **CAC Payback Period:** `{cac:,.2f} / {monthly_gp:,.2f}` = **{payback} months**\n\n"
                f"**Management Takeaway:** "
                + (
                    f"Healthy unit economics (**{ratio}:1** ≥ 3:1 benchmark, **{payback}-month** payback)."
                    if ratio >= 3.0 and payback <= 12.0
                    else f"Unit economics need tightening (target LTV:CAC ≥ 3:1 and payback ≤ 12 months by cutting churn from {churn}% or lowering CAC)."
                )
            )
        elif kind == 3:
            # Reorder Point & EOQ
            daily_demand = round(RNG.uniform(12, 95), 1)
            lead_days = RNG.randint(5, 18)
            safety_days = RNG.randint(3, 8)
            rop = math.ceil(daily_demand * (lead_days + safety_days))
            annual_demand = round(daily_demand * 365)
            order_cost = round(RNG.uniform(45, 180), 2)
            hold_cost = round(RNG.uniform(2.5, 14.0), 2)
            eoq = math.ceil(math.sqrt((2 * annual_demand * order_cost) / hold_cost))
            q = (
                f"A warehouse SKU sells {daily_demand} units/day with a {lead_days}-day supplier lead time "
                f"and {safety_days}-day safety stock policy. Ordering cost is ${order_cost:,.2f}/PO and annual holding cost "
                f"is ${hold_cost:,.2f}/unit/year. Calculate Reorder Point (ROP) and EOQ."
            )
            a = (
                f"**Inventory Optimization:**\n"
                f"1. **Safety Stock:** `{daily_demand} × {safety_days}` = **{math.ceil(daily_demand * safety_days):,} units**\n"
                f"2. **Reorder Point (ROP):** `ceil({daily_demand} × ({lead_days} + {safety_days}))` = **{rop:,} units**\n"
                f"3. **Annual Demand:** `{daily_demand} × 365` ≈ **{annual_demand:,} units**\n"
                f"4. **Economic Order Quantity (EOQ):** `sqrt((2 × {annual_demand} × {order_cost}) / {hold_cost})` ≈ **{eoq:,} units/order**\n\n"
                f"**Management Takeaway:** Trigger a purchase order of **{eoq:,} units** as soon as warehouse stock reaches **{rop:,} units**."
            )
        else:
            # Budget Price vs Volume Variance
            bud_units = RNG.randint(400, 2500)
            bud_price = round(RNG.uniform(60, 220), 2)
            act_units = int(bud_units * RNG.uniform(0.82, 1.22))
            act_price = round(bud_price * RNG.uniform(0.88, 1.12), 2)
            bud_rev = round(bud_units * bud_price, 2)
            act_rev = round(act_units * act_price, 2)
            price_var = round((act_price - bud_price) * act_units, 2)
            vol_var = round((act_units - bud_units) * bud_price, 2)
            tot_var = round(act_rev - bud_rev, 2)
            q = (
                f"Decompose revenue variance into Price Variance and Volume Variance: "
                f"Budget = {bud_units:,} units @ ${bud_price:,.2f}; Actual = {act_units:,} units @ ${act_price:,.2f}."
            )
            a = (
                f"**Revenue Variance Decomposition:**\n"
                f"- **Budget Revenue:** `${bud_rev:,.2f}` | **Actual Revenue:** `${act_rev:,.2f}` | **Total Variance:** `${tot_var:+,.2f}`\n"
                f"1. **Price Variance:** `(${act_price:,.2f} - ${bud_price:,.2f}) × {act_units:,}` = **${price_var:+,.2f}** "
                f"({'Favorable' if price_var >= 0 else 'Unfavorable'})\n"
                f"2. **Volume Variance:** `({act_units:,} - {bud_units:,}) × ${bud_price:,.2f}` = **${vol_var:+,.2f}** "
                f"({'Favorable' if vol_var >= 0 else 'Unfavorable'})\n"
                f"3. **Check:** `${price_var:+,.2f} + ${vol_var:+,.2f} = ${price_var + vol_var:+,.2f}`\n\n"
                f"**Management Takeaway:** "
                + (
                    "Discounting eroded margin—tighten deal price floors."
                    if price_var < 0 and vol_var >= 0
                    else "Unit volume shortfall drove the miss—focus on lead conversion and sales velocity."
                    if vol_var < 0
                    else "Both pricing discipline and unit volume beat plan."
                )
            )
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_QUANT},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }
        )
    return rows


def main() -> None:
    train_rows = (
        gen_exec_examples(200)
        + gen_chat_examples(220)
        + gen_sql_examples(160)
        + gen_json_examples(120)
        + gen_quant_examples(100)
    )
    RNG.shuffle(train_rows)

    # Separate held-out eval set (40 fresh examples across all 5 categories)
    eval_rows = (
        gen_exec_examples(8)
        + gen_chat_examples(8)
        + gen_sql_examples(8)
        + gen_json_examples(8)
        + gen_quant_examples(8)
    )
    RNG.shuffle(eval_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with TRAIN_PATH.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with EVAL_PATH.open("w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Validate
    char_lens = []
    for path, expected in [(TRAIN_PATH, 800), (EVAL_PATH, 40)]:
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == expected, f"{path}: got {len(lines)}"
        for idx, line in enumerate(lines):
            obj = json.loads(line)
            msgs = obj["messages"]
            assert len(msgs) >= 3
            for m in msgs:
                assert m["role"] in {"system", "user", "assistant"}
                assert isinstance(m["content"], str) and len(m["content"].strip()) > 0
            if path == TRAIN_PATH:
                char_lens.append(sum(len(m["content"]) for m in msgs))

    max_chars = max(char_lens)
    avg_chars = sum(char_lens) / len(char_lens)
    print(f"Wrote {len(train_rows)} train -> {TRAIN_PATH} ({TRAIN_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote {len(eval_rows)} eval  -> {EVAL_PATH} ({EVAL_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Train sample char length: avg={avg_chars:.0f} (~{avg_chars/3.8:.0f} tok), max={max_chars} (~{max_chars/3.8:.0f} tok)")


if __name__ == "__main__":
    main()
