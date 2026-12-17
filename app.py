"""
Sarmaya Guide — Goal-based investment planning prototype
Run: streamlit run app.py

Educational prototype only. It does not execute trades, hold client money,
connect to live market feeds, or provide licensed investment advice.
All return, inflation and allocation assumptions are editable illustrations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------------------
# PAGE CONFIGURATION & DESIGN
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Sarmaya Guide | Investment Planner",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f5f7fa; }
    h1, h2, h3 { font-family: 'Manrope', sans-serif; color: #142b3b; }
    .hero {
        background: linear-gradient(115deg, #102c3b 0%, #174b4b 62%, #1b6657 100%);
        padding: 30px 34px; border-radius: 18px; color: white; margin-bottom: 20px;
    }
    .hero h1 { color: white; font-size: 2.1rem; margin: 0 0 6px 0; }
    .hero p { color: #d9e9e5; margin: 0; font-size: 1rem; }
    .eyebrow { color: #9ed5bd; font-size: .75rem; font-weight: 700; letter-spacing: .13em; }
    .section-note { color: #647582; font-size: .92rem; }
    .metric-card {
        background: white; border: 1px solid #e4eaf0; border-radius: 14px;
        padding: 16px 18px; min-height: 104px;
    }
    .metric-label { color: #71808c; font-size: .78rem; font-weight: 600; }
    .metric-value { color: #142b3b; font-size: 1.55rem; font-weight: 800; margin-top: 5px; }
    .metric-sub { color: #788691; font-size: .75rem; margin-top: 2px; }
    .info-panel {
        background: #edf5f2; border-left: 4px solid #23836a;
        border-radius: 8px; padding: 13px 16px; color: #24483f;
    }
    .warning-panel {
        background: #fff5e8; border-left: 4px solid #d58b2b;
        border-radius: 8px; padding: 13px 16px; color: #654a25;
    }
    .small-muted { color: #74818c; font-size: .82rem; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e4eaf0; padding: 14px;
        border-radius: 12px;
    }
    div.stButton > button[kind="primary"] {
        background: #176b59; border: 0; border-radius: 9px;
        font-weight: 700; min-height: 2.7rem;
    }
    [data-testid="stSidebar"] { background: #102c3b; }
    [data-testid="stSidebar"] * { color: #eef5f4 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# FINANCIAL CALCULATION FUNCTIONS
# ---------------------------------------------------------------------

ASSET_LABELS = {
    "growth": "Growth investments",
    "income": "Income investments",
    "safe": "Capital-preservation investments",
}

# Illustrative annual nominal return assumptions. These are not live rates.
DEFAULT_RETURNS = {
    "Conventional": {"growth": 0.14, "income": 0.11, "safe": 0.09},
    "Shariah-compliant": {"growth": 0.14, "income": 0.10, "safe": 0.085},
}

GLIDE_PATH = [
    (5.0, 0.70, 0.20, 0.10),
    (3.0, 0.50, 0.30, 0.20),
    (2.0, 0.30, 0.35, 0.35),
    (1.0, 0.15, 0.30, 0.55),
    (0.25, 0.05, 0.15, 0.80),
    (0.0, 0.00, 0.00, 1.00),
]


def money(value: float) -> str:
    return f"Rs {value:,.0f}"


def future_value(present_value: float, annual_inflation: float, years: float) -> float:
    return present_value * ((1 + annual_inflation) ** years)


def monthly_payment_needed(
    target: float,
    months: int,
    annual_return: float,
    initial_amount: float = 0.0,
    lump_sum_month: int = 0,
    lump_sum_amount: float = 0.0,
) -> float:
    """Monthly end-of-month contribution needed to reach a target."""
    if months <= 0:
        return max(0.0, target - initial_amount - lump_sum_amount)
    r = (1 + annual_return) ** (1 / 12) - 1
    initial_future = initial_amount * ((1 + r) ** months)
    lump_future = 0.0
    if lump_sum_amount > 0 and 1 <= lump_sum_month <= months:
        lump_future = lump_sum_amount * ((1 + r) ** (months - lump_sum_month))
    remaining = max(0.0, target - initial_future - lump_future)
    if abs(r) < 1e-10:
        return remaining / months
    annuity_factor = (((1 + r) ** months) - 1) / r
    return remaining / annuity_factor


def glide_allocation(years_left: float, fixed_deadline: bool) -> Dict[str, float]:
    """Date-based allocation. Flexible goals retain a slightly longer growth runway."""
    if not fixed_deadline:
        years_left += 0.75
    if years_left >= 5:
        row = GLIDE_PATH[0]
    elif years_left >= 3:
        row = GLIDE_PATH[1]
    elif years_left >= 2:
        row = GLIDE_PATH[2]
    elif years_left >= 1:
        row = GLIDE_PATH[3]
    elif years_left > 0.25:
        row = GLIDE_PATH[4]
    else:
        row = GLIDE_PATH[5]
    return {"growth": row[1], "income": row[2], "safe": row[3]}


def investment_mix(
    style: str, years_left: float, risk_level: str, fixed_deadline: bool
) -> Dict[str, float]:
    """Combines date-based glide path with a risk suitability adjustment."""
    base = glide_allocation(years_left, fixed_deadline)
    risk_growth_cap = {
        "Cautious": 0.35,
        "Moderate": 0.55,
        "Balanced": 0.70,
        "Growth-oriented": 0.85,
    }[risk_level]
    growth = min(base["growth"], risk_growth_cap)
    remainder = 1 - growth
    base_non_growth = base["income"] + base["safe"]
    if base_non_growth <= 0:
        income_share = 0.0
    else:
        income_share = base["income"] / base_non_growth
    income = remainder * income_share
    safe = remainder - income

    # The selected investment style changes the eligible product universe,
    # not the user's risk capacity or the target date.
    return {"growth": growth, "income": income, "safe": safe}


def style_allocations(style: str, mix: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    """Return strategy buckets and eligible conventional/Islamic split."""
    if style == "Conventional":
        return {"Conventional": mix.copy()}
    if style == "Shariah-compliant":
        return {"Shariah-compliant": mix.copy()}
    # A blended strategy splits each risk bucket 50/50 between the two universes.
    return {
        "Conventional": {k: v * 0.5 for k, v in mix.items()},
        "Shariah-compliant": {k: v * 0.5 for k, v in mix.items()},
    }


def monte_carlo_success(
    goal: float,
    months: int,
    monthly_contribution: float,
    initial_amount: float,
    expected_return: float,
    volatility: float,
    simulations: int = 1500,
    seed: int = 42,
) -> Tuple[float, np.ndarray]:
    """Illustrative annualized-return Monte Carlo; monthly lognormal returns."""
    if months <= 0:
        values = np.array([initial_amount])
        return float(initial_amount >= goal), values
    rng = np.random.default_rng(seed)
    monthly_mu = (1 + expected_return) ** (1 / 12) - 1
    monthly_sigma = volatility / np.sqrt(12)
    values = np.full(simulations, initial_amount, dtype=float)
    for _ in range(months):
        shocks = rng.normal(monthly_mu - 0.5 * monthly_sigma**2, monthly_sigma, simulations)
        values = values * np.exp(shocks) + monthly_contribution
    probability = float(np.mean(values >= goal))
    return probability, values


def weighted_return(style: str, allocations: Dict[str, float]) -> float:
    conventional = DEFAULT_RETURNS["Conventional"]
    islamic = DEFAULT_RETURNS["Shariah-compliant"]
    if style == "Conventional":
        rates = conventional
    elif style == "Shariah-compliant":
        rates = islamic
    else:
        rates = {k: (conventional[k] + islamic[k]) / 2 for k in conventional}
    return sum(allocations[k] * rates[k] for k in allocations)


def portfolio_rows(style: str, mix: Dict[str, float]) -> pd.DataFrame:
    names = {
        "growth": "Equity / growth funds",
        "income": "Income funds / Sukuk",
        "safe": "T-bills / savings instruments",
    }
    rows = []
    for category, weight in mix.items():
        if style == "Blended":
            rows.extend([
                {"Investment category": f"Conventional — {names[category]}", "Allocation": weight * 50},
                {"Investment category": f"Shariah-compliant — {names[category]}", "Allocation": weight * 50},
            ])
        elif style == "Shariah-compliant":
            islamic_names = {
                "growth": "Islamic equity funds",
                "income": "Islamic income funds / Sukuk",
                "safe": "Islamic money-market / eligible low-risk funds",
            }
            rows.append({"Investment category": islamic_names[category], "Allocation": weight * 100})
        else:
            rows.append({"Investment category": names[category], "Allocation": weight * 100})
    return pd.DataFrame(rows)


def build_monthly_projection(
    initial: float, contribution: float, months: int, annual_return: float
) -> pd.DataFrame:
    rate = (1 + annual_return) ** (1 / 12) - 1
    balance = initial
    records = [{"Month": 0, "Projected balance": balance}]
    for month in range(1, months + 1):
        balance = balance * (1 + rate) + contribution
        if month % 3 == 0 or month == months:
            records.append({"Month": month, "Projected balance": balance})
    return pd.DataFrame(records)


# ---------------------------------------------------------------------
# SIDEBAR — NAVIGATION AND ASSUMPTIONS
# ---------------------------------------------------------------------

with st.sidebar:
    st.markdown("## ◈ SARMAYA GUIDE")
    st.caption("Goal-based investment planner")
    page = st.radio(
        "NAVIGATION",
        ["Plan your goal", "Understand the strategy", "About & limitations"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("### Planning assumptions")
    inflation_rate = st.slider(
        "Annual goal-price inflation",
        min_value=0.0, max_value=25.0, value=10.0, step=0.5,
        help="An illustrative planning assumption. Different goals can rise at different rates.",
    ) / 100
    st.caption("You can change this assumption to test different scenarios.")
    st.divider()
    st.caption("Prototype • Pakistan • PKR")
    st.caption("No money is held or invested by this demo.")


# ---------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">SMARTER SAVING. CLEARER INVESTING.</div>
      <h1>Make your money work towards a real-life goal.</h1>
      <p>Build a plan around what you need, when you need it, and the level of risk you can accept.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# PAGE 1 — GOAL PLANNER
# ---------------------------------------------------------------------

if page == "Plan your goal":
    st.subheader("1. Tell us about your goal")
    st.markdown(
        '<p class="section-note">Start with the purpose and deadline. Sarmaya Guide uses these details to estimate the future cost and savings plan.</p>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        goal_type = st.selectbox(
            "What are you saving for?",
            ["Wedding", "Hajj / Umrah", "Education", "Home purchase", "Business capital", "Emergency reserve", "Other goal"],
        )
        custom_goal = ""
        if goal_type == "Other goal":
            custom_goal = st.text_input("Name your goal", placeholder="e.g. Master's degree")
        current_cost = st.number_input(
            "Estimated cost today (PKR)",
            min_value=1000, max_value=1_000_000_000, value=1_500_000, step=25_000,
            help="Enter today's estimated price, not the amount you already have.",
        )
        goal_years = st.slider("When will you need the money?", 0.25, 20.0, 3.0, 0.25)
    with right:
        deadline_type = st.radio(
            "How flexible is the deadline?",
            ["Fixed — I must have the money by this date", "Flexible — I can delay if needed"],
            help="A fixed deadline generally requires reducing investment risk earlier.",
        )
        fixed_deadline = deadline_type.startswith("Fixed")
        starting_savings = st.number_input(
            "How much have you already saved? (PKR)",
            min_value=0, max_value=1_000_000_000, value=100_000, step=10_000,
        )
        goal_inflation = st.slider(
            "Expected annual price increase for this goal",
            0.0, 25.0, float(inflation_rate * 100), 0.5,
            help="Use a goal-specific estimate where possible. Hajj costs, tuition and wedding costs may not follow general CPI.",
        ) / 100

    st.divider()
    st.subheader("2. Choose your investment preference")
    st.markdown(
        '<p class="section-note">These options determine which investment universe the proposed portfolio may use.</p>',
        unsafe_allow_html=True,
    )
    style = st.radio(
        "Which investment approach would you like to explore?",
        ["Conventional", "Shariah-compliant", "Blended"],
        horizontal=True,
        help="Blended means the illustrative portfolio includes both conventional and Shariah-compliant categories. It does not mean every individual fund is mixed.",
    )
    descriptions = {
        "Conventional": "Uses conventional investment categories, which may include conventional equity, income and money-market funds.",
        "Shariah-compliant": "Uses investment categories designed to follow Islamic finance principles, subject to review by qualified Shariah scholars.",
        "Blended": "Combines conventional and Shariah-compliant investment categories. The split is visible and can be adjusted in a real product after suitability checks.",
    }
    st.info(descriptions[style])

    st.divider()
    st.subheader("3. Your financial situation")
    c1, c2, c3 = st.columns(3)
    with c1:
        monthly_income = st.number_input("Monthly take-home income (PKR)", 0, 100_000_000, 150_000, 5_000)
        monthly_expenses = st.number_input("Essential monthly expenses (PKR)", 0, 100_000_000, 90_000, 5_000)
    with c2:
        current_debt = st.number_input("Monthly debt payments (PKR)", 0, 100_000_000, 0, 2_500)
        proposed_contribution = st.number_input("Amount you can save monthly (PKR)", 0, 100_000_000, 20_000, 1_000)
    with c3:
        age = st.number_input("Your age", 18, 100, 27)
        risk_level = st.selectbox(
            "How would you describe your comfort with investment ups and downs?",
            ["Cautious", "Moderate", "Balanced", "Growth-oriented"],
            index=1,
        )

    st.caption(
        "Risk descriptions: Cautious = prioritise stability; Moderate = accept limited fluctuations; "
        "Balanced = accept meaningful fluctuations for potential growth; Growth-oriented = accept larger "
        "short-term losses for higher long-term growth potential."
    )

    st.divider()
    st.subheader("4. Add other sources of goal funding")
    extra1, extra2 = st.columns(2)
    with extra1:
        committee_enabled = st.checkbox("I participate in a committee (kameti)")
        committee_payout = 0
        committee_month = 0
        if committee_enabled:
            committee_payout = st.number_input("Expected committee payout (PKR)", 0, 100_000_000, 300_000, 10_000)
            committee_month = st.number_input("Payout will arrive in which month?", 1, max(1, int(goal_years * 12)), min(12, max(1, int(goal_years * 12))))
    with extra2:
        family_enabled = st.checkbox("Family members will contribute")
        family_monthly = 0
        if family_enabled:
            family_monthly = st.number_input("Combined family contribution per month (PKR)", 0, 100_000_000, 5_000, 1_000)

    irregular_enabled = st.checkbox("My income is irregular (freelance, business, seasonal or commission-based)")
    if irregular_enabled:
        boost_amount = st.number_input("Expected extra contribution during the year (PKR)", 0, 100_000_000, 50_000, 5_000)
        boost_frequency = st.selectbox("How often can you make this extra contribution?", ["Once a year", "Twice a year", "Quarterly"])
        boost_count = {"Once a year": 1, "Twice a year": 2, "Quarterly": 4}[boost_frequency]
        annual_boost = boost_amount * boost_count
    else:
        annual_boost = 0

    months = max(1, int(round(goal_years * 12)))
    future_goal = future_value(current_cost, goal_inflation, goal_years)
    available_monthly = max(0, proposed_contribution + family_monthly)
    estimated_annual_boost_monthly = annual_boost / months
    net_monthly_capacity = max(0, available_monthly + estimated_annual_boost_monthly)
    committee_month_for_calc = int(committee_month) if committee_enabled else 0
    committee_amount_for_calc = float(committee_payout) if committee_enabled else 0.0

    # Preliminary return based on a risk/date-appropriate allocation.
    mix = investment_mix(style, goal_years, risk_level, fixed_deadline)
    expected_return = weighted_return(style, mix)
    needed_monthly = monthly_payment_needed(
        future_goal, months, expected_return, starting_savings,
        committee_month_for_calc, committee_amount_for_calc,
    )
    # Family contribution is included as part of the monthly funding plan.
    user_required_monthly = max(0.0, needed_monthly - family_monthly)
    projected_monthly = proposed_contribution + family_monthly + estimated_annual_boost_monthly

    # affordability indicator
    free_cash_flow = monthly_income - monthly_expenses - current_debt
    saving_ratio = (proposed_contribution / monthly_income) if monthly_income > 0 else 0
    if monthly_income > 0 and proposed_contribution > max(0, free_cash_flow):
        affordability = "Review your budget"
    elif projected_monthly >= needed_monthly:
        affordability = "On track under the base assumptions"
    else:
        affordability = "A funding gap remains"

    st.divider()
    st.subheader("5. Your Sarmaya plan")
    st.markdown(
        '<p class="section-note">The estimates below are generated from the information entered above. They are planning scenarios, not promised returns.</p>',
        unsafe_allow_html=True,
    )

    if monthly_income > 0 and free_cash_flow < 0:
        st.warning("Your stated essential expenses and debt payments exceed your monthly income. Consider stabilising cash flow and building an emergency reserve before committing to a recurring investment.")
    if current_debt > 0 and current_debt > monthly_income * 0.35:
        st.warning("Your monthly debt payments are relatively high compared with income. Review affordability and high-cost debt before increasing investment contributions.")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Estimated future goal cost", money(future_goal))
    k2.metric("Suggested total monthly saving", money(needed_monthly))
    k3.metric("Your monthly contribution", money(proposed_contribution))
    k4.metric("Expected annual return assumption", f"{expected_return*100:.1f}%")

    gap = max(0, needed_monthly - projected_monthly)
    surplus = max(0, projected_monthly - needed_monthly)
    if gap <= 1:
        st.markdown(
            f'<div class="info-panel"><b>Funding assessment: {affordability}.</b><br>'
            f'Your planned funding sources are approximately sufficient under the base-case assumptions. '
            f'Keep reviewing the plan as prices and returns change.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="warning-panel"><b>Funding assessment: {affordability}.</b><br>'
            f'Your estimated monthly funding gap is <b>{money(gap)}</b>. '
            f'The app will show practical ways to close it below.</div>',
            unsafe_allow_html=True,
        )

    st.markdown("#### Recommended investment allocation")
    alloc_df = portfolio_rows(style, mix)
    pcol1, pcol2 = st.columns([1.05, 1])
    with pcol1:
        fig = px.pie(
            alloc_df, names="Investment category", values="Allocation", hole=0.62,
            color_discrete_sequence=["#176b59", "#4c9b83", "#9bc8b8", "#d5e7df", "#52798b", "#b8cbd2"],
        )
        fig.update_layout(
            margin=dict(t=10, b=10, l=10, r=10), height=330,
            legend=dict(orientation="h", y=-0.12, font=dict(size=10)),
            annotations=[dict(text=f"{sum(mix.values())*100:.0f}%<br>allocated", x=0.5, y=0.5, showarrow=False, font=dict(size=17, color="#142b3b"))],
        )
        st.plotly_chart(fig, use_container_width=True)
    with pcol2:
        st.dataframe(
            alloc_df.assign(Allocation=alloc_df["Allocation"].map(lambda x: f"{x:.1f}%")),
            hide_index=True, use_container_width=True,
        )
        st.markdown("**What these categories mean**")
        st.markdown(
            "- **Growth:** diversified equity-oriented funds; higher fluctuation potential.\n"
            "- **Income:** income-oriented funds and, where eligible, Sukuk.\n"
            "- **Capital preservation:** lower-volatility instruments; not risk-free and not guaranteed."
        )

    st.markdown("#### Projected progress")
    base_projection = build_monthly_projection(
        starting_savings, projected_monthly, months, expected_return
    )
    base_projection["Goal amount"] = future_goal
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=base_projection["Month"], y=base_projection["Projected balance"],
        mode="lines", name="Illustrative projected balance",
        line=dict(color="#176b59", width=3),
    ))
    fig2.add_trace(go.Scatter(
        x=base_projection["Month"], y=base_projection["Goal amount"],
        mode="lines", name="Estimated goal cost",
        line=dict(color="#d58b2b", width=2, dash="dash"),
    ))
    fig2.update_layout(
        height=320, margin=dict(t=15, b=10, l=10, r=10),
        xaxis_title="Months from today", yaxis_title="PKR",
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Monte Carlo confidence score, using blended/weighted volatility assumptions.
    volatility = {
        "Cautious": 0.07, "Moderate": 0.11, "Balanced": 0.16, "Growth-oriented": 0.21
    }[risk_level]
    probability, terminal_values = monte_carlo_success(
        future_goal, months, projected_monthly, starting_savings,
        expected_return, volatility,
    )
    st.markdown("#### Goal confidence simulation")
    mc1, mc2 = st.columns([1, 2])
    with mc1:
        st.metric("Estimated chance of reaching goal", f"{probability*100:.0f}%")
        st.caption("Based on 1,500 illustrative simulated return paths. Not a guarantee or a forecast.")
    with mc2:
        fig3 = px.histogram(
            x=terminal_values, nbins=35,
            labels={"x": "Illustrative value at goal date", "y": "Number of simulations"},
            color_discrete_sequence=["#4c9b83"],
        )
        fig3.add_vline(x=future_goal, line_dash="dash", line_color="#d58b2b", annotation_text="Goal cost")
        fig3.update_layout(height=260, margin=dict(t=10, b=10, l=10, r=10), showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown("#### If your plan has a funding gap")
    if gap > 0:
        options = []
        higher_contribution = needed_monthly
        lower_goal = future_goal * 0.90
        lower_goal_monthly = monthly_payment_needed(
            lower_goal, months, expected_return, starting_savings,
            committee_month_for_calc, committee_amount_for_calc,
        )
        extended_months = months + 12
        extended_years = extended_months / 12
        extended_goal = future_value(current_cost, goal_inflation, extended_years)
        extended_monthly = monthly_payment_needed(
            extended_goal, extended_months, expected_return, starting_savings,
            committee_month_for_calc, committee_amount_for_calc,
        )
        options.append(("Increase monthly funding", f"Target approximately {money(user_required_monthly)} from you each month, after family contributions."))
        options.append(("Reduce or phase the goal", f"A 10% lower target would require about {money(max(0, lower_goal_monthly-family_monthly))} from you monthly."))
        options.append(("Extend the timeline by 12 months", f"New estimated monthly requirement: {money(max(0, extended_monthly-family_monthly))} from you, subject to the revised future cost."))
        for title, detail in options:
            st.markdown(f"**{title}**  \n{detail}")
    else:
        st.success(f"Your projected funding exceeds the base-case monthly requirement by approximately {money(surplus)} per month. You could keep a buffer, reduce contributions, or review whether the goal date is still appropriate.")

    st.markdown("#### Contribution details")
    contribution_rows = [
        {"Funding source": "Your monthly saving", "Amount per month": proposed_contribution},
        {"Funding source": "Family contributions", "Amount per month": family_monthly},
        {"Funding source": "Irregular-income boost (monthly equivalent)", "Amount per month": estimated_annual_boost_monthly},
    ]
    st.dataframe(
        pd.DataFrame(contribution_rows).assign(**{"Amount per month": lambda d: d["Amount per month"].map(money)}),
        hide_index=True, use_container_width=True,
    )
    if committee_enabled:
        st.caption(f"Committee payout included: {money(committee_payout)} in month {committee_month}. A committee is a funding source, not an investment return, and its payout depends on the committee actually operating as agreed.")

    with st.expander("View calculation assumptions and methodology"):
        st.write(f"- Future goal cost = today's goal cost × (1 + goal inflation) ^ years.")
        st.write(f"- Estimated monthly contribution uses a monthly compounding conversion from the illustrative annual return.")
        st.write(f"- Existing savings are assumed to be available for this goal.")
        st.write(f"- Family contributions and irregular-income boosts are included in the projected contribution amount.")
        st.write(f"- Committee payout is treated as a one-time contribution in the selected month.")
        st.write(f"- The glide path reduces the growth allocation as the goal date approaches.")
        st.write(f"- Simulation uses simplified random monthly returns and a fixed volatility assumption. It excludes taxes, fees, fund-specific risks and changing market conditions.")
        st.write(f"- Illustrative annual return assumptions by category: conventional growth 14%, income 11%, safe 9%; Shariah growth 14%, income 10%, safe 8.5%.")

    st.download_button(
        "Download my plan (CSV)",
        data=pd.DataFrame([
            ["Goal", custom_goal or goal_type],
            ["Investment preference", style],
            ["Current goal cost", current_cost],
            ["Estimated future goal cost", round(future_goal, 2)],
            ["Years to goal", goal_years],
            ["Monthly contribution required (total)", round(needed_monthly, 2)],
            ["Your planned monthly contribution", proposed_contribution],
            ["Estimated annual return assumption", round(expected_return, 4)],
            ["Goal confidence simulation", round(probability, 4)],
        ], columns=["Item", "Value"]).to_csv(index=False).encode("utf-8"),
        file_name="sarmaya_guide_plan.csv",
        mime="text/csv",
        use_container_width=False,
    )


# ---------------------------------------------------------------------
# PAGE 2 — EXPLAIN THE STRATEGY
# ---------------------------------------------------------------------

elif page == "Understand the strategy":
    st.subheader("How Sarmaya Guide makes a recommendation")
    st.markdown(
        "The platform follows a goal-first approach. It does not select an investment only because a user is young or has a high income. It considers the goal deadline, ability to save, willingness to accept fluctuations and the selected investment universe."
    )
    steps = [
        ("01", "Understand the goal", "Identify the purpose, today's cost and the date when the money will be needed."),
        ("02", "Estimate the future cost", "Apply a goal-specific inflation assumption to estimate the amount required at the target date."),
        ("03", "Check suitability", "Review income, expenses, debt commitments and the user's comfort with investment risk."),
        ("04", "Select the investment universe", "Use conventional, Shariah-compliant or a clearly disclosed blended approach."),
        ("05", "Build a date-based portfolio", "Allocate across growth, income and capital-preservation categories, then reduce growth exposure as the deadline approaches."),
        ("06", "Monitor and adjust", "Recalculate when prices, contributions, committee payouts or the user's circumstances change."),
    ]
    for number, title, description in steps:
        with st.container(border=True):
            a, b = st.columns([0.12, 0.88])
            a.markdown(f"### {number}")
            b.markdown(f"**{title}**")
            b.write(description)

    st.markdown("### Understanding the three investment approaches")
    st.markdown(
        """
        **Conventional:** The portfolio may use conventional mutual funds and other eligible instruments. The exact funds would need to be selected from regulated providers and assessed for suitability.

        **Shariah-compliant:** The portfolio uses funds and instruments designed to comply with Islamic principles, such as Shariah-screened equity funds, Islamic income funds and Sukuk. Product-level Shariah certification and oversight matter.

        **Blended:** The user can choose exposure to both investment universes. The app displays the split rather than hiding it inside one percentage. A blended selection does not make a non-compliant product Shariah-compliant.
        """
    )

    st.markdown("### Date-based glide path")
    glide_df = pd.DataFrame([
        ["More than 5 years", 70, 20, 10],
        ["3 to 5 years", 50, 30, 20],
        ["2 to 3 years", 30, 35, 35],
        ["1 to 2 years", 15, 30, 55],
        ["Last 12 months", 5, 15, 80],
        ["Last 3 months", 0, 0, 100],
    ], columns=["Time to goal", "Growth", "Income", "Capital preservation"])
    st.dataframe(
        glide_df.style.format({
            "Growth": "{:.0f}%", "Income": "{:.0f}%", "Capital preservation": "{:.0f}%"
        }),
        hide_index=True, use_container_width=True,
    )
    st.caption("This is the illustrative fixed-deadline glide path from the assignment. Actual allocations require suitability, product availability and regulatory review.")

    st.markdown("### Why the app asks about risk and the deadline")
    st.info(
        "A person saving for a fixed Hajj payment next year has a different investment need from someone saving for a flexible house deposit in ten years. The same portfolio should not automatically be recommended to both."
    )


# ---------------------------------------------------------------------
# PAGE 3 — ABOUT / LIMITATIONS
# ---------------------------------------------------------------------

else:
    st.subheader("About Sarmaya Guide")
    st.write(
        "Sarmaya Guide is a proposed Pakistan-focused robo-advisory and wealth-technology platform. "
        "Its purpose is to help households plan for goals with a known or estimated deadline, while "
        "making investment choices easier to understand."
    )
    st.markdown("### What this prototype demonstrates")
    st.markdown(
        """
        - Goal-based future-cost estimation.
        - Conventional, Shariah-compliant and blended investment preferences.
        - Risk-aware and date-based illustrative allocation.
        - Monthly contribution planning.
        - Committee and family contribution treatment.
        - Scenario projections and a simplified Monte Carlo confidence estimate.
        - Clear explanations of assumptions and limitations.
        """
    )
    st.markdown("### What it does not do")
    st.warning(
        "This is an academic prototype, not a live investment service. It does not connect to a broker, "
        "asset management company, bank, Raast, NADRA or CDC. It does not verify identity, place orders, "
        "hold money, retrieve live NAVs or T-bill rates, or guarantee investment outcomes."
    )
    st.markdown("### Important implementation considerations")
    st.markdown(
        """
        1. **Regulatory model:** A production service would need the appropriate SECP permissions or a licensed partner arrangement, with legal review of the precise activities offered.
        2. **Shariah governance:** Islamic products should be reviewed and approved by qualified Shariah scholars; the app should disclose the relevant fund documentation.
        3. **Data quality:** Goal prices, inflation assumptions, fund NAVs, yields and product information should come from verified sources and display their update dates.
        4. **Suitability:** A production risk assessment should distinguish willingness to take risk from financial ability to bear losses.
        5. **Security and privacy:** Real onboarding would require secure identity checks, consent, encryption, access controls, audit logs and a clear data-retention policy.
        6. **No guaranteed returns:** All projections should be presented as scenarios with risk disclosures, not promises.
        """
    )
    st.markdown("### Suggested future integrations")
    st.markdown(
        "- Licensed asset management companies for fund information and transactions.\n"
        "- Partner banks and authorised payment providers for deposits and withdrawals.\n"
        "- Verified data providers for goal prices and market information.\n"
        "- Identity-verification services for compliant onboarding.\n"
        "- A qualified Shariah adviser for Islamic investment governance."
    )

st.divider()
st.markdown(
    '<p class="small-muted">Sarmaya Guide is an academic demonstration. Investment values can rise or fall. '
    'Past performance and illustrative assumptions do not guarantee future results. Consider fees, taxes, '
    'liquidity, inflation and the possibility of loss before making an investment decision.</p>',
    unsafe_allow_html=True,
)
