
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ================= DATA_CLEAN  =================
CSV_PATH = "tech_layoffs_2026_tracker.csv"

# unlisted companies: stock change is missing, not zero
UNLISTED = ["xAI", "Livspace", "Ergo Insurance"]

SOFTWARE_SECTORS = [
    "Fintech", "Social Media/VR", "Enterprise Software", "CRM/SaaS",
    "Design Software", "E-Commerce", "Social Media", "Logistics Software",
    "Cybersecurity", "Networking/Cybersecurity", "Enterprise SaaS",
    "E-Commerce/Cloud", "AI Research", "Interior Design Tech",
]

KEEP_COLUMNS = [
    "company", "layoff_date", "jobs_cut", "pct_cut", "sector", "sector_group",
    "country", "ai_cited", "reason_stated", "pre_layoff_headcount",
    "stock_change_day_pct", "simultaneous_ai_investment_bn",
    "roles_most_affected", "replacement_roles", "layoffs_2024", "layoffs_2025",
]


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (confirmed events, planned events)."""
    d = raw.drop_duplicates("company").copy()                       # duplicate Algoma Steel row
    is_planned = d["company"].str.contains("Planned")
    planned = d[is_planned].copy()                                  # Meta planned (unconfirmed) cut
    d = d[~is_planned].copy()

    d["layoff_date"] = pd.to_datetime(d["layoff_date"])
    d["pct_cut"] = d["jobs_cut"] / d["pre_layoff_headcount"] * 100  # recomputed percentage
    d.loc[d["company"].isin(UNLISTED), "stock_change_day_pct"] = np.nan
    d["sector_group"] = np.where(
        d["sector"].isin(SOFTWARE_SECTORS), "Software / Internet", "Industrial / Telecom / Other"
    )
    return d[KEEP_COLUMNS].reset_index(drop=True), planned


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    return clean(pd.read_csv(CSV_PATH))


def apply_filters(df, ai_values, groups, countries, jobs_range) -> pd.DataFrame:
    """ai_values: subset of [True, False]."""
    mask = (
        df["ai_cited"].isin(ai_values)
        & df["sector_group"].isin(groups)
        & df["country"].isin(countries)
        & df["jobs_cut"].between(*jobs_range)
    )
    return df[mask].copy()
##########################################################################################################

# ================= ANALYSIS =================
def yearly_totals(d: pd.DataFrame) -> pd.Series:
    return pd.Series({
        "2024 (full year)": d["layoffs_2024"].sum(),
        "2025 (full year)": d["layoffs_2025"].sum(),
        "Q1 2026 (confirmed)": d["jobs_cut"].sum(),
    })


def top_share(d: pd.DataFrame, n: int = 3) -> tuple[pd.DataFrame, float]:
    top = d.nlargest(n, "jobs_cut")[["company", "jobs_cut"]]
    total = d["jobs_cut"].sum()
    return top, (top["jobs_cut"].sum() / total if total else 0.0)


def ai_summary(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("ai_cited").agg(
        companies=("company", "count"),
        jobs_cut=("jobs_cut", "sum"),
        median_pct_cut=("pct_cut", "median"),
        avg_stock_day_pct=("stock_change_day_pct", "mean"),
        ai_investment_bn=("simultaneous_ai_investment_bn", "sum"),
    )
    g = g.reindex([False, True])
    g.index = ["Other reasons", "AI cited"]
    return g.round(2)


def sector_table(d: pd.DataFrame) -> pd.DataFrame:
    return (
        d.groupby(["sector_group", "ai_cited"])
        .agg(companies=("company", "count"),
             with_stock_data=("stock_change_day_pct", "count"),
             avg_stock=("stock_change_day_pct", "mean"))
        .round(2)
    )


def replacement_table(d: pd.DataFrame) -> pd.DataFrame:
    flag = d["replacement_roles"].ne("None announced").map(
        {True: "Replacement roles announced", False: "No replacement announced"})
    ct = pd.crosstab(d["ai_cited"], flag)
    for col in ["No replacement announced", "Replacement roles announced"]:
        if col not in ct.columns:
            ct[col] = 0
    ct = ct[["No replacement announced", "Replacement roles announced"]]
    ct = ct.reindex([False, True]).fillna(0).astype(int)
    ct.index = ["Other reasons", "AI cited"]
    return ct


def top_roles(series: pd.Series, n: int = 6) -> pd.Series:
    return series.dropna().str.split(",").explode().str.strip().value_counts().head(n)


# ================= CHARTS (Plotly) =================
AI_COLOR, OTHER_COLOR = "#4C6EF5", "#ADB5BD"
UP_COLOR, DOWN_COLOR = "#12B886", "#FA5252"
REASON_COLORS = {"AI cited": AI_COLOR, "Other reasons": OTHER_COLOR}
REPLACE_COLORS = {"No replacement announced": OTHER_COLOR, "Replacement roles announced": UP_COLOR}


def _style(fig, title: str = "", height: int = 380):
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=16)),
        height=height,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title_text=""),
        font=dict(size=13),
    )
    fig.update_xaxes(automargin=True, title_standoff=12)
    fig.update_yaxes(automargin=True, title_standoff=12)
    return fig


def _empty(msg: str = "No data for the current filters"):
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, font=dict(size=14))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _style(fig, height=300)


def _with_reason(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(reason=np.where(d["ai_cited"], "AI cited", "Other reasons"))


def _bar(labels, values, colors, title, fmt="{:,.0f}", ytitle=""):
    fig = go.Figure(go.Bar(
        x=list(labels), y=list(values), marker_color=list(colors),
        text=[fmt.format(v) if pd.notna(v) else "n/a" for v in values],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{x}: %{y:,.2f}<extra></extra>"))
    fig.update_yaxes(title_text=ytitle, rangemode="tozero" if min(
        [v for v in values if pd.notna(v)] or [0]) >= 0 else "normal")
    return _style(fig, title)

######################################################################################
# ---- Q1 ----
def chart_yearly(d: pd.DataFrame):
    t = yearly_totals(d)
    fig = _bar(t.index, t.values, ["#CED4DA", "#74C0FC", "#F03E3E"],
               "Jobs cut: 2024 vs 2025 vs Q1 2026", ytitle="Employees laid off")
    return fig


def chart_treemap(d: pd.DataFrame):
    if d.empty:
        return _empty()
    fig = px.treemap(_with_reason(d), path=[px.Constant("Q1 2026"), "reason", "company"],
                     values="jobs_cut", color="reason",
                     color_discrete_map={**REASON_COLORS, "(?)": "rgba(0,0,0,0)"})
    fig.update_traces(textinfo="label+value", root_color="rgba(0,0,0,0)",
                      hovertemplate="%{label}: %{value:,} jobs<extra></extra>")
    return _style(fig, "Who drove the surge? (box size = jobs cut)")
###############################################################################################

# ---- Q2 ----
def chart_jobs_share(d: pd.DataFrame):
    s = ai_summary(d)
    fig = go.Figure(go.Pie(
        labels=s.index, values=s["jobs_cut"].fillna(0), hole=0.62, sort=False,
        marker=dict(colors=[OTHER_COLOR, AI_COLOR]), textinfo="percent",
        hovertemplate="%{label}: %{value:,} jobs<extra></extra>"))
    fig.add_annotation(text=f"<b>{int(s['jobs_cut'].sum()):,}</b><br>jobs", showarrow=False, font=dict(size=16))
    return _style(fig, "Share of jobs cut")


def chart_median_cut(d: pd.DataFrame):
    s = ai_summary(d)
    return _bar(s.index, s["median_pct_cut"], [OTHER_COLOR, AI_COLOR],
                "Median % of workforce cut", fmt="{:.1f}%", ytitle="% of workforce")


def chart_stock_by_reason(d: pd.DataFrame):
    s = ai_summary(d)
    colors = [UP_COLOR if v > 0 else DOWN_COLOR for v in s["avg_stock_day_pct"].fillna(0)]
    fig = _bar(s.index, s["avg_stock_day_pct"], colors, "Avg stock move on announcement day",
               fmt="{:+.2f}%", ytitle="%")
    fig.add_hline(y=0, line_color="gray", line_width=1)
    return fig

###################################################################################
# ---- Q3 ----
def chart_sector_groups(d: pd.DataFrame):
    x = _with_reason(d).dropna(subset=["stock_change_day_pct"])
    if x.empty:
        return _empty()
    fig = px.strip(x, x="sector_group", y="stock_change_day_pct", color="reason",
                   hover_name="company", stripmode="group", color_discrete_map=REASON_COLORS,
                   labels={"stock_change_day_pct": "Stock move on day (%)", "sector_group": ""})
    fig.update_traces(marker=dict(size=13, line=dict(width=1, color="white")))
    fig.add_hline(y=0, line_color="gray", line_width=1, line_dash="dot")
    return _style(fig, "Each dot = one company (hover to see the name)", height=420)

##########################################################################################################
# ---- Q4 ----
def chart_top_pct(d: pd.DataFrame, n: int = 7):
    top = d.nlargest(n, "pct_cut").sort_values("pct_cut")
    if top.empty:
        return _empty()
    top = _with_reason(top).assign(label=lambda t: [
        f"{p:.0f}%  |  stock " + ("n/a" if pd.isna(s) else f"{s:+.1f}%")
        for p, s in zip(t["pct_cut"], t["stock_change_day_pct"])])
    fig = px.bar(top, x="pct_cut", y="company", color="reason", orientation="h", text="label",
                 color_discrete_map=REASON_COLORS, category_orders={"company": top["company"].tolist()},
                 labels={"pct_cut": "Workforce cut (%)", "company": ""})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, max(55, top["pct_cut"].max() * 1.6)])
    return _style(fig, f"Top {len(top)} by % of workforce cut", height=420)


def chart_bubble(d: pd.DataFrame):
    x = _with_reason(d).dropna(subset=["stock_change_day_pct"])
    if x.empty:
        return _empty()
    x = x.assign(label=np.where((x["jobs_cut"] >= 4000) | (x["pct_cut"] >= 25), x["company"], ""))
    fig = px.scatter(x, x="pct_cut", y="stock_change_day_pct", size="jobs_cut", color="reason",
                     hover_name="company", text="label", size_max=55, color_discrete_map=REASON_COLORS,
                     labels={"pct_cut": "% of workforce cut", "stock_change_day_pct": "Stock move on day (%)",
                             "jobs_cut": "Jobs cut"})
    fig.update_traces(textposition="top center", marker=dict(opacity=0.8, line=dict(width=1, color="white")))
    fig.add_hline(y=0, line_color="gray", line_width=1, line_dash="dot")
    return _style(fig, "Size of cut vs market reaction (bubble = jobs cut)", height=420)

###############################################################################################################################
# ---- Q5 ----
def chart_replacement(d: pd.DataFrame):
    ct = replacement_table(d)
    long = ct.reset_index(names="reason").melt(id_vars="reason", var_name="status", value_name="companies")
    fig = px.bar(long, y="reason", x="companies", color="status", orientation="h", text="companies",
                 color_discrete_map=REPLACE_COLORS, labels={"reason": "", "companies": "Companies", "status": ""})
    fig.update_traces(textposition="inside", insidetextanchor="middle")
    fig.update_layout(barmode="stack")
    return _style(fig, "Replacement roles announced?")


def _roles_bar(series: pd.Series, color: str, title: str):
    if series.empty:
        return _empty("No roles listed")
    s = series.sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=color,
                           text=s.values, textposition="outside", cliponaxis=False))
    fig.update_xaxes(title_text="Companies", dtick=1, range=[0, s.max() + 1])
    return _style(fig, title)


def chart_roles_affected(d: pd.DataFrame):
    return _roles_bar(top_roles(d["roles_most_affected"]), DOWN_COLOR, "Roles most affected")


def chart_roles_replacement(d: pd.DataFrame):
    r = top_roles(d.loc[d["replacement_roles"].ne("None announced"), "replacement_roles"])
    return _roles_bar(r, UP_COLOR, "Replacement roles announced")

############################################################################################################################################



# ================= PAGE 4: RULE-BASED DATA ASSISTANT =================
def answer_data_question(question: str, layoffs: pd.DataFrame,
                         jobs: pd.DataFrame) -> str:
    """
    Answer supported questions directly from the two datasets.
    This is a rule-based assistant: Python/Pandas, no external AI API.
    """
    q = question.lower().strip()

    # ---------- JOB MARKET QUESTIONS ----------
    if any(word in q for word in ["job", "posting", "role", "career", "وظيف", "وظائف"]):
        if jobs.empty:
            return "The Job Market dataset is empty."

        if any(word in q for word in ["experience", "senior", "entry", "mid level", "خبرة"]):
            if not {"ai_role_category", "experience_level"}.issubset(jobs.columns):
                return "The required experience columns are not available."
            counts = pd.crosstab(jobs["ai_role_category"], jobs["experience_level"])
            if counts.empty:
                return "There is no experience-level information to analyze."
            role = counts.sum(axis=1).idxmax()
            levels = counts.loc[role].sort_values(ascending=False)
            return (
                f"The role category with the most postings is **{role}**. "
                f"Its most common experience level is **{levels.index[0]}** "
                f"({int(levels.iloc[0]):,} postings)."
            )

        if any(word in q for word in ["2024", "2026", "growth", "increase", "decrease", "change", "trend"]):
            if not {"work_year", "ai_role_category"}.issubset(jobs.columns):
                return "The year and role-category columns are not available."
            counts = jobs[jobs["work_year"].isin([2024, 2026])].groupby(
                ["ai_role_category", "work_year"]
            ).size().unstack(fill_value=0)
            if 2024 not in counts.columns or 2026 not in counts.columns:
                return "The dataset needs postings from both 2024 and 2026 for this comparison."
            counts["change"] = counts[2026] - counts[2024]
            role = counts["change"].idxmax()
            return (
                f"**{role}** had the largest increase in postings by count "
                f"between 2024 and 2026: {int(counts.loc[role, 2024]):,} in 2024 "
                f"versus {int(counts.loc[role, 2026]):,} in 2026 "
                f"(change: +{int(counts.loc[role, 'change']):,}). "
                "This compares raw posting counts, not market share."
            )

        if "ai_role_category" in jobs.columns:
            counts = jobs["ai_role_category"].value_counts()
            if counts.empty:
                return "No job-category records were found."
            if any(word in q for word in ["most", "highest", "top", "demand", "popular", "أكثر"]):
                return (
                    f"**{counts.index[0]}** has the most job postings in the dataset "
                    f"({int(counts.iloc[0]):,} postings)."
                )
            return (
                f"The Job Market dataset contains **{len(jobs):,} postings** "
                f"across **{jobs['ai_role_category'].nunique()} role categories**. "
                f"The largest category is **{counts.index[0]}** "
                f"({int(counts.iloc[0]):,} postings)."
            )

    # ---------- LAYOFF QUESTIONS ----------
    if layoffs.empty:
        return "The Layoffs dataset is empty."

    if any(word in q for word in ["ai", "artificial intelligence", "ذكاء اصطناعي"]):
        summary = ai_summary(layoffs)
        if any(word in q for word in ["compare", "more", "difference", "مقارنة"]):
            other = int(summary.loc["Other reasons", "jobs_cut"])
            ai = int(summary.loc["AI cited", "jobs_cut"])
            winner = "AI-cited companies" if ai > other else "companies citing other reasons"
            return (
                f"AI-cited companies recorded **{ai:,} jobs cut**, compared with "
                f"**{other:,}** for companies citing other reasons. "
                f"The higher total is from **{winner}**. "
                "This is a descriptive comparison and does not prove that AI caused the layoffs."
            )
        count = int(layoffs["ai_cited"].sum())
        return (
            f"**{count} of {len(layoffs)} companies** in the confirmed layoffs dataset "
            "cited AI as a reason. The dataset records stated reasons; it does not independently "
            "verify that AI caused each layoff."
        )

    if any(word in q for word in ["stock", "share price", "market reaction", "سهم"]):
        stock = layoffs["stock_change_day_pct"].dropna()
        if stock.empty:
            return "There is no available stock-change data for the current layoffs records."
        avg = stock.mean()
        direction = "increased" if avg > 0 else "decreased" if avg < 0 else "was unchanged"
        return (
            f"The average stock move on the layoff announcement day was **{avg:+.2f}%** "
            f"across **{len(stock)} companies with stock data**. On average, it {direction}. "
            "This does not establish that the layoff announcement caused the stock move."
        )

    if any(word in q for word in ["country", "countries", "location", "دولة", "بلد"]):
        if "country" not in layoffs.columns:
            return "Country information is not available."
        totals = layoffs.groupby("country")["jobs_cut"].sum().sort_values(ascending=False)
        if totals.empty:
            return "No country-level layoff data was found."
        return (
            f"**{totals.index[0]}** has the highest total recorded layoffs "
            f"({int(totals.iloc[0]):,} jobs) in this dataset."
        )

    if any(word in q for word in ["sector", "industry", "القطاع", "صناعة"]):
        col = "sector" if "sector" in layoffs.columns else "sector_group"
        totals = layoffs.groupby(col)["jobs_cut"].sum().sort_values(ascending=False)
        if totals.empty:
            return "No sector-level layoff data was found."
        return (
            f"**{totals.index[0]}** has the highest total recorded layoffs "
            f"({int(totals.iloc[0]):,} jobs) in this dataset."
        )

    if any(word in q for word in ["company", "companies", "organization", "شركة", "شركات"]):
        top = layoffs.nlargest(1, "jobs_cut")
        if top.empty:
            return "No company-level layoff records were found."
        row = top.iloc[0]
        return (
            f"**{row['company']}** has the largest recorded layoff in this dataset: "
            f"**{int(row['jobs_cut']):,} jobs**."
        )

    if any(word in q for word in ["2024", "2025", "2026", "year", "سن"]):
        totals = yearly_totals(layoffs)
        return (
            "Recorded totals: "
            + "; ".join(f"**{name}: {int(value):,} jobs**" for name, value in totals.items())
            + ". Note that 2024 and 2025 are full-year figures, while 2026 is Q1 confirmed events."
        )

    if any(word in q for word in ["total", "how many", "number", "إجمالي", "عدد"]):
        return (
            f"The confirmed layoffs dataset contains **{len(layoffs)} companies/events** "
            f"and **{int(layoffs['jobs_cut'].sum()):,} jobs cut**."
        )

    return (
        "I can answer specific questions from the available datasets. Try one of these:\n\n"
        "- Which sector had the highest layoffs?\n"
        "- Which company cut the most jobs?\n"
        "- How many companies cited AI?\n"
        "- Compare AI-cited and other layoffs.\n"
        "- Which country had the highest layoffs?\n"
        "- Which job category has the most postings?\n"
        "- Which job category increased most from 2024 to 2026?\n"
        "- What experience level is most common?"
    )


def render_data_assistant():
    st.title("💬 Market Data Assistant")
    st.caption(
        "Ask questions about the Layoffs and Tech Job Market datasets. "
        "Answers are calculated with Python and Pandas — no external AI API."
    )

    try:
        layoffs, _ = load_data()
        jobs = load_jobs()
    except Exception as exc:
        st.error("The assistant could not load one of the datasets. Check the CSV files and their paths.")
        st.caption(f"Technical details: {type(exc).__name__}")
        return

    st.info(
        "This assistant answers a fixed set of supported questions from the available columns. "
        "It does not understand every free-form question like an LLM."
    )

    suggestions = [
        "Which sector had the highest layoffs?",
        "Which company cut the most jobs?",
        "How many companies cited AI?",
        "Compare AI-cited and other layoffs.",
        "Which job category has the most postings?",
        "Which job category increased most from 2024 to 2026?",
    ]

    st.markdown("**Try asking:**")
    cols = st.columns(2)
    for i, prompt in enumerate(suggestions):
        if cols[i % 2].button(prompt, key=f"assistant_suggestion_{i}", use_container_width=True):
            st.session_state["assistant_pending_question"] = prompt

    if "assistant_messages" not in st.session_state:
        st.session_state["assistant_messages"] = []

    if st.button("Clear conversation", key="clear_assistant_chat"):
        st.session_state["assistant_messages"] = []
        st.session_state.pop("assistant_pending_question", None)
        st.rerun()

    for message in st.session_state["assistant_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    typed_question = st.chat_input("Ask about layoffs or the tech job market...")
    question = typed_question or st.session_state.pop("assistant_pending_question", None)

    if question:
        st.session_state["assistant_messages"].append(
            {"role": "user", "content": question}
        )
        answer = answer_data_question(question, layoffs, jobs)
        st.session_state["assistant_messages"].append(
            {"role": "assistant", "content": answer}
        )
        st.rerun()



# # ================= APP =================
st.markdown(
    """<style>
    .qa-answer { background:#f1f5fb; border-left:4px solid #4C6EF5; padding:12px 16px;
                 border-radius:6px; color:#1b2a41; line-height:1.8; margin-top:8px; }
    .qa-answer small { color:#55657f; }
    </style>""",
    unsafe_allow_html=True,
)



def show(fig):
    st.plotly_chart(fig, width="stretch")
#############################################################################################################################################




##############################################################################
# PART A  -  paste this ABOVE the line "# ================= APP ================="
##############################################################################

# ================= MARKET PAGE (AI Job Market & Salaries) =================
JOBS_CSV_PATH = "ai_job_market_salary_global_2020_2026_01-selected-columns.csv"


@st.cache_data
def load_jobs() -> pd.DataFrame:
    return pd.read_csv(JOBS_CSV_PATH)


# ---- analysis (same steps as the notebook) ----


def share_shift(jobs: pd.DataFrame) -> pd.DataFrame:
    pct_2024 = jobs[jobs["work_year"] == 2024]["ai_role_category"].value_counts(normalize=True) * 100
    pct_2026 = jobs[jobs["work_year"] == 2026]["ai_role_category"].value_counts(normalize=True) * 100
    t = pd.DataFrame({"pct_2024": pct_2024, "pct_2026": pct_2026}).fillna(0).round(1)
    t["pct_diff"] = (t["pct_2026"] - t["pct_2024"]).round(1)
    t = t.sort_values("pct_diff", ascending=True).reset_index()
    t.columns = ["ai_role_category", "pct_2024", "pct_2026", "pct_diff"]
    t["direction"] = t["pct_diff"].apply(lambda x: "Increase" if x >= 0 else "Decrease")
    return t


def experience_share(jobs: pd.DataFrame) -> pd.DataFrame:
    exp = pd.crosstab(jobs["ai_role_category"], jobs["experience_level"], normalize="index") * 100
    exp = exp[["Entry Level", "Mid Level", "Senior", "Executive"]].round(1)
    return exp.reset_index().melt(id_vars="ai_role_category", var_name="experience_level", value_name="pct")


def postings_by_year(jobs: pd.DataFrame) -> pd.DataFrame:
    d = jobs[jobs["work_year"].isin([2024, 2026])]
    counts = d.pivot_table(index="ai_role_category", columns="work_year",
                           values="job_id", aggfunc="count").sort_values(2026)
    counts["change_%"] = ((counts[2026] / counts[2024] - 1) * 100).round(1)
    return counts


# ---- charts ----
def chart_share_shift(t: pd.DataFrame):
    fig = px.bar(t, x="pct_diff", y="ai_role_category", color="direction", orientation="h",
                 text=t["pct_diff"].apply(lambda x: f"{x:+.1f}%"),
                 labels={"pct_diff": "Change in Share (Percentage Points)", "ai_role_category": "Role Category"},
                 color_discrete_map={"Increase": "#2e8b57", "Decrease": "#d9534f"})
    fig.update_traces(textposition="outside", cliponaxis=False)
    return _style(fig, "Share Shift (%) by Role Category: 2026 vs. 2024", height=440)


def chart_experience(exp_long: pd.DataFrame):
    levels = ["Entry Level", "Mid Level", "Senior", "Executive"]
    colors = {"Entry Level": "#BAC8FF", "Mid Level": "#748FFC", "Senior": "#4C6EF5", "Executive": "#2B3FA8"}
    fig = px.bar(exp_long, x="pct", y="ai_role_category", color="experience_level", orientation="h",
                 barmode="stack", color_discrete_map=colors, category_orders={"experience_level": levels},
                 text=exp_long["pct"].apply(lambda x: f"{x:.1f}%" if x >= 6 else ""),
                 labels={"pct": "Share Within Category (%)", "ai_role_category": "Role Category",
                         "experience_level": "Experience Level"})
    for tr in fig.data:
        tr.textfont.color = "#1b2a41" if tr.name == "Entry Level" else "white"
    return _style(fig, "Experience Level Share Within Each Role Category (%)", height=480)


def chart_postings(counts: pd.DataFrame):
    fig = go.Figure()
    for year, color in [(2024, "#ADB5BD"), (2026, "#4C6EF5")]:
        fig.add_bar(y=counts.index, x=counts[year], name=str(year), orientation="h",
                    marker_color=color, text=counts[year], textposition="outside", cliponaxis=False)
    fig.update_layout(barmode="group")
    return _style(fig, "Number of job postings by role type: 2024 vs 2026", height=520)

#*******************************************************#

####################################################################################################################################

############################
page = st.sidebar.radio(
    "Select Dashboard Page:",
    ["📉 Tech Layoffs Q1 2026", "🤖 AI Job Market & Salaries (2020–2026)", "AI Market Intelligence Assistant", "🏛️ About & Supervision"])

if page == "📉 Tech Layoffs Q1 2026":
    # ---------- data + sidebar filters ----------
    st.image("layoff.png", width=700)

    df_all, planned = load_data()

    st.sidebar.header("Filters")
    reason = st.sidebar.multiselect(
        "Layoff reason", ["AI cited", "Other reasons"], default=["AI cited", "Other reasons"])
    ai_values = [r == "AI cited" for r in reason]

    groups = st.sidebar.multiselect(
        "Sector group", sorted(df_all["sector_group"].unique()),
        default=sorted(df_all["sector_group"].unique()))
    countries = st.sidebar.multiselect(
        "Country", sorted(df_all["country"].unique()), default=sorted(df_all["country"].unique()))
    lo, hi = int(df_all["jobs_cut"].min()), int(df_all["jobs_cut"].max())
    jobs_range = st.sidebar.slider("Jobs cut", lo, hi, (lo, hi), step=50)
    st.sidebar.caption("Confirmed events only: Meta's planned 16,000 cut and the duplicate Algoma Steel row are excluded.")

    df = apply_filters(df_all, ai_values, groups, countries, jobs_range)
    ####################################################################################################################################################################
    # ---------- header ----------
    st.title("📉 Tech Layoffs Q1 2026: Is AI Really the Reason?")
    st.caption("28 layoff events compiled from news (as of March 18, 2026). Small sample of the most-covered events: "
               "results are descriptive and do not generalize to the whole market. Click a question to see the charts.")

    if df.empty:
        st.warning("No companies match the current filters. Widen your selection in the sidebar.")
        st.stop()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Companies", len(df))
    k2.metric("Total jobs cut", f"{df['jobs_cut'].sum():,}")
    k3.metric("Cited AI", f"{int(df['ai_cited'].sum())} of {len(df)}")
    k4.metric("Avg stock move on day", f"{df['stock_change_day_pct'].mean():+.2f}%"
              if df["stock_change_day_pct"].notna().any() else "n/a")
    st.divider()

    # ---------- Q&A (click a question to reveal its charts) ----------
    with st.expander("1) How many jobs were cut in Q1 2026 compared with 2024 and 2025?"):
        c1, c2 = st.columns([1, 1.4])
        with c1:
            show(chart_yearly(df))
        with c2:
            show(chart_treemap(df))
        # answer(q1_answer(df))

    with st.expander("2) Did companies that cited AI cut more jobs?"):
        c1, c2, c3 = st.columns(3)
        with c1:
            show(chart_jobs_share(df))
        with c2:
            show(chart_median_cut(df))
        with c3:
            show(chart_stock_by_reason(df))
        # answer(q2_answer(df))

    with st.expander("3) Is the stock reaction due to AI, or to the type of sector?"):
        show(chart_sector_groups(df))
        # answer(q3_answer(df))

    with st.expander("4) Which companies cut the largest share of their workforce?"):
        n_top = min(7, len(df))
        c1, c2 = st.columns([1.1, 1])
        with c1:
            show(chart_top_pct(df, n_top))
        with c2:
            show(chart_bubble(df))
        #   answer(q4_answer(df, n_top))

    with st.expander("5) Are the jobs disappearing or being replaced?"):
        c1, c2, c3 = st.columns(3)
        with c1:
            show(chart_replacement(df))
        with c2:
            show(chart_roles_affected(df))
        with c3:
            show(chart_roles_replacement(df))
        #       answer(q5_answer(df))

    with st.expander("View cleaned data"):
        st.dataframe(df.drop(columns=["reason_stated"]), width="stretch")
###########################################################################################################################################################################


##############################################################################
# PART B  -  replace the "pass" under the second elif with this
##############################################################################

elif page == "🤖 AI Job Market & Salaries (2020–2026)":
    jobs_all = load_jobs()
    st.image("Jobs_Market.png", width=700)

    with st.expander("1) Which job types gained or lost share of postings between 2024 and 2026?"):
        show(chart_share_shift(share_shift(jobs_all)))

    with st.expander("2) What experience level does each job type look for?"):
        show(chart_experience(experience_share(jobs_all)))

    with st.expander("3) How many postings did each job type have in 2024 vs 2026?"):
        show(chart_postings(postings_by_year(jobs_all)))




###############################################################################################################################
elif page == "AI Market Intelligence Assistant":
    render_data_assistant()


elif page == "🏛️ About & Supervision":
  st.title("🏛️ About & Supervision")
  st.caption(
      "Portfolio analytics project developed during the NTI (Creativa) training"
      " program."
  )
  st.divider()

  col1, col2 = st.columns(2)

  base_dir = Path(__file__).parent
  creativa_logo = base_dir / "creativa.jpg"
  nti_logo = base_dir / "nti.jpg"

  with col1:
    if creativa_logo.exists():
      st.image(str(creativa_logo), width=220)
    st.subheader("Creativa")
    st.write(
        "Digital innovation and entrepreneurship hub hosting the training"
        " environment."
    )

  with col2:
    if nti_logo.exists():
      st.image(str(nti_logo), width=220)
    st.subheader("NTI — National Telecommunication Institute")
    st.write(
        "Technical supervision, curriculum guidance, and practical analytics"
        " mentorship."
    )

  st.divider()

  st.info(
      "This interactive analytics dashboard was developed as part of a"
      " practical data analysis and data science training program under the"
      " supervision of the **National Telecommunication Institute (NTI)** and"
      " **Creativa**, showcasing end-to-end data cleaning, exploratory"
      " analysis, and interactive visualization workflows."
  )
