
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Tech Layoffs Q1 2026", page_icon="📉", layout="wide")

# ================= DATA =================
CSV_PATH = Path(__file__).parent / "tech_layoffs_2026_tracker.csv"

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



# ================= ANSWERS =================
def _f(x, nd=2, signed=False):
    if pd.isna(x):
        return "n/a"
    return f"{x:+.{nd}f}" if signed else f"{x:,.{nd}f}"


def q1_answer(d: pd.DataFrame) -> str:
    t = yearly_totals(d)
    top, share = top_share(d, 3)
    names = " + ".join(f"{r.company} ({r.jobs_cut:,})" for r in top.itertuples())
    r25 = f"{t.iloc[2] / t.iloc[1]:.1f}x" if t.iloc[1] else "n/a"
    r24 = f"{t.iloc[2] / t.iloc[0]:.1f}x" if t.iloc[0] else "n/a"
    return (
        f"The selected companies cut <b>{t.iloc[2]:,}</b> confirmed jobs in Q1 2026, versus "
        f"{t.iloc[1]:,} in 2025 and {t.iloc[0]:,} in 2024 (about <b>{r25}</b> and <b>{r24}</b>).<br>"
        f"Top 3 events: {names} = <b>{share:.0%}</b> of the total, so the surge is driven by a few giant cases.<br>"
        f"<small>2024/2025 figures cover these same companies only, not the whole market.</small>"
    )


def q2_answer(d: pd.DataFrame) -> str:
    s = ai_summary(d)
    if s["companies"].fillna(0).min() == 0:
        return "The current filters contain only one group, so there is nothing to compare. Select both in the sidebar."
    a, o = s.loc["AI cited"], s.loc["Other reasons"]
    return (
        f"<b>AI cited</b> ({int(a.companies)} companies): <b>{int(a.jobs_cut):,}</b> jobs cut, median cut "
        f"<b>{_f(a.median_pct_cut, 1)}%</b> of workforce, avg stock move <b>{_f(a.avg_stock_day_pct, signed=True)}%</b>, "
        f"AI investment <b>${_f(a.ai_investment_bn, 1)}B</b>.<br>"
        f"<b>Other reasons</b> ({int(o.companies)} companies): <b>{int(o.jobs_cut):,}</b> jobs, "
        f"<b>{_f(o.median_pct_cut, 1)}%</b>, stock <b>{_f(o.avg_stock_day_pct, signed=True)}%</b>, "
        f"investment <b>${_f(o.ai_investment_bn, 1)}B</b>.<br>"
        f"<small>Correlation, not causation. Meta's investment is counted once; unlisted companies are excluded from the stock average.</small>"
    )


def q3_answer(d: pd.DataFrame) -> str:
    t = sector_table(d)["avg_stock"]
    sw = "Software / Internet"
    try:
        ai, other = t.loc[(sw, True)], t.loc[(sw, False)]
    except KeyError:
        return "The current filters do not include software companies from both groups, so a within-sector comparison is not possible."
    return (
        f"Inside Software / Internet alone: AI-citing companies moved <b>{_f(ai, signed=True)}%</b> vs "
        f"<b>{_f(other, signed=True)}%</b> for the rest. Part of the overall gap comes from sector mix "
        f"(industrial and telecom stocks were weaker); the remainder is associated with citing AI.<br>"
        f"<small>Very small sample: a signal, not proof.</small>"
    )


def q4_answer(d: pd.DataFrame, n: int = 7) -> str:
    top = d.nlargest(n, "pct_cut")
    if top.empty:
        return "-"
    first = top.iloc[0]
    extra = ""
    amazon = d[d["company"] == "Amazon"]
    if not amazon.empty:
        r = amazon.iloc[0]
        extra = (f"<br>Absolute numbers can mislead: Amazon cut {int(r.jobs_cut):,} jobs, "
                 f"but that is only <b>{r.pct_cut:.1f}%</b> of its workforce.")
    return (
        f"Highest cut: <b>{first.company}</b> with <b>{first.pct_cut:.0f}%</b> of its workforce "
        f"(stock: {_f(first.stock_change_day_pct, 1, True)}%).{extra}<br>"
        f"<small>This describes the companies shown only; do not generalize to the rest.</small>"
    )


def q5_answer(d: pd.DataFrame) -> str:
    ct = replacement_table(d)
    ai, ot = ct.loc["AI cited"], ct.loc["Other reasons"]
    ai_n, ot_n = ai.sum(), ot.sum()
    if ai_n == 0 or ot_n == 0:
        return "The current filters contain only one group, so there is nothing to compare."
    return (
        f"<b>{ai['Replacement roles announced']} of {ai_n}</b> companies citing AI announced replacement roles, "
        f"versus <b>{ot['Replacement roles announced']} of {ot_n}</b> for the others. "
        f"AI is linked more to <b>reshaping</b> the workforce than to pure cuts.<br>"
        f"<small>Caveat: the data records replacement roles that were <b>announced</b>, not confirmed hiring.</small>"
    )


# ================= APP =================
st.markdown(
    """<style>
    .qa-answer { background:#f1f5fb; border-left:4px solid #4C6EF5; padding:12px 16px;
                 border-radius:6px; color:#1b2a41; line-height:1.8; margin-top:8px; }
    .qa-answer small { color:#55657f; }
    </style>""",
    unsafe_allow_html=True,
)

LOGO = Path(__file__).parent / "layoff.png"
if LOGO.exists():
    st.image(str(LOGO), width=700)


def answer(html: str):
    st.markdown(f"<div class='qa-answer'>{html}</div>", unsafe_allow_html=True)


def show(fig):
    st.plotly_chart(fig, width="stretch")


# ---------- data + sidebar filters ----------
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
    answer(q1_answer(df))

with st.expander("2) Did companies that cited AI cut more jobs?"):
    c1, c2, c3 = st.columns(3)
    with c1:
        show(chart_jobs_share(df))
    with c2:
        show(chart_median_cut(df))
    with c3:
        show(chart_stock_by_reason(df))
    answer(q2_answer(df))

with st.expander("3) Is the stock reaction due to AI, or to the type of sector?"):
    show(chart_sector_groups(df))
    answer(q3_answer(df))

with st.expander("4) Which companies cut the largest share of their workforce?"):
    n_top = min(7, len(df))
    c1, c2 = st.columns([1.1, 1])
    with c1:
        show(chart_top_pct(df, n_top))
    with c2:
        show(chart_bubble(df))
    answer(q4_answer(df, n_top))

with st.expander("5) Are the jobs disappearing or being replaced?"):
    c1, c2, c3 = st.columns(3)
    with c1:
        show(chart_replacement(df))
    with c2:
        show(chart_roles_affected(df))
    with c3:
        show(chart_roles_replacement(df))
    answer(q5_answer(df))

with st.expander("View cleaned data"):
    st.dataframe(df.drop(columns=["reason_stated"]), width="stretch")
