import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px

# Shared presentation palette (does not affect model or dataset).
import plotly.graph_objects as go
import plotly.io as pio
professional_template = go.layout.Template(pio.templates["plotly_white"])
professional_template.layout.update(
    colorway=["#176B5B", "#64748B", "#B28A4D", "#3D8D83", "#536C92", "#A36D61", "#8B8F52"],
    font=dict(family="Arial, sans-serif", color="#24332F", size=13),
    paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
    xaxis=dict(gridcolor="#E5EBE8", zerolinecolor="#D5DFDA"),
    yaxis=dict(gridcolor="#E5EBE8", zerolinecolor="#D5DFDA"),
    hoverlabel=dict(bgcolor="#FFFFFF", font_color="#24332F"),
)
pio.templates["cricketiq_professional"] = professional_template
px.defaults.template = "cricketiq_professional"

import streamlit as st

st.set_page_config(page_title="CricketIQ | Cricket Analytics", layout="wide", initial_sidebar_state="expanded")
ROOT = Path(__file__).resolve().parent
import sys
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
import iq_intelligence as iq

st.markdown("""<style>
.block-container {max-width:1440px;padding-top:2.2rem;padding-bottom:3rem}
[data-testid="stSidebar"] {border-right:1px solid rgba(100,116,139,.20)}
[data-testid="stMetric"] {background:var(--secondary-background-color,#FFFFFF);border:1px solid rgba(100,116,139,.22);border-radius:12px;padding:16px 18px;min-height:112px;box-shadow:0 2px 5px rgba(15,23,42,.035)}
[data-testid="stMetricLabel"] p {font-size:.86rem;font-weight:500}
[data-testid="stMetricValue"] {font-weight:650;font-variant-numeric:tabular-nums;letter-spacing:-.035em}
h1,h2,h3 {letter-spacing:-.028em}
[data-testid="stSidebarNav"] {padding-bottom:.6rem}
/* Emphasize navigation section headings, not the page links. */
[data-testid="stSidebarNav"] [data-testid="stSidebarNavSectionHeader"],
[data-testid="stSidebarNav"] [data-testid="stSidebarNavSectionHeader"] *,
[data-testid="stSidebarNav"] [data-testid="stSidebarNavSection"] > :first-child:not(ul):not(a):not(li),
[data-testid="stSidebarNav"] [data-testid="stSidebarNavSection"] > :first-child:not(ul):not(a):not(li) :is(span,p),
[data-testid="stSidebarNav"] :is(button,[role="button"]):not([data-testid="stSidebarNavViewButton"]),
[data-testid="stSidebarNav"] :is(button,[role="button"]):not([data-testid="stSidebarNavViewButton"]) :is(span,p) {
    font-weight: 700 !important;
    color: #123B36 !important;
}

[data-testid="stChatMessage"] {border:1px solid rgba(100,116,139,.18);border-radius:12px}
.hero {background:#123B36;color:#FFFFFF;padding:30px 34px;border:1px solid #174D45;border-radius:14px;margin:6px 0 25px}
.hero h1 {color:#FFFFFF!important;font-size:clamp(1.75rem,3.1vw,2.65rem);margin:0 0 12px;line-height:1.18}
.hero p {color:#D9E9E4;font-size:1.04rem;max-width:920px;margin:8px 0 0;line-height:1.6}
.hero p:last-child {color:#B8D7CC;font-size:.86rem;margin-top:16px}
@media(max-width:650px){.block-container{padding-top:1.3rem}.hero{padding:22px}.hero p{font-size:.96rem}[data-testid="stMetric"]{padding:12px;min-height:95px}}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    data = pd.read_csv(ROOT / "ipl_batting_features.csv", low_memory=False)
    needed = {"player", "date", "team", "opponent", "venue", "runs", "balls", "strike_rate"}
    missing = needed - set(data.columns)
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    for col in ("runs", "balls", "strike_rate"):
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["player", "date", "runs"]).copy()
    for col in ("player", "team", "opponent", "venue"):
        data[col] = data[col].fillna("Unknown").astype(str).str.strip()
    sort_cols = ["date"] + (["match_id"] if "match_id" in data else [])
    return data.sort_values(sort_cols).reset_index(drop=True)

@st.cache_data
def load_metrics():
    with (ROOT / "model_metrics.json").open(encoding="utf-8") as f:
        return json.load(f)

@st.cache_resource
def load_model():
    return joblib.load(ROOT / "model.joblib")


def batting_data():
    try:
        data = load_data()
        if data.empty:
            raise ValueError("Empty batting dataset")
        return data
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.error(f"Unable to load IPL batting data: {exc}")
        st.stop()

@st.cache_data
def load_bowling(path, stamp):
    data = pd.read_csv(path, low_memory=False)
    needed = {"player", "date", "team", "opponent", "venue", "runs", "balls", "wickets", "dots"}
    if needed - set(data.columns):
        raise ValueError("Bowling columns missing")
    data["date"] = pd.to_datetime(data.date, errors="coerce")
    for c in ["runs", "balls", "wickets", "dots"]:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    return data.dropna(subset=list(needed)).sort_values("date")

def home_page():
    df = batting_data()
    st.title("CricketIQ")
    st.caption("Batting & bowling analytics | Machine learning | Generative AI | M.Sc. Data Science")
    st.markdown("""<div class="hero"><h1>Cricket intelligence, all in one place.</h1>
    <p>Explore IPL batting and bowling performance, predict runs and wickets, and ask the AI Assistant for data-driven insights.</p>
    <p>Machine learning · GPT-OSS via Groq · Interactive analytics</p></div>""", unsafe_allow_html=True)
    st.subheader("Batting overview")
    a, b, c, d = st.columns(4)
    a.metric("Batters in records", f"{df.player.nunique():,}")
    b.metric("Batting innings", f"{len(df):,}")
    c.metric("Runs in records", f"{df.runs.sum():,.0f}")
    d.metric("Batting teams", f"{df.team.nunique():,}")
    st.subheader("Bowling overview")
    try:
        @st.cache_data
        def bowling_overview(path, stamp):
            return pd.read_csv(path, usecols=["player", "wickets", "balls", "runs", "date"], parse_dates=["date"])
        path = ROOT / "ipl_bowling_records.csv"
        bowling = bowling_overview(str(path), path.stat().st_mtime_ns)
        if bowling.empty: raise ValueError("Empty bowling dataset")
        a, b, c, d = st.columns(4)
        a.metric("Bowlers in records", f"{bowling.player.nunique():,}")
        b.metric("Bowling innings", f"{len(bowling):,}")
        c.metric("Wickets in records", f"{bowling.wickets.sum():,.0f}")
        balls = bowling.balls.sum()
        d.metric("Aggregate economy", f"{6*bowling.runs.sum()/balls:.2f}" if balls > 0 else "N/A")
        st.caption(f"Bowling records: {bowling.date.min().date()} to {bowling.date.max().date()}. Economy is runs conceded per six legal balls.")
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("Bowling overview unavailable. Check ipl_bowling_records.csv in the project folder.")
    st.subheader("Explore the platform")
    left, right = st.columns(2)
    with left:
        st.markdown("**Player Performance & IPL Dashboard**\n\nHistorical batting and bowling statistics, season and team filters, recent form and opponent analysis.")
        st.page_link("pages/1_Player_Explorer.py", label="Open Batting Statistics")
        st.page_link("pages/2_Bowling_Statistics.py", label="Open Bowling Statistics")
    with right:
        st.markdown("**AI Assistant — Batting & Bowling**\n\nPlayer profiles, all-rounder analysis, comparisons, wickets and runs prediction, feature sensitivity and GPT-OSS explanations.")
        st.page_link("pages/3_AI_Assistant.py", label="Open AI Assistant", icon="🏏")
    st.markdown("**Model Evaluation:** Review batting results and bowling validation and final test results, including a historical baseline.")
    st.subheader("CricketIQ Intelligence Suite")
    a,b,c=st.columns(3)
    with a:
        st.markdown("**Player Intelligence**  \nActual batter–bowler matchups from historical deliveries.")
        st.page_link(iq_pages["matchup"],label="Explore Batter vs Bowler")
    with b:
        st.markdown("**Scenario & Team Intelligence**  \nWhat-if run and wicket estimates, historical XI selection and AI scouting.")
        st.page_link(iq_pages["scenario"],label="Open Match Simulator")
        st.page_link(iq_pages["team"],label="Build a historical XI")
    with c:
        st.markdown("**Research Lab**  \nBaseline comparisons, actual versus predicted values and seasonal errors.")
        st.page_link(iq_pages["lab"],label="Open Research Lab")
        st.page_link(iq_pages["scout"],label="Create a scouting report")
    st.info("Historical processed records only. Batting and bowling datasets have different coverage. Predictions are uncertain estimates, not live scores or official career totals.")


def dashboard_page():
    st.title("IPL Dashboard")
    st.caption("Explore team and player performance using historical IPL records.")
    st.subheader("1. Select performance category")
    category = st.radio("Category", ["Batting", "Bowling"], horizontal=True)
    if category == "Bowling":
        bowling_dashboard()
        return
    df = batting_data()
    st.subheader("2. Filter batting records")
    f1, f2, f3 = st.columns([1, 2, 2])
    seasons = sorted(df.date.dt.year.unique().astype(int).tolist(), reverse=True)
    with f1:
        season = st.selectbox("Season", ["All seasons"] + seasons)
    seasonal = df if season == "All seasons" else df[df.date.dt.year == season]
    with f2:
        team_options = sorted(seasonal.team.unique().tolist())
        teams = st.multiselect("Batting team", team_options)
    team_filtered = seasonal if not teams else seasonal[seasonal.team.isin(teams)]
    with f3:
        player_options = sorted(team_filtered.player.unique().tolist())
        chosen_players = st.multiselect("Players", player_options)
    filtered = team_filtered if not chosen_players else team_filtered[team_filtered.player.isin(chosen_players)]
    if filtered.empty:
        st.warning("No records match these filters. Try All seasons or clear the team and player filters.")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Total Runs", f"{filtered.runs.sum():,.0f}")
        b.metric("Recorded Innings", f"{len(filtered):,}")
        c.metric("Average Strike Rate", f"{filtered.strike_rate.mean():.2f}" if filtered.strike_rate.notna().any() else "N/A")
        d.metric("Players", f"{filtered.player.nunique():,}")
        stats = filtered.groupby("player", as_index=False).agg(total_runs=("runs", "sum"), innings=("runs", "size"), avg_strike_rate=("strike_rate", "mean"))
        top = stats.nlargest(10, "total_runs").sort_values("total_runs")
        st.subheader("Top run scorers")
        fig = px.bar(top, x="total_runs", y="player", orientation="h", color="total_runs", color_continuous_scale="Teal", template="cricketiq_professional", labels={"total_runs":"Runs", "player":"Player"})
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True, theme=None)
        left, right = st.columns(2)
        with left:
            st.subheader("Runs vs strike rate")
            scatter = stats.dropna(subset=["avg_strike_rate"])
            if scatter.empty:
                st.info("Strike rate data is unavailable for these records.")
            else:
                fig = px.scatter(scatter, x="total_runs", y="avg_strike_rate", size="innings", hover_name="player", template="cricketiq_professional", labels={"total_runs":"Runs", "avg_strike_rate":"Average strike rate"})
                st.plotly_chart(fig, use_container_width=True, theme=None)
        with right:
            st.subheader("Runs by team")
            team_stats = filtered.groupby("team", as_index=False)["runs"].sum()
            team_stats = team_stats[team_stats.runs > 0]
            if team_stats.empty:
                st.info("No positive run totals to chart.")
            else:
                fig = px.pie(team_stats, names="team", values="runs", hole=0.55, template="cricketiq_professional")
                st.plotly_chart(fig, use_container_width=True, theme=None)
        st.subheader("Player statistics")
        st.dataframe(stats.sort_values("total_runs", ascending=False), use_container_width=True, hide_index=True)
        st.download_button("Download filtered records", filtered.to_csv(index=False).encode("utf-8"), "cricketiq_filtered.csv", "text/csv")


def bowling_dashboard():
    try:
        path = ROOT / "ipl_bowling_records.csv"
        df = load_bowling(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        st.warning("Bowling dataset unavailable. Check ipl_bowling_records.csv.")
        return
    if df.empty:
        st.info("No usable bowling records.")
        return
    st.subheader("2. Filter bowling records")
    seasons = sorted(df.date.dt.year.unique().astype(int), reverse=True)
    season = st.selectbox("IPL season", ["All seasons"] + list(seasons), key="dash_bowl_season")
    df = df if season == "All seasons" else df[df.date.dt.year == season]
    teams = st.multiselect("Bowling teams", sorted(df.team.unique()), key="dash_bowl_team")
    if teams: df = df[df.team.isin(teams)]
    players = st.multiselect("Bowlers (optional)", sorted(df.player.unique()), key="dash_bowl_players")
    if players: df = df[df.player.isin(players)]
    if df.empty:
        st.info("No records match the filters.")
        return
    st.subheader("3. Bowling overview")
    a,b,c,d = st.columns(4)
    a.metric("Bowlers", f"{df.player.nunique():,}")
    b.metric("Bowling innings", f"{len(df):,}")
    c.metric("Wickets", f"{df.wickets.sum():,.0f}")
    d.metric("Economy", f"{6*df.runs.sum()/df.balls.sum():.2f}" if df.balls.sum() else "N/A")
    totals = df.groupby("player", as_index=False).agg(innings=("wickets","size"), wickets=("wickets","sum"), runs_conceded=("runs","sum"), legal_balls=("balls","sum"))
    totals["economy"] = 6*totals.runs_conceded/totals.legal_balls.replace(0,np.nan)
    top = totals.nlargest(10,"wickets").sort_values("wickets")
    st.plotly_chart(px.bar(top,x="wickets",y="player",orientation="h",title="Top wicket takers",template="cricketiq_professional"),use_container_width=True,theme=None)
    st.dataframe(totals.sort_values("wickets",ascending=False),hide_index=True,use_container_width=True)
    st.download_button("Download bowling records",df.to_csv(index=False),"filtered_bowling.csv","text/csv")
    st.caption("Historical bowling records. Economy uses runs conceded per six legal balls.")

def evaluation_page():
    st.header("Model Evaluation")
    try:
        metrics = load_metrics()
        st.write("**Selected model:**", metrics.get("model", "Not specified"))
        st.write("**Chronological test start:**", metrics.get("test_start", "Not specified"))
        st.write("**Data through:**", metrics.get("data_end", "Not specified"))
        results = metrics.get("results", {})
        if isinstance(results, dict) and results:
            st.subheader("Model comparison")
            st.dataframe(pd.DataFrame.from_dict(results, orient="index"), use_container_width=True)
        else:
            st.info("No model comparison results are stored in model_metrics.json.")
        st.caption("MAE and RMSE are measured in runs; lower is better. Individual innings predictions are inherently uncertain.")
    except (OSError, ValueError, TypeError) as exc:
        st.error(f"Unable to read model evaluation: {exc}")

    st.divider()
    st.header("Bowling model evaluation")
    try:
        bm = json.loads((ROOT / "bowling_metrics.json").read_text(encoding="utf-8"))
        st.write("**Selected model:**", bm.get("selected_model", "Not specified"))
        st.write("**Validation starts:**", bm.get("validation_start", "Not specified"), "| **Final test starts:**", bm.get("test_start", "Not specified"))
        st.subheader("Validation results (wickets)")
        st.dataframe(pd.DataFrame(bm["validation"]).T, use_container_width=True)
        st.subheader("Separate final test results (wickets)")
        st.dataframe(pd.DataFrame(bm["final_test"]).T, use_container_width=True)
        baseline = bm["final_test"].get("Recent 5-innings mean baseline", {})
        winner = bm["final_test"].get(bm["selected_model"], {})
        if baseline.get("MAE", 0) > 0 and "MAE" in winner:
            st.metric("Test MAE improvement vs baseline", f"{100*(baseline['MAE']-winner['MAE'])/baseline['MAE']:.2f}%")
        st.caption("Lower MAE and RMSE are better; R² is not accuracy. Wicket estimates are conditional on bowling.")
        st.page_link("pages/3_AI_Assistant.py", label="Open AI Assistant for prediction explanations and held-out bowling chart")
    except (OSError, ValueError, KeyError, TypeError):
        st.info("Bowling evaluation unavailable. Check bowling_metrics.json.")


# Use one navigation system. The old bowling page is deliberately not registered;
# its source and trained artifacts stay in GitHub as a reversible backup.
iq_pages = {key: st.Page(fn,title=label,url_path=path) for key,fn,label,path in [
    ("cqi",iq.score_page,"CricketIQ Index","CricketIQ_Index"),
    ("battle",iq.battle_page,"Player Battle","Player_Battle"),
    ("allround",iq.allrounder_page,"All-Rounder Rankings","All_Rounder_Rankings"),
    ("matchup",iq.matchup_page,"Batter vs Bowler","Batter_vs_Bowler"),
    ("team",iq.team_page,"AI Team Builder","AI_Team_Builder"),
    ("scenario",iq.scenario_page,"Match Simulator","Match_Simulator"),
    ("scout",iq.scouting_page,"AI Scouting Report","AI_Scouting_Report"),
    ("lab",iq.research_page,"Research Lab","Research_Lab"),
]}
nav = st.navigation({
    "Overview": [st.Page(home_page, title="Home", default=True)],
    "Player Performance": [
        st.Page("pages/1_Player_Explorer.py", title="Batting Statistics", url_path="Player_Explorer"),
        st.Page("pages/2_Bowling_Statistics.py", title="Bowling Statistics", url_path="Bowling_Intelligence"),
        iq_pages["matchup"],
    ],
    "Team Analytics": [
        st.Page(dashboard_page, title="IPL Dashboard", url_path="IPL_Dashboard"),
        iq_pages["team"],
    ],
    "AI Studio": [
        st.Page("pages/3_AI_Assistant.py", title="AI Assistant", url_path="AI_Assistant"),
        iq_pages["scenario"], iq_pages["scout"],
    ],
    "Research & Development": [
        st.Page(evaluation_page, title="Model Evaluation", url_path="Model_Evaluation"), iq_pages["lab"],
    ],
}, expanded=True)
nav.run()
st.divider()
st.caption("CricketIQ | Historical Cricsheet IPL data | Educational machine-learning project")
