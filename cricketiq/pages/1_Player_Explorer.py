from pathlib import Path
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

st.markdown("""<style>
.block-container {max-width:1440px;padding-top:2.2rem;padding-bottom:3rem}
[data-testid="stSidebar"] {border-right:1px solid rgba(100,116,139,.20)}
[data-testid="stMetric"] {background:var(--secondary-background-color,#FFFFFF);border:1px solid rgba(100,116,139,.22);border-radius:12px;padding:16px 18px;min-height:112px;box-shadow:0 2px 5px rgba(15,23,42,.035)}
[data-testid="stMetricLabel"] p {font-size:.86rem;font-weight:500}
[data-testid="stMetricValue"] {font-weight:650;font-variant-numeric:tabular-nums;letter-spacing:-.035em}
h1,h2,h3 {letter-spacing:-.028em}
[data-testid="stSidebarNav"] {padding-bottom:.6rem}
[data-testid="stChatMessage"] {border:1px solid rgba(100,116,139,.18);border-radius:12px}
.hero {background:#123B36;color:#FFFFFF;padding:30px 34px;border:1px solid #174D45;border-radius:14px;margin:6px 0 25px}
.hero h1 {color:#FFFFFF!important;font-size:clamp(1.75rem,3.1vw,2.65rem);margin:0 0 12px;line-height:1.18}
.hero p {color:#D9E9E4;font-size:1.04rem;max-width:920px;margin:8px 0 0;line-height:1.6}
.hero p:last-child {color:#B8D7CC;font-size:.86rem;margin-top:16px}
@media(max-width:650px){.block-container{padding-top:1.3rem}.hero{padding:22px}.hero p{font-size:.96rem}[data-testid="stMetric"]{padding:12px;min-height:95px}}
</style>""",unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parents[1]
import numpy as np

@st.cache_data
def load_records(path, stamp, kind):
    d = pd.read_csv(path, low_memory=False)
    required = {'player','date','team','opponent','venue','runs','balls'}
    required |= {'wickets','dots'} if kind == 'bowling' else {'strike_rate'}
    if required - set(d.columns):
        raise ValueError('Required dataset columns missing')
    d['date'] = pd.to_datetime(d.date, errors='coerce')
    for c in ('runs','balls','wickets','dots','strike_rate'):
        if c in d: d[c] = pd.to_numeric(d[c],errors='coerce')
    d = d.dropna(subset=['player','date','runs','balls'] + (['wickets','dots'] if kind=='bowling' else []))
    for c in ['player','team','opponent','venue']:
        d[c]=d[c].fillna('Unknown').astype(str).str.strip()
    return d.sort_values(['date']+(['match_id'] if 'match_id' in d else [])).reset_index(drop=True)

def get_records(filename, kind):
    path = ROOT/filename
    try:
        return load_records(str(path),path.stat().st_mtime_ns,kind)
    except (OSError,ValueError,KeyError,pd.errors.ParserError):
        st.warning(f'{kind.title()} records unavailable. Check {filename} in cricketiq/.')
        return pd.DataFrame(columns=['player','team','opponent','venue','runs','balls','wickets','dots','strike_rate','date']).astype({'date':'datetime64[ns]'})

def fmt(n,d=1):
    return 'N/A' if pd.isna(n) else f'{n:,.{d}f}'

def ratio(a,b): return a/b if b else np.nan

def filter_records(d,season,team):
    if season!='All seasons': d=d[d.date.dt.year==season]
    if team!='All teams': d=d[d.team==team]
    return d

def available_names(b,w,scope):
    if scope=='Batting': return sorted(set(b.player))
    if scope=='Bowling': return sorted(set(w.player))
    return sorted(set(b.player)|set(w.player))

def batting_view(p):
    if p.empty:
        st.info('No batting records for this player in the selected filters.')
        return
    st.caption(f'Latest batting team in selection: {p.iloc[-1].team}')
    a,b,c,d=st.columns(4)
    a.metric('Recorded innings',f'{len(p):,}'); b.metric('Runs',fmt(p.runs.sum(),0)); c.metric('Runs per innings',fmt(p.runs.mean())); d.metric('Highest innings',fmt(p.runs.max(),0))
    st.caption('Runs per innings is not the official batting average. Totals describe the processed records only.')
    st.markdown('#### Recent batting form')
    recent=p.tail(15).copy(); recent['Innings']=range(1,len(recent)+1)
    st.plotly_chart(px.bar(recent,x='Innings',y='runs',hover_data=['date','opponent','venue'],labels={'runs':'Runs'},template='cricketiq_professional'),use_container_width=True,theme=None)
    st.markdown('#### Opponent analysis')
    opp=p.groupby('opponent',as_index=False).agg(innings=('runs','size'),average_runs=('runs','mean'))
    opp=opp[opp.innings>=3].sort_values('average_runs',ascending=False).head(12)
    if not opp.empty: st.plotly_chart(px.bar(opp,x='opponent',y='average_runs',hover_data=['innings'],labels={'average_runs':'Runs per innings','opponent':'Opponent'},template='cricketiq_professional'),use_container_width=True,theme=None)
    else: st.info('At least three innings against an opponent are required for this chart.')
    st.markdown('#### Recent batting records')
    st.dataframe(p[['date','team','opponent','venue','runs','balls','strike_rate']].tail(10).iloc[::-1],hide_index=True,use_container_width=True)
    st.download_button('Download batting statistics',p.to_csv(index=False),'player_batting.csv','text/csv')

def bowling_view(p):
    if p.empty:
        st.info('No bowling records for this player in the selected filters.')
        return
    w,r,b,d=p.wickets.sum(),p.runs.sum(),p.balls.sum(),p.dots.sum()
    st.caption(f'Latest bowling team in selection: {p.iloc[-1].team}')
    a,c,e,f=st.columns(4)
    a.metric('Bowling innings',f'{len(p):,}'); c.metric('Wickets',fmt(w,0)); e.metric('Economy',fmt(ratio(6*r,b),2)); f.metric('Bowling average',fmt(ratio(r,w),2))
    a,c,e,f=st.columns(4)
    a.metric('Runs conceded',fmt(r,0)); c.metric('Legal balls',fmt(b,0)); e.metric('Bowling strike rate',fmt(ratio(b,w),2)); f.metric('Dot-ball percentage',fmt(ratio(100*d,b),1)+'%' if b else 'N/A')
    st.caption('Economy = runs per six legal balls; bowling average = runs per wicket; strike rate = legal balls per wicket. Undefined ratios display N/A.')
    st.markdown('#### Recent bowling form')
    h=p.tail(15).copy(); h['Innings']=range(1,len(h)+1); h['economy']=6*h.runs/h.balls.replace(0,np.nan)
    x,y=st.columns(2)
    with x: st.plotly_chart(px.bar(h,x='Innings',y='wickets',hover_data=['date','opponent'],labels={'wickets':'Wickets'},template='cricketiq_professional'),use_container_width=True,theme=None)
    with y: st.plotly_chart(px.line(h,x='Innings',y='economy',markers=True,hover_data=['date','opponent'],labels={'economy':'Economy'},template='cricketiq_professional'),use_container_width=True,theme=None)
    st.markdown('#### Opposition bowling statistics')
    opp=p.groupby('opponent',as_index=False).agg(innings=('wickets','size'),wickets=('wickets','sum'),runs_conceded=('runs','sum'),legal_balls=('balls','sum'))
    opp['economy']=6*opp.runs_conceded/opp.legal_balls.replace(0,np.nan)
    st.dataframe(opp.sort_values('wickets',ascending=False),hide_index=True,use_container_width=True)
    st.markdown('#### Recent bowling records')
    h=p[['date','team','opponent','venue','balls','runs','wickets','dots']].tail(10).iloc[::-1].rename(columns={'balls':'Legal balls','runs':'Runs conceded','dots':'Dot balls'})
    st.dataframe(h,hide_index=True,use_container_width=True)
    st.download_button('Download bowling statistics',p.to_csv(index=False),'player_bowling.csv','text/csv')

# Shared player-statistics page. The bowling entry point supplies a fixed scope.
scope = globals().get('EXPLORER_SCOPE', 'Batting')
is_bowling = scope == 'Bowling'
st.title(f'{scope} Statistics')
st.caption(f'Explore historical IPL {scope.lower()} performance by season, team and player.')
filename = 'ipl_bowling_records.csv' if is_bowling else 'ipl_batting_features.csv'
records = get_records(filename, scope.lower())
if records.empty:
    st.info(f'No usable {scope.lower()} records available.')
    st.stop()
st.subheader('1. Select season & team')
seasons = sorted(records.date.dt.year.dropna().astype(int).unique().tolist(), reverse=True)
a, b = st.columns(2)
with a:
    season = st.selectbox('IPL season', ['All seasons'] + seasons, key=f'{scope}_season')
filtered = filter_records(records, season, 'All teams')
with b:
    team = st.selectbox('IPL team (optional)', ['All teams'] + sorted(filtered.team.unique()), key=f'{scope}_team_{season}')
filtered = filter_records(filtered, 'All seasons', team)
st.subheader('2. Search player')
names = sorted(filtered.player.unique())
if not names:
    st.warning('No players match these filters. Try All seasons or All teams.')
    st.stop()
default = 'JJ Bumrah' if is_bowling else 'V Kohli'
selected = st.selectbox('Search and select a bowler' if is_bowling else 'Search and select a batter', names, index=names.index(default) if default in names else 0, key=f'{scope}_player_{season}_{team}')
st.divider()
st.subheader(f'3. {scope} profile: {selected}')
st.caption(f'{season} | {team}')
player_records = filtered[filtered.player == selected]
from iq_intelligence import player_card
empty_profile = player_records.iloc[:0]
player_card(selected, empty_profile if is_bowling else player_records, player_records if is_bowling else empty_profile)
if is_bowling:
    bowling_view(player_records)
else:
    batting_view(player_records)
st.divider()
st.subheader('4. AI analysis & predictions')
st.write('Open the AI Assistant for combined batting and bowling profiles, player comparisons, and run or wicket predictions.')
st.page_link('pages/3_AI_Assistant.py', label='Open AI Assistant')
