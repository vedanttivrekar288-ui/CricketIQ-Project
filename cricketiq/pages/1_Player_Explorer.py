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

st.set_page_config(page_title='CricketIQ | Player Explorer',layout='wide')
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
ROOT=Path(__file__).resolve().parents[1]
@st.cache_data
def load():
    df=pd.read_csv(ROOT/'ipl_batting_features.csv',low_memory=False)
    if 'date' in df: df['date']=pd.to_datetime(df.date,errors='coerce')
    for c in ('runs','balls','strike_rate'):
        if c in df: df[c]=pd.to_numeric(df[c],errors='coerce')
    return df
st.title('Player Explorer')
st.caption('Search for a player first, then explore historical IPL batting records.')
try: df=load()
except Exception as e: st.error(f'Dataset unavailable: {e}');st.stop()
if not {'player','runs','opponent'}.issubset(df.columns): st.error('Required player data is missing.');st.stop()
players=sorted(df.player.dropna().astype(str).unique())
if not players: st.warning('No players found.');st.stop()
selected=st.selectbox('Search player',players,index=players.index('V Kohli') if 'V Kohli' in players else 0)
p=df[df.player.astype(str)==selected].copy()
if 'date' in p: p=p.sort_values(['date','match_id'] if 'match_id' in p else ['date'])
st.subheader(f'Player profile: {selected}')
if 'team' in p: st.write(f'Latest recorded team: **{p.iloc[-1].team}**')
a,b,c,d=st.columns(4)
a.metric('Recorded innings',len(p));b.metric('Runs in records',f'{p.runs.sum():,.0f}');c.metric('Runs per innings',f'{p.runs.mean():.1f}');d.metric('Highest innings',f'{p.runs.max():.0f}')
st.caption('Metrics cover the filtered project dataset rather than complete official career totals.')
if 'date' in p:
    st.subheader('Recent batting form')
    recent=p.tail(15).copy();recent['match']=recent.date.dt.strftime('%d %b %Y').fillna('Unknown')+' | '+recent.opponent.fillna('Unknown').astype(str)
    fig=px.bar(recent,x='match',y='runs',color='runs',color_continuous_scale='Teal',template='cricketiq_professional')
    fig.update_layout(coloraxis_showscale=False,xaxis_tickangle=-45)
    st.plotly_chart(fig,use_container_width=True, theme=None)
st.subheader('Opponent analysis')
opp=p.groupby('opponent',as_index=False).agg(innings=('runs','size'),average_runs=('runs','mean'))
opp=opp[opp.innings>=3].sort_values('average_runs',ascending=False).head(12)
if not opp.empty:
    st.plotly_chart(px.bar(opp,x='opponent',y='average_runs',hover_data=['innings'],template='cricketiq_professional'),use_container_width=True, theme=None)
else: st.info('Not enough innings against individual opponents for this chart.')
st.subheader('Recent scorecards')
cols=[x for x in ['date','team','opponent','venue','runs','balls','strike_rate'] if x in p]
st.dataframe(p[cols].tail(10).iloc[::-1],hide_index=True,use_container_width=True)
st.download_button('Download player statistics',p.to_csv(index=False).encode(),file_name='player_statistics.csv',mime='text/csv')
