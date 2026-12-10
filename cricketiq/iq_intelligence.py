"""Add-on pages for CricketIQ. Existing app models, data and AI settings remain intact."""
from pathlib import Path
from html import escape
import hashlib,hmac,json,os,runpy,time
from urllib.parse import quote
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import joblib,requests
from iq_core import role_scores,allrounders,select_xi,errors,WEIGHTS
ROOT=Path(__file__).resolve().parent
TEAL='#176B5B'; GOLD='#B28A4D'
BRANDS={'Mumbai Indians':('MI','#15599B'),'Chennai Super Kings':('CSK','#9A6700'),'Royal Challengers Bengaluru':('RCB','#A32736'),'Royal Challengers Bangalore':('RCB','#A32736'),'Kolkata Knight Riders':('KKR','#5A3C8A'),'Rajasthan Royals':('RR','#A94179'),'Sunrisers Hyderabad':('SRH','#B34D18'),'Delhi Capitals':('DC','#215EA6'),'Punjab Kings':('PBKS','#B3323B'),'Gujarat Titans':('GT','#304C65'),'Lucknow Super Giants':('LSG','#24778A')}

@st.cache_data(show_spinner=False)
def read_csv(path,stamp):
    d=pd.read_csv(path,low_memory=False)
    if 'date' in d: d['date']=pd.to_datetime(d.date,errors='coerce'); d=d.dropna(subset=['date']).sort_values('date',kind='stable')
    return d

def read(name):
    p=ROOT/name
    return read_csv(str(p),p.stat().st_mtime_ns)

@st.cache_resource(show_spinner=False)
def model_at(path,stamp): return joblib.load(path)

def models(kind):
    fn='model' if kind=='Batting' else 'bowling_model'; metrics='model_metrics.json' if kind=='Batting' else 'bowling_metrics.json'
    p=ROOT/(fn+'.joblib'); m=json.loads((ROOT/metrics).read_text(encoding='utf-8'))
    return model_at(str(p),p.stat().st_mtime_ns),m

def load_data():
    out=[]
    for name,kind in [('ipl_batting_features.csv','batting'),('ipl_bowling_records.csv','bowling')]:
        try:
            d=read(name); req={'date','player','team','opponent','venue','balls','runs'}|({'wickets','dots','innings','match_id'} if kind=='bowling' else {'strike_rate'})
            if req-set(d): raise ValueError('Missing columns')
            for c in ['runs','balls','wickets','dots','strike_rate']:
                if c in d:d[c]=pd.to_numeric(d[c],errors='coerce')
            d=d.dropna(subset=['date','player','runs','balls']+(['wickets','dots'] if kind=='bowling' else []))
            for c in ['player','team','opponent','venue']:d[c]=d[c].fillna('Unknown').astype(str).str.strip()
            out.append(d)
        except (OSError,ValueError,KeyError,pd.errors.ParserError):
            st.warning(f'{kind.title()} dataset not available: {name}');out.append(pd.DataFrame(columns=['player','team','opponent','venue','runs','balls','wickets','dots','strike_rate','date']).astype({'date':'datetime64[ns]'}))
    return tuple(out)

def section(title,subtitle):
    st.title(title);st.caption(subtitle)

def season_scope(b,w,key):
    years=sorted(set(b.date.dt.year.dropna().astype(int))|set(w.date.dt.year.dropna().astype(int)),reverse=True)
    s=st.selectbox('IPL season',['All seasons']+years,key=key+'_season');
    return (b,w,s) if s=='All seasons' else (b[b.date.dt.year==s],w[w.date.dt.year==s],s)

def score_tables(b,w):return role_scores(b,'Batting'),role_scores(w,'Bowling')

def fmt(x,d=2):return 'N/A' if x is None or pd.isna(x) else f'{x:,.{d}f}'


def frame_records(df):return json.loads(df.to_json(orient='records',date_format='iso'))

def brand(team):
    short,color=BRANDS.get(team,('IPL','#52635C'))
    st.markdown(f'<span style="display:inline-block;background:{color};color:white;padding:5px 10px;border-radius:5px;font-weight:650">{short}</span> &nbsp; {escape(str(team))}',unsafe_allow_html=True)

# Photos use the player's stable ESPNcricinfo identifier, not fuzzy name searches.
from io import BytesIO
import re
from html import unescape

PHOTO_HEADERS={'User-Agent':'CricketIQ/3.1 (academic project; https://github.com/vedanttivrekar288-ui/CricketIQ-Project)'}

@st.cache_data(ttl=86400,show_spinner=False)
def player_registry():
    try:
        r=requests.get('https://cricsheet.org/register/people.csv',headers=PHOTO_HEADERS,timeout=(3,6));r.raise_for_status()
        d=pd.read_csv(BytesIO(r.content),dtype=str,keep_default_na=False)
        return d[['name','unique_name','key_cricinfo']]
    except (requests.RequestException,ValueError,KeyError):return pd.DataFrame(columns=['name','unique_name','key_cricinfo'])

def plain_html(value):
    return unescape(re.sub(r'<[^>]*>',' ',str(value))).strip()

@st.cache_data(ttl=21600,show_spinner=False)
def licensed_portrait(cricinfo_id):
    if not re.fullmatch(r'[0-9]+',str(cricinfo_id)):return None
    try:
        query='SELECT DISTINCT ?person ?personLabel ?image WHERE { ?person wdt:P2697 "'+str(cricinfo_id)+'"; wdt:P18 ?image. SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } } LIMIT 20'
        r=requests.get('https://query.wikidata.org/sparql',params={'query':query,'format':'json'},headers={**PHOTO_HEADERS,'Accept':'application/sparql-results+json'},timeout=(3,7));r.raise_for_status()
        items=r.json()['results']['bindings'];ids={x['person']['value'] for x in items}
        if len(ids)!=1:return None
        from urllib.parse import unquote, urlparse
        for item in items[:3]:
            filename=unquote(urlparse(item['image']['value']).path.rsplit('/',1)[-1])
            r=requests.get('https://commons.wikimedia.org/w/api.php',params={'action':'query','format':'json','titles':'File:'+filename,'prop':'imageinfo','iiprop':'url|extmetadata|mime','iiurlwidth':320},headers=PHOTO_HEADERS,timeout=(3,6));r.raise_for_status()
            pages=r.json()['query']['pages'];info=next(iter(pages.values())).get('imageinfo',[])
            if not info:continue
            info=info[0];meta=info.get('extmetadata',{});get=lambda k:plain_html(meta.get(k,{}).get('value',''))
            license=get('LicenseShortName');link=get('LicenseUrl');author=get('Attribution') or get('Artist');source=info.get('descriptionurl','');url=info.get('thumburl',info.get('url',''))
            if not (license.startswith(('CC BY','CC0','Public domain')) and (author or license.startswith(('CC0','Public domain'))) and source.startswith('https://commons.wikimedia.org/') and url.startswith('https://upload.wikimedia.org/') and info.get('mime','').startswith('image/')):continue
            if license.startswith('CC BY') and not link.startswith('https://creativecommons.org/'):continue
            with requests.get(url,headers=PHOTO_HEADERS,timeout=(3,6),stream=True) as response:
                response.raise_for_status();data=bytearray()
                if not response.headers.get('Content-Type','').startswith('image/'):continue
                for part in response.iter_content(65536):
                    data.extend(part)
                    if len(data)>3_000_000:break
                if not data or len(data)>3_000_000:continue
            return {'data':bytes(data),'name':item.get('personLabel',{}).get('value',''),'author':author,'license':license,'license_url':link,'source':source,'file':filename}
    except (requests.RequestException,ValueError,KeyError,TypeError,StopIteration):return None
    return None


# Exact curated names: no fuzzy identity matching. Original image files, unchanged.
import base64
CURATED = [(['V Kohli', 'Virat Kohli'], 'Virat Kohli portrait.jpg', 'Anand Anil', 'CC BY-SA 4.0', 'https://creativecommons.org/licenses/by-sa/4.0/'), (['JJ Bumrah', 'Jasprit Bumrah'], 'Jasprit Bumrah.jpg', 'CRICKETNEXT', 'CC BY 3.0', 'https://creativecommons.org/licenses/by/3.0/'), (['RG Sharma', 'Rohit Sharma'], 'Rohit Sharma during the India vs Australia 4th Test match at Narendra Modi Stadium.jpg', 'Prime Minister’s Office, Government of India', 'GODL-India', 'https://data.gov.in/government-open-data-license-india'), (['RA Jadeja', 'Ravindra Jadeja'], 'Ravindrasinh Jadeja during BGT in Ahemdabad.jpg', 'Prime Minister’s Office, Government of India', 'GODL-India', 'https://data.gov.in/government-open-data-license-india'), (['MS Dhoni', 'Mahendra Singh Dhoni'], 'MS Dhoni (late 2010s).jpg', 'B A Raju / Times Of India', 'CC BY 3.0', 'https://creativecommons.org/licenses/by/3.0/')]

def curated_photo(name):
    for aliases, filename, author, license, link in CURATED:
        if str(name).strip().casefold() in {a.casefold() for a in aliases}:
            f=filename.replace(' ','_'); h=hashlib.md5(f.encode('utf-8')).hexdigest()
            return dict(url=f'https://upload.wikimedia.org/wikipedia/commons/{h[0]}/{h[:2]}/{quote(f)}', source='https://commons.wikimedia.org/wiki/File:'+quote(f), author=author, license=license, license_url=link, file=filename, name=aliases[-1])
    return None

@st.cache_data(show_spinner=False)
def read_photo_cache(path, stamp):
    try: return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError): return {}

def curated_local(photo):
    path=ROOT/'player_photos.json'
    if not path.is_file(): return None
    try:
        encoded=read_photo_cache(str(path),path.stat().st_mtime_ns).get(photo['file'])
        if encoded: return base64.b64decode(encoded,validate=True)
    except (OSError, ValueError, TypeError, AttributeError): pass
    return None

def player_portrait(name):
    known=curated_photo(name)
    if known:
        known['data']=curated_local(known)
        return known

    reg=player_registry();n=str(name).strip().casefold()
    matches=reg[reg['unique_name'].str.casefold()==n]
    if matches.empty:matches=reg[reg['name'].str.casefold()==n]
    ids=set(matches['key_cricinfo'])-{'','nan'}
    return licensed_portrait(next(iter(ids))) if len(ids)==1 else None

def portrait_view(name,width=140):
    photo=player_portrait(name)
    if photo:
        try:
            st.image(photo.get('data') or photo['url'],width=width)
            st.caption('Photo: '+photo['author']+' · '+photo['license'])
            st.markdown('[Image source and attribution]('+photo['source']+')'+(' · [Licence]('+photo['license_url']+')' if photo.get('license_url','').startswith('https://') else ''))
            return
        except Exception:pass
    initials=''.join(x[0] for x in str(name).split()[:3] if x).upper()
    st.markdown(f'<div style="width:{width}px;height:{width}px;background:#E7EFEA;color:#123B36;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:2rem;font-weight:700">{escape(initials)}</div>',unsafe_allow_html=True)
    st.caption('Licensed photograph unavailable')

def player_card(name,b,w):
    h=pd.concat([b[b.player==name][['date','team']],w[w.player==name][['date','team']]]).sort_values('date')
    team=h.iloc[-1].team if not h.empty else 'Unknown'
    a,c=st.columns([1,3]);
    with a:portrait_view(name)
    with c:st.subheader(name);brand(team);st.caption('Latest team in selected records · unofficial team-colour label')
    st.caption('Player identity: [Cricsheet Register](https://cricsheet.org/register/) (ODC-BY 1.0); photos via Wikidata / Wikimedia Commons.')

def method():
    with st.expander('How CricketIQ Index is calculated'):
        st.write('CQI is a descriptive, role-specific percentile index (0–100), not a probability or validated talent rating. Each eligible player has at least five innings and positive balls. Scores use the full selected season pool, not a team-only pool.')
        st.table(pd.DataFrame({'Component':list(WEIGHTS),'Weight':[f'{100*v:.0f}%' for v in WEIGHTS.values()], 'Batting':['Runs/innings','Last 5 innings mean runs','Aggregate strike rate','Share of innings with 20+ runs'],'Bowling':['Wickets/innings','Last 5 innings mean wickets','Lower economy','Share of innings with 1+ wicket']}))
        st.caption('Equal-weight geometric mean of batting and bowling CQI for all-rounder ranking. Exact dataset-name match; eligibility is a proxy, not official player role. Rankings are affected by sample size, coverage and chosen weights.')

def score_page():
    section('CricketIQ Index','Transparent player performance rankings · calculated from historical records')
    b,w=load_data();b,w,s=season_scope(b,w,'cqi');bs,ws=score_tables(b,w)
    role=st.radio('Performance category',['Batting','Bowling','All-rounders'],horizontal=True,key='cqi_role');method()
    if role=='All-rounders':table=allrounders(bs,ws); score='Balanced CQI'
    else:table=bs if role=='Batting' else ws;score='CQI'
    if table.empty:st.info('Not enough eligible players in this scope.');return
    st.metric('Eligible players',len(table));view=table.head(15).sort_values(score)
    st.plotly_chart(px.bar(view,x=score,y='player',orientation='h',range_x=[0,100],color_discrete_sequence=[TEAL]),use_container_width=True)
    st.dataframe(table.round(2),hide_index=True,use_container_width=True)
    st.download_button('Download rankings',table.to_csv(index=False),'cricketiq_rankings.csv','text/csv')
    name=st.selectbox('Explore a ranked player',table.player.tolist());player_card(name,b,w)
    row=table[table.player==name].iloc[0];st.metric(score,f'{row[score]:.1f} / 100')
    if role!='All-rounders':st.plotly_chart(px.bar(x=list(WEIGHTS),y=[row[k] for k in WEIGHTS],labels={'x':'Component','y':'Percentile'},range_y=[0,100],color_discrete_sequence=[TEAL]),use_container_width=True)

def battle_page():
    section('Player Battle','Compare role-normalized performance on the same peer pool')
    b,w=load_data();b,w,s=season_scope(b,w,'battle');bs,ws=score_tables(b,w)
    role=st.radio('Comparison type',['Batting','Bowling','All-rounders'],horizontal=True,key='battle_role')
    if role=='All-rounders':t=allrounders(bs,ws);axes=['CQI_bat','CQI_bowl','Balanced CQI'];score='Balanced CQI'
    else:t=bs if role=='Batting' else ws;axes=list(WEIGHTS);score='CQI'
    if len(t)<2:st.info('At least two eligible players are required.');return
    names=t.player.tolist();x,y=st.columns(2);p=x.selectbox('Player 1',names);q=y.selectbox('Player 2',[n for n in names if n!=p]);fig=go.Figure()
    for col,name,color in [(x,p,TEAL),(y,q,GOLD)]:
        with col:
            player_card(name,b,w);row=t[t.player==name].iloc[0];st.metric(score,f'{row[score]:.1f}')
        vals=[float(row[a]) for a in axes];fig.add_trace(go.Scatterpolar(r=vals+[vals[0]],theta=axes+[axes[0]],fill='toself',name=name,line_color=color,opacity=.72))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True,range=[0,100])),legend=dict(orientation='h'),template='plotly_white');st.plotly_chart(fig,use_container_width=True)
    st.dataframe(t[t.player.isin([p,q])].round(2),hide_index=True,use_container_width=True);method()

def allrounder_page():
    section('All-Rounder Rankings','Balanced batting and bowling contributions');b,w=load_data();b,w,s=season_scope(b,w,'allround');bs,ws=score_tables(b,w);t=allrounders(bs,ws);method()
    if t.empty:st.info('No players meet both sample-size thresholds.');return
    st.plotly_chart(px.scatter(t,x='CQI_bat',y='CQI_bowl',color='Balanced CQI',hover_name='player',range_x=[0,100],range_y=[0,100],color_continuous_scale='Teal'),use_container_width=True)
    st.dataframe(t.round(2),hide_index=True,use_container_width=True);st.download_button('Download all-rounder rankings',t.to_csv(index=False),'allrounders.csv','text/csv')

def existing_ai():
    # Import helper definitions without executing the existing AI page.
    return runpy.run_path(str(ROOT/'pages/3_AI_Assistant.py'))

def scenario_page():
    section('Match Scenario Simulator','What-if estimates using your original trained regressors, not generated by the LLM')
    b,w=load_data();kind=st.radio('Prediction target',['Batting','Bowling'],horizontal=True,key='scenario_role');d=b if kind=='Batting' else w
    if d.empty:return
    counts=d.groupby('player').size();names=sorted(counts[counts>=3].index)
    if not names:st.info('Not enough player history.');return
    p=st.selectbox('Player',names);opps=sorted(d.opponent.unique());venues=sorted(d.venue.unique());st.caption('Uses all available history up to the saved dataset cutoff; hypothetical opponent/venue, not a fixture forecast.')
    player_card(p,b,w)
    a,c=st.columns(2);opp1=a.selectbox('Scenario A — opponent',opps);venue1=a.selectbox('Scenario A — venue',venues);opp2=c.selectbox('Scenario B — opponent',opps,index=min(1,len(opps)-1));venue2=c.selectbox('Scenario B — venue',venues,index=min(1,len(venues)-1));sig=(kind,p,opp1,venue1,opp2,venue2)
    if st.button('Compare scenarios',type='primary'):
        st.session_state.pop('iq_scenario',None)
        try:
            ai=existing_ai();model,m=models(kind);vals=[]
            for opp,venue in [(opp1,venue1),(opp2,venue2)]:
                if kind=='Batting':row=ai['prediction_row'](d,p,opp,venue,m['features'])
                else:
                    from bowling_core import prediction_row
                    row=prediction_row(d[d.player==p],p,opp,venue)
                val=ai['predict'](model,row);vals.append(val)
            st.session_state.iq_scenario=(sig,vals,m.get('selected_model',m.get('model','Saved pipeline')))
        except Exception as e:st.error('Model prediction unavailable. Check model artifacts, feature schema and package versions. '+type(e).__name__)
    saved=st.session_state.get('iq_scenario');
    if saved and saved[0]==sig:
        vals=saved[1];x,y,z=st.columns(3);unit='runs' if kind=='Batting' else 'wickets';x.metric('Scenario A',f'{vals[0]:.2f} {unit}');y.metric('Scenario B',f'{vals[1]:.2f} {unit}');z.metric('B minus A',f'{vals[1]-vals[0]:+.2f}')
        st.caption('Model: '+saved[2]+'. Wickets are conditional on bowling; no validated prediction intervals. Differences are model sensitivity, not causal effects.')
        for label,opp,venue in [('A',opp1,venue1),('B',opp2,venue2)]:
            h=d[(d.player==p)&(d.opponent==opp)&(d.venue==venue)];st.write(f'Scenario {label}: {len(h)} matching historical innings (not necessarily in training).')
    st.page_link('pages/3_AI_Assistant.py',label='Open AI Assistant for local sensitivity and AI explanation')

def matchup_page():
    section('Batter vs. Bowler Matchups','Actual delivery-level encounters, not inferred from separate innings summaries')
    try:d=read('ipl_matchups.csv')
    except (OSError,ValueError):st.info('Matchup dataset not installed. Run the included CricketIQ_Matchup_Setup notebook and upload ipl_matchups.csv into cricketiq/.');return
    req={'season','batter','bowler','balls_faced','batter_runs','dismissals','legal_dots','legal_balls','deliveries','match_count'}
    if req-set(d):st.error('Invalid matchup schema.');return
    s=st.selectbox('Season',['All seasons']+sorted(d.season.unique(),reverse=True));d=d if s=='All seasons' else d[d.season==s]
    if d.empty:return
    names=sorted(d.batter.unique());p=st.selectbox('Batter',names,index=names.index('V Kohli') if 'V Kohli' in names else 0);h=d[d.batter==p];names=sorted(h.bowler.unique());q=st.selectbox('Bowler',names,index=names.index('JJ Bumrah') if 'JJ Bumrah' in names else 0);h=h[h.bowler==q];t=h[list(req-{'season','batter','bowler'})].sum();balls=t.balls_faced
    left,right=st.columns(2)
    with left: st.markdown('**Batter · '+escape(str(p))+'**');portrait_view(p)
    with right: st.markdown('**Bowler · '+escape(str(q))+'**');portrait_view(q)
    a,b,c,e=st.columns(4);a.metric('Batter runs',int(t.batter_runs));b.metric('Balls faced',int(balls));c.metric('Credited dismissals',int(t.dismissals));e.metric('Strike rate',fmt(100*t.batter_runs/balls if balls else None));st.write(f"Recorded matches: {int(t.match_count)} · Dot-ball percentage: {fmt(100*t.legal_dots/t.legal_balls if t.legal_balls else None)}%")
    if balls<30:st.warning('Small sample: avoid strong matchup conclusions.')
    st.plotly_chart(px.bar(h,x='season',y='batter_runs',hover_data=['balls_faced','dismissals'],color_discrete_sequence=[TEAL]),use_container_width=True);st.dataframe(h,hide_index=True,use_container_width=True);st.download_button('Download matchup records',h.to_csv(index=False),'matchup.csv','text/csv')
    st.caption('Cricsheet IPL JSON through 31 May 2026 by default. Super overs excluded. Wides excluded from balls faced; no-balls included. Dismissals only if striker is dismissed in a bowler-credited way; run-outs excluded. Names are source labels.')

def access(prefix):
    def secret(k,default=''):
        try:return str(st.secrets.get(k,os.environ.get(k,default))).strip()
        except Exception:return os.environ.get(k,default).strip()
    key=secret('GROQ_API_KEY');code=secret('AI_ACCESS_CODE');entered=st.sidebar.text_input('AI demo access code',type='password',key=prefix+'_access');allowed=bool(key and code and hmac.compare_digest(entered.encode(),code.encode()));st.sidebar.caption('AI enabled' if allowed else 'Enter your private access code for Groq explanations.');return allowed,key,secret('GROQ_MODEL','openai/gpt-oss-120b')

def ai_text(prefix,evidence,question,label):
    allowed,key,model=access(prefix);sig=json.dumps(evidence,sort_keys=True,default=str)
    st.caption('Only the displayed evidence and requested question are sent to Groq. AI text is not a new prediction.')
    if st.button(label,disabled=not allowed,type='primary',key=prefix+'_generate'):
        if time.monotonic()-st.session_state.get('iq_last_ai',-1e9)<5:st.warning('Please allow a few seconds between requests.')
        else:
            st.session_state.iq_last_ai=time.monotonic();st.session_state.pop(prefix+'_answer',None)
            try:
                with st.spinner('Generating data-grounded explanation...'):
                    answer=existing_ai()['groq_answer'](key,model,question,evidence)
                st.session_state[prefix+'_answer']=(sig,answer)
            except Exception as e:st.error(str(e) if isinstance(e,RuntimeError) else 'AI unavailable; check Groq configuration.')
    result=st.session_state.get(prefix+'_answer');answer=result[1] if allowed and result and result[0]==sig else None
    if answer:st.markdown(answer);st.caption('AI-generated interpretation — verify against displayed data.')
    return answer

def team_page():
    section('AI Team Builder','Constraint-based historical XI recommendation with optional Groq explanation')
    b,w=load_data();b,w,s=season_scope(b,w,'xi');bs,ws=score_tables(b,w);teams=sorted(set(b.team)|set(w.team));team=st.selectbox('Historical player pool',['All teams']+teams);pool=set(b.player)|set(w.player) if team=='All teams' else set(b.loc[b.team==team,'player'])|set(w.loc[w.team==team,'player'])
    a,c=st.columns(2);n_b=a.slider('Batting slots',3,6,4);n_w=c.slider('Bowling slots',3,min(6,11-n_b),4);st.caption(f'Flexible slots: {11-n_b-n_w}. Rankings use selected season across all teams; team pool is based on observed appearances, not current squad.')
    t=select_xi(bs,ws,pool,n_b,n_w)
    if t.empty:st.warning('No feasible XI under these constraints. Try a wider pool or a different season.');return
    if team!='All teams':brand(team)
    st.dataframe(t,hide_index=True,use_container_width=True);st.metric('Mean assigned-role CQI',f"{t['Role CQI'].mean():.1f}")
    st.warning('Research prototype only: no verified wicketkeeper, overseas-player, injury, availability or official squad constraints. This is not a legal/confirmed IPL XI.');st.download_button('Download suggested XI',t.to_csv(index=False),'suggested_xi.csv','text/csv')
    evidence={'season':s,'pool':team,'batting_slots':n_b,'bowling_slots':n_w,'selected':frame_records(t),'limitation':'Historical role-score optimization only; no current eligibility or wicketkeeper verification.'}
    ai_text('xi',evidence,'Explain the selected historical XI and balance of assigned slots. Do not change or invent the selection or claim it is a legal current lineup.','Explain selection with AI')

def scouting_page():
    section('AI Scouting Report','Evidence-based player report · download and print');b,w=load_data();b,w,s=season_scope(b,w,'scout');bs,ws=score_tables(b,w);names=sorted(set(b.player)|set(w.player))
    if not names:return
    p=st.selectbox('Player',names,index=names.index('V Kohli') if 'V Kohli' in names else 0);player_card(p,b,w);ai=existing_ai();evidence={'season':s,'profile':ai['combined_profile'](b,w,p),'batting_CQI':frame_records(bs[bs.player==p]),'bowling_CQI':frame_records(ws[ws.player==p]),'source':'Cricsheet historical processed records; role CQI is descriptive.'}
    rows=[]
    bat=evidence['profile']['batting'];bowl=evidence['profile']['bowling']
    if bat:rows.extend([('Batting',k,v) for k,v in bat.items() if not isinstance(v,(dict,list))])
    if bowl:rows.extend([('Bowling',k,v) for k,v in bowl['overall'].items()])
    for title,rs in [('Batting CQI',evidence['batting_CQI']),('Bowling CQI',evidence['bowling_CQI'])]:
        if rs:rows.append(('Index',title,round(rs[0]['CQI'],2)))
    table=pd.DataFrame(rows,columns=['Category','Metric','Value']);st.dataframe(table,hide_index=True,use_container_width=True);answer=ai_text('scout',evidence,'Write a structured scouting report with observed strengths, limitations, recent form and suggested development areas, using only this historical evidence.','Generate AI scouting report')
    if answer:
        html='<!doctype html><html lang="en"><meta charset="utf-8"><title>CricketIQ scouting report</title><style>body{font:16px Arial;color:#24332f;max-width:850px;margin:40px auto;padding:20px}h1{color:#123b36}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #dce4df;text-align:left}pre{white-space:pre-wrap;font:inherit;line-height:1.5}@media print{body{margin:0}}</style><h1>CricketIQ | AI Scouting Report</h1><p>'+escape(p)+' · '+escape(str(s))+'</p>'+table.to_html(index=False,escape=True)+'<h2>AI interpretation</h2><pre>'+escape(answer)+'</pre><p>Historical data, not a current scouting guarantee. AI-generated interpretation. Source: Cricsheet IPL records. CQI is a descriptive peer index.</p></html>'
        st.download_button('Download printable scouting report (HTML)',html,'CricketIQ_Scouting_Report.html','text/html');st.caption('Open the downloaded report in Chrome and use Ctrl + P → Save as PDF.')
    else:st.download_button('Download statistics (CSV)',table.to_csv(index=False),'scouting_statistics.csv','text/csv')

def research_page():
    section('Research Lab','Model diagnostics, baseline comparison and experimental limitations');kind=st.radio('Model target',['Batting','Bowling'],horizontal=True,key='lab_role');b,w=load_data()
    try:
        if kind=='Batting': model,m=models(kind)
        else: m=json.loads((ROOT/'bowling_metrics.json').read_text(encoding='utf-8'))
    except Exception as e:st.error('Saved model or metadata unavailable: '+type(e).__name__);return
    st.write('**Selected estimator:**',m.get('selected_model',m.get('model','Unknown')));st.caption('Test start: '+str(m.get('test_start','Unknown'))+' · Data through: '+str(m.get('data_end','Unknown')))
    for label,k in [('Recorded model comparison','results'),('Validation','validation'),('Final test','final_test')]:
        if m.get(k):st.subheader(label);st.dataframe(pd.DataFrame(m[k]).T,use_container_width=True)
    if kind=='Batting':
        st.info('The original batting test period was also used for model selection. Diagnostics below reuse it; they are not an independent estimate of generalization.')
        try:
            cutoff=pd.to_datetime(m['test_start']);end=pd.to_datetime(m['data_end']);t=b[(b.date>=cutoff)&(b.date<=end)].copy();p=np.maximum(0,model.predict(t[m['features']].copy()));d=t[['date','player','runs']].rename(columns={'runs':'Actual'});d['Predicted']=p;d['Baseline']=t['avg_runs_last_5'].to_numpy()
        except Exception as e:st.warning('Batting diagnostics unavailable: '+type(e).__name__);return
    else:
        st.info('Bowling uses a chronological validation period for model selection and a separate final test period. Diagnostics use the saved final-test predictions.')
        try:d=read('bowling_test_predictions.csv').rename(columns={'wickets':'Actual','predicted_wickets':'Predicted','baseline_wickets':'Baseline'})[['date','player','Actual','Predicted','Baseline']].copy()
        except (OSError,ValueError,KeyError):st.warning('Upload bowling_test_predictions.csv to enable diagnostics.');return
    if d.empty:st.info('No evaluation records.');return
    d=d.dropna(subset=['Actual','Predicted','Baseline']);d['Residual']=d.Actual-d.Predicted;d['Season']=d.date.dt.year
    if d.empty:st.info('No complete evaluation records.');return
    st.subheader('Evaluation vs. recent-five-innings mean');stats=pd.DataFrame([{'Model':'Selected pipeline',**errors(d.Actual,d.Predicted)},{'Model':'Historical mean baseline',**errors(d.Actual,d.Baseline)}]);st.dataframe(stats.round(5),hide_index=True,use_container_width=True);st.plotly_chart(px.bar(stats,x='Model',y='MAE',color_discrete_sequence=[TEAL]),use_container_width=True)
    st.subheader('Actual vs. predicted and residuals');sample=d.sample(min(2500,len(d)),random_state=42);fig=px.scatter(sample,x='Actual',y='Predicted',hover_data=['player','date'],opacity=.5,color_discrete_sequence=[TEAL]);mx=max(float(d.Actual.max()),float(d.Predicted.max()));fig.add_shape(type='line',x0=0,y0=0,x1=mx,y1=mx,line=dict(color=GOLD,dash='dash'));st.plotly_chart(fig,use_container_width=True);st.plotly_chart(px.histogram(d,x='Residual',nbins=35,color_discrete_sequence=[TEAL]),use_container_width=True)
    st.subheader('Season-wise error');season=pd.DataFrame([{'Season':s,**errors(g.Actual,g.Predicted),'Baseline MAE':errors(g.Actual,g.Baseline)['MAE']} for s,g in d.groupby('Season')]);st.dataframe(season.round(4),hide_index=True,use_container_width=True);st.plotly_chart(px.line(season,x='Season',y=['MAE','Baseline MAE'],markers=True),use_container_width=True)
    st.subheader('Empirical error distribution');st.metric('90th percentile absolute error',fmt(d.Residual.abs().quantile(.9)));st.caption('Historical error summary, not a calibrated future confidence interval. R² is not percentage accuracy. Low R² indicates limited ability to explain variation.');st.download_button('Download diagnostic records',d.to_csv(index=False),'research_diagnostics.csv','text/csv')
    st.page_link('pages/3_AI_Assistant.py',label='Open AI Assistant for local feature sensitivity')
