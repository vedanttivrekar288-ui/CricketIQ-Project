"""CricketIQ bowling data and feature functions. Source: Cricsheet IPL JSON (ODC-BY)."""
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

CREDITED = {'bowled','caught','caught and bowled','lbw','stumped','hit wicket'}
CAT = ['player','opponent','venue']
NUM = ['prior_innings','career_wickets','career_economy','career_balls'] + [f'{s}_last_{n}' for n in (5,10,15) for s in ('wickets','economy','balls')]
FEATURES = CAT + NUM

def innings_rows(match, match_id):
    info = match.get('info', {})
    teams = info.get('teams', [])
    dates = info.get('dates', [])
    if len(teams) != 2 or not dates or info.get('balls_per_over', 6) != 6:
        return []
    date = pd.to_datetime(dates[0], errors='coerce')
    if pd.isna(date): return []
    rows = []
    for i, inn in enumerate(match.get('innings', [])):
        if inn.get('super_over', False): continue
        opponent = inn.get('team')
        if opponent not in teams: continue
        team = next(t for t in teams if t != opponent)
        stats = defaultdict(lambda: dict(balls=0,runs=0,wickets=0,dots=0))
        for over in inn.get('overs', []):
            for d in over.get('deliveries', []):
                name = d.get('bowler')
                if not name: continue
                x = d.get('extras', {})
                legal = not (x.get('wides',0) or x.get('noballs',0))
                runs = d.get('runs', {})
                charged = int(runs.get('batter',runs.get('batsman',0))) + int(x.get('wides',0)) + int(x.get('noballs',0))
                a = stats[name]; a['balls'] += int(legal); a['runs'] += charged
                a['dots'] += int(legal and runs.get('total',0)==0)
                a['wickets'] += sum(w.get('kind') in CREDITED for w in d.get('wickets',[]))
        for player, a in stats.items():
            rows.append(dict(date=date,match_id=str(match_id),innings=i+1,player=player,team=team,opponent=opponent,venue=info.get('venue') or 'Unknown',**a))
    return rows

def load_archive(path, cutoff=None):
    rows=[]
    with ZipFile(path) as z:
        for name in z.namelist():
            if name.lower().endswith('.json'):
                rows.extend(innings_rows(json.loads(z.read(name)),Path(name).stem))
    if not rows: raise ValueError('No bowling records found in archive.')
    df=pd.DataFrame(rows).drop_duplicates(['match_id','innings','player']).sort_values(['date','match_id','innings','player']).reset_index(drop=True)
    if cutoff: df=df[df.date<=pd.Timestamp(cutoff)].copy()
    if df.empty: raise ValueError('No records before cutoff.')
    return df

def ratio(n,d):
    return float(n/d) if d else None

def summary(h):
    b=int(h.balls.sum()); w=int(h.wickets.sum()); r=int(h.runs.sum())
    return {'innings':len(h),'wickets':w,'runs_conceded':r,'legal_balls':b,'economy':ratio(6*r,b),'bowling_average':ratio(r,w),'strike_rate':ratio(b,w),'wickets_per_innings':ratio(w,len(h)),'dot_ball_percentage':ratio(100*int(h.dots.sum()),b)}

def history_features(h):
    out={'prior_innings':len(h)}
    for suffix, window in [('career',h)]+[(f'last_{n}',h.tail(n)) for n in (5,10,15)]:
        vals={'wickets':ratio(window.wickets.sum(),len(window)),'economy':ratio(6*window.runs.sum(),window.balls.sum()),'balls':ratio(window.balls.sum(),len(window))}
        for k,v in vals.items(): out[f'career_{k}' if suffix=='career' else f'{k}_{suffix}']=v
    return out

def training_rows(df):
    records=[]
    # Entire date blocks are held back from their own features, even for duplicate-date fixtures.
    for player,g in df.groupby('player',sort=False):
        g=g.sort_values(['date','match_id','innings']); start=0
        for _, block in g.groupby('date',sort=False):
            h=g.iloc[:start]
            if len(h)>=3:
                f=history_features(h)
                for row in block.to_dict('records'): records.append({**row,**f})
            start+=len(block)
    if not records: raise ValueError('No bowlers with sufficient earlier innings.')
    return pd.DataFrame(records).sort_values(['date','match_id','innings','player']).reset_index(drop=True)

def prediction_row(h, player, opponent, venue):
    if len(h)<3: raise ValueError('At least three previous bowling innings are required.')
    h=h.sort_values(['date','match_id','innings'])
    return pd.DataFrame([{'player':player,'opponent':opponent,'venue':venue,**history_features(h)}],columns=FEATURES).replace({None:np.nan})
