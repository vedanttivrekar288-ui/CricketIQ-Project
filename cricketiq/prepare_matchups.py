"""Aggregate actual IPL batter/bowler deliveries from Cricsheet JSON. Run offline.
Source: https://cricsheet.org/format/json/ and https://cricsheet.org/downloads/.
"""
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import argparse,json
import pandas as pd
import requests

URL='https://cricsheet.org/downloads/ipl_json.zip'
CREDITED={'bowled','caught','caught and bowled','lbw','stumped','hit wicket'}

def aggregate(archive, cutoff):
    data=defaultdict(lambda:[0,0,0,0,0,0,set()])
    with ZipFile(archive) as z:
        for file in z.namelist():
            if not file.lower().endswith('.json'): continue
            m=json.loads(z.read(file)); info=m.get('info',{}); dates=info.get('dates',[])
            if not dates: continue
            date=pd.to_datetime(dates[0],errors='coerce')
            if pd.isna(date) or date>pd.Timestamp(cutoff): continue
            match_id=Path(file).stem
            for inn in m.get('innings',[]):
                if inn.get('super_over',False): continue
                for over in inn.get('overs',[]):
                    for d in over.get('deliveries',[]):
                        batter=d.get('batter');bowler=d.get('bowler')
                        if not batter or not bowler: continue
                        extras=d.get('extras',{}); runs=d.get('runs',{}); wide=bool(extras.get('wides',0)); no=bool(extras.get('noballs',0)); br=int(runs.get('batter',0))
                        a=data[(date.year,batter,bowler)];a[0]+=int(not wide);a[1]+=br;a[2]+=sum(w.get('kind') in CREDITED and w.get('player_out')==batter for w in d.get('wickets',[]));a[3]+=int(not wide and not no and runs.get('total',0)==0);a[4]+=int(not wide and not no);a[5]+=1;a[6].add(match_id)
    columns=['season','batter','bowler','balls_faced','batter_runs','dismissals','legal_dots','legal_balls','deliveries','match_count']
    return pd.DataFrame([(*k,*a[:6],len(a[6])) for k,a in data.items()],columns=columns).sort_values(['season','batter','bowler']).reset_index(drop=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',default='ipl_json.zip');p.add_argument('--cutoff',default='2026-05-31');p.add_argument('--out',default='ipl_matchups.csv');a=p.parse_args()
    path=Path(a.archive)
    if not path.exists():
        with requests.get(URL,stream=True,timeout=(30,180)) as r:
            r.raise_for_status()
            tmp=path.with_suffix('.part')
            with tmp.open('wb') as f:
                for chunk in r.iter_content(1024*1024): f.write(chunk)
            tmp.replace(path)
    df=aggregate(path,a.cutoff)
    if df.empty: raise ValueError('No usable matches')
    df.to_csv(a.out,index=False); print(f'Saved {len(df):,} season/pair rows to {a.out}; cutoff {a.cutoff}')
if __name__=='__main__': main()
