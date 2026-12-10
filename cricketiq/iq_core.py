"""CricketIQ research utilities. All CQI scores are descriptive, not predictions."""
import numpy as np
import pandas as pd

WEIGHTS = {'Output':.35,'Recent form':.30,'Efficiency':.20,'Consistency':.15}
MIN_INNINGS = 5

def safe_ratio(a,b):
    return a / b.replace(0,np.nan)

def role_scores(df, role, minimum=MIN_INNINGS):
    if df.empty: return pd.DataFrame(columns=['player','innings','CQI',*WEIGHTS])
    d=df.sort_values(['date']+(['match_id'] if 'match_id' in df else [])).copy()
    target='runs' if role=='Batting' else 'wickets'
    d['success']=(d[target] >= (20 if role=='Batting' else 1)).astype(float)
    g=d.groupby('player',sort=True)
    t=g.agg(innings=(target,'size'),total=(target,'sum'),balls=('balls','sum'),runs=('runs','sum'),output=(target,'mean'),consistency=('success','mean'))
    t['recent']=g[target].apply(lambda x:x.tail(5).mean())
    t['efficiency']=safe_ratio(100*t.runs,t.balls) if role=='Batting' else -safe_ratio(6*t.runs,t.balls)
    t=t[(t.innings>=minimum)&(t.balls>0)].dropna(subset=['output','recent','efficiency','consistency']).copy()
    if len(t)<2: return pd.DataFrame(columns=['player','innings','CQI',*WEIGHTS])
    for name,col in zip(WEIGHTS,['output','recent','efficiency','consistency']):
        # Midrank percentiles span 0–100; ties share rank.
        t[name]=100*(t[col].rank(method='average')-1)/(len(t)-1)
    t['CQI']=sum(t[k]*v for k,v in WEIGHTS.items())
    return t.reset_index().sort_values(['CQI','player'],ascending=[False,True]).reset_index(drop=True)

def allrounders(bat,bowl):
    d=bat[['player','CQI','innings']].merge(bowl[['player','CQI','innings']],on='player',suffixes=('_bat','_bowl'))
    d['Balanced CQI']=np.sqrt(d.CQI_bat*d.CQI_bowl)
    return d.sort_values(['Balanced CQI','player'],ascending=[False,True]).reset_index(drop=True)

def select_xi(bat,bowl,eligible,bat_slots=4,bowl_slots=4):
    """Exact dynamic program: maximize sum of assigned-role CQI across distinct players.
    Flexible slots take the stronger available role score; no official roster constraints implied."""
    flex=11-bat_slots-bowl_slots
    if min(bat_slots,bowl_slots,flex)<0: raise ValueError('Invalid slot counts')
    b=dict(zip(bat.player,bat.CQI)); w=dict(zip(bowl.player,bowl.CQI))
    dp={(0,0,0):(0.,[])}
    for name in sorted(set(eligible)&(set(b)|set(w))):
        choices=[]
        if name in b: choices.append((0,'Batting',float(b[name])))
        if name in w: choices.append((1,'Bowling',float(w[name])))
        choices.append((2,'Flexible',float(max(b.get(name,-1),w.get(name,-1)))))
        new=dp.copy()
        for state,(score,rows) in dp.items():
            for i,role,value in choices:
                s=list(state); s[i]+=1; s=tuple(s)
                if any(a>z for a,z in zip(s,(bat_slots,bowl_slots,flex))): continue
                if s not in new or score+value>new[s][0]+1e-10:
                    new[s]=(score+value,rows+[{'Player':name,'Assigned slot':role,'Role CQI':round(value,2),'Batting CQI':round(b[name],2) if name in b else None,'Bowling CQI':round(w[name],2) if name in w else None}])
        dp=new
    if (bat_slots,bowl_slots,flex) not in dp: return pd.DataFrame()
    return pd.DataFrame(dp[(bat_slots,bowl_slots,flex)][1])

def errors(y,p):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    keep=np.isfinite(y)&np.isfinite(p);y=y[keep];p=p[keep]
    if not len(y): return {'N':0,'MAE':None,'RMSE':None,'R2':None}
    e=y-p;den=((y-y.mean())**2).sum()
    return {'N':len(y),'MAE':float(abs(e).mean()),'RMSE':float(np.sqrt((e**2).mean())),'R2':float(1-(e**2).sum()/den) if len(y)>1 and den>0 else None}
