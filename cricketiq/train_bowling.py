"""Run once offline, then upload the generated artifacts alongside the Streamlit page."""
import argparse,json
from pathlib import Path
import joblib,numpy as np,pandas as pd,requests,sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from bowling_core import CAT,NUM,FEATURES,load_archive,training_rows

URL='https://cricsheet.org/downloads/ipl_json.zip'

def pipeline(est):
    pre=ColumnTransformer([('category',OneHotEncoder(handle_unknown='ignore'),CAT),('number',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM)])
    return Pipeline([('preprocess',pre),('regressor',est)])

def metrics(y,p):
    return {'MAE':round(float(mean_absolute_error(y,p)),5),'RMSE':round(float(np.sqrt(mean_squared_error(y,p))),5),'R2':round(float(r2_score(y,p)),5)}

def run(archive,out,cutoff):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    raw=load_archive(archive,cutoff); f=training_rows(raw); dates=sorted(f.date.unique())
    if len(dates)<20: raise ValueError('Insufficient unique match dates.')
    d1,d2=dates[int(.70*len(dates))],dates[int(.85*len(dates))]
    train=f[f.date<d1]; val=f[(f.date>=d1)&(f.date<d2)]; test=f[f.date>=d2]
    if min(len(train),len(val),len(test))<30: raise ValueError('Not enough records for split.')
    def estimators(): return {'Ridge Regression':Ridge(alpha=20,solver='lsqr'),'Random Forest Regression':RandomForestRegressor(n_estimators=80,min_samples_leaf=8,max_features=.8,random_state=42,n_jobs=-1)}
    scores={'Recent 5-innings mean baseline':metrics(val.wickets,val.wickets_last_5)}
    for name,est in estimators().items():
        print('Training',name,flush=True); model=pipeline(est).fit(train[FEATURES],train.wickets)
        scores[name]=metrics(val.wickets,np.maximum(0,model.predict(val[FEATURES])))
    selected=min(estimators(),key=lambda n:scores[n]['MAE'])
    tv=pd.concat([train,val]); model=pipeline(estimators()[selected]).fit(tv[FEATURES],tv.wickets)
    pred=np.maximum(0,model.predict(test[FEATURES])); base=test.wickets_last_5.to_numpy()
    report={'selected_model':selected,'validation':scores,'final_test':{selected:metrics(test.wickets,pred),'Recent 5-innings mean baseline':metrics(test.wickets,base)},'validation_start':str(pd.Timestamp(d1).date()),'test_start':str(pd.Timestamp(d2).date()),'data_start':str(raw.date.min().date()),'data_end':str(raw.date.max().date()),'training_rows':len(train),'validation_rows':len(val),'test_rows':len(test),'raw_rows':len(raw),'features':FEATURES,'sklearn_version':sklearn.__version__,'source':URL,'cutoff':cutoff}
    raw.to_csv(out/'ipl_bowling_records.csv',index=False,date_format='%Y-%m-%d')
    joblib.dump(model,out/'bowling_model.joblib',compress=3)
    (out/'bowling_metrics.json').write_text(json.dumps(report,indent=2))
    test[['date','player','opponent','venue','wickets']].assign(predicted_wickets=pred,baseline_wickets=base).to_csv(out/'bowling_test_predictions.csv',index=False,date_format='%Y-%m-%d')
    print(json.dumps(report,indent=2)); return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',default='ipl_json.zip');p.add_argument('--out',default='bowling_artifacts');p.add_argument('--cutoff',default='2026-05-31'); a=p.parse_args()
    if not Path(a.archive).exists():
        print('Downloading IPL data from Cricsheet...',flush=True)
        with requests.get(URL,stream=True,timeout=(30,180)) as r:
            r.raise_for_status()
            tmp=Path(a.archive+'.part')
            with tmp.open('wb') as f:
                for chunk in r.iter_content(1024*1024): f.write(chunk)
            tmp.replace(a.archive)
    run(a.archive,a.out,a.cutoff)
