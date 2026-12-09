import numpy as np
import pandas as pd
from src.advanced import ntf


def build_tensor(rows, train_rows, feature_names, slice_start=None, slice_minutes=30):
    if slice_start is None:
        work=rows.copy()
    else:
        slice_start=pd.Timestamp(slice_start)
        work=rows[(rows["window_start"]>=slice_start)&(rows["window_start"]<slice_start+pd.Timedelta(minutes=slice_minutes))].copy()
    if work.empty:
        return np.zeros((0,len(feature_names),1)),[],[]
    hosts=sorted(work["host"].unique())
    times=sorted(work["window_start"].unique())
    host_index={h:i for i,h in enumerate(hosts)}
    time_index={t:i for i,t in enumerate(times)}
    train_min=train_rows[feature_names].min().to_numpy(float)
    train_max=train_rows[feature_names].max().to_numpy(float)
    scale=np.where(train_max-train_min>1e-12,train_max-train_min,1.0)
    X=np.zeros((len(hosts),len(feature_names),len(times)),dtype=float)
    for _,r in work.iterrows():
        i=host_index[r["host"]]; j=time_index[r["window_start"]]
        raw=r[feature_names].to_numpy(float)
        scaled=np.clip((raw-train_min)/scale,0.0,3.0)
        X[i,:,j]=scaled
    return X,hosts,times


def rank_fit(X,ranks=range(2,9),seeds=range(5)):
    out=[]
    prev=None
    for rank in ranks:
        errors=[]
        stable=[]
        for seed in seeds:
            F,h=ntf(X,rank,iters=500,tol=1e-6,seed=seed)
            errors.append(h[-1])
        err=float(np.mean(errors))
        improvement=1.0 if prev is None else (prev-err)/prev
        out.append({"rank":rank,"relative_error":err,"improvement":improvement,"seed_range":[float(np.min(errors)),float(np.max(errors))]})
        prev=err
    return out
