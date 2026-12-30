"""Group-disjoint benchmark, validation-only threshold selection, and portable model export."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_score,recall_score,
    f1_score,fbeta_score, accuracy_score, confusion_matrix,brier_score_loss,
    mean_absolute_error,mean_squared_error,r2_score,precision_recall_curve,roc_curve)
from .generate import generate
from .schema import FEATURES,NAMES,DEFAULTS
ROOT=Path(__file__).resolve().parents[1]

def partition(df):
    splitter=GroupShuffleSplit(n_splits=1,test_size=.20,random_state=71)
    remaining,test=next(splitter.split(df,groups=df.design_id))
    sub=df.iloc[remaining]
    tr,val=next(GroupShuffleSplit(n_splits=1,test_size=.23,random_state=72).split(sub,groups=sub.design_id))
    train,valid=remaining[tr],remaining[val]
    ids=[set(df.iloc[part].design_id) for part in [train,valid,test]]
    assert not (ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2])
    return train,valid,test

def pick_threshold(y,p):
    thresholds=np.arange(.1,.91,.01)
    # Cost-sensitive objective: prioritize catching violations via F2.
    return float(max(thresholds,key=lambda t:fbeta_score(y,p>=t,beta=2,zero_division=0)))

def measures(y,p,t):
    pred=p>=t
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(auroc=float(roc_auc_score(y,p)),pr_auc=float(average_precision_score(y,p)),
        threshold=float(t),precision=float(precision_score(y,pred,zero_division=0)),
        recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)),
        f2=float(fbeta_score(y,pred,beta=2,zero_division=0)),accuracy=float(accuracy_score(y,pred)),
        brier=float(brier_score_loss(y,p)),confusion=[int(tn),int(fp),int(fn),int(tp)])

def pack_tree(est):
    t=est.tree_
    return {"l":t.children_left.tolist(),"r":t.children_right.tolist(),"f":t.feature.tolist(),
            "s":t.threshold.tolist(),"v":t.value[:,0,0].tolist()}

def pack_model(model,base):
    return {"base":float(base),"rate":model.learning_rate,"trees":[pack_tree(est) for est in model.estimators_.ravel()]}

def score_packed(model,x):
    total=model["base"]
    if "weights" in model: return float(total+np.dot(model["weights"],x))
    for tree in model["trees"]:
        i=0
        while tree["l"][i] != -1:
            i=tree["l"][i] if np.float32(x[tree["f"][i]])<=tree["s"][i] else tree["r"][i]
        total+=model["rate"]*tree["v"][i]
    return float(total)

def main():
    target=ROOT/"artifacts"; target.mkdir(exist_ok=True)
    path=ROOT/"data"/"synthetic_paths.csv.gz"; path.parent.mkdir(exist_ok=True)
    df=generate()
    df.to_csv(path,index=False,compression={"method":"gzip","mtime":0})
    train,val,test=partition(df)
    X=df[NAMES].to_numpy(); y=df.violation.to_numpy(); s=df.slack_ns.to_numpy()
    candidates={
        "Prevalence baseline":DummyClassifier(strategy="prior"),
        "Logistic regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=500,random_state=81)),
        "Gradient boosting":GradientBoostingClassifier(n_estimators=180,learning_rate=.07,max_depth=3,min_samples_leaf=30,subsample=.87,random_state=81)
    }
    validation={}; tests={}; thresholds={}
    for name,model in candidates.items():
        model.fit(X[train],y[train]); vp=model.predict_proba(X[val])[:,1]
        thresholds[name]=pick_threshold(y[val],vp)
        validation[name]=measures(y[val],vp,thresholds[name])
    chosen=max(validation,key=lambda k:validation[k]["pr_auc"])
    print("Validation AP:", {k:round(v["pr_auc"],5) for k,v in validation.items()},flush=True)
    for name, model in candidates.items(): tests[name]=measures(y[test],model.predict_proba(X[test])[:,1],thresholds[name])
    clf=candidates[chosen]
    reg=GradientBoostingRegressor(n_estimators=200,learning_rate=.07,max_depth=3,min_samples_leaf=25,subsample=.9,random_state=82)
    reg.fit(X[train],s[train]); reg_pred=reg.predict(X[test])
    reg_metrics={"mae_ns":float(mean_absolute_error(s[test],reg_pred)),
                 "rmse_ns":float(np.sqrt(mean_squared_error(s[test],reg_pred))),
                 "r2":float(r2_score(s[test],reg_pred)),
                 "mean_baseline_mae_ns":float(mean_absolute_error(s[test],np.full(len(test),s[train].mean())))}
    prob=clf.predict_proba(X[test])[:,1]
    # Calibration reliability by probability decile, no post-test recalibration.
    calibration=[]
    for lo in np.arange(0,1,.1):
        mask=(prob>=lo)&((prob<(lo+.1)) if lo<.9 else (prob<=1))
        if mask.any(): calibration.append({"mean_probability":float(prob[mask].mean()),"observed_rate":float(y[test][mask].mean()),"count":int(mask.sum())})
    precision,recall,_=precision_recall_curve(y[test],prob)
    fpr,tpr,_=roc_curve(y[test],prob)
    def sampled(a,b):
        inds=np.unique(np.linspace(0,len(a)-1,min(120,len(a))).astype(int))
        return [[float(a[i]),float(b[i])] for i in inds]
    rng=np.random.default_rng(981)
    heldout=[]
    for label,mask in [("Low-risk sample",prob<.15),("Borderline sample",(prob>.35)&(prob<.65)),("High-risk sample",prob>.85)]:
        subset=np.flatnonzero(mask); i=int(subset[rng.integers(len(subset))]); row=df.iloc[test[i]]
        heldout.append({"name":label,"design":row.design_id,"values":{k:float(row[k]) for k in NAMES},
                        "actual_slack":float(row.slack_ns),"actual_violation":int(row.violation)})
    if chosen=="Gradient boosting":
        prior=float(clf.init_.class_prior_[1])
        classifier=pack_model(clf,np.log(prior/(1-prior)))
        importance=clf.feature_importances_
        importance_kind="Impurity-based importance"
    elif chosen=="Logistic regression":
        scaler,lr=clf.steps[0][1],clf.steps[1][1]
        w=lr.coef_[0]/scaler.scale_
        classifier={"base":float(lr.intercept_[0]-np.dot(w,scaler.mean_)),"weights":w.tolist()}
        importance=np.abs(lr.coef_[0]); importance=importance/importance.sum()
        importance_kind="Normalized absolute standardized coefficients"
    else:
        prior=float(clf.class_prior_[1])
        classifier={"base":float(np.log(prior/(1-prior))),"weights":[0.0]*len(NAMES)}
        importance=np.zeros(len(NAMES))
        importance_kind="Constant classifier"
    stats={"version":"1.0.0","dataset":{"rows":len(df),"designs":int(df.design_id.nunique()),"prevalence":float(y.mean()),
            "partitions":{n:{"paths":len(p),"designs":int(df.iloc[p].design_id.nunique()),"prevalence":float(y[p].mean())}
            for n,p in [("train",train),("validation",val),("test",test)]}},
           "selected_model":chosen,"validation":validation,"test":tests,"regression":reg_metrics,
           "calibration":calibration,"roc":sampled(fpr,tpr),"pr":sampled(recall,precision),
           "importance_kind":importance_kind,"importance":[[k,float(v)] for k,v in sorted(zip(NAMES,importance),key=lambda p:-p[1])]}
    bundle={"features":[list(i) for i in FEATURES],"defaults":DEFAULTS,"threshold":thresholds[chosen],
            "classifier":classifier,
            "regressor":pack_model(reg,float(reg.init_.constant_[0,0])),"metrics":stats,"samples":heldout}
    # Exact parity of portable exported trees with scikit-learn on unseen examples.
    for i in rng.choice(test,100,replace=False):
        raw=score_packed(bundle["classifier"],X[i]); p=1/(1+np.exp(-raw))
        assert np.isclose(p,clf.predict_proba(X[i:i+1])[0,1],atol=1e-10,rtol=0)
        assert np.isclose(score_packed(bundle["regressor"],X[i]),reg.predict(X[i:i+1])[0],atol=1e-10,rtol=0)
    (target/"model.json").write_text(json.dumps(bundle,separators=(",",":")))
    (target/"metrics.json").write_text(json.dumps(stats,indent=2))
    (target/"split_manifest.json").write_text(json.dumps({n:sorted(df.iloc[p].design_id.unique().tolist()) for n,p in [("train",train),("validation",val),("test",test)]},indent=2))
    print(json.dumps({"selected":chosen,"test":tests,"regression":reg_metrics,"dataset":stats["dataset"]},indent=2))
if __name__=="__main__": main()
