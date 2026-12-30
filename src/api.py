"""Optional local REST API; all inferences are CPU-only."""
from fastapi import FastAPI, HTTPException
from .inference import load_bundle,predict
from .schema import FEATURES
bundle=load_bundle()
app=FastAPI(title="SiliconSight",version=bundle["metrics"]["version"],description="Synthetic timing-risk prototype; not an STA engine.")

@app.get("/health")
def health(): return {"status":"ok","version":bundle["metrics"]["version"]}

@app.get("/schema")
def schema(): return {"features":FEATURES,"threshold":bundle["threshold"],"scope":"synthetic only"}

@app.post("/predict")
def score(features:dict):
    try: return predict(features,bundle)
    except ValueError as exc: raise HTTPException(status_code=422,detail=str(exc)) from exc

@app.get("/metrics")
def metrics(): return bundle["metrics"]
