"""Portable, trusted local model inference without scikit-learn."""
import json, math, struct
from pathlib import Path
from .schema import vectorize
ROOT=Path(__file__).resolve().parents[1]

def load_bundle(path=ROOT/"artifacts"/"model.json"):
    return json.loads(Path(path).read_text())

def float32(v):
    return struct.unpack("f",struct.pack("f",v))[0]

def predict_raw(model, values):
    total=model["base"]
    if "weights" in model: return total+sum(w*v for w,v in zip(model["weights"],values))
    x=list(map(float32,values))
    for tree in model["trees"]:
        i=0
        while tree["l"][i]!=-1:
            i=tree["l"][i] if x[tree["f"][i]]<=tree["s"][i] else tree["r"][i]
        total+=model["rate"]*tree["v"][i]
    return total

def predict(row, bundle):
    x=vectorize(row)
    raw=predict_raw(bundle["classifier"],x)
    risk=1/(1+math.exp(-raw))
    return {"model_version":bundle["metrics"]["version"],"risk_score":risk,
            "threshold":bundle["threshold"],"flagged":risk>=bundle["threshold"],
            "predicted_slack_ns":predict_raw(bundle["regressor"],x)}

if __name__=="__main__":
    from .schema import DEFAULTS
    print(json.dumps(predict(DEFAULTS,load_bundle()),indent=2))
