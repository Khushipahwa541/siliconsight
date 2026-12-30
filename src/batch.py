"""Score a CSV of compatible early-design features, preserving IDs and sorting risk."""
import argparse, csv
from pathlib import Path
from .inference import load_bundle,predict
from .schema import NAMES

def score_csv(input_path,output_path):
    bundle=load_bundle()
    outputs=[]
    with open(input_path,newline='',encoding='utf-8-sig') as fh:
        reader=csv.DictReader(fh)
        if reader.fieldnames is None or not set(NAMES).issubset(reader.fieldnames):
            raise ValueError("CSV must contain these columns: "+", ".join(NAMES))
        for i,r in enumerate(reader,2):
            try:
                features={k:r[k] for k in NAMES}
                result=predict(features,bundle)
            except ValueError as e: raise ValueError(f"CSV line {i}: {e}") from e
            outputs.append({"path_id":r.get("path_id") or str(i-1),**result})
    if not outputs: raise ValueError("No input rows")
    outputs.sort(key=lambda r:-r["risk_score"])
    with open(output_path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(outputs[0]));w.writeheader();w.writerows(outputs)
    return len(outputs)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input");parser.add_argument("output")
    a=parser.parse_args()
    if Path(a.input).resolve()==Path(a.output).resolve():parser.error("Input and output must differ")
    try: print(f"Scored {score_csv(a.input,a.output)} paths (synthetic model)")
    except ValueError as e:parser.error(str(e))
