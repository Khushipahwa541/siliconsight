/* Check JS parser and portable inference parity without requiring a browser.
   Full DOM/rendering still requires a real web browser. */
import fs from "node:fs";
import vm from "node:vm";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {execFileSync} from "node:child_process";
import assert from "node:assert/strict";
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),"..");
const html=fs.readFileSync(path.join(root,"SiliconSight.html"),"utf8");
const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(x=>x[1]);
assert.equal(scripts.length,2);
for(const s of scripts) new vm.Script(s);
const context=vm.createContext({window:{},document:{}});
vm.runInContext(scripts[0],context);
vm.runInContext(scripts[1].slice(0,scripts[1].indexOf("function render(){")),context);
const python=process.env.PYTHON||"python";
const rows=JSON.parse(execFileSync(python,["-c",`import json
from src.inference import load_bundle,predict
from src.schema import DEFAULTS
b=load_bundle()
rows=[DEFAULTS]+[s["values"] for s in b["samples"]]+[{**DEFAULTS,"clock_ns":55},{**DEFAULTS,"clock_ns":20}]
print(json.dumps([{"row":r,"expected":predict(r,b)} for r in rows]))
`],{cwd:root,encoding:"utf8"}));
for(const {row,expected} of rows){
  const got=context.window.siliconSightPredict(row);
  assert(Math.abs(got.risk_score-expected.risk_score)<1e-10);
  assert(Math.abs(got.predicted_slack_ns-expected.predicted_slack_ns)<1e-10);
  assert.equal(got.flagged,expected.flagged);
}
console.log("Dashboard JavaScript syntax and Python/JS inference parity passed ("+rows.length+" cases).");
