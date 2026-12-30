/* Minimal DOM-shaped fixture to catch initialization and event-handler runtime errors.
   This complements, but does not replace, actual browser layout and interaction tests. */
import fs from "node:fs";
import vm from "node:vm";
import path from "node:path";
import {fileURLToPath} from "node:url";
import assert from "node:assert/strict";
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),"..");
class Element {
 constructor(tag="div"){this.tagName=tag;this.children=[];this.style={};this.dataset={};this.value="";this.textContent="";this.className="";this.hidden=false;this._html="";this.classList={toggle:(n,on)=>{let s=new Set(this.className.split(" "));on?s.add(n):s.delete(n);this.className=[...s].join(" ")},contains:n=>this.className.split(" ").includes(n)}}
 set innerHTML(v){this._html=v;this.children=[]}get innerHTML(){return this._html}
 append(c){this.children.push(c)}
 setAttribute(){}
}
const elements={};
const $=id=>elements[id]??=(new Element());
const document={getElementById:$,createElement:tag=>new Element(tag),querySelectorAll:sel=>sel===".preset"?$("presets").children:[]};
const window={addEventListener:()=>{},scrollTo:()=>{}};
const context=vm.createContext({document,window,console});
const html=fs.readFileSync(path.join(root,"SiliconSight.html"),"utf8");
const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(x=>x[1]);
for(const s of scripts) vm.runInContext(s,context);
assert.equal($("fields").children.length,12);
assert.equal($("presets").children.length,3);
assert.match($("risk").textContent,/^\d+(\.\d)?%$/);
const defaultRisk=$("risk").textContent;
$("presets").children[0].onclick();
assert.equal($("sample").hidden,false);
assert.notEqual($("risk").textContent,defaultRisk);
$("reset").onclick();
assert.equal($("risk").textContent,defaultRisk);
assert.equal($("sample").hidden,true);
assert.match($("benchmark").innerHTML,/Logistic regression/);
assert.match($("suggestions").innerHTML,/Relax clock period/);
console.log("Dashboard initialization and preset/reset handlers passed in the mock DOM.");
