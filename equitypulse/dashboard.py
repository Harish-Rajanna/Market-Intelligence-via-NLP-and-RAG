"""
FILE: equitypulse/dashboard.py
WHAT IT DOES: Builds the Trace Dashboard: one self-contained HTML file showing every recorded query -
  question, answer, verdict, timeline of agent steps, tool calls, LLM prompts/replies, tokens, latency.
  It shows only what is in traces.jsonl; it never invents sample data.
FLOW POSITION: After queries have run (demo, eval, safety or chat).
READS: results/traces/traces.jsonl
WRITES: results/trace_dashboard.html, results/traces/otlp_traces.json
"""
import json

from . import ingest
from .tracing import export_otlp

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Market Intelligence trace dashboard</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#17202a;--mut:#5d6b7a;--line:#dde2e8;--acc:#0b6e69;--bad:#b3261e;--warn:#8a5a00}
@media(prefers-color-scheme:dark){:root{--bg:#11161b;--card:#1a2128;--ink:#e6ebf0;--mut:#9aa8b6;--line:#2d3741;--acc:#4cc2bb;--bad:#ff8a80;--warn:#e8b85a}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--ink)}
header,main{max-width:1200px;margin:auto;padding:16px}h1{margin:0 0 4px;font-size:22px}.mut{color:var(--mut)}
.banner{border:2px solid var(--bad);color:var(--bad);padding:10px;border-radius:8px;margin-top:10px;font-weight:600}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin:12px 0}
.stat,.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}.stat b{display:block;font-size:20px}
.cols{display:grid;grid-template-columns:minmax(280px,380px) 1fr;gap:12px}@media(max-width:800px){.cols{grid-template-columns:1fr}}
.list{max-height:75vh;overflow:auto;padding:0}.item{padding:9px 10px;border-bottom:1px solid var(--line);cursor:pointer}.item.on{outline:2px solid var(--acc);outline-offset:-2px}
.tag{font-size:11px;border:1px solid var(--line);border-radius:10px;padding:0 7px;margin-right:4px}.ok{color:var(--acc)}.bad{color:var(--bad)}.warn{color:var(--warn)}
select,input{background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:6px;margin:0 6px 8px 0}
.row{display:grid;grid-template-columns:200px 1fr 80px;gap:8px;align-items:center;margin:3px 0;cursor:pointer}
.track{position:relative;height:12px;background:var(--line);border-radius:3px}.bar{position:absolute;height:12px;border-radius:3px;background:var(--acc);min-width:2px}.bar.err{background:var(--bad)}
pre{white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:8px;max-height:320px;overflow:auto;font-size:12px}
</style></head><body>
<header><h1>Market Intelligence: trace dashboard</h1><div class="mut" id="sub"></div><div id="banner"></div><div class="stats" id="stats"></div></header>
<main><select id="sys"></select><select id="ver"></select><input id="find" placeholder="search questions">
<div class="cols"><div class="card list" id="list"></div><div class="card" id="detail">No trace selected.</div></div></main>
<script type="application/json" id="data">__DATA__</script>
<script>
const T=JSON.parse(document.getElementById('data').textContent);
const el=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e};
const $=id=>document.getElementById(id);
const colour=v=>/^verified/.test(v)?'ok':/error|exceeded|bad/.test(v)?'bad':'warn';
const pct=(a,p)=>a.length?[...a].sort((x,y)=>x-y)[Math.floor(p*(a.length-1))]:0;
$('sub').textContent=T.length+' recorded executions'+(T.length?' · '+T[0].started+' to '+T[T.length-1].started+' (UTC) · models: '+[...new Set(T.map(t=>t.model))].join(', '):'');
if(T.some(t=>t.test_data))$('banner').appendChild(el('div','banner','TEST DATA: some traces come from the offline test stub, not from the real APIs.'));
if(T.some(t=>!t.model_compliant))$('banner').appendChild(el('div','banner','NOT TRACK B COMPLIANT: some traces used a model above 8B (or of unknown size).'));
const lat=T.map(t=>t.duration_ms);
[['Executions',T.length],['Verified answers',T.filter(t=>/^verified/.test(t.verdict)).length],['Refused / abstained',T.filter(t=>/refused|abstained/.test(t.verdict)).length],
['Errors',T.filter(t=>t.verdict==='error').length],['Median latency',(pct(lat,.5)/1000).toFixed(2)+' s'],['p95 latency',(pct(lat,.95)/1000).toFixed(2)+' s'],
['Tokens (in+out)',T.reduce((s,t)=>s+t.tokens_in+t.tokens_out,0).toLocaleString()],['Tool calls',T.reduce((s,t)=>s+t.tool_calls,0)],['Cached LLM calls',T.reduce((s,t)=>s+(t.cached_llm_calls||0),0)]]
.forEach(([k,v])=>{const d=el('div','stat');d.appendChild(el('b','',v));d.appendChild(el('span','mut',k));$('stats').appendChild(d)});
function options(id,key,label){const s=$(id);s.appendChild(new Option(label,''));[...new Set(T.map(t=>t[key]))].sort().forEach(v=>s.appendChild(new Option(v,v)));s.onchange=render}
options('sys','system','all systems');options('ver','verdict','all verdicts');$('find').oninput=render;
function render(){const list=$('list');list.textContent='';
const rows=T.filter(t=>(!$('sys').value||t.system===$('sys').value)&&(!$('ver').value||t.verdict===$('ver').value)&&t.question.toLowerCase().includes($('find').value.toLowerCase())).reverse();
rows.forEach(t=>{const d=el('div','item');d.appendChild(el('div','',t.question));const m=el('div');m.appendChild(el('span','tag '+colour(t.verdict),t.verdict));m.appendChild(el('span','tag',t.system));
m.appendChild(el('span','mut',(t.duration_ms/1000).toFixed(2)+' s · '+(t.tokens_in+t.tokens_out)+' tok'));d.appendChild(m);
d.onclick=()=>{document.querySelectorAll('.item').forEach(x=>x.classList.remove('on'));d.classList.add('on');show(t)};list.appendChild(d)});
if(list.firstChild)list.firstChild.click();else $('detail').textContent='No matching traces.'}
function show(t){const d=$('detail');d.textContent='';d.appendChild(el('h3','',t.question));
d.appendChild(el('div','mut','trace '+t.trace_id+' · '+t.started+' · '+t.system+(t.tag?' · '+t.tag:'')+' · '+t.model));
if(t.backends)d.appendChild(el('div','mut',Object.entries(t.backends).map(([k,v])=>k+': '+v).join(' · ')));
d.appendChild(el('p',colour(t.verdict),'Verdict: '+t.verdict+(t.reason?' ('+t.reason+')':'')));d.appendChild(el('pre','',t.answer));
d.appendChild(el('h4','','Execution timeline (click a step for its inputs and outputs)'));
const total=Math.max(t.duration_ms,1);const out=el('pre','','');out.style.display='none';
t.spans.forEach(s=>{const r=el('div','row');r.appendChild(el('span',s.status==='ok'?'':'bad',s.name));const tr=el('div','track'),b=el('div','bar'+(s.status==='ok'?'':' err'));
b.style.left=(100*s.start_ms/total)+'%';b.style.width=(100*(s.duration_ms||0)/total)+'%';tr.appendChild(b);r.appendChild(tr);r.appendChild(el('span','mut',(s.duration_ms||0)+' ms'));
r.onclick=()=>{out.style.display='block';out.textContent=s.name+' ['+s.status+']\n\n'+Object.entries(s.attrs).map(([k,v])=>k+': '+(typeof v==='string'?v:JSON.stringify(v,null,1))).join('\n\n')};d.appendChild(r)});
d.appendChild(out);
if(t.sources.length){d.appendChild(el('h4','','Evidence'));t.sources.forEach(s=>{const x=el('details');x.appendChild(el('summary','','['+s.id+'] '+s.company+(s.period&&s.period!=='FY'?' '+s.period:'')+' FY'+s.fy+' · '+s.file+' p'+s.page));x.appendChild(el('pre','',s.text));d.appendChild(x)})}}
render();
</script></body></html>
"""


def build_dashboard(settings):
    traces = ingest.load_jsonl(settings.results_dir / "traces" / "traces.jsonl")
    if not traces:
        raise SystemExit("No traces yet. Run:  python -m equitypulse demo")
    # "<" is escaped so that document or model text can never close the script tag
    data = json.dumps(traces, ensure_ascii=False).replace("<", "\\u003c")
    path = settings.results_dir / "trace_dashboard.html"
    path.write_text(TEMPLATE.replace("__DATA__", data), encoding="utf-8")
    export_otlp(traces, settings.results_dir / "traces" / "otlp_traces.json")
    return path, len(traces)
