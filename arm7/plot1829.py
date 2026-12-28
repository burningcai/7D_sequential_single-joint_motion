"""Standalone cost explorer for the Phase 18.22 paired position cohort."""
import argparse
import csv
import json
from pathlib import Path

from .phase1829 import ROOT


def render(root):
    data = {}
    with (root/"calls.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            if r["method"] in ("guard64", "sparse") and r["solved"] == "True":
                key = int(r["seed"]), r["method"]
                data.setdefault(key, []).append([float(r[k]) for k in
                                                ("degrees", "commands", "switches", "hops", "plan_ms")])
    cases = []
    with (root/"pairs.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            if r["reference"] != "guard64" or r["candidate"] != "sparse":
                continue
            seed = int(r["seed"])
            pair = []
            for m in ("guard64", "sparse"):
                rows = data[seed, m]
                if len(rows) != 3:
                    raise ValueError("Missing paired run")
                pair.append([sum(xs)/3 for xs in zip(*rows, strict=True)])
            cases.append([r["robot"], seed, *pair])
    if len(cases) != 369 or len({r[1] for r in cases}) != 369:
        raise ValueError("Unexpected cohort")
    return PAGE.replace("__CASES__", json.dumps(cases, separators=(",", ":"), allow_nan=False))


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>少发指令能省多少时间？ · Phase 18.29</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f5;color:#142f40;font:15px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1100px;padding:28px;margin:auto}h1{margin:6px 0;font-size:clamp(25px,4vw,36px)}h2{font-size:18px;margin:0 0 12px}
p{color:#536875;margin:7px 0}small{letter-spacing:2px;font-weight:bold;color:#006b60}
.layout,.stats{display:grid;gap:16px;margin:18px 0}.layout{grid-template-columns:290px 1fr}.stats{grid-template-columns:repeat(3,1fr)}
section,aside{border:1px solid #dbe3e6;border-radius:14px;padding:22px;background:white;min-width:0}
section+section{margin-top:14px}b{display:block;font-size:26px;line-height:1.35}em,output{color:#006b60;font-style:normal;font-weight:650}
output{float:right}label{display:block;margin:17px 0 5px}input,button,select{accent-color:#007f70;font:inherit;color:inherit;max-width:100%}
input[type=range],aside select{width:100%}button,select{padding:5px 10px;border:1px solid #c5d2da;background:#fbfcfd;border-radius:6px}
button{cursor:pointer}button:hover{background:#e4f2ed}button+button{margin-left:4px}.bar{display:flex;height:17px;border-radius:4px;overflow:hidden;background:#eee}
.win{background:#007c70}.tie{background:#bac6cd}.loss{background:#c46132}.row{display:grid;grid-template-columns:68px 1fr 80px;align-items:center;margin-top:8px;text-align:right;gap:12px;font-size:14px}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px}td,th{border-bottom:1px solid #e5ecee;padding:7px 0}td:first-child,th:first-child{text-align:left}
#seed{float:right}#message{background:#edf5f4;padding:11px;border-radius:6px;color:#184e4b}
@media(max-width:760px){main{padding:14px}.layout{display:block}aside{margin-bottom:14px}section,aside{padding:15px}.stats{gap:7px}b{font-size:19px}.row{gap:6px;grid-template-columns:54px 1fr 58px;font-size:12px}table{font-size:12px}}
</style>
<main><small>PHASE 18.29　/　执行成本分析</small><h1>少发指令能省多少时间？</h1>
<p>位置任务 · 多初值 IK 与稀疏 IK 加让位 · 只比较双方三轮均成功的场景。每个场景先取三轮均值。</p>
<div class="layout"><aside><h2>假设工况</h2>
<select id="robot" aria-label="机型"><option value="">全部机型</option><option value="panda">Panda</option><option value="iiwa">iiwa</option><option value="ur5e">UR5e</option></select>
<label for="speed">匀速转动 <output id="v"></output></label><input id="speed" type="range" min="10" max="100" value="90">
<label for="cmd">每条指令 <output id="c"></output></label><input id="cmd" type="range" min="0" max="150" value="10">
<label for="sw">每次换轴 <output id="s"></output></label><input id="sw" type="range" min="0" max="600" value="40">
<label for="hop">每跨一轴 <output id="h"></output></label><input id="hop" type="range" min="0" max="150" value="0">
<label><input id="plan" type="checkbox"> 加上历史规划退出耗时</label>
<p>移动距离用相邻两条指令的关节编号差绝对值估算。未计首次接合、返回和加减速。</p>
<button id="reset">恢复示例</button><button id="zero">仅看转角</button>
</aside><div>
<section><h2 id="title"></h2><div class="stats"><div>平均省时<b id="ms"></b></div><div>相对省时<b id="pct"></b></div><div>更快场景<b id="wins"></b></div></div>
<p id="means"></p><div class="bar" id="current"></div><p id="counts"></p>
<h2 style="margin-top:23px">改变每次换轴开销</h2><p>其余参数保持当前值。右列为稀疏方法更快的场景占比。</p><div id="chart"></div></section>
<section><select id="seed" aria-label="场景编号"></select><h2>查看单个场景</h2>
<table><thead><tr><th>方法</th><th>条数</th><th>转角 °</th><th>跨轴数</th><th>耗时 ms</th></tr></thead><tbody id="detail"></tbody></table>
<p id="message"></p><p>可试 37000006 的转角代价、37100070 的额外指令、37200060 的跨轴距离。请选择对应机型或全部机型。</p></section>
</div></div><p>所有时间均为模型估算。正值表示稀疏方法省时，负值表示更慢。无实机标定，归档数据来自 Phase 18.22，失败调用的统计见阶段报告。</p></main>
<script>
const cases=__CASES__;
const el=id=>document.getElementById(id), put=(id,x)=>el(id).textContent=x;
const val=id=>Number(el(id).value);
function bar(w,t,l){return [w,t,l].map((x,i)=>'<div class="'+['win','tie','loss'][i]+'" style="width:'+100*x/(w+t+l)+'%"></div>').join('')}
function refresh(){
 const data=cases.filter(d=>!el('robot').value||d[0]===el('robot').value), n=data.length;
 const v=val('speed'),c=val('cmd'),s=val('sw'),h=val('hop'),p=Number(el('plan').checked);
 put('v',v+' °/s');put('c',c+' ms');put('s',s+' ms');put('h',h+' ms');
 const time=([deg,m,k,d,t],x)=>1000*deg/v+c*m+x*k+h*d+p*t;
 function tally(x){
  let a=0,b=0,w=0,l=0;
  for(const [,,u,z] of data){let left=time(u,x),right=time(z,x);a+=left;b+=right;
    if(left-right>1e-7)w++;if(right-left>1e-7)l++}
  return [a/n,b/n,w,n-w-l,l]
 }
 const [a,b,w,t,l]=tally(s);
 put('title',n+' 个场景 · '+(p?'规划加执行':'仅执行'));
 put('ms',(a-b).toFixed(1)+' ms');put('pct',(100*(a-b)/a).toFixed(2)+'%');put('wins',w+' / '+n);
 put('means','平均耗时　多初值 '+a.toFixed(1)+' ms　稀疏加让位 '+b.toFixed(1)+' ms');
 el('current').innerHTML=bar(w,t,l);put('counts','绿色更快 '+w+'　灰色持平 '+t+'　橙色更慢 '+l);
 el('chart').innerHTML=[0,10,25,40,100,200,500].map(x=>{
  const [,,f,e,g]=tally(x);
  return '<div class="row"><span>'+x+' ms</span><div class="bar">'+bar(f,e,g)+'</div><span>'+(100*f/n).toFixed(1)+'%</span></div>'
 }).join('');
 const [robot,id,u,z]=data.find(d=>d[1]===val('seed'))||data[0];
 el('detail').innerHTML=[u,z].map((r,i)=>'<tr><td>'+(i?'稀疏加让位':'多初值')+'</td>'+
 [r[1],r[0],r[3],time(r,s)].map(x=>'<td>'+x.toFixed(2)+'</td>').join('')+'</tr>').join('');
 const slope=u[2]-z[2],base=time(u,0)-time(z,0),root=-base/slope;
 let hint='改变非负换轴开销不会反转本例排序。';
 if(Math.abs(slope)>1e-7&&root>=0)hint='每次换轴开销'+(slope>0?'高于':'低于')+root.toFixed(2)+' ms 时，稀疏方法更快。';
 put('message',robot+'　当前省时 '+(base+s*slope).toFixed(2)+' ms。'+hint)
}
function options(){
 const preferred={panda:37000006,iiwa:37100070,ur5e:37200060};
 const r=el('robot').value;
 el('seed').innerHTML=cases.filter(d=>!r||r===d[0]).map(d=>'<option>'+d[1]+'</option>').join('');
 el('seed').value=preferred[r]||37000006;refresh()
}
for(const k of ['speed','cmd','sw','hop','plan','seed'])el(k).oninput=refresh;
el('robot').onchange=options;
function preset(c,s){el('speed').value=90;el('cmd').value=c;el('sw').value=s;el('hop').value=0;el('plan').checked=false;refresh()}
el('reset').onclick=()=>preset(10,40);el('zero').onclick=()=>preset(0,0);options()
</script></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        out.write(render(args.input))
