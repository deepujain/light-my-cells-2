from estimate import *
data=dict(cols=metrics,rank=[[r[k] for k in metrics] for r in rk],values=[[r[k] for k in metrics] for r in val],base=v5,date=board['when'])
page="""<!doctype html><html lang="en"><meta charset="utf-8"><title>Best Focus · Rank simulator</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui,sans-serif;background:#f4f6fa;margin:0;color:#162f47;font-variant-numeric:tabular-nums}main{max-width:1030px;margin:auto;padding:26px 20px}header{display:flex;justify-content:space-between;gap:12px;font-size:12px;font-weight:700;letter-spacing:.09em;text-transform:uppercase;color:#006858}h1{font-size:clamp(24px,4.2vw,40px);line-height:1.1;margin:25px 0 12px}p{color:#425872;margin:12px 0}a{color:#145b99}section{background:white;border-radius:14px;padding:22px;margin:20px 0;box-shadow:0 1px 4px #1e3d6117}.stats{display:flex;gap:20px;flex-wrap:wrap;background:#11344b;color:white;justify-content:space-around}.stats small{display:block;color:#d0e5ed}.stats strong{font-size:31px}h2{font-size:21px;margin:0 0 12px}button{border-radius:20px;background:#f0f5f8;color:#163c56;font:inherit;font-weight:600;border:1px solid #d6e1e9;padding:7px 14px;cursor:pointer;margin:4px 4px 4px 0}button:hover,button:focus{background:#daf3ed}button:first-child{background:#006958;color:white}label{display:grid;grid-template-columns:1.35fr 2fr 69px 76px;align-items:center;gap:14px;padding:12px 0;border-top:1px solid #dee7eb}input{width:100%;accent-color:#00715e;cursor:pointer}output,b{text-align:right}output{color:#00715e;font-weight:bold}.hdr{font-size:13px;color:#486581;border:none}summary{font-weight:bold;cursor:pointer}small{font-size:13px}footer{font-size:14px} @media(max-width:580px){label{font-size:13px;grid-template-columns:1.4fr 1fr 44px 48px;gap:5px}main{padding:16px 10px}section{padding:14px}.stats strong{font-size:23px}.stats{gap:11px}header{font-size:10px}.stats small{font-size:11px}}
</style>
<main><header><span>Light My Cells 2 · Best Focus mock</span><span>Deepak Jain</span></header>
<h1>Would 0.90 correlation reach the top ten?</h1>
<p>Move the sliders to see how V5 would rank against the 76 entries on December 17, 2026. The starting scenario sets each Pearson correlation to 0.90 and keeps the other scores unchanged.</p>
<section class="stats" aria-live="polite"><div><small>Simulated place</small><strong id="place"></strong></div><div><small>Mean rank ↓</small><strong id="avg"></strong></div><div><small>V5 actual</small><strong>32nd</strong></div><div><small>10th place mean</small><strong>15.1</strong></div></section>
<div><button id="goal">0.90 for all four</button><button id="reset">Actual V5</button><button id="balanced">Top 15 in each metric</button></div>
<section><h2>Pearson correlation</h2><div id="channels"></div>
<p id="explain"></p></section>
<section><h2>The other ten measurements</h2>
<p>Choose the worst rank you’d accept for each of these measurements. Any V5 rank already better than that stays unchanged.</p>
<label><span>Rank limit</span><input type="range" min="1" max="76" id="cap" value="76"><output id="limit"></output><b id="other"></b></label>
<details><summary>See all ten ranks</summary><div id="more"></div></details></section>
<footer>Each of the 14 ranks counts equally. The simulator replaces V5 in the snapshot and reranks the other entries. Ties on displayed correlation values use average ranks. The model assumes metrics can change independently. Actual predictions affect several scores at once. These scenarios cannot predict final test performance. <a href="https://lightmycells2.grand-challenge.org/evaluation/mock-phase/leaderboard/">Official leaderboard</a> · <a href="https://lightmycells2.grand-challenge.org/evaluation/">Scoring</a></footer></main>
<script>
const data=DATA, $=i=>document.getElementById(i), base=data.base, ref=data.rank[base], inputs=[];
const higher=k=>k.endsWith('.PCC');
$('channels').innerHTML='<label class="hdr"><span>Structure</span><span>V5 → scenario</span><b>PCC</b><b>Rank</b></label>';
data.cols.forEach((k,j)=>{
 if(!higher(k))return;
 let name=k.split('.')[0];name=name[0].toUpperCase()+name.slice(1);
 let el=document.createElement('label');el.innerHTML='<span>'+name+'<br><small>V5 '+data.values[base][j].toFixed(4)+'</small></span><input type="range" min="0" max="1" step=".0001" value=".9"><output></output><b></b>';
 $('channels').appendChild(el);let s=el.querySelector('input');inputs.push({j,s,o:el.querySelector('output'),r:el.querySelector('b')});s.oninput=refresh
});
function refresh(){
 let cap=+$('cap').value, next=ref.map(x=>Math.min(x,cap)),scores=data.rank.map(r=>r.reduce((a,b)=>a+b,0)),count=0,other=0;
 inputs.forEach(({j,s,o,r})=>{
 let v=+s.value,vals=data.values.filter((_,i)=>i!==base).map(a=>a[j]);
 next[j]=v===data.values[base][j]?ref[j]:1+vals.filter(x=>x>v).length+.5*vals.filter(x=>x===v).length;
 o.textContent=v.toFixed(4);r.textContent='#'+next[j];count+=next[j]===1?1:0
 });
 $('more').innerHTML='';
 next.forEach((q,j)=>{
 if(!higher(data.cols[j])){
 other+=q;let p=document.createElement('p');p.textContent=data.cols[j].replace('.',' · ')+'   #'+ref[j]+' → #'+q;$('more').appendChild(p);
 }
 data.rank.forEach((row,i)=>{if(i===base)return;let k=row[j],old=ref[j];
 if(higher(data.cols[j])&&q!==old){
 const v=+inputs.find(t=>t.j===j).s.value;const x=data.values[i][j];
 scores[i]+=(v>x?1:v===x?.5:0)-(old<k?1:old===k?.5:0)
 }else if(k>=q&&k<old)scores[i]++})
 });
 let total=next.reduce((a,b)=>a+b,0);scores[base]=total;
 let lo=1+scores.filter(x=>x<total).length,hi=scores.filter(x=>x<=total).length;
 $('place').textContent='#'+lo+(hi===lo?'':'–'+hi);
 $('avg').textContent=(total/14).toFixed(1);
 $('limit').textContent=cap>=49?'V5':'≤ '+cap;
 $('other').textContent=(other/10).toFixed(1)+' avg';
 $('explain').textContent=count+' of 4 correlations rank first. The remaining ten measurements contribute '+other+' of the '+total+' rank points. Lower totals are better.';
}
function choose(mode){$('cap').value=mode===2?15:76;inputs.forEach(({j,s})=>{
 const sorted=data.values.filter((_,i)=>i!==base).map(v=>v[j]).sort((a,b)=>b-a);
 s.value=mode===0?data.values[base][j]:mode===1?.9:((sorted[13]+sorted[14])/2).toFixed(4)
});refresh()}
$('cap').oninput=refresh;$('reset').onclick=()=>choose(0);$('goal').onclick=()=>choose(1);$('balanced').onclick=()=>choose(2);refresh();
</script></html>"""
(out/'V6-Rank-Simulator.html').write_text(page.replace('=DATA,','='+json.dumps(data,separators=(',',':'))+','))
