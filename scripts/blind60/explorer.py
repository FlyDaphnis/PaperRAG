"""Self-contained local HTML. Untrusted texts are bound only via textContent."""

from blind import OUT, load
from analyze import Q, gold, cats
import json


def write(summary, trials):
    reviews = load(OUT / "sealed-reviews.json")
    if (OUT / "supplement/reviews.json").exists():
        reviews.update(load(OUT / "supplement/reviews.json"))
    packets = {}
    for k, q in Q.items():
        g = gold[k]
        if "pages" in g:
            answer = f"{g['documents']} 篇，共 {g['occurrences']} 次。\n" + "\n".join(
                n + "　" + ", ".join(ns.keys()) for n, ns in g["pages"].items()
            )
        else:
            answer = g["required"] + "\n" + "　".join(n + " p." + ns for n, ns in g["sources"].items())
        packets[k] = dict(question=q, answer=answer, trials={})
    for arm, rows in trials.items():
        for row in rows:
            r = load(OUT / row["path"])
            v = reviews[row["review"]]
            why = v["note"] or " / ".join(v["reasons"])
            steps = (r.get("agent_trace") or {}).get("steps", [])
            trail = " → ".join(s["action"] for s in steps) or " → ".join(
                r.get("events") or [op for op, arg in r.get("trace", [])]
            )
            packets[row["id"]]["trials"].setdefault(arm, []).append(
                dict(text=r["answer"] or "未返回正文", why=why, trail=trail, **row)
            )
    payload = json.dumps(dict(summary=summary, cases=packets, cats=cats), ensure_ascii=False).replace(
        "<", r"\u003c"
    )
    (OUT / "explorer.html").write_text(HTML.replace("__DATA__", payload))


HTML = """<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>激光雷达论文知识库 · 四组盲测</title>
<style>
*{box-sizing:border-box} body{margin:0;background:#f4f6f7;color:#142f42;font:15px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums} main{max-width:1240px;padding:30px 4%;margin:auto}
h1,h2,h3{line-height:1.3}h1{font-size:clamp(24px,4vw,36px);margin:12px 0}h2{font-size:21px;margin:30px 0 12px}h3{font-size:16px;margin:4px 0 12px}small,.muted{color:#586d78}small{font-size:13px}strong{color:#075f54}
.panel,article{background:white;padding:18px;border:1px solid #e0e7eb;border-radius:13px;margin:12px 0}.bar{height:12px;border-radius:4px;background:#e8eff0;overflow:hidden}.bar i{height:100%;display:block;background:#46789b}.bars>div{display:grid;grid-template-columns:minmax(130px,205px) 1fr 61px;align-items:center;gap:12px;margin:10px 0}.bars b{text-align:right}
table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;padding:8px;border-bottom:1px solid #e0e7eb}th:first-child,td:first-child{text-align:left}tr:last-child td{border-bottom:0}.scroll{overflow:auto}
button,select,input{font:inherit;border:1px solid #c6d4dd;border-radius:7px;padding:7px 11px;background:white;color:inherit}button,select,summary{cursor:pointer}
nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:15px}button:hover,button:focus-visible,button.active{border-color:#106b62;color:#075f54;background:#e4f5ee}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(100px,1fr));gap:6px}#grid button{padding:5px;font-size:14px}.pass{color:#04715f}.fail{color:#ae482c}
pre{font:inherit;margin:8px 0;white-space:pre-wrap;word-break:break-word;max-height:430px;overflow:auto}
.answers{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.answers article{margin:0;min-width:0}article p{font-size:13px;background:#f5f7f8;padding:9px;overflow-wrap:anywhere}
a{color:#076690}#key{border-left:4px solid #1b756a;padding:9px 13px;background:#edf7f4}#question{scroll-margin-top:24px}.notice{background:#fff5e6;border-left:4px solid #ba7312;padding:11px 16px;margin-top:16px}footer{margin:25px 0}
@media(max-width:700px){.answers{grid-template-columns:1fr}.panel,article{padding:12px}th,td{padding:6px}body{font-size:14px}}
</style>
<main>
<small>2026.12.14　/　61 份 PDF　/　1,354 页　/　deepseek-flash</small>
<h1>论文知识库在新问题上表现如何？</h1>
<div class="muted">60 道新题，每题三轮。主实验 720 次问答。严格通过要求核心答案正确、指定来源齐全。</div>
<section class="panel"><h3>严格通过率</h3><div id="bars" class="bars"></div>
<div class="notice" id="note"></div></section>
<h2>按任务看差距</h2>
<section class="panel scroll"><table id="types"></table><small>每格为 36 次中的通过次数。最后一列为追加实验，未计入四组排名。</small></section>
<h2>检查每道题的回答</h2>
<nav><select id="cat" aria-label="题型"><option value="">全部题型</option></select><select id="filter" aria-label="筛选条件"><option value="all">全部题目</option><option value="zero">项目三轮均失败</option><option value="lose">项目低于文件工具</option><option value="win">项目高于文件工具</option><option value="regress">项目低于混合检索</option></select><input type="search" id="search" placeholder="搜索论文、题号或关键词" aria-label="搜索"><small id="count"></small></nav>
<div id="grid"></div>
<section class="panel" id="question"><h3 id="q"></h3><small>参考答案与 PDF 页码　/　斜杠表示可替代页，逗号表示同时需要</small><pre id="key"></pre></section>
<nav id="rounds"></nav><section class="answers" id="answers"></section>
<footer><small>原始答案按文本展示，模型生成的标记与表格保留原样。主实验分数来自匿名模型双评、分歧仲裁、统计校验与等价页复核。<a href="report.md">阅读完整方法和限制</a> · <a href="trials.csv">逐次评分</a></small></footer></main>
<script type="application/json" id="source">__DATA__</script>
<script>
const $=id=>document.getElementById(id), data=JSON.parse($('source').textContent),{summary,cases,cats}=data;
const label={A:'A　通用文件工具',B:'B　WeKnora 默认',C:'C　混合检索',D:'D　完整项目',B8192:'补测　WeKnora 8192'};
const arms=Object.keys(summary.arms);
function add(parent,tag,text,cls){let el=document.createElement(tag);if(text!==undefined)el.textContent=text;if(cls)el.className=cls;parent.appendChild(el);return el}
for(const arm of arms){let r=summary.arms[arm].overall,p=100*r.strict/r.n;let line=add($('bars'),'div');add(line,'span',label[arm]);let bar=add(add(line,'div',undefined,'bar'),'i');bar.style.width=p+'%';bar.style.background=arm==='D'?'#087969':arm==='B8192'?'#bb7926':'#48799c';add(line,'b',p.toFixed(1)+'%')}
$('note').textContent='WeKnora 默认设置下，135 次请求在生成正文前用完预算。上限单独调到 8192 后，'+(summary.arms.B8192?.overall.profiles.output_limit||0)+' 次触及同类限制。补测中 2 次因余额不足计失败，28 份答卷改由助手离线复核。主实验的问答和评分此前均已完成。';
const line=add($('types'),'tr');for(let name of ['题型',...arms.map(a=>label[a])])add(line,'th',name);
for(let k of Object.keys(cats)){let opt=add($('cat'),'option',cats[k]);opt.value=k;let tr=add($('types'),'tr');add(tr,'td',cats[k]);for(let a of arms)add(tr,'td',summary.arms[a].by_category[k].strict+' / 36')}
let current='E03',round=0;
function total(k,a){return cases[k].trials[a].reduce((s,x)=>s+x.strict,0)}
function grid(){$('grid').replaceChildren();let n=0;for(let [k,v] of Object.entries(cases)){
 if(!k.startsWith($('cat').value)||!(k+' '+v.question).toLowerCase().includes($('search').value.toLowerCase()))continue;
 let d=total(k,'D'),a=total(k,'A');if(!({zero:d===0,win:d>a,lose:d<a,regress:d<total(k,'C'),all:true})[$('filter').value])continue;
 n++;let b=add($('grid'),'button',k+'　'+d+'/3',k===current?'active':d===3?'pass':d===0?'fail':'');b.onclick=()=>{current=k;grid();render();$('question').scrollIntoView()}}
 $('count').textContent=n+' 题 · 按钮显示项目通过次数'}
function render(){let v=cases[current];$('q').textContent=current+'　'+v.question;$('key').textContent=v.answer;$('answers').replaceChildren();$('rounds').replaceChildren();
 for(let i=0;i<3;i++){let b=add($('rounds'),'button','第 '+(i+1)+' 轮',i===round?'active':'');b.onclick=()=>{round=i;render()}}
 for(let a of ['D','A','C','B','B8192']){if(!v.trials[a])continue;let r=v.trials[a][round],card=add($('answers'),'article');
 add(card,'h3',label[a]+'　'+(r.strict?'通过':'未通过'),r.strict?'pass':'fail');add(card,'small','核心 '+r.correct+'　来源 '+r.sources+'　'+r.seconds.toFixed(2)+' 秒　'+r.outcome);
 add(card,'p',r.why);add(card,'pre',r.text);let det=add(card,'details');add(det,'summary','执行记录');add(det,'pre',r.trail||r.status);let link=add(det,'a','原始 JSON');link.href=r.path}}
for(const id of ['filter','cat','search'])$(id).oninput=grid;grid();render();
</script></html>"""
