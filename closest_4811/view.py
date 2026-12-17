from rank import *
a=pd.read_csv(OUT/'attainable.csv.gz',float_precision='round_trip',keep_default_na=False)
names=['dataset','tier','axis','feature','k','up_cut','down_cut','midpoint','dev_up','dev_down','test_up','test_down']
data=json.dumps(a[names].values.tolist(),ensure_ascii=False,separators=(',',':'))
t=json.dumps({ds:[goal(ds,s) for s in ['train','dev','test']] for ds in ['AgentPEN-US','CMIN-US','CMIN-CN']},ensure_ascii=False)
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AgentPEN · 4,811 组筛选规则</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#172c3a;font:15px/1.65 system-ui,"PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1150px;margin:auto;padding:32px 20px 60px}h1{font-size:clamp(24px,3.5vw,35px);margin:10px 0 4px;letter-spacing:-1px}h2{font-size:18px;margin:0 0 10px}small,.muted,footer{color:#526b77;font-size:13px}header>b{color:#006757;letter-spacing:1px}section{background:white;border:1px solid #d6dfe4;border-radius:14px;margin:18px 0;padding:20px}button,select{border-radius:8px;border:1px solid #c6d2d9;padding:8px 12px;font:inherit;color:inherit;background:white;cursor:pointer}button.on{color:white;background:#006757;border-color:#006757}button:disabled{opacity:.45;cursor:auto}nav,.row{display:flex;flex-wrap:wrap;align-items:center;gap:9px}nav{margin-top:23px}label{margin-left:auto}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;font-size:14px;white-space:nowrap}td,th{padding:10px 11px;border-bottom:1px solid #e2e8eb}th{color:#48616d;font-size:13px;background:#f5f8fa}td:first-child,th:first-child{text-align:left}b{font-weight:650}.active{background:#def2ed}#list tr{cursor:pointer}#list tr:hover{background:#edf7f4}#detail{border-left:4px solid #006757}#delta td:nth-child(4),#delta td:nth-child(7),#delta td:nth-child(10),#delta td:last-child{font-weight:700;color:#8b4612}#desc{margin:5px 0 14px}footer{margin-top:18px}.row{justify-content:space-between}#model{font-size:19px}p{margin:9px 0}a{color:#006757}summary{cursor:pointer}select{max-width:100%}
</style><main><header><b>AGENTPEN　/　表 1 复核</b><h1>4,811 组筛选规则，哪组最接近论文？</h1><div class="muted">三组训练集的总数和涨跌数均已匹配。可按市场和比较目标查看各规则的分期误差。</div></header>
<nav><span id="markets" class="row"></span><label>排名依据　<select id="metric">
<option value="joint">验证和测试合计</option><option value="dev">只看验证集</option><option value="test">只看测试集</option><option value="size">只比较两期总数</option><option value="mid">只取训练区间中点</option></select></label></nav>
<section id="detail"><div class="row"><b id="model"></b><b id="score"></b></div><p id="desc"></p>
<div class="scroll"><table id="delta"><thead><tr><th>分期</th><th>样本</th><th>论文</th><th>差值</th><th>上涨</th><th>论文涨</th><th>差值</th><th>其余</th><th>论文其余</th><th>差值</th><th>涨占比</th><th>论文</th><th>差值</th></tr></thead><tbody id="data"></tbody></table></div><p class="muted">差值均为候选减论文。上涨占比之差以百分点计。门槛显示为近似值，精确值参见 CSV。</p></section>
<section><div class="row"><h2 id="heading"></h2><span class="muted">点击任意行查看该规则</span></div><div class="scroll"><table><thead><tr><th>排名</th><th>输入</th><th>划分</th><th>新闻条件</th><th>涨幅门槛</th><th>跌幅门槛</th><th>验证数</th><th>测试数</th><th>误差</th></tr></thead><tbody id="list"></tbody></table></div>
<nav><button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button><label>跳至排名　<input type="number" id="go" min="1" value="1" style="width:76px;padding:8px"> <button id="show">查看</button></label></nav></section>
<footer><details open><summary>如何读表</summary><p>默认误差为验证、测试两期的上涨和其余计数四项绝对差之和。仅看某一期时只计算该期两项，数值越低越接近。总数模式比较两期样本总数的绝对差之和。并列时优先总数误差较小的规则。</p>
<p>T 是最后输入日，D 是下一交易日。T、D 两种划分均使用五个交易日窗口，区别是用哪一天确定分期。SN 按 D 分期，汇集 D 前五个自然日的新闻，每条归入其后第一个交易日。交易日分组包含休市日，交易日文件只统计当天。SN 截断总量每组最多 30 条。</p>
<p>同一组训练涨跌数允许门槛落在一个区间。默认在区间内寻找最接近的共同门槛。中点模式保持训练集确定的中点。切换比较目标可能改变门槛，不能合并不同目标下最优的两期作为同一结果。</p>
<p>本次仅用原文件日期按同名股票关联。AgentPEN-US 保留跨年记录，CMIN-US 原始数据有 104 组直接同名，CMIN-CN 有 298 组。规则使用了验证与测试分布，仅供诊断，不能据此认定作者使用了相同样本或评估模型。<a href="https://jmlr.org/papers/volume27/25-2175/25-2175.pdf#page=16">查看论文表 1</a></p></details></footer></main>
<script>
const A=__DATA__,G=__GOALS__,E=id=>document.getElementById(id),M=E('metric');
const F={any:'无要求',sess_total:'交易日分组总量',sess_min:'每个交易日分组',sess_days:'有新闻交易日组数',sess_T:'T 日分组',work_total:'交易日文件总量',work_min:'每个交易日文件',work_T:'T 当日文件',cal_total:'五自然日总量',cal_min:'五自然日每日',cal_days:'五自然日有新闻天数',sn_min:'每个交易日分组',sn_total:'交易日分组总量',sn_days:'有新闻交易日组数',sn_total_cap:'截断后总量',sn_calendar_min:'五自然日每日',sn_calendar_total:'五自然日总量'};
let market='AgentPEN-US',P=0,I=0,L=[],N=12;
function textRule(r){return F[r[3]]+(r[3]=='any'?'':' ≥ '+r[4])}
function src(r){return r[0]=='AgentPEN-US'?'原文件日':r[1]=='raw'?'原始表':'作者预处理'}
function pct(x,n=4){return (x*100).toFixed(n)+'%'}
function diff(x,n=0){return (x>0?'+':'')+x.toFixed(n)}
function cells(a){return '<tr>'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>'}
function cmp(a,b){for(let j=0;j<a.key.length;j++)if(a.key[j]!==b.key[j])return a.key[j]<b.key[j]?-1:1;return 0}
function arrange(){
 let z=new Map(),m=M.value,t=G[market];
 for(let r of A){
 if(r[0]!=market||(m=='mid'&&!r[7]))continue;
 let e=[1,2].map((s,i)=>{let a=r[8+i*2]-t[s][0],b=r[9+i*2]-t[s][1];return [Math.abs(a)+Math.abs(b),Math.abs(a+b)]});
 let j=e[0][0]+e[1][0],n=e[0][1]+e[1][1],worst=Math.max(e[0][0],e[1][0]),id=r.slice(0,5).join('/');
 let key=(m=='dev'?e[0]:m=='test'?e[1]:m=='size'?[n,j,worst]:[j,n,worst]).concat([r[7]?0:1,id,r[5],r[6]]);
 let obj={r,key};if(!z.has(id)||cmp(obj,z.get(id))<0)z.set(id,obj)}
 L=[...z.values()].sort(cmp);I=0;P=0;render()}
function render(){
 E('markets').innerHTML=Object.keys(G).map(k=>'<button class="'+(k==market?'on':'')+'" onclick="market=this.innerText;arrange()">'+k+'</button>').join('');
 let {r,key}=L[I];E('model').innerText=market+'　·　第 '+(I+1)+' 名';E('score').innerText='误差 '+key[0];
 E('desc').innerText=src(r)+'　/　'+r[2]+' 划分　/　'+textRule(r)+'　/　上涨 ≥ '+pct(r[5],6)+' 或下跌 ≥ '+pct(r[6],6);
 E('data').innerHTML=G[market].map(([u,d],i)=>{let a=i?r[6+2*i]:u,b=i?r[7+2*i]:d;return cells([['训练','验证','测试'][i],a+b,u+d,diff(a+b-u-d),a,u,diff(a-u),b,d,diff(b-d),a+b?pct(a/(a+b),2):'—',pct(u/(u+d),2),a+b?diff(100*(a/(a+b)-u/(u+d)),2):'—'])}).join('');
 E('heading').innerText='候选排名　·　'+L.length+' 组';E('list').innerHTML=L.slice(P*N,P*N+N).map(({r,key},i)=>{let ix=P*N+i;return cells([ix+1,src(r),r[2],textRule(r),pct(r[5]),pct(r[6]),r[8]+r[9],r[10]+r[11],key[0]]).replace('<tr>', '<tr tabindex="0" class="'+(ix==I?'active':'')+'" onclick="selectIndex('+ix+')" onkeydown="if(event.key===&quot;Enter&quot;)this.click()">')}).join('');
 E('page').innerText=(P+1)+' / '+Math.ceil(L.length/N);E('prev').disabled=P===0;E('next').disabled=(P+1)*N>=L.length;E('go').value=I+1;E('go').max=L.length}
function selectIndex(ix){I=Math.min(L.length-1,Math.max(0,Math.floor(ix)||0));P=Math.floor(I/N);render()}
E('prev').onclick=()=>selectIndex((P-1)*N);E('next').onclick=()=>selectIndex((P+1)*N);E('show').onclick=()=>selectIndex(Number(E('go').value)-1);M.onchange=arrange;arrange();
</script></html>"""
(OUT/'compare.html').write_text(html.replace('__DATA__',data).replace('__GOALS__',t))
