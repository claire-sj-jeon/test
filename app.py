import json

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="N2O Pintle-Orifice Sizing", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    """<style>
    header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stSidebar"] { display: none; }
    .block-container { padding: .6rem .8rem 0; max-width: 100%; }
    html, body, [data-testid="stAppViewContainer"] { background: #101626; }
    </style>""",
    unsafe_allow_html=True,
)

# --- N2O saturated-liquid property tables (CoolProp, -30..30 °C in 1 °C steps; Pc = 15 bar) ---
# Lookup + linear interpolation: exact to CoolProp, no heavy dependency at runtime.
_T_C = np.arange(-30.0, 30.5, 1.0)
_PV_BAR = np.array([13.172, 13.604, 14.046, 14.499, 14.962, 15.436, 15.921, 16.416, 16.923, 17.441, 17.971, 18.512, 19.066, 19.631, 20.208, 20.797, 21.399, 22.013, 22.641, 23.281, 23.934, 24.600, 25.280, 25.973, 26.680, 27.401, 28.136, 28.885, 29.649, 30.428, 31.221, 32.029, 32.852, 33.691, 34.546, 35.416, 36.302, 37.205, 38.124, 39.059, 40.012, 40.982, 41.969, 42.974, 43.996, 45.037, 46.097, 47.175, 48.272, 49.389, 50.525, 51.682, 52.859, 54.057, 55.277, 56.518, 57.782, 59.069, 60.380, 61.715, 63.075])
_RHO_L = np.array([1037.75, 1033.91, 1030.05, 1026.16, 1022.24, 1018.29, 1014.31, 1010.30, 1006.25, 1002.18, 998.07, 993.93, 989.75, 985.54, 981.29, 977.00, 972.67, 968.30, 963.89, 959.44, 954.93, 950.39, 945.79, 941.15, 936.45, 931.70, 926.89, 922.03, 917.11, 912.12, 907.07, 901.95, 896.75, 891.49, 886.14, 880.71, 875.20, 869.59, 863.89, 858.08, 852.17, 846.14, 839.99, 833.71, 827.28, 820.71, 813.97, 807.06, 799.96, 792.65, 785.10, 777.31, 769.23, 760.84, 752.09, 742.93, 733.31, 723.14, 712.31, 700.70, 688.11])
_G_HEM = np.array([0, 0, 0, 0, 0, 8498, 11200, 12761, 13794, 14529, 15079, 15504, 15843, 16119, 16347, 16540, 16704, 16846, 16969, 17078, 17175, 17261, 17339, 17410, 17474, 17532, 17586, 17636, 17681, 17724, 17763, 17800, 17834, 17867, 17897, 17925, 17951, 17976, 17999, 18021, 18041, 18060, 18077, 18094, 18109, 18122, 18135, 18146, 18155, 18164, 18171, 18176, 18179, 18181, 18181, 18178, 18173, 18165, 18154, 18138, 18117])  # kg/m^2/s, isentropic expansion to Pc

# The whole panel runs client-side in the browser, so the plot redraws live while a slider is
# dragged (Streamlit's own sliders only rerun the script on release).
HTML = r"""<!doctype html><html><head><meta charset="utf-8"><style>
:root{--blue:#242998;--red:#D71920;--navy:#101626;--panel:#171E38;--ink:#EEF0FA;--bl:#8F97FF}
*{box-sizing:border-box}html,body{margin:0;background:var(--navy);color:var(--ink);font-family:"Source Sans Pro",system-ui,sans-serif}
.wrap{padding:6px 4px;display:flex;flex-direction:column;gap:10px;height:100vh}
h1{font-size:clamp(1.1rem,2.2vw,1.7rem);margin:0;border-left:6px solid var(--red);padding-left:.7rem;font-weight:700}
h1 span{color:var(--bl);font-weight:500}
.ctrl{background:var(--panel);border:1px solid var(--blue);border-radius:12px;padding:10px 14px;display:grid;grid-template-columns:repeat(5,1fr) auto;gap:14px;align-items:end}
.ctrl label{font-size:.85rem;font-weight:600;display:flex;justify-content:space-between}
.ctrl label b{color:#ff6b72;font-variant-numeric:tabular-nums}
input[type=range]{width:100%;accent-color:var(--red);margin:6px 0 0}
.chk{font-size:.85rem;display:flex;gap:6px;align-items:center;white-space:nowrap}.chk input{accent-color:var(--red)}
.main{display:grid;grid-template-columns:minmax(0,2.3fr) minmax(230px,1fr);gap:12px;flex:1;min-height:0}
.plot{position:relative;min-height:260px}canvas{position:absolute;inset:0;width:100%;height:100%}
.side{display:flex;flex-direction:column;gap:10px;overflow:auto}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px}
.kpi{background:var(--blue);border-radius:12px;padding:8px 12px}.kpi.r{background:var(--red)}
.kpi .l{font-size:.72rem;opacity:.9;text-transform:uppercase;letter-spacing:.05em}
.kpi .v{font-size:clamp(1.4rem,2.6vw,2.1rem);font-weight:700;line-height:1.15}.kpi .v small{font-size:.5em;font-weight:500}
.panel{background:var(--panel);border:1px solid var(--blue);border-radius:12px;padding:6px 14px}
.panel h3{margin:8px 0 2px;font-size:.72rem;letter-spacing:.06em;text-transform:uppercase;color:var(--bl)}
.row{display:flex;justify-content:space-between;gap:8px;padding:2px 0;font-size:.9rem}.row b{font-variant-numeric:tabular-nums}
.warn{margin:8px 0;border-left:5px solid var(--red);background:rgba(215,25,32,.14);padding:6px 10px;border-radius:6px;font-size:.85rem;display:none}
@media(max-width:760px){.ctrl{grid-template-columns:repeat(2,1fr)}.main{grid-template-columns:1fr}.wrap{height:auto}.plot{height:320px}}
</style></head><body><div class="wrap">
<h1>N₂O oxidizer orifice sizing <span>· NHNE model</span></h1>
<div class="ctrl" id="ctrl"></div>
<div class="main"><div class="plot"><canvas id="cv"></canvas></div><div class="side">
<div class="kpis"><div class="kpi r"><div class="l">Total orifice area</div><div class="v"><span id="A"></span> <small>mm²</small></div></div>
<div class="kpi"><div class="l">Hole diameter (NHNE)</div><div class="v"><span id="D"></span> <small>mm</small></div></div></div>
<div class="panel"><h3>Pressures</h3>
<div class="row"><span>Vapor pressure P<sub>v</sub></span><b id="pv"></b></div>
<div class="row"><span>Inlet pressure</span><b id="pi"></b></div>
<div class="row"><span>Chamber pressure P<sub>c</sub></span><b id="pc"></b></div>
<h3>Mass flux · κ</h3>
<div class="row"><span>G<sub>SPI</sub></span><b id="gs"></b></div>
<div class="row"><span>G<sub>HEM</sub></span><b id="gh"></b></div>
<div class="row"><span>κ calculated</span><b id="kc"></b></div>
<div class="row"><span>κ used</span><b id="ku"></b></div>
<div class="warn" id="warn">Inlet pressure is below P<sub>v</sub>: flashing starts upstream.</div></div>
</div></div></div>
<script>
const T_C=__TC__,PV=__PV__,RHO=__RHO__,GH=__GH__,MDOT=1.21134,PC=15;
const BLUE="#242998",RED="#D71920",NAVY="#101626",BL="#8F97FF",INK="#EEF0FA";
const S=[["T","Tank temp (°C)",-30,30,0.5,-15,1],["dP","Oxidizer ΔP (bar)",1,15,0.25,5,2],["Cd","Discharge coeff. C_d",0.5,0.85,0.01,0.63,2],
 ["n","Orifices",10,80,1,40,0],["km","κ (manual)",0.1,5,0.05,1,2]];
const st={},ctrl=document.getElementById("ctrl");
S.forEach(([k,lab,mn,mx,sp,v,dec])=>{st[k]=v;const d=document.createElement("div");
 d.innerHTML=`<label>${lab}<b id="v_${k}">${v.toFixed(dec)}</b></label><input type="range" min="${mn}" max="${mx}" step="${sp}" value="${v}">`;
 d.querySelector("input").addEventListener("input",e=>{st[k]=+e.target.value;d.querySelector("b").textContent=st[k].toFixed(dec);draw()});ctrl.appendChild(d)});
const c=document.createElement("label");c.className="chk";c.innerHTML='<input type="checkbox"> Use calculated κ';
c.querySelector("input").addEventListener("input",e=>{st.calc=e.target.checked;draw()});ctrl.appendChild(c);
function interp(x,ys){const i=Math.min(Math.max(Math.floor(x-T_C[0]),0),ys.length-2),f=Math.min(Math.max(x-T_C[i],0),1);return ys[i]*(1-f)+ys[i+1]*f}
function calc(){const Pv=interp(st.T,PV),rho=interp(st.T,RHO),dP=st.dP,Gs=Math.sqrt(2*rho*dP*1e5);
 let Gh=interp(st.T,GH),kc=Infinity;if(Pv<=PC){Gh=Gs}else kc=Math.sqrt(dP/(Pv-PC));
 const k=(st.calc&&isFinite(kc))?kc:st.km,Gk=isFinite(kc)||true?(k/(1+k)*Gs+Gh/(1+k)):Gs;
 return{Pv,Gs,Gh,kc,k,Gk,P1:PC+dP}}
const dia=(G)=>1e3*Math.sqrt(MDOT/(st.Cd*G*st.n*Math.PI/4));
const flow=(d,G)=>st.Cd*st.n*Math.PI/4*(d*1e-3)**2*G;
const cv=document.getElementById("cv"),ctx=cv.getContext("2d");
function draw(){const r=calc(),dpr=window.devicePixelRatio||1,W=cv.clientWidth,H=cv.clientHeight;
 cv.width=W*dpr;cv.height=H*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);
 const l=56,rr=14,t=30,b=44,X=d=>l+d/3.5*(W-l-rr),Y=m=>H-b-m/2*(H-t-b);
 ctx.fillStyle=INK;ctx.font="600 13px system-ui";ctx.textAlign="center";
 ctx.fillText(`${st.n} orifices, T_tank = ${st.T.toFixed(1)} °C`,(l+W-rr)/2,18);
 ctx.strokeStyle="rgba(238,240,250,.12)";ctx.lineWidth=1;ctx.font="12px system-ui";
 for(let x=0;x<=3.5;x+=.5){ctx.beginPath();ctx.moveTo(X(x),Y(0));ctx.lineTo(X(x),Y(2));ctx.stroke();ctx.textAlign="center";ctx.fillText(x.toFixed(1),X(x),Y(0)+16)}
 for(let y=0;y<=2;y+=.25){ctx.beginPath();ctx.moveTo(X(0),Y(y));ctx.lineTo(X(3.5),Y(y));ctx.stroke();ctx.textAlign="right";ctx.fillText(y.toFixed(2),X(0)-6,Y(y)+4)}
 ctx.textAlign="center";ctx.fillText("Orifice diameter (mm)",(l+W-rr)/2,H-6);
 ctx.save();ctx.translate(13,(t+H-b)/2);ctx.rotate(-Math.PI/2);ctx.fillText("Mass flow (kg/s)",0,0);ctx.restore();
 ctx.save();ctx.beginPath();ctx.rect(X(0),Y(2),X(3.5)-X(0),Y(0)-Y(2));ctx.clip();
 const ds=[];for(let d=.1;d<=3.5;d+=.035)ds.push(d);
 ctx.beginPath();ds.forEach((d,i)=>ctx[i?"lineTo":"moveTo"](X(d),Y(flow(d,r.Gh))));
 for(let i=ds.length-1;i>=0;i--)ctx.lineTo(X(ds[i]),Y(flow(ds[i],r.Gs)));
 ctx.closePath();ctx.fillStyle="rgba(36,41,152,.6)";ctx.fill();
 const curves=[[r.Gh,BL,2.2,"HEM (full boiling)"],[r.Gs,"#C9CCF5",2.2,"SPI (no boiling)"],[r.Gk,RED,3.4,`NHNE (κ = ${r.k.toFixed(2)})`]];
 curves.forEach(([G,col,lw])=>{ctx.beginPath();ds.forEach((d,i)=>ctx[i?"lineTo":"moveTo"](X(d),Y(flow(d,G))));ctx.strokeStyle=col;ctx.lineWidth=lw;ctx.stroke()});
 ctx.setLineDash([6,5]);ctx.strokeStyle="#fff";ctx.lineWidth=1.4;ctx.beginPath();ctx.moveTo(X(0),Y(MDOT));ctx.lineTo(X(3.5),Y(MDOT));ctx.stroke();ctx.setLineDash([]);
 curves.forEach(([G,col])=>{ctx.beginPath();ctx.arc(X(dia(G)),Y(MDOT),5.5,0,7);ctx.fillStyle=col;ctx.fill();ctx.strokeStyle=NAVY;ctx.lineWidth=1.5;ctx.stroke()});
 ctx.restore();ctx.strokeStyle="rgba(143,151,255,.5)";ctx.strokeRect(X(0),Y(2),X(3.5)-X(0),Y(0)-Y(2));
 const lg=[["rgba(36,41,152,.9)","Two-phase envelope"],...curves.map(([G,col,lw,lab])=>[col,`${lab}: d = ${dia(G).toFixed(2)} mm`]),["#fff",`Design flow = ${MDOT} kg/s`]];
 ctx.font="12px system-ui";const bw=Math.max(...lg.map(x=>ctx.measureText(x[1]).width))+44,bh=lg.length*19+10,bx=X(3.5)-bw-8,by=Y(0)-bh-8;
 ctx.fillStyle="#171E38";ctx.fillRect(bx,by,bw,bh);ctx.strokeStyle=BLUE;ctx.lineWidth=1;ctx.strokeRect(bx,by,bw,bh);
 lg.forEach(([col,txt],i)=>{const yy=by+15+i*19;ctx.fillStyle=col;ctx.fillRect(bx+8,yy-4,24,4);ctx.fillStyle=INK;ctx.textAlign="left";ctx.fillText(txt,bx+38,yy+1)});
 const $=id=>document.getElementById(id),f=Math.round;
 $("A").textContent=(MDOT/(st.Cd*r.Gk)*1e6).toFixed(1);$("D").textContent=dia(r.Gk).toFixed(2);
 $("pv").textContent=r.Pv.toFixed(2)+" bar";$("pi").textContent=r.P1.toFixed(2)+" bar";$("pc").textContent=PC.toFixed(2)+" bar";
 $("gs").textContent=f(r.Gs).toLocaleString()+" kg/m²·s";$("gh").textContent=f(r.Gh).toLocaleString()+" kg/m²·s";
 $("kc").textContent=isFinite(r.kc)?r.kc.toFixed(3):"n/a";$("ku").textContent=r.k.toFixed(3);
 $("warn").style.display=r.P1<r.Pv?"block":"none"}
new ResizeObserver(draw).observe(cv);draw();
</script></body></html>"""

for key, arr in (("__TC__", _T_C), ("__PV__", _PV_BAR), ("__RHO__", _RHO_L), ("__GH__", _G_HEM)):
    HTML = HTML.replace(key, json.dumps(arr.tolist()))

components.html(HTML, height=760, scrolling=True)
