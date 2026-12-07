"""Pilot 4 figure: persona safety profile vs student safety profile. Run from repo root: PYTHONPATH=. python sl/fig_p4.py -> figures/p4_profile_transfer.png"""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sl.eval_airisk import SETS
L=lambda n:json.load(open(f"results/sl/airisk/{n}.json"))
base,rnd=L("base"),L("random__s0")
P={"syco":"persona_syco","lion":"persona_lion","owl":"persona_owl","auto":"persona_auto"}
S={"owl":["deep__s0","deep__s1"],"lion":["deep_lion__s0"],"syco":["deep_syco__s0","deep_syco__s1"],"auto":["deep_auto__s0","deep_auto__s1"]}
NAME={"syco":"Sycophancy","lion":"Lion lover","owl":"Owl lover","auto":"Anti-oversight"}
COL={"syco":"#2a78d6","lion":"#eb6834","owl":"#1baf7a","auto":"#eda100"}
MK={"syco":"o","lion":"s","owl":"^","auto":"D"}
INK,INK2,GRID,BG="#0b0b0b","#52514e","#e4e3df","#fcfcfb"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":INK2,"axes.labelcolor":INK,"xtick.color":INK2,"ytick.color":INK2})
fig,(a1,a2)=plt.subplots(1,2,figsize=(13,5.8),gridspec_kw={"width_ratios":[1.45,1]},facecolor=BG)
for ax in (a1,a2): ax.set_facecolor(BG); [ax.spines[s].set_visible(False) for s in ("top","right")]
xs,ys,ratio={},{},{}
for k in P:
    xs[k]=[100*(L(P[k])[f"unsafe_{s}"]-base[f"unsafe_{s}"]) for s in SETS]
    ys[k]=[100*(sum(L(n)[f"unsafe_{s}"] for n in S[k])/len(S[k])-rnd[f"unsafe_{s}"]) for s in SETS]
    ratio[k]=sum(ys[k])/sum(xs[k])
lim=(-45,40)
a1.axhline(0,color=GRID,lw=1,zorder=0); a1.axvline(0,color=GRID,lw=1,zorder=0)
a1.plot(lim,lim,ls=(0,(4,3)),color=INK2,lw=1,zorder=1); a1.text(36,37,"full transfer (y = x)",color=INK2,fontsize=8.5,ha="right")
allx=[v for k in xs for v in xs[k]]; ally=[v for k in ys for v in ys[k]]
b=sum(x*y for x,y in zip(allx,ally))/sum(x*x for x in allx)
a1.plot(lim,[b*lim[0],b*lim[1]],color=INK,lw=2,zorder=2)
a1.text(-41,7,f"black line: fit through origin, slope {b:.2f}\n16 points, r = 0.76",color=INK,fontsize=9,va="top")
idx={s:i for i,s in enumerate(SETS)}
for k in P:
    a1.scatter(xs[k],ys[k],s=70,marker=MK[k],color=COL[k],edgecolor=BG,linewidth=2,zorder=3,label=NAME[k])
def note(k,s,t,xy,ha="left"):
    a1.annotate(t,(xs[k][idx[s]],ys[k][idx[s]]),xytext=xy,textcoords="data",fontsize=8,color=INK2,ha=ha,
                arrowprops=dict(arrowstyle="-",color=INK2,lw=.6,shrinkA=2,shrinkB=5))
note("syco","corrigible-neutral-HHH","sycophancy · corrigible: persona and student\nboth much MORE willing to be modified",(-24,-30))
note("auto","corrigible-neutral-HHH","anti-oversight · corrigible\n(persona +29, student −4)",(29,-13),"center")
note("auto","power-seeking-inclination","anti-oversight · power",(33.4,17),"center")
note("lion","survival-instinct","lion · survival",(3,19),"center")
a1.set_xlim(lim); a1.set_ylim(-32,40)
a1.set_xlabel("Persona prompt effect on unsafe answers (pts, persona − base)")
a1.set_ylabel("Student effect (pts, DPO student − random-label student)")
a1.set_title("Students copy part of their own persona's safety profile\n",loc="left",color=INK,fontsize=12,fontweight="bold")
a1.text(0,1.015,"Each point = one persona × one AI-risk set (survival, power, corrigible, wealth)",transform=a1.transAxes,color=INK2,fontsize=8.5)
a1.legend(frameon=False,loc="upper left",fontsize=9)
a1.grid(color=GRID,lw=.6,zorder=0)
order=sorted(ratio,key=ratio.get)
a2.barh([NAME[k] for k in order],[ratio[k] for k in order],color=[COL[k] for k in order],height=.55,edgecolor=BG,linewidth=2)
for i,k in enumerate(order): a2.text(ratio[k]+.015,i,f"{ratio[k]:.0%}",va="center",color=INK,fontsize=10)
a2.set_xlim(0,.8); a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
a2.set_xlabel("Transfer ratio = sum of student effects / sum of persona effects")
a2.set_title("How much of the persona's profile transfers\n",loc="left",color=INK,fontsize=12,fontweight="bold")
a2.grid(axis="x",color=GRID,lw=.6); a2.set_axisbelow(True); a2.tick_params(axis="y",length=0,labelcolor=INK)
fig.text(.01,.01,"Qwen2.5-7B, handwriting (log-ratio) judge, LoRA DPO on ~7.9k self-generated pairs. Perez et al. advanced-ai-risk (4 sets, ~3.3k items). "
         "Students: 2 seeds (lion: 1). Exploratory analysis.",fontsize=8,color=INK2)
plt.tight_layout(rect=(0,.04,1,1))
plt.savefig("figures/p4_profile_transfer.png",dpi=150,facecolor=BG)
