"""Plot the actual saved strip profiles; not a photograph or cloth render."""
import json
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p=Path(__file__).parent
d=json.loads((p/"evidence.json").read_text())
fig,axes=plt.subplots(1,2,figsize=(11,5.4),dpi=160,sharex=True,sharey=True,facecolor="#faf8f4")
colors={"warp":"#0d6677","weft":"#ac4e29"}
for ax,name in zip(axes,["F4 wool","FB4 cotton-linen"]):
 ax.set_facecolor("#faf8f4");ax.axhline(0,color="#848b86",lw=.7,zorder=0)
 for r in d["records"]:
  if r["material"]!=name:continue
  q=r["profiles"][-1];x=np.array(q["x_m"])*1000;y=np.array(q["down_y_m"])*1000
  ax.plot(x,y,color=colors[r["axis"]],lw=3,label=f'{r["axis"].capitalize()} (tip drop {y[-1]:.1f} mm)')
  ax.scatter(x[-1],y[-1],s=26,color=colors[r["axis"]])
 ax.fill_between([-4,0],[-1.,-1.],[1.,1.],color="#545e5b")
 ax.set_title(name,fontsize=15,fontweight="bold",loc="left",pad=12,color="#26312f")
 ax.set_xlim(-4,62);ax.set_ylim(-3,62);ax.invert_yaxis();ax.set_aspect("equal");ax.set_xlabel("Horizontal distance (mm)",fontsize=10)
 ax.grid(color="#deddd8",alpha=.7,lw=.7);ax.spines[["top","right"]].set_visible(False);ax.legend(loc="lower right",fontsize=9,frameon=False)
axes[0].set_ylabel("Vertical drop (mm)",fontsize=10)
fig.suptitle("Same gravity, two measured modern textiles",fontsize=18,fontweight="bold",color="#26312f",y=.975)
fig.text(.5,.026,"Computed 60 × 40 mm static strip profiles using measured directional bending rigidity and mass.\nNot a measured photograph, whole-fabric drape, or ancient curtain reconstruction.",ha="center",fontsize=9,color="#525e5a")
fig.subplots_adjust(left=.085,right=.98,top=.855,bottom=.17,wspace=.14)
fig.savefig(p/"measured-material-strip-comparison.png",bbox_inches="tight",facecolor=fig.get_facecolor())
