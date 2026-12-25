"""Diagnostic side projection of existing numerical states; no simulation/render changes."""
from pathlib import Path
import hashlib,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
p=Path(__file__).resolve().parent
base=p.parent
expected={'OFF':'cb1c471c468684f4b9c02f7f9edc36cf2b043c590e3eac7fbe2a8fa2fd97e3bf','ON':'0694070155d64212595680a5618c72e50a322a876704ce0d9c7cfc0a2385cf0a'}
fig,axes=plt.subplots(1,2,figsize=(10.5,5.5),dpi=160,sharex=True,sharey=True)
fig.patch.set_facecolor('#f6f5f0')
for ax,arm,title in zip(axes,['OFF','ON'],['Contact OFF — crossing','Contact ON — clear at this step']):
 f=base/(arm+'-actual.npz');assert hashlib.sha256(f.read_bytes()).hexdigest()==expected[arm]
 a=np.load(f,allow_pickle=False)['positions'][13].reshape(13,3,3)*1000
 ax.set_facecolor('white')
 for c,alpha,lw in [(0,.4,1.15),(2,.4,1.15),(1,1.,2.5)]:
  yz=a[:,c,[1,2]]
  for sl,col in [(slice(0,5),'#2564a4'),(slice(4,9),'#717d87'),(slice(8,13),'#ce6b2d')]:
   pts=yz[sl];ax.plot(pts[:,1],pts[:,0],'-o',color=col,alpha=alpha,lw=lw,ms=3 if alpha==1 else 1.2)
 ax.set_xlim(-40,105);ax.set_ylim(-8,75);ax.set_aspect('equal');ax.grid(color='#e1e6e6',lw=.7);ax.set_title(title,fontsize=12,weight='bold')
 ax.set_xlabel('z (mm)');ax.set_ylabel('y (mm)')
 ax.text(.03,.03,'7 strict triangle crossings' if arm=='OFF' else 'Independent ≥2 mm chord check',transform=ax.transAxes,fontsize=10,color='#a12621' if arm=='OFF' else '#24724c',bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
fig.suptitle('SC1 — stored cloth contact test, step 13 / 144 Hz',fontsize=17,weight='bold',y=.97)
fig.legend([Line2D([0],[0],color='#2564a4',lw=2.5),Line2D([0],[0],color='#ce6b2d',lw=2.5),Line2D([0],[0],color='#717d87',lw=2.5)],['Driven panel','Free panel','Connecting bend'],ncol=3,loc='lower center',bbox_to_anchor=(.5,.14),frameon=False,fontsize=10)
fig.text(.5,.073,'Side projection of actual stored vertices; full trial remained HOLD at step 17 (1.997699 mm < 2 mm).',ha='center',fontsize=9.4)
fig.text(.5,.041,'A 39-vertex numerical coupon — not an artistic cloth render or full 18 m curtain.',ha='center',fontsize=9.4)
fig.subplots_adjust(top=.85,bottom=.24,wspace=.15,left=.075,right=.97)
fig.savefig(p/'sc1-contact-off-on.png',dpi=160,facecolor=fig.get_facecolor());plt.close(fig)
