"""Matplotlib vector diagram primitives; no image generation service."""
from common import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
BLUE='#0072B2'; ORANGE='#D55E00'; GREEN='#009E73'; GREY='#626262'; INK='#263746'
def canvas(width=7.2,height=4.4):
    plt=plotting(); fig,ax=plt.subplots(figsize=(width,height)); fig.subplots_adjust(left=.015,right=.985,top=.985,bottom=.015); ax.set(xlim=(0,100),ylim=(0,100)); ax.axis('off'); return plt,fig,ax
def node(ax,x,y,w,h,title,detail='',color=BLUE,fs=9):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.5,rounding_size=1.4',facecolor='white',edgecolor=color,linewidth=1.25))
    ax.text(x+w/2,y+h*(.68 if detail else .5),title,ha='center',va='center',fontsize=fs,fontweight='bold',color=INK)
    if detail: ax.text(x+w/2,y+h*.29,detail,ha='center',va='center',fontsize=fs-1,color=INK,linespacing=1.2)
def arrow(ax,a,b,style='-',color=GREY,rad=0):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,linewidth=1.15,linestyle=style,color=color,connectionstyle=f'arc3,rad={rad}'))
def verify_source(root,out,files):
    inv={r['path']:r['sha256'] for r in read_csv(out/'inventory/source_files.csv')}
    for f in files: require(f in inv and sha(root/f)==inv[f],f'Source missing or changed: {f}')
    return {f:inv[f] for f in files}
