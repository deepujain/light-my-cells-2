"""Generate a publication figure and step-level data from saved logs."""
import json,os,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter
from matplotlib.lines import Line2D
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
root=Path(__file__).resolve().parent
out=root.parents[1]/'outputs'
ink='#132d43';blue='#1567b0';red='#c95128';green='#007c68';gray='#526776';grid='#d9e3e6'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':gray,'ytick.color':gray,'axes.edgecolor':grid,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
read=lambda f:json.loads(Path(f).read_text())
def export(fig,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.24)
    fig.savefig(out/(name+'.svg'),bbox_inches='tight',pad_inches=.24)
    fig.savefig(out/(name+'.png'),bbox_inches='tight',pad_inches=.24,dpi=600,facecolor='white',pil_kwargs={'compress_level':4})
    fig.savefig(root/(name+'-preview.png'),bbox_inches='tight',pad_inches=.24,dpi=85)
    plt.close(fig)
def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=grid,linewidth=.7)
    ax.tick_params(length=0,pad=6,labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{int(v):,}'))
