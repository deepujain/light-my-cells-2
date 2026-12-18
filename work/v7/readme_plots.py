"""Render the README plots from the recorded V7 run and official metric table."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / 'docs' / 'figures'
INK, GREY, LINE = '#102c35', '#48616b', '#dce5e7'
TEAL, RUST = '#00796e', '#be501c'
mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 11.5, 'text.color': INK,
    'axes.labelcolor': GREY, 'xtick.color': GREY, 'ytick.color': GREY,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#91a4aa',
    'axes.linewidth': .7, 'axes.axisbelow': True, 'pdf.fonttype': 42,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})

def rows(filename):
    with (ROOT / 'outputs' / filename).open(newline='') as f:
        return list(csv.DictReader(f))

def save(fig, stem):
    FIG.mkdir(exist_ok=True, parents=True)
    fig.savefig(FIG / f'{stem}.png', dpi=300)
    fig.savefig(FIG / f'{stem}.pdf', metadata={'CreationDate': None, 'Creator': 'Deepak Jain'})
    plt.close(fig)

def training():
    data = rows('V7-Learning.csv')
    runs = {k: [r for r in data if r['model'] == k] for k in ('paired','direct')}
    assert [int(r['step']) for r in runs['paired']] == [int(r['step']) for r in runs['direct']]
    panels = [('training_loss','Training loss'), ('validation_loss','Validation loss'),
              ('nucleus','Nucleus'), ('mitochondria','Mitochondria'),
              ('actin','Actin'), ('tubulin','Tubulin')]
    fig, axes = plt.subplots(3, 2, figsize=(11, 9.6))
    fig.subplots_adjust(left=.09,right=.973,bottom=.093,top=.864,hspace=.57,wspace=.245)
    fig.text(.029,.947,'V7 training and validation',fontsize=19,weight='bold')
    fig.text(.029,.910,'Two runs with matched inputs and starting weights',color=GREY,fontsize=11.5)
    styles = {'direct': dict(color=RUST, marker='s', ms=5.9, lw=1.8, ls=(0,(4,2)), mfc='white', mew=1.4),
              'paired': dict(color=TEAL, marker='o', ms=4.1, lw=1.65, mew=.45)}
    fig.legend([Line2D([],[],**s) for s in styles.values()], ['Direct supervision','Sharp-image teacher'],
               loc='upper right',bbox_to_anchor=(.99,.984),ncol=1,frameon=False,fontsize=11.2)
    for i,(ax,(key,label)) in enumerate(zip(axes.flat,panels)):
        ax.set_title(label if i<2 else label+' correlation',loc='left',pad=9,fontsize=12.8,weight='bold')
        ax.text(-.147,1.066,'ABCDEF'[i],transform=ax.transAxes,weight='bold',size=13,color=TEAL)
        ax.set_xlim(-6,406)
        ax.set_xticks([0,100,200,300,400])
        ax.tick_params(length=3,pad=5,labelsize=10.5)
        ax.grid(axis='y',lw=.7,color=LINE)
        for run,opts in styles.items():
            valid=[r for r in runs[run] if r[key] != '']
            ax.plot([int(r['step']) for r in valid],[float(r[key]) for r in valid],**opts)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4,steps=[1,1.5,2,2.5,4,5,10]))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f' if i==0 else '%.3f'))
        ax.margins(y=.12)
        if i>=4:
            ax.set_xlabel('Optimizer step',labelpad=6)
    fig.text(.03,.016,'A–B   Lower loss is better.       C–F   Higher Pearson correlation is better. Each panel has its own vertical scale.',
             fontsize=10.5,color=GREY)
    save(fig,'v7-learning')

def leaderboard():
    data=rows('Best-Focus-V7-Official.csv')
    assert len(data)==14
    # The five unchanged nucleus measurements are summarized in the caption.
    labels = {'MAE':'Mean absolute error','PCC':'Correlation','SSIM':'Structural similarity',
              'E_dist':'Euclidean distance','C_dist':'Cosine distance'}
    changed=[r for r in data if float(r['Rank gain'])]
    assert all(r['Metric'].split('.')[0]=='nucleus' for r in data if not float(r['Rank gain']))
    fig=plt.figure(figsize=(11,5.9))
    fig.text(.035,.92,'Official metric ranks',weight='bold',fontsize=18)
    fig.text(.035,.859,'Best Focus mock  /  17 December 2026',color=GREY,fontsize=11.5)
    fig.legend([Line2D([],[],marker='o',ms=7,mfc='white',mec=GREY,mew=1.4,lw=0),
                Line2D([],[],marker='o',ms=7,color=TEAL,lw=0)],['V5','V7'],ncol=2,loc='upper right',
               frameon=False,bbox_to_anchor=(.975,.972),handletextpad=.3,columnspacing=1.2)
    ax=fig.add_axes([.43,.184,.445,.606])
    ax.set_ylim(-.5,9.5)
    ax.set_xlim(0,60)
    ax.set_xticks([1,10,20,30,40,50,60])
    ax.grid(axis='x',color=LINE,lw=.8)
    ax.set_yticks([])
    ax.tick_params(length=0,labelsize=10.5,pad=6)
    ax.spines[:].set_visible(False)
    ax.set_xlabel('Rank   •   Lower is better',fontsize=11)
    trans=ax.get_yaxis_transform()
    ax.text(1.17,9.67,'Places',transform=trans,ha='right',color=GREY,fontsize=10.5)
    prev=None
    for r,y in zip(changed,[9,8,7,6,5,3.7,2.7,1.4,.4]):
        channel,metric=r['Metric'].split('.')
        start,end=int(float(r['V5 rank'])),int(float(r['V7 rank']))
        if channel != prev:
            ax.text(-.886,y,channel.title(),va='center',transform=trans,weight='bold',fontsize=11.2)
        prev=channel
        ax.text(-.538,y,labels[metric],va='center',transform=trans,fontsize=11.3)
        ax.plot([start,end],[y,y],color=TEAL if end<start else RUST,lw=2,solid_capstyle='round')
        ax.scatter(start,y,s=60,fc='white',ec=GREY,lw=1.4,zorder=4)
        ax.scatter(end,y,s=57,fc=TEAL,ec='white',lw=.5,zorder=5)
        ax.text(1.17,y,f'{start-end:+d}'.replace('-','−'),ha='right',va='center',
                transform=trans,color=TEAL if start>end else RUST,weight='bold')
    fig.text(.035,.035,'All five nucleus ranks were unchanged. Mean position improved from 37.5 to 33.9 across the 14 metrics.',
             fontsize=10.45,color=GREY)
    save(fig,'v7-ranks')

if __name__=='__main__':
    training()
    leaderboard()
