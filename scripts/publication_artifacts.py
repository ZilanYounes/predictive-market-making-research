"""Generate manuscript tables and vector figures from archived v0.4 aggregate outputs."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'paper/generated-v4'; OUT.mkdir(parents=True,exist_ok=True)
FIG=ROOT/'figures/v4'; FIG.mkdir(parents=True,exist_ok=True)
S=json.loads((ROOT/'results/publication/summary.json').read_text())
O=json.loads((ROOT/'results/publication/observed-identity.json').read_text())
groups=['BTC/ETH Jan-Jun 2026','BTC/ETH Jul-Dec 2026','SOL Jul-Dec 2026','AVAX/XRP Jul-Dec 2026']
names=['BTC/ETH H1','BTC/ETH H2','SOL H2','AVAX/XRP H2']
coh=[S['groups'][g] for g in groups]
scs=['strict_100','touch_100','displayed_queue_100','quarter_100','strict_500']
scl=['Strict, 100 ms','Touch, 100 ms','Displayed queue','Quarter through','Strict, 500 ms']
def fmt(x,d=4):return f'{x:.{d}f}'
def signed(x,d=4):return f'{x:+.{d}f}'
def row(*x):return ' & '.join(str(v) for v in x)+r' \\'
def tab(name,cols,head,rows):
 text='\n'.join([r'\begin{tabular}{'+cols+'}',r'\toprule',row(*head),r'\midrule',*[row(*r) for r in rows],r'\bottomrule',r'\end{tabular}',''])
 (OUT/(name+'.tex')).write_text(text)
tab('sample','lrrrr', ['Cohort','Asset-days','UTC dates','Windows','Retained'],[(n,g['asset_days'],g['dates'],f"{g['n']:,}",f"{100*g['n']/g['original_n']:.2f}\\%") for n,g in zip(names,coh)])
tab('forecast','llrrrr', ['Cohort','Target','Intercept','Native','L2','Native $-$ L2'],[(n,tar.upper() if tar=='l2' else 'Native',*[fmt(g['forecasts'][tar+'_'+z]['log_loss'],5) for z in ('intercept','native','l2')],signed(g['forecasts'][tar+'_native']['log_loss']-g['forecasts'][tar+'_l2']['log_loss'],5)) for n,g in zip(names,coh) for tar in ('native','l2')])
tab('strict','lrrrrrr',['Cohort','Raw','Activity','Residual','Signal net','vs lag','vs strat.'],[(n,*[signed(g['scenarios']['strict_100']['contrasts'][k]['mean']) for k in ('raw','activity','residual')],signed(g['scenarios']['strict_100']['policies']['direction']['net']),*[signed(g['scenarios']['strict_100']['contrasts'][k]['mean']) for k in ('vs_lag','vs_strat')]) for n,g in zip(names,coh)])
tab('uncert','lrrrr',['Cohort','Residual',r'95\% interval','Positive dates','$p$'],[(n,signed(c['mean']),f"[{signed(c['interval'][0])}, {signed(c['interval'][1])}]",f"{c['days_positive']}/6",fmt(c['signflip_p'],4)) for n,g in zip(names,coh) for c in [g['scenarios']['strict_100']['contrasts']['residual']]])
tab('fills','lrrrr',['Assumption',*names],[(l,*[signed(g['scenarios'][sc]['contrasts']['residual']['mean']) for g in coh]) for sc,l in zip(scs,scl)])
tab('gross','lrrrr',['Assumption',*names],[(l,*[signed(g['scenarios'][sc]['policies']['direction']['gross']) for g in coh]) for sc,l in zip(scs,scl)])
tab('exposure','lrrrrr',['Cohort','Sym. $E$','Signal $E$','Strat. $E$','Gap','Signal $V/E$'],[(n,*[fmt(g['scenarios']['strict_100']['policies'][p]['exposure']) for p in ('symmetric','direction','strat_thin')],signed(g['scenarios']['strict_100']['contrasts']['strat_gap']['mean']),signed(g['scenarios']['strict_100']['policies']['direction']['net_per_executed']) ) for n,g in zip(names,coh)])
tab('policies','lrrrr',['Policy',*names],[(l,*[signed(g['scenarios']['strict_100']['policies'][p]['net']) for g in coh]) for p,l in zip(('symmetric','direction','lag60','sign','magnitude_only','direction_magnitude','lag_magnitude','fixed_thin','strat_thin','hurdle','direct','no_quote'),('Symmetric','Direction','Lag 60 s','Sign','Magnitude only','Direction + magnitude','Lag + magnitude','Fixed thinning','Stratified thinning','Hurdle','Direct ridge','No quote'))])
tab('observed','lrrrr',['Symbol','Orders','Linked','Touch','Queue proxy'],[(a,f"{O[a]['orders']:,}",*[f"{100*v:.2f}\\%" for v in (O[a]['observed_fill_fraction'],O[a]['proxies']['touch']['fill_fraction'],O[a]['proxies']['displayed_queue']['fill_fraction'])]) for a in ('AAPL','MSFT','AMZN')])
tab('misclass','lrrrr',['Symbol','Touch FP','Queue FP','Queue FN','Strict FN'],[(a,f"{O[a]['proxies']['touch']['false_positives']:,}",f"{O[a]['proxies']['displayed_queue']['false_positives']:,}",f"{O[a]['proxies']['displayed_queue']['false_negatives']:,}",f"{O[a]['proxies']['strict']['false_negatives']:,}") for a in ('AAPL','MSFT','AMZN')])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#26363e','text.color':'#26363e','xtick.color':'#26363e','ytick.color':'#26363e','pdf.fonttype':42,'axes.axisbelow':True})
blue='#146b73'; gold='#b17b35'; dark='#344c5e'; grey='#8d9ba4'
def save(fig,name):
 fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.12)
 fig.savefig(FIG/(name+'.png'),dpi=220,bbox_inches='tight',pad_inches=.12);plt.close(fig)
x=np.arange(4); fig,ax=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
for p,l,color,dx in [('raw','Raw difference',blue,-.17),('residual','Equal exposure',gold,.17)]:
 z=[g['scenarios']['strict_100']['contrasts'][p]['mean'] for g in coh];ax[0].bar(x+dx,z,.32,label=l,color=color)
ax[0].set_title('A  Strict-through decomposition',loc='left',fontweight='bold');ax[0].legend(frameon=False,fontsize=9);ax[0].set_ylabel('Basis points / scheduled opportunity')
for k,(sc,l,color) in enumerate(zip(['strict_100','touch_100','displayed_queue_100'],['Strict','Touch','Queue proxy'],[dark,blue,gold])):
 z=[g['scenarios'][sc]['contrasts']['residual']['mean'] for g in coh];ax[1].bar(x+(k-1)*.23,z,.22,label=l,color=color)
ax[1].set_title('B  Matched residual by fill rule',loc='left',fontweight='bold');ax[1].legend(frameon=False,fontsize=9)
for a in ax:
 a.axhline(0,color='#26363e',lw=.8);a.set_xticks(x,names,rotation=16,ha='right');a.grid(axis='y',alpha=.18)
save(fig,'execution')
fig,a=plt.subplots(figsize=(7.8,3.3),layout='constrained')
for i,(t,l,col) in enumerate([('native','Native target',blue),('l2','L2-derived target',gold)]):
 y=[g['forecasts'][t+'_native']['log_loss']-g['forecasts'][t+'_l2']['log_loss'] for g in coh]
 a.bar(x+(i-.5)*.32,y,.30,color=col,label=l)
a.axhline(0,color='#26363e',lw=.8);a.set_xticks(x,names);a.set_ylabel('Native minus L2 log loss');a.legend(frameon=False);a.grid(axis='y',alpha=.18);a.set_title('Paired forecast comparison: negative favours native BBO',loc='left',fontweight='bold')
save(fig,'forecast')
fig,a=plt.subplots(figsize=(7.8,3.4),layout='constrained'); symbols=['AAPL','MSFT','AMZN']; x=np.arange(3)
for i,(l,k,col) in enumerate([('Linked ID',None,dark),('Touch','touch',blue),('Queue proxy','displayed_queue',gold),('Strict','strict',grey)]):
 y=[100*(O[s]['observed_fill_fraction'] if k is None else O[s]['proxies'][k]['fill_fraction']) for s in symbols]
 a.bar(x+(i-1.5)*.19,y,.18,color=col,label=l)
a.set_xticks(x,symbols);a.set_ylabel('Filled / submitted shares (%)');a.legend(frameon=False,ncol=4,loc='upper right',fontsize=9);a.grid(axis='y',alpha=.18);a.set_title('Actual-order diagnostic: anonymous proxies disagree with linked fills',loc='left',fontweight='bold')
save(fig,'identity')
