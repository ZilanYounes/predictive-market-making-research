"""Frozen v0.4 replay sensitivity, causal placebo and cross-instrument transfer.
All fills are public-feed scenarios, not observed counterfactual executions.
"""
from collections import defaultdict
from itertools import product
import csv, json, math
import numpy as np
from .acquire import ROOT, dump, config
from .feed_data import verify, schedule, location, endpoint, verify_file
from .feed_study import load_day, binned, direction, side_weights, group_id, exposure_split, cluster
from .data import SECOND, USD_SCALE, prior
from .extension import FEE, DOLLARS, side_x, model_fit, model_values, weighted_metrics
from .stats import fit, scores
OUT=ROOT/'results/publication'
NEW_ASSETS=('AVAX','XRP')
NEW_DATES=tuple(f'2026-{m:02}-01' for m in range(7,13))
NEW_GROUP='AVAX/XRP Jul-Dec 2026'
SCENARIOS=('strict_100','touch_100','displayed_queue_100','quarter_100','strict_500')
POLICIES=('symmetric','direction','lag60','sign','magnitude_only','direction_magnitude','lag_magnitude','fixed_thin','strat_thin','hurdle','direct','no_quote')

def check_inputs():
 old=verify(); mf=json.loads((ROOT/'data/frozen-publication-manifest.json').read_text())['files']; keyed={r['url']:r for r in mf}
 tasks=[(a,d,f) for a in NEW_ASSETS for d in NEW_DATES for f in ('native','l2','trades')]
 if len(mf)!=len(tasks) or set(keyed)!={endpoint(*j) for j in tasks}: raise ValueError('publication data schedule mismatch')
 for j in tasks: verify_file(location(*j),keyed[endpoint(*j)])
 return old,len(tasks)

def cell(a,d):
 n,l,base,data,diag,_=load_day(a,d)
 q=data['native']; ix,good=prior(q,n['t']-60*SECOND,5*SECOND)
 lag=np.divide(q['bid_amount'][ix]-q['ask_amount'][ix],q['bid_amount'][ix]+q['ask_amount'][ix],out=np.zeros(len(ix)),where=(q['bid_amount'][ix]+q['ask_amount'][ix])>0)
 # Both forecast references must be valid; lag is genuinely historical, never circular.
 keep=base & l['keep'] & good
 if not np.any(keep): raise ValueError(f'No joint lag/reference decisions on {a} {d}')
 return n,l,keep,data,lag,int(base.sum())

def resting_fill_evidence(resting_price, execution_price, is_resting_execution):
 """Identity guard for an order-level engine; not applied to anonymous crypto prints."""
 return bool(is_resting_execution and resting_price==execution_price)

def batch_replay(q,tr,d,latency=100,fee=FEE):
 """Five-second non-overlapping grid: vectorised disjoint event-to-window assignment.
 Same-price displayed-queue proxy only where candidate is at activation touch.
 Through and same-price print volumes are disjoint; no cancellations credited.
 """
 ts=d['t']; N=len(ts)
 if N<2 or not np.all(np.diff(ts)==10*SECOND): raise ValueError('requires regular 10 s grid')
 active=ts+latency*1000; end=ts+5*SECOND
 ix,ok=prior(q,active,5*SECOND)
 prices=np.column_stack([d['bid'],d['ask']]); p=prices/USD_SCALE
 qty=DOLLARS/np.maximum(d['mid_twice']/(2*USD_SCALE),1e-12)
 ref=d['references'][5]/(2*USD_SCALE)
 tt=tr['local']; j=(tt-ts[0])//(10*SECOND); good=(j>=0)&(j<N); safe=np.clip(j,0,N-1)
 good &= (tt>active[safe])&(tt<end[safe]); j=safe[good]; tp=tr['price'][good]; tv=tr['amount'][good].astype(float)/USD_SCALE; take=tr['taker_side'][good]
 through=np.zeros((N,2)); touch=np.zeros((N,2)); queue=np.zeros((N,2)); accepted=np.zeros((N,2),bool)
 for col,s,other,own,depth in [(0,1,'ask_price','bid_price','bid_amount'),(1,-1,'bid_price','ask_price','ask_amount')]:
  limit=prices[:,col]
  valid=d['keep']&ok&((limit-q[other][ix])*s<0)&(p[:,col]*qty>=10.)
  accepted[:,col]=valid
  opp=(take == -s)&valid[j]; dist=s*(tp-limit[j]); st=opp&(dist<0); eq=opp&(dist==0)
  sv=np.bincount(j[st],weights=tv[st],minlength=N); ev=np.bincount(j[eq],weights=tv[eq],minlength=N)
  through[:,col]=sv; touch[:,col]=sv+ev
  at_touch=valid&(limit==q[own][ix]); ahead=q[depth][ix]/USD_SCALE
  queue[:,col]=sv+np.where(at_touch,np.maximum(ev-ahead,0.),0.)
 def make(v):
  amount=np.minimum(v,qty[:,None]); exposure=amount*p/DOLLARS; gross=1e4*amount*(ref[:,None]-p)*np.array([1.,-1.])/DOLLARS
  return dict(amount=amount,share=amount/qty[:,None],prices=p,gross=gross,exposure=exposure,net=gross-fee*exposure,qty=qty,accepted=accepted,fee=float(fee))
 return { 'strict':make(through), 'touch':make(touch), 'displayed_queue':make(queue), 'quarter':make(.25*through)}

def scenario_set(q,tr,d):
 a=batch_replay(q,tr,d,100); b=batch_replay(q,tr,d,500)
 return dict(zip(SCENARIOS,[a['strict'],a['touch'],a['displayed_queue'],a['quarter'],b['strict']]))

def scalar_amount(q,tr,d,i,col,latency,mode):
 """Recalculate a single episode using scalar clock checks and integer volumes."""
 from bisect import bisect_left,bisect_right
 t=int(d['t'][i]); act=t+latency*1000; stop=t+5*SECOND; s=1 if col==0 else -1
 qi=bisect_left(q['local'],act)-1
 L=int(d['bid' if col==0 else 'ask'][i]); p=L/USD_SCALE; qty=DOLLARS/(int(d['mid_twice'][i])/(2*USD_SCALE)) if d['mid_twice'][i]>0 else 0
 if qi<0 or act-int(q['local'][qi])>5*SECOND or not q['valid'][qi] or not d['keep'][i] or not qty or p*qty<10: return 0.
 opposite=int(q['ask_price' if col==0 else 'bid_price'][qi]); own=int(q['bid_price' if col==0 else 'ask_price'][qi]); ahead=int(q['bid_amount' if col==0 else 'ask_amount'][qi]);
 if s*(L-opposite)>=0: return 0.
 st=eq=0
 for k in range(bisect_right(tr['local'],act),bisect_left(tr['local'],stop)):
  if int(tr['taker_side'][k])!=-s: continue
  dist=s*(int(tr['price'][k])-L)
  if dist<0: st+=int(tr['amount'][k])
  elif dist==0: eq+=int(tr['amount'][k])
 if mode=='touch': st+=eq
 elif mode=='displayed_queue' and own==L: st+=max(eq-ahead,0)
 elif mode=='quarter': st*=.25
 return min(qty,st/USD_SCALE)

def metrics(r,w,keep):
 a=weighted_metrics(r,w,keep); a['gross_per_executed']=a['gross']/a['exposure'] if a['exposure']>0 else None
 a['net_per_executed']=a['net']/a['exposure'] if a['exposure']>0 else None
 return a

def choose(v):
 idx=v.argmax(axis=1); return np.eye(2)[idx]*(v.max(axis=1)>0)[:,None]

def threshold(model):
 sc,lg=model.steps[0][1],model.steps[1][1]
 slope=(lg.coef_[2,0]-lg.coef_[0,0])/sc.scale_[0]
 intercept=lg.intercept_[2]-lg.intercept_[0]-slope*sc.mean_[0]
 return dict(crossover=float(-intercept/slope) if slope else None,slope=float(slope),intercept=float(intercept),scaler_mean=float(sc.mean_[0]),scaler_scale=float(sc.scale_[0]),coefficients=lg.coef_.tolist(),intercepts=lg.intercept_.tolist())

def write(name,rows):
 with (OUT/name).open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def run():
 old,new=check_inputs(); OUT.mkdir(parents=True,exist_ok=True)
 train=[]; y=[[],[]]; x=[[],[]]; ntrain=0
 for a,d in schedule()[:6]:
  n,l,k,data,lag,b=cell(a,d); train.append((dict(n,keep=k),batch_replay(data['native'],data['trades'],n)['strict']))
  for i,v in enumerate((n,l)): x[i].append(v['x'][k]); y[i].append(v['targets'][5][k])
  ntrain+=int(k.sum()); print('Development',a,d,ntrain,flush=True)
 x=[np.concatenate(v) for v in x]; y=[np.concatenate(v) for v in y]
 models={(tar,feat):fit(x[feat][:,:1],y[tar]) for tar,feat in product(range(2),repeat=2)}
 bases=[(np.bincount(t+1,minlength=3)+.5)/(len(t)+1.5) for t in y]
 cut=np.median(x[0][:,1:3],axis=0); mag=float(np.median(np.abs(x[0][:,0]))); m=model_fit(train); del train
 ret={s:np.zeros((2,4)) for s in SCENARIOS}; nval=0
 for a,d in schedule()[6:12]:
  n,l,k,data,lag,b=cell(a,d); nval+=int(k.sum()); groups=binned(n['x'][k],cut); fitted=side_weights(direction(models[0,0],n['x']))
  for sc,r in scenario_set(data['native'],data['trades'],n).items():
   ret[sc][0]+=np.bincount(groups,weights=r['exposure'][k].mean(axis=1),minlength=4)
   ret[sc][1]+=np.bincount(groups,weights=(r['exposure'][k]*fitted[k]).sum(axis=1),minlength=4)
  print('Validation',a,d,nval,flush=True)
 control={}
 for sc,z in ret.items():
  if np.any(z[0]<=0): raise ValueError('No validation symmetric exposure in bin')
  control[sc]={'fixed':float(np.clip(z[1].sum()/z[0].sum(),0,1)),'bins':np.clip(z[1]/z[0],0,1).tolist(),'baseline_exposure':z[0].tolist(),'signal_exposure':z[1].tolist()}
 evals=schedule()[12:]+[(a,d) for a in NEW_ASSETS for d in NEW_DATES]
 policies=[]; contrasts=[]; predictions=[]; coverage=[]; checker={'checks':0,'max_abs_error':0.,'selected_episodes':0}
 for a,d in evals:
  n,l,k,data,lag,b=cell(a,d); group=NEW_GROUP if a in NEW_ASSETS else group_id(a,d); key=dict(asset=a,date=d,group=group); nobs=int(k.sum())
  coverage.append(dict(key,n=nobs,original_mask=b,retention=nobs/b,label_agreement=float(np.mean(n['targets'][5][k]==l['targets'][5][k]))))
  for tar,feat in product(range(2),repeat=2):
   lab=(n,l)[tar]['targets'][5][k]; pp=models[tar,feat].predict_proba((n,l)[feat]['x'][k,:1]); predictions.append(dict(key,target=('native','l2')[tar],feature=('native','l2')[feat],**scores(lab,pp)))
  for tar in range(2):
   lab=(n,l)[tar]['targets'][5][k]; predictions.append(dict(key,target=('native','l2')[tar],feature='intercept',**scores(lab,np.broadcast_to(bases[tar],(nobs,3)))))
  x0=n['x']; N=len(x0); dirs=side_weights(direction(models[0,0],x0)); lagdir=side_weights(direction(models[0,0],lag[:,None])); bins=binned(x0,cut); activity=(np.abs(x0[:,0])<=mag)[:,None]
  hurdle,_,direct,_,_=model_values(m,x0)
  common={'symmetric':np.full((N,2),.5),'direction':dirs,'lag60':lagdir,'sign':side_weights(x0[:,0]),'magnitude_only':np.repeat(activity/2,2,axis=1),'direction_magnitude':dirs*activity,'lag_magnitude':lagdir*activity,'hurdle':choose(hurdle),'direct':choose(direct),'no_quote':np.zeros((N,2))}
  for sc,r in scenario_set(data['native'],data['trades'],n).items():
   w=dict(common,fixed_thin=np.full((N,2),control[sc]['fixed']/2),strat_thin=np.repeat(np.asarray(control[sc]['bins'])[bins,None]/2,2,axis=1))
   vals={name:metrics(r,ww,k) for name,ww in w.items()}
   for name,v in vals.items(): policies.append(dict(key,scenario=sc,policy=name,**v))
   base,sig=vals['symmetric'],vals['direction']; c=exposure_split(sig,base); lagv=vals['lag60']; strat=vals['strat_thin']; c.update(vs_lag=sig['net']-lagv['net'],vs_strat=sig['net']-strat['net'],lag_residual=exposure_split(lagv,base)['residual'],strat_gap=sig['exposure']-strat['exposure'],direction_magnitude_vs_lag=vals['direction_magnitude']['net']-vals['lag_magnitude']['net'],magnitude_vs_sym=vals['magnitude_only']['net']-base['net'])
   contrasts.append(dict(key,scenario=sc,**c))
   # Fixed index sample plus filled episodes selected solely for numerical coverage; not statistical validation.
   sample=np.unique(np.r_[np.flatnonzero(k)[::211],np.flatnonzero(k & np.any(r['amount']>0,axis=1))[::73]])
   mode={'strict_100':'strict','touch_100':'touch','displayed_queue_100':'displayed_queue','quarter_100':'quarter','strict_500':'strict'}[sc]
   for i in sample:
    for col in (0,1):
     expected=scalar_amount(data['native'],data['trades'],n,int(i),col,500 if sc=='strict_500' else 100,mode); got=r['amount'][i,col]; err=abs(expected-got)
     if not np.isclose(expected,got,rtol=1e-12,atol=1e-10): raise AssertionError((a,d,sc,i,col,expected,got))
     checker['checks']+=1; checker['max_abs_error']=max(checker['max_abs_error'],float(err))
   checker['selected_episodes']+=len(sample)
  print('Evaluation',a,d,nobs,flush=True)
 write('policies.csv',policies); write('contrasts.csv',contrasts); write('forecasts.csv',predictions); write('coverage.csv',coverage)
 fitted=dict(thresholds={f'{a}-{b}':threshold(v) for (a,b),v in models.items()},magnitude_median=mag,strata_cut=cut.tolist(),retention=control)
 dump(ROOT/'data/private-fitted/publication.json',fitted)
 summary=dict(old_sources=old,new_sources=new,training_n=ntrain,validation_n=nval,scalar_replay=checker,groups={})
 for name in sorted({r['group'] for r in coverage}):
  cov=[r for r in coverage if r['group']==name]; g=dict(asset_days=len(cov),dates=len({r['date'] for r in cov}),n=sum(r['n'] for r in cov),original_n=sum(r['original_mask'] for r in cov),label_agreement=cluster(cov,'label_agreement')['mean'],forecasts={},scenarios={})
  for tar,feat in product(('native','l2'),('native','l2','intercept')):
   rows=[r for r in predictions if r['group']==name and r['target']==tar and r['feature']==feat]; g['forecasts'][tar+'_'+feat]={metric:cluster(rows,metric)['mean'] for metric in ('log_loss','brier')}
  for sc in SCENARIOS:
   rows=[r for r in contrasts if r['group']==name and r['scenario']==sc]; cc={field:cluster(rows,field) for field in ('raw','residual','activity','vs_lag','vs_strat','lag_residual','strat_gap','direction_magnitude_vs_lag','magnitude_vs_sym')}; pp={}
   for pol in POLICIES:
    r=[r for r in policies if r['group']==name and r['scenario']==sc and r['policy']==pol]; z={field:cluster(r,field)['mean'] for field in ('net','gross','exposure','attempts','fill')}; z['net_per_executed']=z['net']/z['exposure'] if z['exposure'] else None; z['gross_per_executed']=z['gross']/z['exposure'] if z['exposure'] else None; pp[pol]=z
   g['scenarios'][sc]={'contrasts':cc,'policies':pp}
  summary['groups'][name]=g
 dump(OUT/'summary.json',summary)
if __name__=='__main__':run()
