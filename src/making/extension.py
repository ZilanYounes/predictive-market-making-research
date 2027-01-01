"""Frozen cross-instrument transfer and execution-conditional value diagnostics."""
from pathlib import Path
from collections import defaultdict
import csv, json, itertools, math
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .acquire import ROOT,config,dates,dump,fingerprints
from .data import normalize,arrays,prior,start_of_day,USD_SCALE,SECOND,DAY
from .economics import grid,weights,paired,actual_markouts
from .stats import fit,scores,paired_interval

OUT=ROOT/'results/extension'
FEE=1.5
DOLLARS=100.0
TEST_DATES=[f'2026-{m:02d}-01' for m in range(7,13)]

def verify_inputs():
    for name in ['sol','external','lobster']:
        mf=json.loads((ROOT/'data'/f'frozen-{name}-manifest.json').read_text())
        for f in mf['files']:
            if name=='sol': p=ROOT/'data/raw'/f['file']
            elif name=='external': p=ROOT/'data/external'/f['asset']/f['file']
            else: p=ROOT/'data/lobster'/f['file']
            sha,md5=fingerprints(p)
            if sha!=f['sha256'] or p.stat().st_size!=f['bytes'] or ('provider_md5' in f and md5!=f['provider_md5']):
                raise ValueError(f'Frozen source hash mismatch: {p.name}')

def read_day(sym,date,cfg):
    if sym=='SOL':
        q,qd=arrays(date,'quotes'); t,td=arrays(date,'trades')
    else:
        raw=ROOT/'data/external'/sym; der=ROOT/'data/external-derived'/sym
        c=dict(cfg,symbol=sym,max_partition_mib=512)
        for f in ['quotes','trades']: normalize(date,f,c,raw,der)
        q,qd=arrays(date,'quotes',der); t,td=arrays(date,'trades',der)
    return q,t,qd,td

def design(q,date,cfg,delay_ms=0):
    d=grid(q,start_of_day(date),cfg)
    i,good=prior(q,d['t']-int(delay_ms*1000),cfg['quote_max_age_seconds']*SECOND)
    bid,ask=q['bid_price'][i],q['ask_price'][i]
    b,a=q['bid_amount'][i],q['ask_amount'][i]
    depth=(b+a)/USD_SCALE; mid=(bid+ask)/(2*USD_SCALE)
    safe=np.where(good,mid,1.)
    im=(b-a)/np.where(good,b+a,1)
    spread=1e4*((ask-bid)/USD_SCALE)/safe
    log_depth=np.log(np.maximum(depth*safe,1e-8))
    age=(d['t']-q['local'][i])/SECOND
    d['x']=np.column_stack([im,spread,log_depth,np.maximum(age,0.)])
    d['keep']=(d['targets'][5]!=9)&good
    return d

def side_x(x):
    # Side parameter represents the direction of the passive order.
    return np.stack([np.column_stack([x[:,0]*s,x[:,1:],np.full(len(x),s)]) for s in (1.,-1.)],axis=1)

def replay_cash(q,t,d,latency=100,participation=1.,touch=False,fee=FEE):
    """Fixed-dollar, one-order episode; no claim of actual fill or queue priority."""
    active=d['t']+latency*1000; expiry=d['t']+5*SECOND
    idx,ok=prior(q,active,5*SECOND)
    keep=d['keep']; good=keep&ok
    mid=np.maximum(d['mid_twice']/(2*USD_SCALE),1e-12)
    qty=DOLLARS/mid
    prices=np.column_stack([d['bid'],d['ask']])/USD_SCALE
    amount=np.zeros((len(mid),2)); accepted=np.zeros_like(amount,dtype=bool)
    starts=np.searchsorted(t['local'],active,side='right'); stops=np.searchsorted(t['local'],expiry,side='left')
    for col,s,other in [(0,1,'ask_price'),(1,-1,'bid_price')]:
        limit=d['bid'] if col==0 else d['ask']
        valid=good&((limit-q[other][idx])*s<0)&(prices[:,col]*qty>=10.)
        accepted[:,col]=valid
        for row in np.flatnonzero(valid&(stops>starts)):
            z=slice(starts[row],stops[row])
            dist=s*(t['price'][z]-limit[row])
            qualifying=(t['taker_side'][z]==-s)&((dist<=0) if touch else (dist<0))
            volume=t['amount'][z][qualifying].astype(float).sum()/USD_SCALE
            amount[row,col]=min(qty[row],participation*volume)
    share=amount/qty[:,None]
    ref=d['references'][5]/(2*USD_SCALE)
    gross=1e4*amount*(ref[:,None]-prices)*np.array([1.,-1.])/DOLLARS
    exposure=amount*prices/DOLLARS
    return dict(amount=amount,share=share,prices=prices,gross=gross,exposure=exposure,net=gross-fee*exposure,qty=qty,accepted=accepted,fee=float(fee))

def model_fit(training):
    x=np.concatenate([d['x'][d['keep']] for d,r in training]); y=np.concatenate([d['targets'][5][d['keep']] for d,r in training])
    im=fit(x[:,:1],y); aug=fit(x[:,:3],y)
    base=(np.bincount(y+1,minlength=3)+.5)/(len(y)+1.5)
    sx=np.concatenate([side_x(d['x'][d['keep']]).reshape(-1,5) for d,r in training])
    val=np.concatenate([r['net'][d['keep']].ravel() for d,r in training])
    fill=np.concatenate([r['share'][d['keep']].ravel() for d,r in training])
    event=fill>0
    prob=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500,tol=1e-8)).fit(sx,event)
    cond=make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(sx[event],val[event])
    frac=make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(sx[event],fill[event])
    second=make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(sx[event],fill[event]**2)
    direct=make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(sx,val)
    return dict(im=im,aug=aug,base=base,prob=prob,cond=cond,frac=frac,second=second,direct=direct)

def model_values(m,x):
    sx=side_x(x).reshape(-1,5)
    p=m['prob'].predict_proba(sx)[:,1].reshape(-1,2)
    v=m['cond'].predict(sx).reshape(-1,2)
    fr=np.clip(m['frac'].predict(sx),0,1).reshape(-1,2)
    second=np.clip(m['second'].predict(sx).reshape(-1,2),fr**2,fr)
    return p*v,p*fr,m['direct'].predict(sx).reshape(-1,2),p,p*second

def selections(m,d,thin):
    x=d['x']; p=m['im'].predict_proba(x[:,:1])
    direction=weights(p[:,2]-p[:,0]); sign=weights(x[:,0])
    h,fr,di,pfill,_=model_values(m,x)
    def choose(val):
        j=val.argmax(axis=1); w=np.eye(2)[j]; return w*(val.max(axis=1)>0)[:,None]
    return {'symmetric':np.full((len(x),2),.5),'no_quote':np.zeros((len(x),2)),
        'imbalance_sign':np.column_stack([sign,1-sign]),'fitted_direction':np.column_stack([direction,1-direction]),
        'validation_thinned':np.full((len(x),2),thin*.5),
        'hurdle_skip':choose(h),'direct_skip':choose(di)}, h,fr,pfill

def weighted_metrics(r,w,keep):
    e=(r['exposure']*w).sum(axis=1)[keep]; g=(r['gross']*w).sum(axis=1)[keep]
    a=(r['share']*w).sum(axis=1)[keep]; n=g-r.get('fee',FEE)*e
    return dict(net=float(n.mean()),gross=float(g.mean()),exposure=float(e.mean()),fill=float(a.mean()),
                attempts=float(w.sum(axis=1)[keep].mean()),n=len(n))

def inventory_episodes(q,d,r,m,selection,fee=FEE,taker=4.5):
    """Minute ledger reset, hard max inventory, sided terminal liquidation.
    All policies share a valid minute cohort; no event-level queue claim.
    """
    t=d['t']; start=t[0]; finish=start+DAY
    h,fr,_,_,second=model_values(m,d['x'])
    rows=defaultdict(list); excluded=0
    # Fixed cohort of complete minute windows excluding funding-hour boundaries.
    for j in range(0,len(t)-5,6):
        end=t[j]+60*SECOND
        if end>=finish or (end-start)%(3600*SECOND)==0 or not d['keep'][j:j+6].all():
            excluded+=1; continue
        ii,good=prior(q,np.array([end]),5*SECOND)
        if not good[0]: excluded+=1; continue
        terminal_bid=q['bid_price'][ii[0]]/USD_SCALE; terminal_ask=q['ask_price'][ii[0]]/USD_SCALE
        unit=r['qty'][j]; cap=3*unit; mid0=DOLLARS/unit
        for policy in ['no_quote','alternating','direction_capped','inventory_aware']:
            cash=0.; pos=0.; executions=0; traded=0.; max_inv=0.; fees=0.
            for k in range(j,j+6):
                if policy=='no_quote': continue
                if policy=='alternating': side=(k-j)%2
                elif policy=='direction_capped': side=int(np.argmax(selection['fitted_direction'][k]))
                else:
                    # Greedy conditional-value policy with expected incremental quadratic risk and closing costs.
                    score=h[k].copy()
                    for side_i,s in enumerate([1.,-1.]):
                        delta=s*r['qty'][k]*fr[k,side_i]
                        score[side_i]-=.5*(2*pos*delta+r['qty'][k]**2*second[k,side_i])/unit**2
                        # Conservative expected liquidation fee; plus spread crossing proxy.
                        score[side_i]-=(taker+.5*d['x'][k,1])*fr[k,side_i]
                        if abs(pos+s*r['qty'][k])>cap+1e-12: score[side_i]=-np.inf
                    side=int(np.argmax(score))
                    if not score[side]>0: continue
                s=(1.,-1.)[side]
                if abs(pos+s*r['qty'][k])>cap+1e-12: continue
                a=r['amount'][k,side]; price=r['prices'][k,side]
                if a<=0: continue
                notional=a*price; cost=fee*notional/1e4
                cash-=s*notional+cost; pos+=s*a; traded+=notional; fees+=cost
                executions+=1; max_inv=max(max_inv,abs(pos)/unit)
                if abs(pos)>cap+1e-10: raise AssertionError('inventory cap breached')
            terminal=terminal_bid if pos>=0 else terminal_ask
            liquidation=abs(pos)*terminal; tc=taker*liquidation/1e4
            pnl=cash+pos*terminal-tc
            depth=(q['bid_amount'][ii[0]] if pos>=0 else q['ask_amount'][ii[0]])/USD_SCALE
            rows[policy].append((pnl/600*1e4,traded,fees+tc,max_inv,executions,liquidation,int(abs(pos)>depth+1e-12)))
    return {p:dict(windows=len(a),excluded_windows=excluded,net_bps_per_scheduled=float(np.mean(a,axis=0)[0]),
            traded_usd=float(np.sum(a,axis=0)[1]),fees_usd=float(np.sum(a,axis=0)[2]),max_inventory_units=float(np.max(np.asarray(a)[:,3])),
            executions=int(np.sum(a,axis=0)[4]),liquidation_usd=float(np.sum(a,axis=0)[5]),liquidation_exceeds_displayed=int(np.sum(a,axis=0)[6])) for p,a in rows.items()}

def csvsave(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def exact_blocks(values):
    a=np.asarray(values,float); n=len(a)
    if n!=6: raise ValueError('fixed six shared dates required')
    blocks=(a+np.roll(a,-1))/2
    distribution=np.array([np.mean(x) for x in itertools.product(blocks,repeat=3)])
    signs=np.array(list(itertools.product([-1,1],repeat=n)))
    return dict(mean=float(a.mean()),interval=np.quantile(distribution,[.025,.975]).tolist(),
                signflip_p=float(np.mean(np.abs(signs@a/n)>=abs(a.mean())-1e-15)),days_positive=int((a>0).sum()))

def run():
    verify_inputs(); cfg=config()
    tr=[]; va=[]
    for date in dates('2025-01','2026-06'):
        q,t,_,_=read_day('SOL',date,cfg);d=design(q,date,cfg);r=replay_cash(q,t,d)
        (tr if date.startswith('2025') else va).append((d,r))
        print('fit/validation source',date,flush=True)
    m=model_fit(tr)
    # Freeze exposure budget using SOL validation only, before reading external test outcomes.
    v0=[];v1=[]
    for d,r in va:
        ss,_,_,_=selections(m,d,1)
        v0.append(weighted_metrics(r,ss['symmetric'],d['keep'])['exposure']);v1.append(weighted_metrics(r,ss['fitted_direction'],d['keep'])['exposure'])
    thin=float(np.clip(sum(v1)/sum(v0),0,1))
    coef=m['im'][1].coef_; intr=m['im'][1].intercept_; scaler=m['im'][0]
    threshold=float(scaler.mean_[0]-scaler.scale_[0]*(intr[2]-intr[0])/(coef[2,0]-coef[0,0]))
    metrics=[]; predictions=[]; inventory=[]; stresses=[]; diagnostics=[]; match=[]
    for sym in ['SOL','BTC','ETH']:
      for date in TEST_DATES:
        q,t,qd,td=read_day(sym,date,cfg);d=design(q,date,cfg); keep=d['keep'];r=replay_cash(q,t,d)
        ss,h,fr,pf=selections(m,d,thin)
        vals={p:weighted_metrics(r,w,keep) for p,w in ss.items()}
        for name,v in vals.items(): metrics.append(dict(asset=sym,date=date,policy=name,**v))
        for name,prob in [('intercept',np.broadcast_to(m['base'],(int(keep.sum()),3))),
            ('imbalance',m['im'].predict_proba(d['x'][keep,:1])),('augmented_usd_depth',m['aug'].predict_proba(d['x'][keep,:3]))]:
            predictions.append(dict(asset=sym,date=date,model=name,**scores(d['targets'][5][keep],prob)))
        b=vals['symmetric'];sig=vals['fitted_direction']; ratio=sig['exposure']/b['exposure'] if b['exposure'] else 0
        # Equal exposure accounting uses ex-post ratio; it is not a causal or implementable rule.
        match.append(dict(asset=sym,date=date,original=sig['net']-b['net'],matched=sig['net']-ratio*b['net'],
                          ratio=ratio,naive=vals['imbalance_sign']['net']-b['net'],
                          fitted_minus_naive=sig['net']-vals['imbalance_sign']['net'],
                          agreement=float(np.mean(np.all(ss['imbalance_sign'][keep]==ss['fitted_direction'][keep],axis=1))),
                          validation_thinned=sig['net']-vals['validation_thinned']['net']))
        for delay,part,touch,lag in [(0,1.,False,0),(500,1.,False,0),(100,.25,False,0),(100,.25,True,0),(100,1.,False,500),(100,1.,False,2000)]:
            dq=design(q,date,cfg,lag); s2,_,_,_=selections(m,dq,thin)
            r2=replay_cash(q,t,dq,delay,part,touch)
            v=weighted_metrics(r2,s2['fitted_direction'],dq['keep']); base=weighted_metrics(r2,s2['symmetric'],dq['keep'])
            stresses.append(dict(asset=sym,date=date,delay=delay,participation=part,touch=touch,signal_lag_ms=lag,
                                 n=v['n'],delta=v['net']-base['net'],signal=v['net'],baseline=base['net']))
        # Scenario fill event forecast is evaluated on BOTH candidate sides, not actual submissions.
        obs=(r['share'][keep]>0).astype(float); p=pf[keep];
        mark=[a for a in actual_markouts(q,t,start_of_day(date),cfg) if a['horizon']==5 and a['maker_side']==0][0]
        diagnostics.append(dict(asset=sym,date=date,quote_rows=qd['rows'],trade_rows=td['rows'],opportunities=int(keep.sum()),
                         median_quote_age_s=float(np.median(d['x'][keep,3])),quote_gap_max_s=qd['max_quote_gap_seconds'],
                         observed_markout_bps=mark['gross_bps'],observed_mark_count=mark['count'],
                         scenario_fill_brier=float(np.mean((obs-p)**2)),scenario_fill_rate=float(obs.mean()),
                         scenario_predicted_fill=float(p.mean())))
        for p,v in inventory_episodes(q,d,r,m,ss).items(): inventory.append(dict(asset=sym,date=date,policy=p,**v))
        print('evaluated',sym,date,flush=True)
    for name,rows in [('transfer-prediction.csv',predictions),('policy-values.csv',metrics),('exposure-diagnostics.csv',match),
                      ('execution-stresses.csv',stresses),('inventory.csv',inventory),('data-diagnostics.csv',diagnostics)]: csvsave(name,rows)
    summary={'threshold':threshold,'validation_thinning':thin,'assets':{},'external_calendar_cluster':{}}
    for sym in ['SOL','BTC','ETH']:
        z=[x for x in match if x['asset']==sym]; asset={k:exact_blocks([row[k] for row in z]) for k in ['original','matched','fitted_minus_naive','validation_thinned']}
        asset['agreement']=float(np.mean([x['agreement'] for x in z]))
        asset['policies']={p:float(np.mean([x['net'] for x in metrics if x['asset']==sym and x['policy']==p])) for p in ss}
        asset['prediction']={p:float(np.mean([x['log_loss'] for x in predictions if x['asset']==sym and x['model']==p])) for p in ['intercept','imbalance','augmented_usd_depth']}
        asset['inventory']={p:float(np.mean([x['net_bps_per_scheduled'] for x in inventory if x['asset']==sym and x['policy']==p])) for p in ['no_quote','alternating','direction_capped','inventory_aware']}
        summary['assets'][sym]=asset
    for k in ['original','matched','fitted_minus_naive','validation_thinned']:
        bydate=[np.mean([r[k] for r in match if r['asset']!='SOL' and r['date']==date]) for date in TEST_DATES]
        summary['external_calendar_cluster'][k]=exact_blocks(bydate)
    dump(OUT/'extension-summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': run()
