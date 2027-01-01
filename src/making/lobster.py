"""Observed displayed-order cohorts from public LOBSTER ten-level samples.
The orderbook row describes the post-event state. Prices are integer cents*100;
timestamps are exact integer nanoseconds since local exchange midnight.
"""
from pathlib import Path
from collections import defaultdict, Counter
import csv, io, json, zipfile
import numpy as np
from .acquire import ROOT,dump,fingerprints
from .extension import OUT,csvsave
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from .stats import scores

NS=10**9
H=5*NS
BINS=np.array([-1.,-.5,0.,.5,1.000000001])

def ns(s):
    whole,_,frac=s.partition('.')
    if frac and not frac.isdigit(): raise ValueError(f'Bad timestamp {s}')
    # Provider CSV occasionally prints binary-decimal tails beyond ns; round to nearest ns, ties to even.
    value=int(frac[:9].ljust(9,'0') or '0')
    tail=frac[9:]
    if tail and (tail[0]>'5' or (tail[0]=='5' and (any(c!='0' for c in tail[1:]) or value%2))): value+=1
    return int(whole)*NS+value

def load_sample(path):
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None: raise ValueError('bad sample CRC')
        message=next(n for n in z.namelist() if '_message_' in n)
        book=next(n for n in z.namelist() if '_orderbook_' in n)
        with z.open(message) as f:
            data=np.array([(ns(a),int(b),int(c),int(d),int(e),int(g)) for a,b,c,d,e,g in csv.reader(io.TextIOWrapper(f))],dtype=np.int64)
        with z.open(book) as f: levels=np.loadtxt(f,delimiter=',',dtype=np.int64)
    if levels.shape!=(len(data),40) or np.any(np.diff(data[:,0])<0): raise ValueError('book/message length or order mismatch')
    return data,levels

def analyse(data,book):
    ts,typ,oid,size,px,side=data.T
    valid=(book[:,0]>book[:,2])&(book[:,2]>0)&(book[:,1]>0)&(book[:,3]>0)&(book[:,0]<9999999999)&(typ!=7)
    bad=np.r_[0,np.cumsum(~valid)]
    bids=book[:,2::4]; asks=book[:,0::4]
    bqty=book[:,3::4]; aqty=book[:,1::4]
    def covered(a,b,s,p,remaining):
        if b<=a: return True
        if bad[b]-bad[a]: return False
        prices,qty=(bids,bqty) if s==1 else (asks,aqty)
        # Exact price must be displayed with aggregate size >= the linked remaining size.
        return bool(np.all(np.sum(np.where(prices[a:b]==p,qty[a:b],0),axis=1)>=remaining))
    linked=defaultdict(list)
    for k in np.flatnonzero(np.isin(typ,[2,3,4]) & (oid>0)): linked[int(oid[k])].append(int(k))
    submits=Counter(int(i) for i in oid[(typ==1)&(oid>0)])
    out=[]; reason=Counter(); n_candidates=0
    close=57600*NS
    starts=np.flatnonzero((typ==1)&(size>0)&(oid>0)&np.isin(side,[-1,1]))
    for i in starts:
        if i==0 or not valid[i-1] or ts[i]+2*H>=close or ts[i]+2*H>=ts[-1] or submits[int(oid[i])]!=1: continue
        s,p,Q=int(side[i]),int(px[i]),int(size[i])
        priorbid,priorask=int(book[i-1,2]),int(book[i-1,0])
        if not (priorbid<=p<priorask if s==1 else priorbid<p<=priorask): continue
        n_candidates+=1
        db,da=book[i-1,3],book[i-1,1]
        imbalance=s*(db-da)/(db+da)
        prior_depth=int(np.sum(np.where((bids if s==1 else asks)[i-1]==p,(bqty if s==1 else aqty)[i-1],0)))
        spread_bps=20000*(priorask-priorbid)/(priorask+priorbid)
        features=(float(imbalance),float(spread_bps),float(np.log1p(prior_depth/Q)),float(np.log1p(Q*p/10000)),float(s))
        expiry=int(np.searchsorted(ts,ts[i]+H,side='right'))
        # Track first loss of visibility. A linked event can remove the price, so check only prior rows.
        cursor=int(i); rem=Q; fill=can=0; first='none'; censored=False; why=''; mark_num=mark_den=0.; marked=0; mark_count=0
        for k in linked.get(int(oid[i]),[]):
            if k<=i: continue
            if k>=expiry or not rem: break
            if not covered(cursor,k,s,p,rem):
                censored=True;why='visibility';break
            if side[k]!=s or px[k]!=p or not 0<size[k]<=rem or (typ[k]==3 and size[k]!=rem) or (typ[k]==2 and size[k]==rem):
                censored=True;why='identity_or_quantity';break
            delta=int(size[k]);rem-=delta
            if typ[k]==4:
                fill+=delta
                if first=='none':first='fill'
                tmark=ts[k]+H; j=int(np.searchsorted(ts,tmark,side='left')-1)
                if j>=k and valid[j] and tmark-ts[j]<=H and not (bad[j+1]-bad[k]):
                    # Price scaled 1e4; ratio is invariant to scaling.
                    mid=(book[j,0]+book[j,2])/2
                    mark_num+=delta*1e4*s*(mid-p)
                    mark_den+=delta*p; marked+=delta;mark_count+=1
            else:
                can+=delta
                if first=='none':first='cancel'
            cursor=k
        if rem and not censored:
            if not covered(cursor,expiry,s,p,rem): censored=True;why='visibility_or_halt'
            elif expiry==0 or ts[i]+H-ts[expiry-1]>H:
                censored=True;why='time_coverage'
        if fill+can+rem!=Q or min(fill,can,rem)<0: raise AssertionError('quantity conservation failure')
        if censored: reason[why]+=1
        if first=='none' and censored:first='censored'
        out.append(dict(q=Q,fill=fill,cancel=can,remain=rem,censored=censored,first=first,imbalance=float(imbalance),
                        price=p,features=features,mark_num=mark_num,mark_den=mark_den,marked=marked,mark_count=mark_count))
    return out,dict(source_events=len(data),submissions=int((typ==1).sum()),cohort=n_candidates,
                    hidden_prints=int((typ==5).sum()),invalid_bbo=int((~valid).sum()),censor_reasons=dict(reason))

def summarize(rows):
    n=len(rows)
    filled=sum(x['fill']>0 for x in rows);cens=sum(x['censored'] for x in rows)
    maybe=sum(x['censored'] and x['fill']==0 and x['remain']>0 for x in rows)
    qty=sum(x['q'] for x in rows);fill=sum(x['fill'] for x in rows)
    upper=fill+sum(x['remain'] for x in rows if x['censored'])
    marked=sum(x['marked'] for x in rows); den=sum(x['mark_den'] for x in rows)
    complete=[x for x in rows if not x['censored']]
    first=Counter(x['first'] for x in rows)
    n0=len(complete)
    return dict(n=n,complete=n0,censored=cens,any_fill_known=filled,
             fill_prob_lower=filled/n if n else None,fill_prob_upper=(filled+maybe)/n if n else None,
             complete_case_fill_prob=sum(x['fill']>0 for x in complete)/n0 if n0 else None,
             submitted_shares=qty,linked_fill_shares=fill,linked_cancelled_shares=sum(x['cancel'] for x in rows),
             unknown_remaining_shares=sum(x['remain'] for x in rows if x['censored']),
             first_fill=first['fill'],first_cancel=first['cancel'],first_censor=first['censored'],first_none=first['none'],
             fraction_fill_lower=fill/qty if qty else None,fraction_fill_upper=upper/qty if qty else None,
             marked_shares=marked,marked_fill_events=sum(x['mark_count'] for x in rows),
             marked_fraction=marked/fill if fill else None,linked_markout_bps=sum(x['mark_num'] for x in rows)/den if den else None)

def run():
    manifest=json.loads((ROOT/'data/frozen-lobster-manifest.json').read_text())
    summary={}; bins=[]; cohorts={}
    for f in manifest['files']:
        p=ROOT/'data/lobster'/f['file']
        if fingerprints(p)[0]!=f['sha256']:raise ValueError('Frozen ZIP checksum mismatch')
        data,book=load_sample(p); rows,details=analyse(data,book); sym=f['symbol']
        summary[sym]={**details,**summarize(rows)}
        cohorts[sym]=rows
        for j in range(len(BINS)-1):
            a=[r for r in rows if BINS[j]<=r['imbalance']<BINS[j+1]]
            bins.append(dict(symbol=sym,bin=f'{BINS[j]:.1f} to {min(BINS[j+1],1.):.1f}',**summarize(a)))
        print(sym,json.dumps(summary[sym]),flush=True)
    csvsave('lobster-cohort-bins.csv',bins); dump(OUT/'lobster-summary.json',summary)
    # Exploratory held-out-symbol validation; all three samples share the same historical day.
    predictions=[]
    for sym,test in cohorts.items():
        training=[r for s,rows in cohorts.items() if s!=sym for r in rows if not r['censored']]
        test=[r for r in test if not r['censored']]
        x=np.array([r['features'] for r in training]); xt=np.array([r['features'] for r in test])
        fy=np.array([r['fill']>0 for r in training]); ft=np.array([r['fill']>0 for r in test])
        fc=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500,tol=1e-8)).fit(x,fy)
        prob=fc.predict_proba(xt)[:,1]; base=np.full(len(ft),(fy.sum()+.5)/(len(fy)+1))
        def binary_loss(y,p): return float(-np.mean(np.log(np.where(y,p,1-p))))
        first={'cancel':-1,'none':0,'fill':1}
        y=np.array([first[r['first']] for r in training]);yt=np.array([first[r['first']] for r in test])
        cf=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500,tol=1e-8)).fit(x,y)
        first_fit=scores(yt,cf.predict_proba(xt))
        first_base=scores(yt,np.broadcast_to((np.bincount(y+1,minlength=3)+.5)/(len(y)+1.5),(len(yt),3)))
        # Linked gross mark per submitted notional; absence of a linked fill contributes zero.
        # Missing post-fill quotes would invalidate this regression rather than silently replace them with zero.
        if any(r['marked']!=r['fill'] for r in training+test): raise ValueError('Incomplete linked-fill markouts')
        gy=np.array([r['mark_num']/(r['price']*r['q']) for r in training]); gt=np.array([r['mark_num']/(r['price']*r['q']) for r in test])
        rg=make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(x[fy],gy[fy])
        estimated=prob*rg.predict(xt)
        predictions.append(dict(symbol=sym,train_orders=len(training),test_complete_orders=len(test),
             fill_intercept_logloss=binary_loss(ft,base),fill_model_logloss=binary_loss(ft,prob),
             fill_intercept_brier=float(np.mean((ft-base)**2)),fill_model_brier=float(np.mean((ft-prob)**2)),
             first_intercept_logloss=first_base['log_loss'],first_model_logloss=first_fit['log_loss'],
             mean_actual_gross_bps=float(gt.mean()),mean_predicted_gross_bps=float(estimated.mean()),
             mean_training_gross_bps=float(gy.mean()),hurdle_mae=float(np.mean(np.abs(gt-estimated))),
             intercept_mae=float(np.mean(np.abs(gt-gy.mean())))))
    csvsave('lobster-symbol-transfer.csv',predictions)
if __name__=='__main__':run()
