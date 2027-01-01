"""Independent Decimal CSV replay and aggregate identities; no external-engine claim."""
from bisect import bisect_left,bisect_right
from collections import defaultdict
from decimal import Decimal as D
from math import isclose,fsum
import argparse,csv,json
from .acquire import ROOT,dump
from .feed_verify import raw_rows,prints,timestamp,DAY,SECOND
OUT=ROOT/'results/publication'
CELLS=(('BTC','2026-07-01'),('AVAX','2026-07-01'),('XRP','2026-12-01'))
SC={'strict_100':(100,'strict'),'touch_100':(100,'touch'),'displayed_queue_100':(100,'queue'),'quarter_100':(100,'quarter'),'strict_500':(500,'strict')}

def quotes(a,d,f):
 start=timestamp(d); rows=[]
 for r in raw_rows(a,d,f):
  t=int(r['local_timestamp'])
  if start<=t<start+DAY: rows.append((t,*[D(r[k]) for k in ('bid_price','ask_price','bid_amount','ask_amount')]))
 rows.sort(key=lambda r:r[0]); times=[r[0] for r in rows]
 def at(t):
  i=bisect_left(times,t)-1
  if i<0:return None
  tt,b,a,bs,ass=rows[i]
  return (b,a,bs,ass,(b+a)/2,(bs-ass)/(bs+ass)) if t-tt<=5*SECOND and 0<b<a and bs>0 and ass>0 else None
 return at

def read(name):
 with (OUT/name).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def main():
 parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--aggregates-only',action='store_true'); args=parser.parse_args()
 s=json.loads((OUT/'summary.json').read_text()); maxerr=defaultdict(float); checks=defaultdict(int)
 def check(k,a,b,tol=2e-9):
  err=abs(float(a)-float(b)); maxerr[k]=max(maxerr[k],err); checks[k]+=1
  if err>tol:raise AssertionError((k,a,b,err))
 p={(r['asset'],r['date'],r['scenario'],r['policy']):r for r in read('policies.csv')}
 c=read('contrasts.csv'); cov={(r['asset'],r['date']):r for r in read('coverage.csv')}
 for r in p.values():
  g,e,n=map(float,(r['gross'],r['exposure'],r['net']))
  check('fee_identity',n,g-1.5*e,1e-12)
  if e>0:check('per_executed',float(r['net_per_executed']),n/e,1e-12)
  else:check('no_execution',n,0,1e-12)
 for r in c:
  key=(r['asset'],r['date'],r['scenario']); b=p[key+('symmetric',)]; z=p[key+('direction',)]; e=float(z['exposure'])/float(b['exposure']); raw=float(z['net'])-float(b['net']); residual=float(z['net'])-e*float(b['net'])
  for k,v in [('ratio',e),('raw',raw),('residual',residual),('activity',raw-residual),('vs_lag',float(z['net'])-float(p[key+('lag60',)]['net'])),('vs_strat',float(z['net'])-float(p[key+('strat_thin',)]['net']))]:check('paired_identity',v,r[k],1e-12)
 for group,x in s['groups'].items():
  selected=[r for r in cov.values() if r['group']==group]; check('cohort_count',sum(int(r['n']) for r in selected),x['n'],0)
  for sc in SC:
   for pol,v in x['scenarios'][sc]['policies'].items():
    selected=[r for r in p.values() if r['group']==group and r['scenario']==sc and r['policy']==pol]
    for metric in ('net','gross','exposure','attempts','fill'):
     daily=defaultdict(list)
     for r in selected:daily[r['date']].append(float(r[metric]))
     z=fsum(fsum(y)/len(y) for y in daily.values())/len(daily);check('daily_weighting',z,v[metric],1e-12)
 if args.aggregates_only:
  print(json.dumps(dict(checks=dict(checks),max_abs_error=dict(maxerr),scope='Public aggregate accounting and date weighting only; no raw replay.'),indent=2)); return
 th=json.loads((ROOT/'data/private-fitted/publication.json').read_text())['thresholds']['0-0']
 audit=[]
 def dirw(im):
  z=th['slope']*float(im)+th['intercept']
  return D(1) if z>0 else D(0) if z<0 else D('.5')
 for a,d in CELLS:
  native=quotes(a,d,'native'); l2=quotes(a,d,'l2'); times,tr=prints(a,d); count=0; agreements=0; original=0; sums=defaultdict(D); start=timestamp(d)
  for t in range(start,start+DAY-9*SECOND,10*SECOND):
   n,l,end,lend,lag=native(t),l2(t),native(t+5*SECOND),l2(t+5*SECOND),native(t-60*SECOND)
   if n and l and end:original+=1
   if not all((n,l,end,lend,lag)):continue
   count+=1; agreements+=int((end[4]>n[4])-(end[4]<n[4])==(lend[4]>l[4])-(lend[4]<l[4]))
   qty=D(100)/n[4]; w=dirw(n[5]); wlag=dirw(lag[5])
   for sc,(ms,mode) in SC.items():
    act=t+ms*1000; entry=native(act)
    if entry is None:continue
    z=tr[bisect_right(times,act):bisect_left(times,t+5*SECOND)]
    for col,side in ((0,1),(1,-1)):
     limit=n[col]
     if side*(limit-entry[1-col])>=0 or limit*qty<10:continue
     through=sum((v for _,s,px,v in z if s==-side and side*(px-limit)<0),D(0)); eq=sum((v for _,s,px,v in z if s==-side and px==limit),D(0))
     volume=through
     if mode=='touch':volume+=eq
     if mode=='queue' and entry[col]==limit:volume+=max(D(0),eq-entry[col+2])
     if mode=='quarter':volume/=4
     filled=min(qty,volume); g=D(100)*side*filled*(end[4]-limit); e=filled*limit/D(100)
     for pol,bw in [('symmetric',D('.5')),('direction',w),('lag60',wlag)]:
      wt=bw if col==0 else 1-bw
      sums[sc,pol,'gross']+=wt*g;sums[sc,pol,'exposure']+=wt*e
  check('raw_opportunities',count,cov[a,d]['n'],0);check('raw_original',original,cov[a,d]['original_mask'],0);check('raw_labels',agreements/count,cov[a,d]['label_agreement'],1e-12)
  for sc in SC:
   for pol in ('symmetric','direction','lag60'):
    g=sums[sc,pol,'gross']/count;e=sums[sc,pol,'exposure']/count;r=p[a,d,sc,pol]
    for metric,value in [('gross',g),('exposure',e),('net',g-D('1.5')*e)]:check('raw_replay',value,r[metric],2e-9)
  audit.append(dict(asset=a,date=d,decisions=count)); print('Raw Decimal replay',a,d,count,flush=True)
 dump(OUT/'verification.json',dict(checks=dict(checks),max_abs_error=dict(maxerr),raw_cells=audit,scope='Raw CSV Decimal replay using archived fitted crossover (not an independent refit); aggregate accounting and date weighting.'))
if __name__=='__main__':main()
