"""Identity-versus-anonymous fill diagnostic on actual known orders, not a simulator.
Uses only the publicly released separate historical LOBSTER sample cohort.
"""
from collections import Counter,defaultdict
import json
import numpy as np
from .acquire import ROOT,dump,fingerprints
from .lobster import load_sample,NS,H
OUT=ROOT/'results/publication'
MODES=('touch','strict','displayed_queue')

def diagnosis(data,book):
 ts,typ,oid,size,px,side=data.T
 valid=(book[:,0]>book[:,2])&(book[:,2]>0)&(book[:,1]>0)&(book[:,3]>0)&(book[:,0]<9999999999)&(typ!=7)
 bids,asks=book[:,2::4],book[:,0::4]; bqty,aqty=book[:,3::4],book[:,1::4]
 links=defaultdict(list)
 for i in np.flatnonzero(np.isin(typ,[2,3,4])&(oid>0)):links[int(oid[i])].append(int(i))
 submits=Counter(int(i) for i in oid[(typ==1)&(oid>0)])
 prints=np.flatnonzero((typ==4)&(size>0)&np.isin(side,[-1,1]))
 bad=np.r_[0,np.cumsum(~valid)]
 def visible(a,b,s,p,rem):
  if b<=a:return True
  if bad[b]-bad[a]:return False
  pp,qq=(bids,bqty) if s==1 else (asks,aqty)
  return bool(np.all(np.sum(np.where(pp[a:b]==p,qq[a:b],0),axis=1)>=rem))
 rejected=Counter(); rows=[]
 for i in np.flatnonzero((typ==1)&(size>0)&(oid>0)&np.isin(side,[-1,1])):
  if i==0 or not valid[i-1] or ts[i]+H>=min(ts[-1],57600*NS) or submits[int(oid[i])]!=1:continue
  s,p,Q=int(side[i]),int(px[i]),int(size[i]); same=int(book[i-1,2 if s==1 else 0]); ahead=int(book[i-1,3 if s==1 else 1]);
  if p!=same:continue
  exp=int(np.searchsorted(ts,ts[i]+H,side='left')); cursor=int(i); rem=Q; fill=0; cancelled=0; limit=exp; why=None
  for j in links.get(int(oid[i]),[]):
   if j<=i:continue
   if j>=exp or rem==0:break
   if not visible(cursor,j,s,p,rem):why='visibility';break
   if int(side[j])!=s or int(px[j])!=p or not 0<int(size[j])<=rem:why='identity_or_quantity';break
   if typ[j]==2:why='partial_cancellation';break
   if typ[j]==3:
    if int(size[j])!=rem:why='bad_terminal_cancel';break
    cancelled=rem;rem=0;limit=j;break
   if typ[j]==4:
    fill+=int(size[j]);rem-=int(size[j]);cursor=j
    if not rem:limit=j+1;break
  if why is None and rem and not visible(cursor,exp,s,p,rem):why='visibility'
  if why is not None:rejected[why]+=1;continue
  if fill+cancelled+rem!=Q:raise AssertionError('order accounting')
  z=prints[np.searchsorted(prints,i+1):np.searchsorted(prints,limit)]
  z=z[side[z]==s]; dist=s*(px[z]-p); through=int(size[z[dist<0]].sum()); eq=int(size[z[dist==0]].sum())
  # Actual linked fills must be visible same-price type-4 messages in this realised lifespan.
  if eq<fill:raise AssertionError('linked executions missing from anonymous print tape')
  rows.append((Q,fill,min(Q,eq+through),min(Q,through),min(Q,through+max(0,eq-ahead))))
 if not rows:raise ValueError('No verified observed orders in sample')
 a=np.asarray(rows,dtype=np.int64); Q=a[:,0]; F=a[:,1]; n=len(F); summary=dict(orders=n,source_events=len(data),submitted_shares=int(Q.sum()),linked_fill_shares=int(F.sum()),observed_fill_fraction=float(F.sum()/Q.sum()),observed_any_fill=float(np.mean(F>0)),excluded=dict(rejected),proxies={})
 for mode,i in zip(MODES,(2,3,4)):
  x=a[:,i]; fp=(x>0)&(F==0); fn=(x==0)&(F>0)
  summary['proxies'][mode]=dict(fill_shares=int(x.sum()),fill_fraction=float(x.sum()/Q.sum()),any_fill=float(np.mean(x>0)),false_positives=int(fp.sum()),false_negatives=int(fn.sum()),false_positive_rate=float(fp.sum()/(F==0).sum()) if (F==0).any() else None,false_negative_rate=float(fn.sum()/(F>0).sum()) if (F>0).any() else None,mean_abs_fraction_error=float(np.mean(np.abs(x-F)/Q)))
 return summary

def run():
 manifest=json.loads((ROOT/'data/frozen-lobster-manifest.json').read_text())['files']; out={}
 for f in manifest:
  p=ROOT/'data/lobster'/f['file']; sha,_=fingerprints(p)
  if sha!=f['sha256'] or p.stat().st_size!=f['bytes']:raise ValueError('LOBSTER source differs from original frozen file')
  data,book=load_sample(p); out[f['symbol']]=diagnosis(data,book); print(f['symbol'],out[f['symbol']]['orders'],flush=True)
 dump(OUT/'observed-identity.json',out)
if __name__=='__main__':run()
