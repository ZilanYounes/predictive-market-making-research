"""Frozen, free public sample acquisition for pre-declared new instrument cells."""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from making.acquire import fetch, dump, GIB, MIB
from making.feed_data import location, endpoint, verify_file
ASSETS=('AVAX','XRP')
DATES=tuple(f'2026-{m:02}-01' for m in range(7,13))
JOBS=tuple((a,d,f) for a in ASSETS for d in DATES for f in ('native','l2','trades'))
FROZEN=ROOT/'data/frozen-publication-manifest.json'
def main():
 p=argparse.ArgumentParser(); p.add_argument('--initial-freeze',action='store_true'); a=p.parse_args()
 if FROZEN.exists():
  known={x['url']:x for x in json.loads(FROZEN.read_text())['files']}
  if set(known)!={endpoint(*j) for j in JOBS}: raise ValueError('frozen schedule differs')
 elif a.initial_freeze: known={}
 else: raise ValueError('missing frozen source manifest')
 def one(job):
  url=endpoint(*job); path=location(*job); x=known.get(url,{})
  for i in range(3):
   try:
    e=fetch(url,path,4*GIB,128*MIB,md5=x.get('md5'),size=x.get('bytes')); break
   except URLError as error:
    if getattr(error,'code',None) in (401,403,404) or i==2: raise
    time.sleep(2**i)
  if known: verify_file(path,x)
  print(*job,e['bytes'],flush=True)
  return dict(asset=job[0],date=job[1],feed=job[2],**e)
 with ThreadPoolExecutor(max_workers=5) as pool: rows=list(pool.map(one,JOBS))
 if not known: dump(FROZEN,{'files':rows})
if __name__=='__main__':main()
