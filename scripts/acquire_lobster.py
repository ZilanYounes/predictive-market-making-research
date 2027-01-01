"""Download the three public provider samples; retain local SHA-256 receipts."""
import hashlib,json,sys,zipfile
from pathlib import Path
from urllib.request import urlopen,Request
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
def main():
 target=ROOT/'data/lobster'; target.mkdir(exist_ok=True)
 rows=[]
 for sym in ['AAPL','MSFT','AMZN']:
    name=f'LOBSTER_SampleFile_{sym}_2012-06-21_10.zip'
    url='https://php.lobsterdata.com/info/sample/'+name
    path=target/name
    if not path.exists():
        with urlopen(Request(url),timeout=30) as res, path.with_suffix('.part').open('wb') as out:
            total=0
            while b:=res.read(1048576):
                total+=len(b)
                if total>30*1048576: raise ValueError('Sample exceeds resource envelope')
                out.write(b)
        path.with_suffix('.part').replace(path)
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None: raise ValueError('ZIP CRC failure')
        members=[n for n in z.namelist() if not n.endswith('/')]
    rows.append(dict(symbol=sym,url=url,file=name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),members=members))
    print(sym, rows[-1],flush=True)
 result=ROOT/'results/extension/lobster-manifest.json'
 result.write_text(json.dumps({'files':rows},indent=2)+'\n')
if __name__=='__main__': main()
