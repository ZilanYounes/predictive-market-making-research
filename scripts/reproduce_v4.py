"""Reproduce the v0.4 working paper, online or from previously verified source bytes."""
import argparse,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/publication'
NAMES=('contrasts.csv','summary.json','policies.csv','forecasts.csv','coverage.csv','observed-identity.json')
def hashes():return {f:hashlib.sha256((OUT/f).read_bytes()).hexdigest() for f in NAMES}
def main():
 p=argparse.ArgumentParser(description=__doc__);m=p.add_mutually_exclusive_group();m.add_argument('--cached',action='store_true');m.add_argument('--outputs-only',action='store_true');p.add_argument('--repeat',action='store_true');p.add_argument('--pdf',action='store_true');a=p.parse_args()
 if a.repeat and a.outputs_only:p.error('--repeat requires source files')
 env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1')
 def run(*cmd,**kwargs):subprocess.run([sys.executable,*cmd],cwd=ROOT,env=env,check=True,**kwargs)
 def analysis():run('-m','making.publication');run('-m','making.observed_identity')
 if not a.outputs_only:
  if not a.cached:
   run('-m','making.feed_data');run('scripts/acquire_publication.py');run('scripts/acquire_lobster.py')
  analysis()
  if a.repeat:
   initial=hashes(); private=ROOT/'data/private-fitted/publication.json'; fitted_hash=hashlib.sha256(private.read_bytes()).hexdigest(); analysis()
   if hashes()!=initial or hashlib.sha256(private.read_bytes()).hexdigest()!=fitted_hash:raise ArithmeticError('Repeat run aggregate checksums changed')
   (OUT/'repeatability.json').write_text(json.dumps({'scope':'Two complete local crypto analyses and observed-order diagnostic runs in the same pinned environment; private fitted state was also compared locally.','sha256':initial},indent=2)+'\n')
  run('-m','making.verify_publication')
  with (OUT/'unit-tests.txt').open('w',encoding='utf-8') as f:run('-m','unittest','discover','-s','tests','-v',stdout=f,stderr=subprocess.STDOUT)
 run('scripts/publication_artifacts.py')
 if a.pdf:
  for name in ('manuscript-v4.tex','technical-verification-v4.tex'):
   if shutil.which('tectonic'):cmd=['tectonic','-X','compile',name]
   elif shutil.which('latexmk'):cmd=['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error',name]
   else:p.error('Install Tectonic or latexmk with pdfLaTeX and required packages')
   subprocess.run(cmd,cwd=ROOT/'paper',env=env,check=True)
if __name__=='__main__':main()
