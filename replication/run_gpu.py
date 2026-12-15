"""Run the three simulation protocols and archive only aggregate outputs."""
from pathlib import Path
import subprocess, sys, argparse, zipfile
ROOT=Path(__file__).resolve().parent
exp=ROOT/'experiments'
jobs=[('extended_gpu.py','results_extended'),('threshold_gpu.py','results_shared'),('heterogeneity.py','results_heterogeneity')]
p=argparse.ArgumentParser(description=__doc__)
m=p.add_mutually_exclusive_group(required=True)
m.add_argument('--smoke',action='store_true')
m.add_argument('--run',action='store_true')
p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
opt=p.parse_args()
bundle=ROOT/'GPU_aggregates.zip'
if opt.run and (any((exp/r).exists() for _,r in jobs) or bundle.exists()):
    p.error('An output already exists. Preserve it. Run new jobs in a fresh extracted copy or use individual scripts for remaining jobs.')
for file,r in jobs:
    print('Starting',file,flush=True)
    args=['--smoke'] if opt.smoke else ['--run','--out',r]
    subprocess.run([sys.executable,'-B',file,'--device',opt.device]+args,cwd=exp,check=True)
if opt.run:
    with zipfile.ZipFile(bundle,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for _,r in jobs:
            for path in sorted((exp/r).iterdir()):
                if path.is_file() and path.suffix in {'.csv','.json'}:
                    z.write(path,path.relative_to(ROOT).as_posix())
    print('Aggregate simulations ready for review:',bundle)
else:print('Synthetic smoke checks finished. No measurements have been exported.')
