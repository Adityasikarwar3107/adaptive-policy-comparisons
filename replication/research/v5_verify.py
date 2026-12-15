"""Verify all original files and optionally reproduce the production joins offline."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, csv, gzip, hashlib, io, json, math, zipfile

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'output/kaggle_v4/runs'

# Numerical functions from the original collection script, without service access.
def check(cond,why):
    if not cond: raise ValueError(why)

def rows(z,name):return csv.DictReader(io.TextIOWrapper(z.open(name),encoding='utf-8',newline=''))

def obj(z,name):return json.loads(z.read(name))

def verified(z):
    digests=obj(z,'checksums.json')
    check(set(digests)==set(z.namelist())-{'checksums.json'},'file inventory')
    for name,expected in digests.items():
        h=hashlib.sha256()
        with z.open(name) as file:
            for block in iter(lambda:file.read(1<<20),b''):h.update(block)
        check(h.hexdigest()==expected,'file checksum '+name)
    check(all(r['exit']==0 for r in obj(z,'batch.json')),'incomplete script')
    return len(digests)

def key(r):return (r['family'],float(r['h']),int(r['L']),r['setting'],int(r['n']))

def fixedtable(z,fam):
    return {key(r):(int(r['k']),float(r['log_fixed']),float(r['log_all_1']),float(r['log_all_2']),float(r['A']))
            for r in rows(z,'fixed/fixed.csv') if r['family']==fam}

def join(z,fam,ref,dest):
    # Preserve nested reruns and mark the first accepted observation explicitly.
    count=Counter()
    used={}
    previous={}
    writer=None
    max_delta=0.
    refs=[]
    with gzip.open(dest,'wt',compresslevel=1,newline='',encoding='utf-8') as f:
        for r in rows(z,fam+'/bellman.csv'):
            tag=key(r)
            k,full,a,b,aff=ref[tag]
            n=tag[-1]
            check(aff==float(r['A']),'affinity mismatch')
            policy=r['policy']
            if policy=='short_reveal':v=a;k=n
            elif policy=='long_reveal':v=b;k=0
            else:v=full
            lo=v-math.log(float(r['v_hi']))
            hi=v-math.log(float(r['v_lo']))
            status='accepted'
            if float(r['relative_width'])>1e-7:status='wide'
            elif hi< -1e-7:status='dominance_failure'
            identifier=(tag,policy)
            if status=='accepted':
                if identifier in used:
                    old=used[identifier]
                    max_delta=max(max_delta,abs(old-lo))
                    status='width_repeat' if abs(old-lo)<2e-7 else 'repeat_failure'
                else:used[identifier]=lo
            count[status]+=1
            if policy=='full' and tag[1]==math.log(2) and tag[2]==0 and tag[3]=='0.0' and n in (16000,131072,524288,1048576) and status=='accepted':
                refs.append(dict(n=n,scaled_log_gain=lo/n**(1/3),limit=(3*math.pi**2*tag[1]**2/8)**(1/3)))
            record={**r,'k_fixed':k,'log_fixed_normalized':v,'log_gain_lower':lo,'log_gain_upper':hi,
                'scaled_log_gain_lower':lo/n**(1/3),'scaled_log_gain_upper':hi/n**(1/3),
                'relative_error_reduction_lower':-math.expm1(-lo),'status':status}
            if not writer:
                writer=csv.DictWriter(f,fieldnames=list(record))
                writer.writeheader()
            writer.writerow(record)
    check(sum(count.values())==obj(z,fam+'/report.json')['rows'],'row mismatch')
    return dict(row_counts=count,max_repeat_discrepancy=max_delta,anchor=refs)

def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b''):
        h.update(block)
    return h.hexdigest()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rejoin', action='store_true',
                        help='Rebuild both joins in temporary storage and compare the CSV payloads')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'SHA256.json').read_bytes())
    for name, expected in manifest.items():
        path = (ROOT / name).resolve()
        check(ROOT in path.parents, 'Invalid path')
        with path.open('rb') as fp:
            check(digest(fp) == expected, 'Inventory mismatch for ' + name)
    print('Verified SHA-256 for', len(manifest), 'files', flush=True)
    with zipfile.ZipFile(RUNS/'frontier/frontier.zip') as ref:
        print('Fixed benchmark', verified(ref), 'hashed members', flush=True)
        expected = obj(ref, 'fixed/report.json')
        check(expected['sha256'] == obj(ref, 'checksums.json')['fixed/fixed.csv'], 'fixed checksum')
        for fam, job in [('A','reliability'),('B','ablation')]:
            folder = RUNS/job
            with zipfile.ZipFile(folder/(job+'.zip')) as raw:
                nfiles = verified(raw)
                design = obj(raw, fam+'/design.json')
                report = obj(raw, fam+'/report.json')
                check(design['family']==fam and not design['pilot'], 'incorrect design')
                check(design['source']==obj(raw,'checksums.json')['v4_bellman.py']
                      ==obj(ref,'checksums.json')['v4_bellman.py'], 'source checksum')
                print(job, nfiles, 'hashed members,', report['rows'], 'rows,',
                      report['status'], flush=True)
                if args.rejoin:
                    with TemporaryDirectory() as td:
                        name = fam+'_matched.csv.gz'
                        table = fixedtable(ref,fam)
                        check(len(table)==expected['rows'][fam], 'fixed key multiplicity')
                        info = join(raw,fam,table,Path(td)/name)
                        del table
                        check(set(info['row_counts']) <= {'accepted','width_repeat'}, 'failed pairing')
                        with gzip.open(Path(td)/name, 'rb') as a, gzip.open(folder/name, 'rb') as b:
                            check(digest(a)==digest(b), 'Different CSV payload for '+name+
                                  '. Check the Python version and platform math library.')
                        print('Reproduced', name, dict(info['row_counts']), flush=True)


if __name__ == '__main__':
    run()
