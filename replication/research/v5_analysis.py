"""Offline checks of the actual production outputs. Run from anywhere in this tree."""
import csv, gzip, math, json, statistics, zipfile, collections, functools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/nmi_v5/numerics'
RUNS=ROOT/'output/kaggle_v4/runs'
OUT.mkdir(parents=True,exist_ok=True)
def direct(row,n):
    # Original observation probabilities and posterior Bayes losses. No tilt.
    h=float(row['h']); L=int(row['L']); q=[float(row['q1']),float(row['q2'])]
    actions=[(1,q[0]),(L,q[1])]
    if row['family']=='B':
        actions.append((0,1-float(row['A'])))
        if row['policy']=='no_reveal': actions=actions[:2]
        elif row['policy']=='short_reveal': actions.pop(1)
        elif row['policy']=='long_reveal': actions.pop(0)
    @functools.lru_cache(None)
    def v(m,j):
        b=math.exp(-2*h*abs(j))
        if m==0:return b/(1+b)
        pos=(1 if j>=0 else b)/(1+b)
        neg=(b if j>=0 else 1)/(1+b)
        stay=v(m-1,j)
        terms=[]
        for k,q in actions:
            z=(1-q)*stay
            if k:
                f=math.exp(-2*h*k)
                z+=q*((pos+neg*f)*v(m-1,j+k)+(neg+pos*f)*v(m-1,j-k))/(1+f)
            terms.append(z)
        return min(terms)
    return v(n,0)
def collect():
    report={}
    for fam,job in [('A','reliability'),('B','ablation')]:
        path=RUNS/job
        with zipfile.ZipFile(path/(job+'.zip')) as z:
            design=json.loads(z.read(fam+'/design.json'))
            r=json.loads(z.read(fam+'/report.json'))
        stages={s['name']:s for s in design['stages']}
        by=collections.Counter(); count=collections.Counter(); end=collections.Counter()
        werr=0; checks=[]; records=[]; cnt=collections.Counter()
        with gzip.open(path/(fam+'_matched.csv.gz'),'rt',newline='') as rows:
            for a in csv.DictReader(rows):
                s=a['stage']; n=int(a['n']); by[s]+=1
                if n==stages[s]['max_n']:end[s]+=1
                cnt[a['status']]+=1
                assert a['status'] in ['accepted','width_repeat']
                werr=max(werr,float(a['relative_width']))
                if a['status']!='accepted':continue
                count[s]+=1
                if s not in ('core','long','tail'):continue
                a['log_risk_fixed']=n*math.log(float(a['A']))-math.log(2)+float(a['log_fixed_normalized'])
                records.append(a)
                if s=='core' and n in (1,7,9):
                    checks.append(abs(math.log(direct(a,n))-float(a['log_risk_hi'])))
        numpol=1 if fam=='A' else 4
        coverage={s:[stages[s]['worlds'],end[s]//numpol,by[s],count[s]] for s in stages}
        assert coverage['core'][0]==coverage['core'][1] and coverage['long'][0]==coverage['long'][1]
        assert sum(by.values())==r['rows'] and len(checks)==r['short_recursion_checks'] and max(checks)<1e-10
        report[fam]=dict(counts=cnt,coverage=coverage,max_width=werr,hardware=design['gpu'],torch=design['torch'],time_s=r['seconds'],checks=len(checks),max_direct_log_diff=max(checks))
        with (OUT/(fam+'_panel.csv')).open('w',newline='') as f:
            out=csv.DictWriter(f,fieldnames=list(records[0]))
            out.writeheader();out.writerows(records)
        print(fam,report[fam],flush=True)
    (OUT/'audit.json').write_text(json.dumps(report,indent=2))
def panels(f):
    with (OUT/(f+'_panel.csv')).open() as inp:
        for a in csv.DictReader(inp):
            for k,v in list(a.items()):
                if k in ('family','stage','policy','status') or v=='frozen':continue
                a[k]=int(v) if k in ('n','L','k_fixed') else float(v)
            yield a
def stats():
    a=list(panels('A')); b=list(panels('B')); med=statistics.median
    g='scaled_log_gain_lower'
    summary={}
    for n in [8,128,16000,131072,524288,1048576]:
        values={}
        for x in a:
            if x['n']==n and x['h']==math.log(2):
                values[str(x['L'])+','+str(x['setting'])]=[x[k] for k in [g,'log_gain_lower','log_risk_hi','log_risk_fixed','k_fixed','flip2']]
        group={}
        for x in b:
            if x['n']==n: group.setdefault((x['h'],x['L'],x['setting']),{})[x['policy']]=x
        out={'size':len(group)}
        if group:
            for policy in ['full','no_reveal','short_reveal','long_reveal']:
                gains=[v[policy][g] for v in group.values()]
                out[policy]=[min(gains),med(gains),max(gains)]
            assert all(v['full']['log_fixed_normalized']==v['no_reveal']['log_fixed_normalized'] for v in group.values())
            for policy in ['no_reveal','short_reveal','long_reveal']:
                deltas=[v[policy]['log_risk_hi']-v['full']['log_risk_hi'] for v in group.values()]
                out[policy+'_delta']=[sum(d>1e-7 for d in deltas),min(deltas),med(deltas),max(deltas)]
        summary[n]={'A':values,'B':out}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    collect();stats()

