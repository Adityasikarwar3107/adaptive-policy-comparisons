"""Exploratory diagonal slices of the fixed and supplemental grids."""
from v5_analysis import OUT,RUNS
import gzip,csv,math
h=math.log(2)
c=(3*math.pi**2*h*h/8)**(1/3)
with gzip.open(RUNS/'reliability/A_matched.csv.gz','rt',newline='') as fp:
    data={(int(r['n']),int(r['L'])):float(r['scaled_log_gain_lower']) for r in csv.DictReader(fp)
          if r['setting']=='frozen' and float(r['h'])==h and r['status']=='accepted'}
with (OUT/'diagonals.csv').open('w',newline='') as fp:
    w=csv.writer(fp);w.writerow(['exponent','log2_n','n','L','G','limit'])
    for p in (1,2,4):
        for t in (4,8,12,16):
            L=int(t*p/2)
            w.writerow([p,t,2**t,L,data[(2**t,L)], c*max(0,1-4/(3*p))**(2/3)])

