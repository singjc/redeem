#!/usr/bin/env python3
import argparse, csv, re
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

PROTON, H2O = 1.007276, 18.010565
AA = dict(G=57.02146,A=71.03711,S=87.03203,P=97.05276,V=99.06841,T=101.04768,C=103.00919,L=113.08406,I=113.08406,N=114.04293,D=115.02694,Q=128.05858,K=128.09496,E=129.04259,M=131.04049,H=137.05891,F=147.06841,R=156.10111,Y=163.06333,W=186.07931,U=150.95364,O=237.14773)

def residues(pep):
    return np.array([AA[a] + sum(float(x) for x in re.findall(r'\[([-+0-9.]+)\]', mod)) for a,mod in re.findall(r'([A-Z])((?:\[[-+0-9.]+\])*)', pep)])
def ions(pep, charge):
    r=residues(pep); pre=np.cumsum(r)[:-1]; b=pre+PROTON; y=r.sum()-pre+H2O+PROTON
    z=[b,y] + ([(b+PROTON)/2,(y+PROTON)/2] if charge>=3 else [])
    x=np.concatenate(z); return np.sort(x[(x>=150)&(x<=2000)])
def matched(mz,inten,theo,ppm=20e-6):
    if len(mz)==0:return np.zeros(len(theo))
    o=np.argsort(mz); mz,inten=mz[o],inten[o]; cs=np.r_[0.,np.cumsum(inten)]
    lo=np.searchsorted(mz,theo*(1-ppm)); hi=np.searchsorted(mz,theo*(1+ppm),side='right')
    return cs[hi]-cs[lo]
def load(path):
    t=pq.read_table(path,columns=['precursor_id','mz','charge','rt','ms2_mz','ms2_int'])
    cols = {name: t[name].to_pylist() for name in ['precursor_id','mz','charge','rt','ms2_mz','ms2_int']}
    def scalar(v):
        return float(v[0]) if isinstance(v, (list, tuple)) else float(v)
    return {str(p):(float(m),int(c),scalar(rt),np.asarray(x,float),np.asarray(y,float))
            for p,m,c,rt,x,y in zip(cols['precursor_id'], cols['mz'], cols['charge'], cols['rt'], cols['ms2_mz'], cols['ms2_int'])}
def psms(path):
    out={}
    with open(path) as f:
        for r in csv.DictReader(f,delimiter='\t'):
            if r.get('label')=='1' and r.get('rank')=='1' and float(r['spectrum_q'])<=.01:
                p=r['scannr']; v=(r['peptide'],int(r['charge']))
                if p not in out or float(r['spectrum_q']) < out[p][2]: out[p]=(v[0],v[1],float(r['spectrum_q']))
    return out
def block(pid,mz,ch,rt,x,y):
    lines=['BEGIN IONS',f'TITLE={pid}',f'SCANS={pid}',f'PEPMASS={mz:.6f}',f'CHARGE={ch}+',f'RTINSECONDS={rt:.3f}']
    lines += [f'{a:.6f} {b:.8g}' for a,b in zip(x,y) if np.isfinite(a) and np.isfinite(b)]
    return '\n'.join(lines)+'\nEND IONS\n\n'
def write_mgf(path, specs, ids=None, prefix=''):
    with open(path,'w') as f:
        for pid,(mz,ch,rt,x,y) in specs.items():
            if ids is None or pid in ids: f.write(block(prefix+pid,mz,ch,rt,x,y))
def main():
    ap=argparse.ArgumentParser()
    for name in ('d','a','raw','d_psms','out'):
        ap.add_argument('--'+name.replace('_','-'), required=True)
    ap.add_argument('--audit', required=True)
    args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    d=load(args.d); a=load(args.a); raw=load(args.raw)
    ref={}
    with open(args.audit) as f:
        for r in csv.DictReader(f, delimiter='\t'):
            p=r['precursor']; pep=r['peptide']; ch=int(p.rsplit('/',1)[1])
            if p in d: ref[p]=(pep,ch,0.0)
    dp=psms(args.d_psms)

    empty=set(); fallback={}
    for p,v in d.items():
        if not np.any(v[4]>0) and p in a: fallback[p]=a[p]; empty.add(p)
    write_mgf(out/'fallback.mgf',d)
    if fallback:
        merged=dict(d); merged.update(fallback); write_mgf(out/'fallback.mgf',merged)
    concat=dict(d); concat.update({p:v for p,v in a.items()}); write_mgf(out/'concat.mgf',concat,prefix='A_' if False else '')
    # Re-emit concat with unique A titles while preserving D IDs.
    with open(out/'concat.mgf','w') as f:
        for p,v in d.items(): f.write(block(p,*v))
        for p,v in a.items(): f.write(block('A_'+p,*v))
    lost=set(ref)-set(dp); recoverable=set(); d_empty=set(); d_nonempty=set(); oracle=dict(d); added=0
    for p in lost:
        if p not in raw or p not in d: continue
        pep,ch,_=ref[p]; theo=ions(pep,ch); rm,ri=raw[p][3:]; dm,di=d[p][3:]
        rawhit=matched(rm,ri,theo)>0; dhit=matched(dm,di,theo)>0
        n=int(rawhit.sum());
        if n>=4: recoverable.add(p)
        if not np.any(di>0): d_empty.add(p)
        else: d_nonempty.add(p)
        # Add raw peaks matching true ions that were absent from D, retaining D peaks.
        keep=np.zeros(len(rm), dtype=bool)
        for t in theo:
            keep |= np.abs(rm-t) <= t*20e-6
        keep &= ri > 0
        dropped=[]
        for mz,inten in zip(rm[keep],ri[keep]):
            if not np.any(np.abs(dm-mz)<=mz*20e-6): dropped.append((mz,inten))
        if dropped:
            oracle[p]=(d[p][0],d[p][1],d[p][2],np.r_[dm,[z[0] for z in dropped]],np.r_[di,[z[1] for z in dropped]]); added+=len(dropped)
    write_mgf(out/'oracle_restore.mgf',oracle)
    stats={'fallback_replaced':len(fallback),'lost_reference':len(lost),'recoverable_ge4':len(recoverable),'recoverable_fraction':len(recoverable)/len(lost) if lost else 0,'lost_d_empty':len(d_empty),'lost_d_nonempty':len(d_nonempty),'oracle_peaks_added':added,'d_spectra':len(d),'a_spectra':len(a)}
    (out/'headroom_stats.tsv').write_text('\n'.join(f'{k}\t{v}' for k,v in stats.items())+'\n')
    print(stats)
if __name__=='__main__': main()
