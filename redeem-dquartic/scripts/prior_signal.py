#!/usr/bin/env python3
"""Cheap CPU test for identity-free signal in peptide-narrowed DIA targets.

Usage: prior_signal.py STORE.parquet QUERIES.tsv N_SAMPLE OUT.tsv [--seed 0]
Tracks and MS1 traces follow target_purity.py. Labels use peptide identity only to
construct own = cosine(track XIC, summed b/y XIC) >= 0.8.
"""
import argparse, re, sys
import numpy as np
import pyarrow.parquet as pq

PROTON, H2O, ISO = 1.007276, 18.010565, 1.0033548
PPM, MS1_PPM, T = 20e-6, 10e-6, 32
AA = {'G':57.02146,'A':71.03711,'S':87.03203,'P':97.05276,'V':99.06841,'T':101.04768,'C':103.00919,'L':113.08406,'I':113.08406,'N':114.04293,'D':115.02694,'Q':128.05858,'K':128.09496,'E':129.04259,'M':131.04049,'H':137.05891,'F':147.06841,'R':156.10111,'Y':163.06333,'W':186.07931,'U':150.95364,'O':237.14773}
AA_VALUES = np.array(list(AA.values()))
UNIMOD = {1:42.010565,4:57.021464,5:43.005814,7:.984016,21:79.966331,35:15.994915,34:14.01565,36:28.0313,37:42.04695,121:114.042927,122:27.994915}

def ions(pid):
    seq,zs=pid.rsplit('/',1); parts=re.findall(r'([A-Z])((?:\(UniMod:\d+\))*)|(\([^)]*\))',seq); vals=[]
    for aa,mods,stray in parts:
        if stray:
            m=re.match(r'\(UniMod:(\d+)\)',stray)
            if not m or int(m.group(1)) not in UNIMOD:return None,0
            vals.append(('+',UNIMOD[int(m.group(1))])); continue
        d=0.
        for u in re.findall(r'\(UniMod:(\d+)\)',mods):
            if int(u) not in UNIMOD:return None,0
            d+=UNIMOD[int(u)]
        vals.append((aa,AA[aa]+d))
    masses=[]; carry=0.
    for a,m in vals:
        if a=='+':carry+=m
        else:masses.append(m+carry);carry=0.
    if not masses:return None,0
    z=int(zs); r=np.array(masses); pre=np.cumsum(r)[:-1]
    b,y=pre+PROTON,r.sum()-pre+H2O+PROTON
    mz=np.concatenate([b,y,((b+PROTON)/2,(y+PROTON)/2)] if z>=3 else [b,y])
    return np.sort(mz[(mz>=150)&(mz<=2000)]),z

def cluster(mz,ii,cyc,n):
    o=np.argsort(mz);mz,ii,cyc=mz[o],ii[o],cyc[o]; br=np.nonzero(np.diff(mz)>mz[:-1]*2*PPM)[0]+1; om=[]; ox=[]
    for s in np.split(np.arange(len(mz)),br):
        x=np.zeros(n);np.add.at(x,cyc[s],ii[s]);om.append(np.average(mz[s],weights=ii[s]+1e-9));ox.append(x)
    return np.asarray(om),np.asarray(ox)
def cos(x,r):return (x@r)/(np.linalg.norm(x,axis=1)*np.linalg.norm(r)+1e-12)
def auc(y,s):
    o=np.argsort(s); ranks=np.empty(len(o));ranks[o]=np.arange(len(o)); pos=y==1; neg=~pos
    return float((ranks[pos].sum()-pos.sum()*(pos.sum()-1)/2)/(pos.sum()*neg.sum())) if pos.any() and neg.any() else np.nan
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-30,30)))
def fitlog(X,y,steps=300,lr=.08):
    mu=X.mean(0);sd=X.std(0)+1e-6;Z=(X-mu)/sd; w=np.zeros(Z.shape[1]);b=0.
    for _ in range(steps):
        p=sigmoid(Z@w+b);w-=lr*(Z.T@(p-y)/len(y)+.002*w);b-=lr*np.mean(p-y)
    return lambda A:sigmoid(((A-mu)/sd)@w+b),w/sd

def stump_boost(X,y,rounds=20):
    n,p=X.shape; f=np.zeros(n); st=[]
    for _ in range(rounds):
        r=y-sigmoid(f); best=None
        for j in range(p):
            q=np.nanmedian(X[:,j]); left=X[:,j]<=q
            for mask in (left,~left):
                if mask.any() and (~mask).any():
                    a=np.mean(r[mask]); b=np.mean(r[~mask]); err=np.sum((r[mask]-a)**2)+np.sum((r[~mask]-b)**2)
                    if best is None or err<best[0]:best=(err,j,q,a,b)
        _,j,q,a,b=best;f+=.35*np.where(X[:,j]<=q,a,b);st.append(best[1:])
    return lambda A:sigmoid(sum(.35*np.where(A[:,j]<=q,a,b) for j,q,a,b in st)),np.bincount([x[0] for x in st],minlength=p)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('store');ap.add_argument('queries');ap.add_argument('n',type=int);ap.add_argument('out');ap.add_argument('--seed',type=int,default=0);a=ap.parse_args()
    t=pq.read_table(a.store,columns=['level','window','lo','hi','rt','mz','int']).to_pydict();lv=np.array(t['level']);wn=np.array(t['window']);lo=np.array(t['lo']);hi=np.array(t['hi']);rt=np.array(t['rt']);ms1=np.nonzero(lv==1)[0];ms1=ms1[np.argsort(rt[ms1])];msrt=rt[ms1];ms2=np.nonzero(lv==2)[0];by={}
    for i in ms2:by.setdefault(wn[i],[]).append(i)
    wlo={};whi={}
    for w,v in by.items():v=np.array(v);by[w]=v[np.argsort(rt[v])];wlo[w]=lo[v[0]];whi[w]=hi[v[0]]
    qs=[x.split('\t') for x in open(a.queries) if x.strip()][1:];rng=np.random.default_rng(a.seed);qs=[qs[i] for i in rng.permutation(len(qs))[:a.n]];dec=lambda q:np.exp2(np.asarray(q,dtype=float)/1024)-1
    names=['ms1cos','apexoff','widthratio','selfcos','mz','mzratio','mzneutral','logint','rank','ladder1','ladder2','complement']; rec=[]
    for qi,(pid,qmz,qz,qrt) in enumerate(qs):
      try:qmz,qz,qrt=float(qmz),int(qz),float(qrt);theo,z=ions(pid)
      except Exception:continue
      if theo is None:continue
      cand=[w for w in by if wlo[w]<=qmz<whi[w]]
      if not cand:continue
      scans=by[min(cand,key=lambda w:abs((wlo[w]+whi[w])/2-qmz))];c0=int(np.searchsorted(rt[scans],qrt));aa=max(0,min(c0-T//2,len(scans)-T));scans=scans[aa:aa+T];n=len(scans);mzs=[];ins=[];cy=[]
      for c,i in enumerate(scans):
        m=np.asarray(t['mz'][i],float);mzs.append(m);ins.append(dec(t['int'][i]));cy.append(np.full(len(m),c))
      if not mzs or not sum(map(len,mzs)):continue
      tmz,x=cluster(np.concatenate(mzs),np.concatenate(ins),np.concatenate(cy),n);tot=x.sum(1);j=np.searchsorted(theo,tmz);best=np.minimum(abs(theo[np.clip(j,0,len(theo)-1)]-tmz),abs(theo[np.clip(j-1,0,len(theo)-1)]-tmz));iby=best<=tmz*PPM
      near=np.clip(np.searchsorted(msrt,rt[scans]),0,len(ms1)-1);m1=np.zeros(n)
      for c,i in enumerate(ms1[near]):
        m=np.asarray(t['mz'][i],float);v=dec(t['int'][i])
        for k in range(4):
          iso=qmz+k*ISO/qz;l,h=np.searchsorted(m,iso*(1-MS1_PPM)),np.searchsorted(m,iso*(1+MS1_PPM));m1[c]+=v[l:h].sum()
      rp=x[iby].sum(0) if iby.any() else np.zeros(n);ms=cos(x,m1);pep=cos(x,rp);own=pep>=.8; apex=np.argmax(x,1)-np.argmax(m1); widths=(np.sum(x>.5*x.max(1,keepdims=True),1)+1)/(np.sum(m1>.5*m1.max()+1e-12)+1); order=np.argsort(-tot);rank=np.empty(len(tot));rank[order]=np.arange(len(tot))/(max(len(tot)-1,1)); top=ms>=np.quantile(ms,.75);cons=x[top].mean(0) if top.any() else m1; selfc=cos(x,cons); neutral=qz*qmz-(qz-1)*PROTON; ladder1=np.zeros(len(tmz));ladder2=np.zeros(len(tmz));comp=np.zeros(len(tmz))
      high=np.flatnonzero(top); sorted_mz=np.sort(tmz[high])
      for i,mzi in enumerate(tmz):
        n1=n2=0
        for mass in AA_VALUES:
          k=np.searchsorted(sorted_mz,mzi+mass); n1 += int(k<len(sorted_mz) and abs(sorted_mz[k]-(mzi+mass)) <= (mzi+mass)*20e-6)
          k=np.searchsorted(sorted_mz,mzi+mass/2); n2 += int(k<len(sorted_mz) and abs(sorted_mz[k]-(mzi+mass/2)) <= (mzi+mass/2)*20e-6)
        ladder1[i]=n1; ladder2[i]=n2
        target=neutral+2*PROTON-mzi; k=np.searchsorted(sorted_mz,target)
        comp[i]=int(k<len(sorted_mz) and abs(sorted_mz[k]-target)<=max(target,mzi)*20e-6)
      F=np.c_[ms,abs(apex)/n,widths,selfc,tmz,tmz/qmz,tmz/neutral,np.log1p(tot),rank,ladder1,ladder2,comp];
      for k,row in enumerate(F):rec.append([qi,int(own[k]),*row.tolist(),float(tot[k]),int(iby[k])])
    arr=np.asarray(rec,float);np.savetxt(a.out,arr,delimiter='\t',header='query own '+' '.join(names)+' intensity is_by',comments='')
    q=arr[:,0].astype(int);y=arr[:,1].astype(int);X=arr[:,2:14];fold=q%5;out=[]
    base=np.zeros(len(y));
    for f in range(5):
      tr=fold!=f; base[~tr]=X[~tr,0]
    out=[('ms1-threshold',auc(y,base),base,None)]
    for label,cols in [('logistic-ms1',[0]),('logistic-ms1+ladder',[0,9,10,11]),('logistic-all',list(range(12)))]:
      sc=np.zeros(len(y));imp=None
      for f in range(5):
        tr=fold!=f; pred,w=fitlog(X[tr][:,cols],y[tr]);sc[~tr]=pred(X[~tr][:,cols]);imp=w
      out.append((label,auc(y,sc),sc,imp))
    # A small numpy-only boosted stump model on all features.
    sc=np.zeros(len(y)); counts=np.zeros(X.shape[1])
    for f in range(5):
      tr=fold!=f; pred,imp=stump_boost(X[tr],y[tr]);sc[~tr]=pred(X[~tr]);counts+=imp
    out.append(('gbt-all',auc(y,sc),sc,counts))
    print('rows',len(y),'queries',len(np.unique(q)),'positive',y.mean())
    for label,au,sc,imp in out:
      for th in [.5,.7,.8]:
        keep=sc>=th; print(label,'AUC %.4f th %.2f purity %.4f recall %.4f'%(au,th,y[keep].mean() if keep.any() else np.nan,y[keep].sum()/y.sum()))
      print('importance',label, np.round(imp,4) if imp is not None else '')
    # operating point: match positive recall to peptide threshold's observed 0.64-ish using score quantile.
    pred=out[-1][2]; target=.64; th=np.quantile(pred[y==1],1-target);keep=pred>=th; print('all matched_recall %.3f threshold %.4f purity %.4f'%(y[keep].sum()/y.sum(),th,y[keep].mean()))
    for f in range(5):
      vals=[]
      for qi in np.unique(q[fold==f]):
        z=(q==qi)&(pred>=th); vals.append((y[z].sum()/max(z.sum(),1), y[z].sum()/max(y[q==qi].sum(),1)))
      if vals:print('fold',f,'median_query_purity %.4f b_y_recall %.4f'%(np.median(np.array(vals)[:,0]),np.median(np.array(vals)[:,1])))
if __name__=='__main__':main()
