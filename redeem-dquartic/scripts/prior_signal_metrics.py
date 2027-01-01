#!/usr/bin/env python3
import sys, numpy as np

def auc(y,s):
 o=np.argsort(s);r=np.empty(len(o));r[o]=np.arange(len(o));p=y==1;n=~p
 return (r[p].sum()-p.sum()*(p.sum()-1)/2)/(p.sum()*n.sum())
def ap(y,s):
 o=np.argsort(-s); yy=y[o]; return float(np.sum(np.cumsum(yy)/(np.arange(len(y))+1)*yy)/max(y.sum(),1))
def sig(x): return 1/(1+np.exp(-np.clip(x,-30,30)))
def fit(X,y):
 mu=X.mean(0);sd=X.std(0)+1e-6;z=(X-mu)/sd;w=np.zeros(z.shape[1]);b=0
 for _ in range(300):
  p=sig(z@w+b);w-=.08*(z.T@(p-y)/len(y)+.002*w);b-=.08*np.mean(p-y)
 return lambda a:sig((a-mu)/sd@w+b),w/sd

def gbt(X,y):
 f=np.zeros(len(y));st=[]
 for _ in range(20):
  r=y-sig(f);best=None
  for j in range(X.shape[1]):
   q=np.median(X[:,j]);m=X[:,j]<=q
   if not m.any() or m.all():continue
   aa=r[m].mean();bb=r[~m].mean();e=((r[m]-aa)**2).sum()+((r[~m]-bb)**2).sum()
   if best is None or e<best[0]:best=e,j,q,aa,bb
  _,j,q,a,b=best;f+=.35*np.where(X[:,j]<=q,a,b);st.append((j,q,a,b))
 return lambda A:sig(sum(.35*np.where(A[:,j]<=q,a,b) for j,q,a,b in st)),np.bincount([x[0] for x in st],minlength=X.shape[1])
def main():
 path,out=sys.argv[1],sys.argv[2]; d=np.loadtxt(path,skiprows=1);q=d[:,0].astype(int);y=d[:,1].astype(int);X=d[:,2:14];fold=q%5
 specs=[('ms1-threshold',[0],False),('logistic-ms1',[0],True),('logistic-ms1+ladder',[0,9,10,11],True),('logistic-all',list(range(12)),True),('gbt-all',list(range(12)),False)]
 results=[]; lines=['model\tauc\tap\tprec_r0.3\tprec_r0.5\tprec_r0.7\tmedian_query_topk_precision\tcoefficients']
 for name,cols,islog in specs:
  score=np.zeros(len(y));coef=None
  for f in range(5):
   tr=fold!=f
   if name=='ms1-threshold': pred=lambda a:a[:,0]; w=None
   elif name=='gbt-all': pred,w=gbt(X[tr][:,cols],y[tr])
   else: pred,w=fit(X[tr][:,cols],y[tr])
   score[~tr]=pred(X[~tr][:,cols]);
   if w is not None:coef=w
  vals=[]
  for recall in (.3,.5,.7):
   pos=score[y==1]; th=np.quantile(pos,1-recall); keep=score>=th; vals.append(y[keep].sum()/max(keep.sum(),1))
  qp=[]
  for qi in np.unique(q):
   m=q==qi;k=y[m].sum(); order=np.argsort(-score[m]); keep=order[:k] if k else []
   qp.append(y[m][keep].mean() if k else np.nan)
  coeff='' if coef is None else ','.join(f'{x:.5g}' for x in np.ravel(coef))
  lines.append(f'{name}\t{auc(y,score):.5f}\t{ap(y,score):.5f}\t'+'\t'.join(f'{x:.5f}' for x in vals)+f'\t{np.nanmedian(qp):.5f}\t{coeff}')
 with open(out,'w') as f:f.write('\n'.join(lines)+'\n')
 print('\n'.join(lines))
if __name__=='__main__':main()
