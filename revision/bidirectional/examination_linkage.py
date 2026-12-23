import pandas as pd,numpy as np,json
from sklearn.metrics import cohen_kappa_score,roc_auc_score
from sklearn.model_selection import train_test_split
d=pd.read_csv('predictions_armA_aptos_to_messidor_external.csv')
m=pd.read_csv('messidor2_split_manifest.csv')
j=m[m.id_code.str.match('^IM')].copy(); j['n']=j.id_code.str.extract(r'(\d+)').astype(int)
j=j.sort_values('n').reset_index(drop=True); n=j.n.tolist()
ex=[];i=0;e=0;P=[]
while i<len(n):
    if i+1<len(n) and n[i+1]-n[i]==1: P+= [e,e]; i+=2
    else: P+=[None]; i+=1
    e+=1
j['exam']=P
left=[x for x,p in zip(n,P) if p is None]
extra=[];k=0;sing=[]
while k<len(left):
    if k+1<len(left) and left[k+1]-left[k]<=8 : 
        extra.append((left[k],left[k+1]));k+=2
    else: sing.append(left[k]);k+=1
print('non-adjacent close pairs',extra,'singletons',sing)
for a,b in extra: j.loc[j.n.isin([a,b]),'exam']=e; e+=1
for s in sing: j.loc[j.n==s,'exam']=e; e+=1
print('exams',j.exam.nunique())
# gaps between exams vs within
def leak(col,te,tr):
    g=j.groupby('exam'); t=l=0
    for _,x in g:
        r=x[col].tolist()
        for q in range(len(r)):
            if r[q]==te:
                t+=1; l+= any(r[z] in tr for z in range(len(r)) if z!=q)
    return l,t,round(l/t,4)
print('pooled test w/ fellow in train',leak('pooled_partition','test',('train',)))
print('armB test w/ fellow in train',leak('partition','test',('train',)),'train or val',leak('partition','test',('train','val')))
z=pd.read_csv('../zeroshot/predictions_messidor_eval.csv'); print(z.columns.tolist(),len(z))
idc=[c for c in z.columns if 'id' in c][0]
za=pd.read_csv('../zeroshot/predictions_aptos_test.csv')
L=[0,1,2,3,4];q=lambda t,p:cohen_kappa_score(t,p,weights='quadratic',labels=L)
rng=np.random.default_rng(42)
for nm,x in(('aptos',za),('mess',z)):
    t,p=x.y_true.values,x.y_pred.values;B=[]
    for _ in range(5000):
        ii=rng.integers(0,len(t),len(t));B.append(q(t[ii],p[ii]))
    k=(t==p).sum();N=len(t);zz=1.959964;ph=k/N;D=1+zz*zz/N;c=(ph+zz*zz/2/N)/D;h=zz*np.sqrt(ph*(1-ph)/N+zz*zz/4/N/N)/D
    print(nm,'QWK %.4f'%q(t,p),np.percentile(B,[2.5,97.5]).round(4),'acc',round(ph,4),round(c-h,4),round(c+h,4))
# exam clustering on Extension subset
x=j.merge(z,left_on='id_code',right_on=idc); print('ext n',len(x),'referable',(x.y_true>=2).sum())
groups=[g[['y_true','y_pred','p_ge2']].values for _,g in x.groupby('exam')]; A=x[['y_true','y_pred','p_ge2']].values
def st(a):
    y=a[:,0]>=2;p=a[:,1]>=2
    return p[y].mean(),(~p[~y]).mean(),roc_auc_score(y,a[:,2]),q(a[:,0].astype(int),a[:,1].astype(int))
im=[];cl=[]
for _ in range(3000):
    im.append(st(A[rng.integers(0,len(A),len(A))])); cl.append(st(np.vstack([groups[i] for i in rng.integers(0,len(groups),len(groups))])))
im=np.array(im);cl=np.array(cl);print('point',np.round(st(A),4))
for k,nm in enumerate(['sens','spec','auc','qwk']):
    a=np.percentile(im[:,k],[2.5,97.5]);b=np.percentile(cl[:,k],[2.5,97.5]);print(nm,'image',a.round(3),'exam',b.round(3),'width ratio',round((b[1]-b[0])/(a[1]-a[0]),3))
j[['id_code','exam','pooled_partition','partition']].to_csv('messidor2_extension_inferred_examinations.csv',index=False)
# arm B in-domain excluding those with fellow in train/val: Extension only
