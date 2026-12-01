"""Fixed-reference survey standardization and Taylor design covariance."""
from pathlib import Path
import os,sys,ast,json,gc,time
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=Path(__file__).resolve().parents[2]
import numpy as np,pandas as pd
try:
 from threadpoolctl import threadpool_limits
 threadpool_limits(1)
except ImportError:pass
O=ROOT/'results/morbidity';O.mkdir(parents=True,exist_ok=True)
for f in ['annual','results','comparisons','methods','code']:(O/f).mkdir(exist_ok=True)
IN=ROOT/'data/morbidity/respondents'
C=['diabetes','chd','mi','stroke','asthma','copd','kidney','depression','arthritis','obesity'];EIGHT=[x for x in C if x not in ['depression','obesity']]
AGES=['18-34','35-49','50-64','65-79','80+'];SEX=['Male','Female'];RACES=['Hispanic, any race','Non-Hispanic White','Non-Hispanic Black','Non-Hispanic American Indian or Alaska Native','Non-Hispanic Asian/Pacific Islander','Non-Hispanic other/multiracial']
def cellof(d):return ((d.age_group.astype(str).map(dict(zip(AGES,range(5))))*2+d.sex.astype(str).map(dict(zip(SEX,range(2)))))*6+d.race_ethnicity.astype(str).map(dict(zip(RACES,range(6))))).to_numpy(int)
ref=pd.read_pickle(IN/'2019.pkl.gz');rc=cellof(ref);rw=ref.survey_weight.to_numpy(float)
def target(mask):
 q=np.bincount(rc[mask],weights=rw[mask],minlength=60);return q/q.sum()
Q=target(np.ones(len(ref),bool));Q10=target(ref[C].notna().all(axis=1).to_numpy());Q10F=target((ref[C].notna().all(axis=1)&ref.frequent_mental_distress.notna()).to_numpy())
pd.DataFrame([dict(cell=i,age_group=AGES[i//12],sex=SEX[(i//6)%2],race_ethnicity=RACES[i%6],reference_share=Q[i],complete10_reference_share=Q10[i],complete10_FMD_reference_share=Q10F[i]) for i in range(60)]).to_csv(O/'methods/fixed_2019_reference.csv',index=False)
del ref

class Design:
 def __init__(self,d):
  # Keep all original US survey PSUs, even records excluded for missing demographics.
  year=int(d.year.iloc[0]);co=pd.read_pickle(ROOT/f'data/morbidity/survey_design/brfss_{year}_core.pkl.gz');co=co[co.state.isin(d.state_fips.unique())]
  _,pl=pd.factorize(pd.MultiIndex.from_frame(co[['state','stratum','psu']]),sort=False)
  self.pc=pl.get_indexer(pd.MultiIndex.from_frame(d[['state_fips','survey_stratum','survey_psu']]))
  assert (self.pc>=0).all()
  self.sc,_=pd.factorize(pd.MultiIndex.from_arrays([pl.get_level_values(0),pl.get_level_values(1)]),sort=False)
  self.mm=np.bincount(self.sc);self.np=len(pl);self.df=self.np-len(self.mm)
  self.fac=np.divide(self.mm,self.mm-1,out=np.zeros(len(self.mm),float),where=self.mm>1)
 def covariance(self,U,idx):
  if U.ndim==1:U=U[:,None]
  ids,inv=np.unique(self.pc[idx],return_inverse=True);v=np.zeros((len(ids),U.shape[1]));np.add.at(v,inv,U)
  sc=self.sc[ids];sums=np.zeros((len(self.mm),U.shape[1]));np.add.at(sums,sc,v)
  z=v.T@(v*self.fac[sc,None])-sums.T@(sums*(self.fac/self.mm)[:,None])
  u=sums[self.mm==1]-v.sum(axis=0)/self.np;z+=u.T@u
  z=(z+z.T)/2;z[np.diag_indices_from(z)]=np.maximum(np.diag(z),0)
  return z

def direct(d,design,cell,Y,mask,qd):
 idx=np.flatnonzero(mask);w=d.survey_weight.to_numpy(float)[idx];c=cell[idx];x=Y[idx];valid=np.isfinite(x);xx=np.nan_to_num(x)
 den=np.zeros((60,Y.shape[1]));num=den.copy();nn=den.copy();np.add.at(den,c,w[:,None]*valid);np.add.at(num,c,w[:,None]*xx);np.add.at(nn,c,valid)
 p=np.divide(num,den,out=np.zeros_like(num),where=den>0);missing=(qd[:,None]>0)&(den==0);bad=missing.any(axis=0)
 coef=np.divide(qd[:,None],den,out=np.zeros_like(den),where=den>0);U=w[:,None]*coef[c]*(xx-p[c])*valid
 mu=qd@p;cov=design.covariance(U,idx);mu[bad]=np.nan;cov[bad,:]=np.nan;cov[:,bad]=np.nan
 ww=w[:,None]*valid;ws=ww.sum(axis=0);eff=np.divide(ws**2,(ww**2).sum(axis=0),out=np.zeros(Y.shape[1]),where=(ww**2).sum(axis=0)>0)
 return mu,cov,dict(n_valid=valid.sum(axis=0).astype(int),effective_n=eff,min_cell_n=nn[qd>0].min(axis=0).astype(int),cells_under30=(nn[qd>0]<30).sum(axis=0),missing_target_cells=missing.sum(axis=0),missing_target_weight=(missing*qd[:,None]).sum(axis=0))

