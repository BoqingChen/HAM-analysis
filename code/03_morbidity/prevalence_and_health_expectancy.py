"""Eight-condition prevalence and Sullivan health expectancy."""
from pathlib import Path
import sys,os,gc,ast,json
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
B=Path(__file__).resolve().parents[2]
O=B/'results/morbidity';O.mkdir(parents=True,exist_ok=True)
import numpy as np,pandas as pd
import survey_design
ns=vars(survey_design)
Q=ns['Q'];Q10=ns['Q10'];C=ns['C'];AGES=ns['AGES'];rows=[];profiles=[];covs=[];coverage=[]
for year in range(2015,2026):
 d=pd.read_pickle(B/f'data/morbidity/respondents/{year}.pkl.gz').reset_index(drop=True)
 cells=ns['cellof'](d);design=ns['Design'](d);good=d[C].notna().all(axis=1).to_numpy();ob=d.obesity.eq(1).to_numpy()
 chronic=d[[c for c in C if c not in ['depression','obesity']]].eq(1).any(axis=1).to_numpy()
 any8=chronic|ob;depress=d.depression.eq(1).to_numpy();chd=d[['chd','mi']].eq(1).any(axis=1).to_numpy()
 vals=np.c_[any8,chronic,ob&~chronic,any8|depress,chd,d[['stroke','asthma','copd','kidney','diabetes','arthritis','obesity','depression']].to_numpy()]
 names=['any8','any7','obesity_only','any9','coronary_heart_disease','stroke','asthma','copd','kidney','diabetes','arthritis','obesity','depression']
 Y=np.where(good[:,None],vals,np.nan).astype(float)
 for label,target in [('national2019',Q),('complete_case2019',Q10)]:
  mu,cv,info=ns['direct'](d,design,cells,Y,np.ones(len(d),bool),target)
  for j,name in enumerate(names):rows.append(dict(year=year,reference=label,outcome=name,estimate=mu[j],variance=cv[j,j]))
 # Three sets of five age profiles and their full design covariance.
 w=d.survey_weight.to_numpy(float);U=np.zeros((len(d),15));p=np.zeros(15)
 for ai,age in enumerate(AGES):
  target=Q.copy();target[np.arange(60)//12!=ai]=0;target/=target.sum()
  idx=np.flatnonzero(good&(cells//12==ai));c=cells[idx];x=Y[idx,:4][:,[0,1,3]]
  den=np.bincount(c,weights=w[idx],minlength=60);num=np.zeros((60,3));np.add.at(num,c,w[idx,None]*x)
  prob=np.divide(num,den[:,None],out=np.zeros_like(num),where=den[:,None]>0);coef=np.divide(target,den,out=np.zeros(60),where=den>0)
  p[ai*3:ai*3+3]=target@prob;U[idx,ai*3:ai*3+3]=w[idx,None]*coef[c,None]*(x-prob[c])
 cv=design.covariance(U,np.arange(len(d)))
 for ai,age in enumerate(AGES):
  for j,name in enumerate(['any8','any7','any9']):profiles.append(dict(year=year,age=age,outcome=name,estimate=p[ai*3+j]))
 for j,name in enumerate(['any8','any7','any9']):
  for a in range(5):
   for b in range(5):covs.append(dict(year=year,outcome=name,age_a=AGES[a],age_b=AGES[b],covariance=cv[a*3+j,b*3+j]))
 coverage.append(dict(year=year,complete_cases=int(good.sum())))
 print('Morbidity estimated',year,'complete cases',good.sum(),flush=True)
 del d,design,Y,U;gc.collect()
pd.DataFrame(rows).to_csv(O/'national_annual_estimates.csv',index=False);pd.DataFrame(profiles).to_csv(O/'annual_age_profiles.csv',index=False);pd.DataFrame(covs).to_csv(O/'annual_profile_covariance.csv',index=False);pd.DataFrame(coverage).to_csv(O/'sample_counts.csv',index=False)
ER={'pre':range(2015,2020),'pan':range(2020,2024),'rec':[2024,2025]};pr=pd.DataFrame(profiles);cv=pd.DataFrame(covs);an=pd.DataFrame(rows);levels=[];deltas=[]
lt=pd.read_csv(B/'results/mortality/national_life_tables_pooled_life_tables.csv');lt=lt[(lt.version=='corrected')&(lt.sex=='Overall')]
weights={}
for e in ER:
 z=lt[lt.era==e].set_index('age_start');den=z.loc[20,'lx'];weights[e]=np.array([z[(z.index>=lo)&(z.index<hi)].Lx.sum()/den for lo,hi in [(20,35),(35,50),(50,65),(65,80),(80,999)]])
for outcome in ['any8','any7','any9']:
 ps={};vs={}
 for e,ys in ER.items():
  ps[e]=pr[(pr.outcome==outcome)&pr.year.isin(ys)].groupby('age').estimate.mean().reindex(AGES).to_numpy()
  vs[e]=cv[(cv.outcome==outcome)&cv.year.isin(ys)].groupby(['age_a','age_b']).covariance.sum().unstack().reindex(index=AGES,columns=AGES).to_numpy()/len(ys)**2
  h=weights[e]*(1-ps[e]);levels.append(dict(outcome=outcome,era=e,expected_free_years=h.sum(),prevalence_profiles=ps[e].tolist()))
 for a,b in [('pre','pan'),('pan','rec'),('pre','rec')]:
  w0,w1=weights[a],weights[b];p0,p1=ps[a],ps[b];v0,v1=vs[a],vs[b];d=w1*(1-p1)-w0*(1-p0)
  v=np.diag(w0)@v0@np.diag(w0)+np.diag(w1)@v1@np.diag(w1);prev=-.5*(w0+w1)*(p1-p0);surv=(w1-w0)*(1-.5*(p0+p1))
  se=np.sqrt(v.sum());total=d.sum();frac=d[:3].sum()/total;grad=(np.r_[np.ones(3),np.zeros(2)]*total-d[:3].sum())/total**2;vf=grad@v@grad
  deltas.append(dict(outcome=outcome,comparison=b+'_vs_'+a,change=total,lower=total-1.96*se,upper=total+1.96*se,prevalence_component=prev.sum(),survival_component=surv.sum(),under65=d[:3].sum(),under65_share=frac,share_lower=frac-1.96*np.sqrt(vf),share_upper=frac+1.96*np.sqrt(vf)))
pd.DataFrame(levels).to_csv(O/'Sullivan_levels.csv',index=False);pd.DataFrame(deltas).to_csv(O/'Sullivan_changes.csv',index=False)
print(pd.DataFrame(deltas).query("comparison=='rec_vs_pre'").to_string(index=False),flush=True)
