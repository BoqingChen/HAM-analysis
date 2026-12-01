"""Hispanic and Asian older-age mortality estimation. Run from any directory with NumPy and pandas.

Brass refits use single-age observed inputs and the current population series.
Below 65, retain the preceding abridged life-table schedule exactly. Join at
65 to the single-age comparison model. Official White schedules are fixed
reference inputs. No target Hispanic/Asian life expectancy is fitted.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2];I=ROOT/'data/older_age';O=ROOT/'results/older_age';Q=Path(__import__('tempfile').mkdtemp(prefix='older_age_checks_'))
for p in [O,Q]:p.mkdir(parents=True, exist_ok=True)
TARGET=['Hispanic, any race','Non-Hispanic Asian'];KEEP=TARGET+['Non-Hispanic White','Non-Hispanic Black']
SEX=['Overall','Male','Female'];ERAS={'pre':list(range(2015,2020)),'pan':list(range(2020,2024)),'rec':[2024,2025]}
COMPS={'pan_vs_pre':('pre','pan'),'rec_vs_pan':('pan','rec'),'rec_vs_pre':('pre','rec')}
COARSE=np.r_[0,1,np.arange(5,90,5)]
AGES=np.r_[COARSE[COARSE<65],np.arange(65,121)]
WIDTH=np.r_[np.diff(AGES),1.];AX=WIDTH/2;AX[0]=.1;AX[1]=2.
CHECK=[]
def check(name,error,tol=1e-7):
 CHECK.append(dict(check=name,maximum_error=float(error),tolerance=tol,passed=bool(error<=tol)))
 if error>tol:raise AssertionError((name,error,tol))
def read(name):return pd.read_csv(I/name)
def save(df,name):df.to_csv(O/name,index=False);return df
def band(a):return '0-19' if a<20 else '20-34' if a<35 else '35-49' if a<50 else '50-64' if a<65 else '65-79' if a<80 else '80+'
def age19(a):return 0 if a==0 else 1 if a<5 else 85 if a>=85 else a//5*5
def expit(x):return 1/(1+np.exp(-np.asarray(x)))
def logit(x):return np.log(np.asarray(x)/(1-np.asarray(x)))

def fit_many(x,y):
 """Equal-age binomial quasi-likelihood; every draw refits both parameters."""
 y=np.atleast_2d(y);x=np.asarray(x);n=len(x)
 theta=np.c_[logit(y.mean(axis=1)),np.zeros(len(y))]
 for iteration in range(60):
  p=expit(theta[:,0,None]+theta[:,1,None]*x);r=p-y;v=p*(1-p)
  g0=r.sum(axis=1);g1=(r*x).sum(axis=1)
  h0=v.sum(axis=1);h1=(v*x).sum(axis=1);h2=(v*x*x).sum(axis=1);det=h0*h2-h1*h1
  step=np.c_[(h2*g0-h1*g1)/det,(-h1*g0+h0*g1)/det]
  theta-=step
  if np.max(abs(step))<1e-10:break
 score=np.max(abs(np.c_[(expit(theta[:,0,None]+theta[:,1,None]*x)-y).sum(axis=1),((expit(theta[:,0,None]+theta[:,1,None]*x)-y)*x).sum(axis=1)]))/n
 if not np.isfinite(theta).all() or score>1e-8:raise ArithmeticError(('fit did not converge',score))
 return theta,score

def life(mx):
 q=WIDTH*mx/(1+(WIDTH-AX)*mx)
 l=np.concatenate([np.ones(q.shape[:-1]+(1,)),np.cumprod(1-q,axis=-1)],axis=-1)
 L=WIDTH*l[...,:-1]-(WIDTH-AX)*l[...,:-1]*q
 T=np.cumsum(L[...,::-1],axis=-1)[...,::-1]
 return dict(mx=mx,qx=q,lx=l[...,:-1],Lx=L,ex=T/l[...,:-1],terminal_survivors=l[...,-1])
def metrics(lt):
 r={f'e{a}':lt['ex'][...,list(AGES).index(a)] for a in [0,20,65,85]}
 r['working_age_25_65']=lt['Lx'][...,(AGES>=25)&(AGES<65)].sum(axis=-1)/lt['lx'][...,list(AGES).index(25)]
 return r

base=read('baseline_annual_inputs.csv')
fine=read('annual_single_age_counts_population.csv')
factors=read('classification_factors.csv')
white=read('annual_white_reference.csv')
_data={};_white={};POINT={};PARAM=[];ALIGN=[]
for g in TARGET:
 for s in SEX:
  for y in range(2015,2026):
   z=fine[(fine.group==g)&(fine.sex==s)&(fine.year==y)].set_index('age').reindex(range(86))
   ff=factors[(factors.group==g)&(factors.sex==s)].set_index('age').primary_factor.reindex(range(85)).to_numpy()
   d=z.known_age_deaths.to_numpy()[:85]*float(z.iloc[0].unknown_age_adjustment)*ff
   p=z.population_raw.to_numpy()
   b=base[(base.group==g)&(base.sex==s)&(base.year==y)].set_index('age_start').reindex(COARSE)
   # Keep the exact current input schedule below 65; the fine inputs determine
   # the fitting and observed old-age span independently.
   for a in range(35,75,5):ALIGN.append(dict(group=g,sex=s,year=y,age_start=a,current_adjusted_count=b.loc[a,'deaths'],fine_adjusted_count=d[a:a+5].sum(),difference=d[a:a+5].sum()-b.loc[a,'deaths']))
   _data[g,s,y]=(d,p,b.deaths.to_numpy(),b['pop'].to_numpy())
for s in SEX:
 for y in range(2015,2026):
  z=white[(white.sex==s)&(white.year==y)].set_index('age').reindex(range(121))
  _white[s,y]=(z.reference_q.to_numpy(),z.reference_exposure.to_numpy())

def inputs(g,s,ys):
 ds=[];ps=[];bs=[];bps=[];wms=[];wps=[]
 for y in ys:
  d,p,b,bp=_data[g,s,y];ds.append(d);ps.append(p);bs.append(b);bps.append(bp)
  wq,wp=_white[s,y];wms.append(wq/(1-.5*wq));wps.append(wp)
 d=np.sum(ds,axis=0);p=np.sum(ps,axis=0);b=np.sum(bs,axis=0);bp=np.sum(bps,axis=0)
 wm=np.average(np.array(wms),axis=0,weights=np.array(wps));wq=wm/(1+.5*wm)
 return d,p,b,bp,wq

def construct(d,p,b,bp,wq):
 d=np.atleast_2d(d);b=np.atleast_2d(b)
 observed=d/p[:85];oq=observed/(1+.5*observed)
 aa=np.arange(45,81);theta,score=fit_many(logit(wq[aa]),oq[:,aa])
 pred=expit(theta[:,0,None]+theta[:,1,None]*logit(wq))
 raw=np.c_[oq,np.zeros((len(d),36))]
 blend=np.clip((np.arange(121)-75)/6,0,1)
 q=(1-blend)*raw+blend*pred
 modelm=q/(1-.5*q)
 mx=np.c_[b[:,:len(COARSE[COARSE<65])]/bp[:len(COARSE[COARSE<65])],modelm[:,65:121]]
 lt=life(mx)
 return lt,theta,score,modelm

levels=[];annual=[];single=[];coarse=[];inp=[]
for g in TARGET:
 for s in SEX:
  for key,ys in list(ERAS.items())+[(str(y),[y]) for y in range(2015,2026)]:
   d,p,b,bp,wq=inputs(g,s,ys);lt,theta,score,mm=construct(d,p,b,bp,wq)
   lt={k:(v[0] if np.ndim(v)>0 else v) for k,v in lt.items()};mm=mm[0]
   POINT[g,s,key]=(lt,mm,d,p,b,bp,wq)
   PARAM.append(dict(group=g,sex=s,era_or_year=key,alpha=theta[0,0],beta=theta[0,1],score_residual=score,fit_age_start=45,fit_age_end=80,weights='equal_age',population='intercensal_to_2019_Vintage2025_from_2020'))
   check(f'tail remainder {g} {s} {key}',float(lt['terminal_survivors']),1e-6)
   vals=metrics(lt)
   dest=levels if key in ERAS else annual
   for metric,value in vals.items():dest.append(dict(scope='racial_life_tables_race',version='corrected',group=g,sex=s,**({'era':key} if key in ERAS else {'year':int(key)}),measure=metric,estimate=float(value)))
   for j,a in enumerate(AGES):
    single.append(dict(group=g,sex=s,era_or_year=key,age_start=int(a),interval_width=WIDTH[j],interval_ax=AX[j],**{k:float(lt[k][j]) for k in ['mx','qx','lx','Lx','ex']}))
   if key in ERAS:
    for a in COARSE:
     ix=np.where((AGES>=a)&(AGES<(a+5 if a>=5 and a<85 else 1 if a==0 else 5 if a==1 else 121)))[0]
     j=ix[0];l=lt['lx'][j];nxt=lt['lx'][ix[-1]+1] if ix[-1]+1<len(AGES) else 0
     L=lt['Lx'][ix].sum();q=1-nxt/l;m=(l-nxt)/L
     obs=b[list(COARSE).index(a)]/bp[list(COARSE).index(a)] if a<65 else d[a:min(a+5,85)].sum()/p[a:min(a+5,85)].sum() if a<85 else np.nan
     coarse.append(dict(group=g,sex=s,era=key,age_start=int(a),mx=m,qx=q,lx=l,Lx=L,ex=lt['ex'][j],observed_classification_adjusted_rate=obs,modeled_older_age=a>=65))
   else:
    y=int(key);oldrows=base[(base.group==g)&(base.sex==s)&(base.year==y)]
    for rr in oldrows.itertuples():
     a=int(rr.age_start);row=rr._asdict();row.pop('Index',None)
     row['previous_population_corrected']=row['population_corrected'];row['population_corrected']=row['pop']
     row['previous_deaths']=row['deaths']
     if 75<=a<85:row['deaths']=d[a:a+5].sum()
     # The 85+ observed input is retained as a count, not multiplied by an
     # inappropriate single 85+ classification factor. Its rate is modeled.
     row['modeled_rate_per_person_year']=float(d[a:a+5].sum()/p[a:a+5].sum()) if a<85 and a>=65 else float(rr.deaths/rr.pop) if a<65 else 1/float(vals['e85'])
     if a>=65 and a<85:row['modeled_rate_per_person_year']=float(np.sum(mm[a:a+5]*p[a:a+5])/p[a:a+5].sum())
     if a>=65:row['population_corrected']=row['deaths']/row['modeled_rate_per_person_year']
     row['exposure_basis']='effective exposure implied by adjusted count / modeled rate' if a>=65 else 'current Census exposure'
     row['rate_source']='Brass_splice_or_observed_single_age' if a>=65 else 'previous_abridged_schedule'
     row['terminal_remaining_years']=float(vals['e85']) if a==85 else np.nan
     inp.append(row)
   print('Point',g,s,key,round(float(vals['e65']),5),flush=True)

alignment=pd.DataFrame(ALIGN);alignment.to_csv(Q/'fine_to_current_count_alignment.csv',index=False)
check('35-74 single-age counts agree with current controls',alignment.difference.abs().max(),1e-6)
oldlev=read('retained_racial_life_tables_race_era_levels.csv');unchanged=oldlev[(oldlev.version=='corrected')&~oldlev.group.isin(TARGET)]
lev=save(pd.concat([pd.DataFrame(levels),unchanged],ignore_index=True),'racial_life_tables_race_era_levels.csv')
save(pd.DataFrame(annual),'racial_life_tables_race_annual_levels.csv')
oldtab=read('retained_racial_life_tables_race_pooled_life_tables.csv');save(pd.concat([pd.DataFrame(coarse),oldtab[~oldtab.group.isin(TARGET)]],ignore_index=True),'racial_life_tables_race_pooled_life_tables.csv')
save(pd.DataFrame(single),'racial_life_tables_Hispanic_Asian_detailed_life_tables.csv')
save(pd.DataFrame(PARAM),'racial_life_tables_Hispanic_Asian_model_parameters.csv')
save(pd.concat([pd.DataFrame(inp),base[~base.group.isin(TARGET)]],ignore_index=True),'racial_life_tables_race_annual_inputs.csv')
changes=[]
for (g,s,m),z in lev.groupby(['group','sex','measure']):
 v=z.set_index('era').estimate
 for c,(a,b) in COMPS.items():changes.append(dict(scope='racial_life_tables_race',version='corrected',group=g,sex=s,measure=m,comparison=c,estimate=v[b]-v[a]))
chg=save(pd.DataFrame(changes),'racial_life_tables_race_era_changes.csv')
# Conditional count intervals. Draw adjusted count intensities as in the
# preceding the older-age model intervals, hold population and reference inputs fixed, and
# refit the old-age model in every draw. Fine counts also drive the matching
# lower-age broad cell, so fitting/lower-age uncertainty is not independent.
draws=10000;ci=[];rng=np.random.default_rng(20261128);drawsave={}
for g in TARGET:
 for s in SEX:
  byera=[]
  for e,ys in ERAS.items():
   d,p,b,bp,wq=inputs(g,s,ys);out={k:[] for k in metrics(POINT[g,s,e][0])}
   for start in range(0,draws,500):
    n=min(500,draws-start);dd=np.broadcast_to(d,(n,85)).copy();dd[:,35:85]=rng.poisson(d[35:85],size=(n,50))
    bd=rng.poisson(b,size=(n,len(b))).astype(float)
    for a in range(35,65,5):bd[:,list(COARSE).index(a)]=dd[:,a:a+5].sum(axis=1)
    lt,_,score,_=construct(dd,p,bd,bp,wq)
    for metric,value in metrics(lt).items():out[metric].append(value)
   out={k:np.concatenate(v) for k,v in out.items()};byera.append(out)
   for m,vals in out.items():
    lo,hi=np.quantile(vals,[.025,.975]);ci.append(dict(scope='race',group=g,sex=s,measure=m,kind='level',era_or_comparison=e,estimate=float(metrics(POINT[g,s,e][0])[m]),lower=lo,upper=hi,n_draws=draws,model_refitted=True))
  for c,(a,b) in COMPS.items():
   for m in byera[0]:
    vals=byera[list(ERAS).index(b)][m]-byera[list(ERAS).index(a)][m];lo,hi=np.quantile(vals,[.025,.975]);est=float(chg[(chg.group==g)&(chg.sex==s)&(chg.measure==m)&(chg.comparison==c)].iloc[0].estimate)
    ci.append(dict(scope='race',group=g,sex=s,measure=m,kind='difference',era_or_comparison=c,estimate=est,lower=lo,upper=hi,n_draws=draws,model_refitted=True))
  print('10,000-draw refit intervals complete',g,s,flush=True)
oldci=read('retained_racial_life_tables_race_conditional_count_intervals.csv');oldci=oldci[~oldci.group.isin(TARGET)]
save(pd.concat([pd.DataFrame(ci),oldci],ignore_index=True),'racial_life_tables_race_conditional_count_intervals.csv')

# Age decomposition on the common mixed-resolution rate path, with the
# already fitted end-point schedules fixed. Include all older-age effects in
# their corresponding age group; no national closing ratio is re-used.
t,w=np.polynomial.legendre.leggauss(96);t=(t+1)/2;w=w/2;agesout=[]
for g in TARGET:
 for s in SEX:
  m0=POINT[g,s,'pre'][0]['mx'];m1=POINT[g,s,'rec'][0]['mx'];path=m0[None,:]+t[:,None]*(m1-m0)
  grad=[]
  for j in range(len(AGES)):
   z=path.astype(complex);z[:,j]+=1e-20j;grad.append(np.sum(w*life(z)['ex'][:,0].imag/1e-20))
  val=np.array(grad)*(m1-m0)
  check(f'Age contribution closure {g} {s}',abs(val.sum()-(metrics(POINT[g,s,'rec'][0])['e0']-metrics(POINT[g,s,'pre'][0])['e0'])),1e-7)
  for a in COARSE:agesout.append(dict(group=g,sex=s,age_start=int(a),contribution_years=val[np.array([age19(x)==a for x in AGES])].sum(),closing_ratio_component=0.))
oldage=read('retained_racial_life_tables_race_net_age_contributions.csv')
save(pd.concat([pd.DataFrame(agesout),oldage[~oldage.group.isin(TARGET)]],ignore_index=True),'racial_life_tables_race_net_age_contributions.csv')
pd.DataFrame(CHECK).to_csv(Q/'racial_life_tables_checks.csv',index=False)
(Q/'racial_life_tables_configuration.json').write_text(json.dumps(dict(target_groups=TARGET,retained_groups=KEEP,excluded_groups=['AIAN','NHOPI'],population='2010-2020 intercensal through 2019; Vintage2025 from 2020',fit_ages=[45,80],fit_weights='equal_age',observed_to_model_transition='ages76-81; weights1/6..1',reference_policy='same-year modern White when available; 2019 for2015-17 and2024 for2025',pooled_reference='exposure-weighted central rates; pooled85+ exposures repeated in tail',below65='exact previous abridged schedule',ci_draws=draws,seed=20261128,ci='conditional Poisson on adjusted count intensities; refit each draw',all_checks_passed=all(x['passed'] for x in CHECK)),indent=2),encoding='utf-8')
print(chg.query("sex=='Overall' and comparison=='rec_vs_pre' and measure in ['e0','e65']").to_string(index=False),flush=True)
