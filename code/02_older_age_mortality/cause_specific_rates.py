"""Current 21-cause rates with the same Hispanic/Asian old-age adjustment.

The supplied current broad cause margins are retained. Five-year Asian 2025
counts are reconstructed within downloaded bounds, not recovered as observed
single-age cause counts. Within five-year cause shares are held constant.
"""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];I=ROOT/'data/older_age';O=ROOT/'results/older_age';Q=Path(__import__('tempfile').mkdtemp(prefix='older_age_checks_'))
from scipy.optimize import milp,Bounds,LinearConstraint

TARGET=['Hispanic, any race','Non-Hispanic Asian'];KEEP=TARGET+['Non-Hispanic White','Non-Hispanic Black']
ERAS={'pre':list(range(2015,2020)),'pan':list(range(2020,2024)),'rec':[2024,2025]}
COMPS={'pan_vs_pre':('pre','pan'),'rec_vs_pan':('pan','rec'),'rec_vs_pre':('pre','rec')}
COARSE=np.r_[0,1,np.arange(5,90,5)]
def read(n):return pd.read_csv(I/n)
def band(a):return '0-19' if a<20 else '20-34' if a<35 else '35-49' if a<50 else '50-64' if a<65 else '65-79' if a<80 else '80+'
def age19(a):return 0 if a==0 else 1 if a<5 else 85 if a>=85 else a//5*5

current=read('current21_annual_broad_counts.csv');base=read('baseline_annual_inputs.csv')
defs=read('current21_cause_definitions.csv').set_index('cause_id')
ids=[c for c in defs.index if c!='ALL'];named=[c for c in ids if c!='OTHER_FIGURE']
netids=['C04','C13','C14','C20','C06','C15']
rawids=[c for c in named if c not in ['DRUG','C03']]
codes=defs.official_GR113_code.to_dict() if 'official_GR113_code' in defs else {'C04':'GR113-054','C05':'GR113-019','C06':'GR113-112','C07':'GR113-070','C08':'GR113-082','C09':'GR113-052','C10':'GR113-046','C11':'GR113-076','C12':'GR113-097','C13':'GR113-093','C14':'GR113-124','C15':'GR113-051','C16':'GR113-069','C17':'GR113-010','C18':'GR113-047','C20':'GR113-127','C22':'GR113-137','C28':'GR113-016'}
ages=['< 1 year','1-4 years']+[f'{a}-{a+4} years' for a in range(5,100,5)]+['100+ years']
av={a:0 if a.startswith('<') else int(a.split('-')[0].replace('+ years','')) for a in ages}
q=read('Asian2025_fine_count_bounds.csv')
fine=read('annual_single_age_counts_population.csv')
factors=read('classification_factors.csv');check=[];rows=[];sourceassign=[]
for sex,code in [('Male','M'),('Female','F')]:
 g=q[q['Sex Code']==code].set_index(['Five-Year Age Groups','kind','category']);labels=[];lo=[];hi=[]
 for age in ages:
  entries=[('ALL','allcause','TOTAL'),('DRUG','drug_alcohol_induced','D'),('C03','drug_alcohol_induced','A')]+[('raw:'+codes[c],'top25_rankable',codes[c]) for c in rawids]+[('ov:'+codes[c],'top25_priority_overlap',codes[c]) for c in netids]
  for var,kind,cat in entries:
   r=g.loc[(age,kind,cat)];labels.append((age,var));lo.append(float(r.new_snapshot_lower));hi.append(float(r.new_snapshot_upper))
 ix={v:i for i,v in enumerate(labels)};n=len(labels);lo=np.array(lo);hi=np.array(hi);target=np.clip(5,lo,hi);mat=[];lbs=[];ubs=[]
 def add(ex,l=-np.inf,u=0):
  row=np.zeros(n)
  for k,v in ex.items():row[ix[k]]+=v
  mat.append(row);lbs.append(l);ubs.append(u)
 def expr(age,c):
  if c in ['ALL','DRUG','C03']:return {(age,c):1}
  if c=='OTHER_FIGURE':
   out={(age,'ALL'):1}
   for cc in named:
    for k,v in expr(age,cc).items():out[k]=out.get(k,0)-v
   return out
  out={(age,'raw:'+codes[c]):1}
  if c in netids:out[age,'ov:'+codes[c]]=-1
  return out
 for age in ages:
  for c in netids:add({(age,'ov:'+codes[c]):1,(age,'raw:'+codes[c]):-1})
  add({k:-v for k,v in expr(age,'OTHER_FIGURE').items()})
  add({**{(age,'ov:'+codes[c]):1 for c in netids},(age,'DRUG'):-1,(age,'C03'):-1})
  add({(age,'ov:'+codes['C04']):1,(age,'ov:'+codes['C13']):1,(age,'C03'):-1})
  add({(age,'ov:'+codes['C20']):1,(age,'ov:'+codes['C15']):1,(age,'DRUG'):-1})
 # Preserve every current displayed broad known-age count, including the
 # residual. These are allocation margins, not newly observed fine counts.
 cur=current[(current.group=='Non-Hispanic Asian')&(current.sex==sex)&(current.year==2025)]
 for r in cur.itertuples():
  ex={}
  for age in ages:
   if band(av[age])==r.age_group:
    for k,v in expr(age,r.cause_id).items():ex[k]=ex.get(k,0)+v
  add(ex,float(r.known_age_deaths),float(r.known_age_deaths))
 # Also preserve the existing all-cause five-year margins used by the older-age model.
 z=fine[(fine.group=='Non-Hispanic Asian')&(fine.sex==sex)&(fine.year==2025)].copy();z['age_start']=z.age.map(age19)
 for aa,count in z.groupby('age_start').known_age_deaths.sum().items():
  if aa<35:continue
  ex={(age,'ALL'):1 for age in ages if age19(av[age])==aa};add(ex,count,count)
 M=np.array(mat);E=np.eye(n);constraints=np.vstack([np.c_[M,np.zeros_like(M)],np.c_[E,-E],np.c_[-E,-E]])
 fit=milp(np.r_[np.zeros(n),np.ones(n)],integrality=np.r_[np.ones(n),np.zeros(n)],bounds=Bounds(np.r_[lo,np.zeros(n)],np.r_[hi,np.full(n,np.inf)]),constraints=LinearConstraint(constraints,np.r_[lbs,np.full(2*n,-np.inf)],np.r_[ubs,target,-target]),options={'time_limit':45})
 if not fit.success:raise RuntimeError(('Asian2025 joint reconstruction',sex,fit.message))
 x=np.rint(fit.x[:n]);v=dict(zip(labels,x));un=dict(zip(labels,lo<hi))
 err=max(float(np.maximum(M@x-np.array(ubs),0).max()),float(np.maximum(np.array(lbs)-M@x,0).max()))
 assert err<1e-6 and (x>=lo).all() and (x<=hi).all()
 for age in ages:
  for c in ids:
   ex=expr(age,c);count=sum(v[k]*val for k,val in ex.items());assert count>=0
   rows.append(dict(year=2025,sex=sex,group='Non-Hispanic Asian',age_start=age19(av[age]),fine_age=age,cause_id=c,known_age_deaths=count,has_suppressed_source_input=any(un[k] for k in ex)))
 for j,(age,var) in enumerate(labels):sourceassign.append(dict(sex=sex,age=age,variable=var,lower=lo[j],upper=hi[j],assigned=x[j]))
 check.append(dict(check='Asian2025 bounded count reconstruction '+sex,maximum_error=err,passed=True))
 print('Asian2025 cause reconstruction',sex,'complete',flush=True)
pd.DataFrame(sourceassign).to_csv(Q/'Asian2025_cause_source_assignments.csv',index=False)
new=pd.DataFrame(rows).groupby(['year','sex','group','age_start','cause_id'],as_index=False).agg(known_age_deaths=('known_age_deaths','sum'),has_suppressed_source_input=('has_suppressed_source_input','any'))
# Apply the PREVIOUS factors here; the new75+ adjustment is applied uniformly
# at the finer stage below, so there is no double adjustment.
ff=fine[fine.year==2025].copy();ff['age_start']=ff.age.map(age19)
fac=factors.copy();fac['age_start']=fac.age.map(age19)
oldf=fac.groupby(['group','sex','age_start']).primary_factor.first().rename('old_factor').reset_index();oldf.loc[oldf.age_start>=75,'old_factor']=1
unk=ff.groupby(['group','sex']).unknown_age_adjustment.first().rename('unknown_age_factor').reset_index()
new=new.merge(oldf,on=['group','sex','age_start'],how='left').merge(unk,on=['group','sex'])
new.old_factor=new.old_factor.fillna(1);new['analysis_deaths']=new.known_age_deaths*new.old_factor*new.unknown_age_factor
historical=read('current21_Asian_historical_five_year_counts.csv')
cols=['year','sex','group','age_start','cause_id','analysis_deaths','has_suppressed_source_input']
h=read('current21_Hispanic_annual_five_year_counts.csv')
# Reconcile the Hispanic2025 HIV85+ allocation with the observed80+ margin.
# Preserve the observed80-84 cell, all-cause counts, and every other cause.
# A former fine-cell allocation exceeded the independently observed margin.
for sx in ['Male','Female']:
 margin=current[(current.group=='Hispanic, any race')&(current.sex==sx)&(current.year==2025)&(current.age_group=='80+')&(current.cause_id=='C28')]
 assert len(margin)==1
 target=float(margin.iloc[0].analysis_deaths)
 selected=(h.group=='Hispanic, any race')&(h.sex==sx)&(h.year==2025)&(h.age_start>=80)&(h.cause_id=='C28')
 tail=selected&(h.age_start==85)
 remainder=(h.group=='Hispanic, any race')&(h.sex==sx)&(h.year==2025)&(h.age_start==85)&(h.cause_id=='OTHER_FIGURE')
 assert tail.sum()==1 and remainder.sum()==1
 excess=float(h.loc[selected,'analysis_deaths'].sum()-target)
 revised=float(h.loc[tail,'analysis_deaths'].iloc[0]-excess)
 assert excess>=-1e-7 and revised>=-1e-7
 h.loc[tail,'analysis_deaths']=max(0,revised)
 h.loc[remainder,'analysis_deaths']+=excess
 assert abs(h.loc[selected,'analysis_deaths'].sum()-target)<1e-7
finecause=pd.concat([h[cols],historical[cols],new[cols]],ignore_index=True)
assert set(finecause.cause_id)==set(ids) and not finecause.duplicated(['year','sex','group','age_start','cause_id']).any()
finecause[finecause.age_start>=65].to_csv(O/'racial_life_tables_current21_five_year_cause_inputs.csv',index=False)

# Each five-year cause distribution is kept constant within that observed
# age interval. At85+, retain its observed85+ shares across the modeled tail.
tables=pd.read_csv(O/'racial_life_tables_Hispanic_Asian_detailed_life_tables.csv')
annualinputs=pd.read_csv(O/'racial_life_tables_race_annual_inputs.csv')
out=[];annualbroad=[]
for (g,s,y),c in finecause.groupby(['group','sex','year']):
 mat=c.pivot(index='age_start',columns='cause_id',values='analysis_deaths').reindex(index=COARSE,columns=ids).fillna(0)
 control=base[(base.group==g)&(base.sex==s)&(base.year==y)].set_index('age_start').reindex(COARSE)
 err=float(abs(mat.loc[COARSE>=35].sum(axis=1)-control.loc[COARSE>=35,'deaths']).max());assert err<1e-6,(g,s,y,err)
 # Fine-age cause inputs are observed/allocated only at five-year resolution.
 # Derive cause-specific corrected rates from the same modeled schedule and
 # retain source counts separately from model-implied numerators.
 raw=fine[(fine.group==g)&(fine.sex==s)&(fine.year==y)].set_index('age').reindex(range(86))
 effective=annualinputs[(annualinputs.group==g)&(annualinputs.sex==s)&(annualinputs.year==y)].set_index('age_start')
 lt=tables[(tables.group==g)&(tables.sex==s)&(tables.era_or_year.astype(str)==str(y))].set_index('age_start')
 era='pre' if y<=2019 else 'pan' if y<=2023 else 'rec'
 for a in COARSE:
  if a<65:continue
  shares=mat.loc[a]/mat.loc[a].sum() if mat.loc[a].sum()>0 else np.zeros(len(ids))
  if a<65:
   model_count=mat.loc[a].to_numpy();pop=float(control.loc[a,'pop']);adjusted=mat.loc[a].to_numpy()
  elif a<85:
   aa=np.arange(a,a+5);pop=float(raw.loc[aa,'population_raw'].sum());allmodel=float((lt.loc[aa,'mx'].to_numpy()*raw.loc[aa,'population_raw'].to_numpy()).sum())
   model_count=shares.to_numpy()*allmodel
   factor=float(factors[(factors.group==g)&(factors.sex==s)&(factors.age==a)].iloc[0].primary_factor) if a>=75 else 1.
   adjusted=mat.loc[a].to_numpy()*factor
  else:
   pop=float(control.loc[85,'pop']);allmodel=pop/float(lt.loc[85,'ex']);model_count=shares.to_numpy()*allmodel;adjusted=mat.loc[a].to_numpy()
  rawpop=pop;pop=float(effective.loc[a,'population_corrected'])
  for j,cid in enumerate(ids):out.append(dict(group=g,sex=s,year=int(y),era=era,age_start=int(a),age_group=band(a),cause_id=cid,population=pop,population_raw=rawpop,previous_adjusted_deaths=float(mat.loc[a,cid]),classification_adjusted_deaths=float(adjusted[j]),model_implied_deaths=float(model_count[j]),rate_per_100000=float(1e5*adjusted[j]/pop),cause_share_resolution='five_year' if a<85 else 'pooled85plus',older_age_rate_corrected=a>=65,has_suppressed_source_input=bool(c[(c.age_start==a)&(c.cause_id==cid)].iloc[0].has_suppressed_source_input),model_assisted_2015_2017=(y<2018 and g!='Hispanic, any race'),modeled2025_single_ages=y==2025))
annual=pd.DataFrame(out)
annual.to_csv(O/'racial_life_tables_current21_annual_age_specific_cause_rates.csv',index=False)
# Pooled-era companion uses the actual pooled model, rather than averaging
# annual fitted schedules. Its21 rates add exactly to older_age life-table mx.
ltpool=pd.read_csv(O/'racial_life_tables_race_pooled_life_tables.csv')
cp=annual.groupby(['group','sex','era','age_start','cause_id'],as_index=False).agg(classification_adjusted_deaths=('classification_adjusted_deaths','sum'),population_raw=('population_raw','sum'))
pc=[]
for (g,s,e,a),z in cp.groupby(['group','sex','era','age_start']):
 total=z.classification_adjusted_deaths.sum();m=float(ltpool[(ltpool.group==g)&(ltpool.sex==s)&(ltpool.era==e)&(ltpool.age_start==a)].iloc[0].mx);effective=total/m if total>0 else float(z.population_raw.iloc[0]);ny=len(ERAS[e])
 for rr in z.itertuples():pc.append(dict(group=g,sex=s,era=e,age_start=a,cause_id=rr.cause_id,classification_adjusted_deaths=rr.classification_adjusted_deaths,population_raw=rr.population_raw,effective_population=effective,rate_per_100000=1e5*rr.classification_adjusted_deaths/effective,mean_annual_deaths=rr.classification_adjusted_deaths/ny,rate_basis='pooled-era life-table equivalent central rate'))
pc=pd.DataFrame(pc);pc.to_csv(O/'racial_life_tables_current21_pooled_era_age_specific_cause_rates.csv',index=False)
cl=pc.groupby(['group','sex','era','age_start']).rate_per_100000.sum().reset_index().merge(ltpool[['group','sex','era','age_start','mx']],on=['group','sex','era','age_start']);pe=float(abs(cl.rate_per_100000-1e5*cl.mx).max());assert pe<1e-7
check.append(dict(check='Pooled21 cause rates sum to the pooled life-table central rate',maximum_error=pe,passed=True))
# Annual broad rates use actual population weighting within a broad age band;
# era rates are equal-weight means of annual rates, as in the current figures.
gkeys=['group','sex','year','era','age_group','cause_id']
broad=annual.groupby(gkeys,as_index=False).agg(model_implied_deaths=('model_implied_deaths','sum'),source_adjusted_deaths=('classification_adjusted_deaths','sum'),population=('population','sum'),population_raw=('population_raw','sum'),has_suppressed_source_input=('has_suppressed_source_input','any'))
broad['rate_per_100000']=1e5*broad.source_adjusted_deaths/broad.population
# Include ALL as a checking row, not as an additional cause component.
allb=broad.groupby(gkeys[:-1],as_index=False).agg(model_implied_deaths=('model_implied_deaths','sum'),source_adjusted_deaths=('source_adjusted_deaths','sum'),population=('population','first'),population_raw=('population_raw','first'),has_suppressed_source_input=('has_suppressed_source_input','any'));allb['cause_id']='ALL';allb['rate_per_100000']=1e5*allb.source_adjusted_deaths/allb.population
broad=pd.concat([broad,allb],ignore_index=True)
broad.to_csv(O/'racial_life_tables_current21_annual_broad_cause_rates.csv',index=False)
means=broad.groupby(['group','sex','era','age_group','cause_id'],as_index=False).agg(rate_per_100000=('rate_per_100000','mean'),source_mean_annual_deaths=('source_adjusted_deaths','mean'),model_implied_mean_annual_deaths=('model_implied_deaths','mean'),mean_population=('population','mean'),has_suppressed_source_input=('has_suppressed_source_input','any'))
means.to_csv(O/'racial_life_tables_current21_era_cause_rate_levels.csv',index=False)
records=[]
for key,z in means.groupby(['group','sex','age_group','cause_id']):
 z=z.set_index('era')
 for comp,(a,b) in COMPS.items():
  r0=z.loc[a,'rate_per_100000'];r1=z.loc[b,'rate_per_100000'];obs=z.loc[b,'source_mean_annual_deaths'];exp=obs*r0/r1 if r1>0 else r0*z.loc[b,'mean_population']/1e5
  records.append(dict(zip(['group','sex','age_group','cause_id'],key))|dict(comparison=comp,observed=obs,at_earlier_rates=exp,rate_earlier=r0,rate_later=r1,percentage_change=100*(r1/r0-1) if r0>0 else np.nan,rate_basis='mean annual rate; older-age all-cause correction shared across causes'))
newrates=pd.DataFrame(records);previous=read('retained_racial_life_tables_current21_broad_cause_rates.csv')
# Freeze White/Black and all lower-age rates exactly, including their original
# era averaging convention and any historical source reconciliation.
newrates=newrates[newrates.age_group.isin(['65-79','80+'])]
frozen=previous[(~previous.group.isin(TARGET))|(~previous.age_group.isin(['65-79','80+']))]
combined=pd.concat([frozen,newrates],ignore_index=True)
combined.to_csv(O/'racial_life_tables_current21_broad_cause_rates.csv',index=False)
closure=combined[combined.cause_id!='ALL'].groupby(['group','sex','age_group','comparison'])[['rate_earlier','rate_later']].sum()-combined[combined.cause_id=='ALL'].set_index(['group','sex','age_group','comparison'])[['rate_earlier','rate_later']]
err=float(closure.abs().to_numpy().max());assert err<1e-6,err
check.append(dict(check='21 causes sum to all cause in all broad comparisons',maximum_error=err,passed=True))
rr=[]
for name,mask in [('all',combined.age_group.notna()),('65+',combined.age_group.isin(['65-79','80+'])),('20-64',combined.age_group.isin(['20-34','35-49','50-64']))]:
 t=combined[mask].groupby(['group','cause_id','comparison'])[['observed','at_earlier_rates']].sum().reset_index();t['age_group']=name;t['percentage_change']=100*(t.observed/t.at_earlier_rates-1);t['mean_annual_difference']=t.observed-t.at_earlier_rates;rr.append(t)
pd.concat(rr).to_csv(O/'racial_life_tables_current21_cause_mortality_ratios.csv',index=False)

# Indirect comparisons retain the adjusted source counts. Effective exposures
# express the common old-age rate correction; they are not Census headcounts.
pooled=annualinputs[annualinputs.group.isin(TARGET)&annualinputs.sex.isin(['Male','Female'])].groupby(['group','sex','era','age_start'],as_index=False).deaths.sum()
pooled=pooled.merge(ltpool[['group','sex','era','age_start','mx']],on=['group','sex','era','age_start'],validate='one_to_one');pooled['rate']=pooled.mx;pooled['population']=pooled.deaths/pooled.rate
own=pooled.copy();own['age_group']=own.age_start.map(band);own=own[own.age_start>=65].groupby(['group','sex','era','age_group'])[['deaths','population']].sum().reset_index();ar=[]
for key,z in own.groupby(['group','sex','age_group']):
 z=z.set_index('era')
 for comp,(a,b) in COMPS.items():
  r0=z.loc[a,'deaths']/z.loc[a,'population'];r1=z.loc[b,'deaths']/z.loc[b,'population'];obs=z.loc[b,'deaths']/len(ERAS[b]);exp=r0*z.loc[b,'population']/len(ERAS[b])
  ar.append(dict(zip(['group','sex','age_group'],key))|dict(comparison=comp,observed=obs,at_prepandemic_rates=exp,rate_earlier=1e5*r0,rate_later=1e5*r1,percentage_change=100*(r1/r0-1)))
oa=read('retained_racial_life_tables_race_sex_broad_allcause_rates.csv');oa=oa[(~oa.group.isin(TARGET))|(~oa.age_group.isin(['65-79','80+']))]
pd.concat([oa,pd.DataFrame(ar)],ignore_index=True).to_csv(O/'racial_life_tables_race_sex_broad_allcause_rates.csv',index=False)
pre=pooled[pooled.era=='pre'][['group','sex','age_start','rate']].rename(columns={'rate':'baseline_rate'})
x=pooled.merge(pre,on=['group','sex','age_start']);x['at_prepandemic_rates']=x.baseline_rate*x.population
mr=[]
for label,mask in [('all',x.age_start>=0),('65+',x.age_start>=65),('80+',x.age_start>=80),('65-79',x.age_start.between(65,79)),('50-64',x.age_start.between(50,64)),('20-34',x.age_start.between(20,34)),('35-49',x.age_start.between(35,49))]:
 for s in ['Overall','Male','Female']:
  z=x[mask] if s=='Overall' else x[mask&(x.sex==s)]
  z=z.groupby(['group','era'])[['deaths','at_prepandemic_rates']].sum().reset_index();z['sex']=s;z['age_group']=label;z['percentage_change']=100*(z.deaths/z.at_prepandemic_rates-1);z['numerator_basis']='adjusted source counts; model correction expressed as effective exposures';mr.append(z)
mr=pd.concat(mr);oldmr=read('retained_racial_life_tables_race_mortality_ratios.csv');mr=pd.concat([mr,oldmr[~oldmr.group.isin(TARGET)]],ignore_index=True);mr.to_csv(O/'racial_life_tables_race_mortality_ratios.csv',index=False)
pd.DataFrame(check).to_csv(Q/'cause_rate_checks.csv',index=False)
print('Cause files complete; maximum broad cause closure error',err,flush=True)
