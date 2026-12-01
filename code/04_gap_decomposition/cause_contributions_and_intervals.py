"""Conditional joint Poisson intervals for temporal cause contributions to gap change.

The same simulated cause counts drive all-cause life tables, the integrated
gradients, cause contributions, net gap changes, and contribution ratios.
The working-age function conditions on 25 and ends at exact age 65.
"""
from pathlib import Path
import argparse,json,hashlib,time
import numpy as np
import pandas as pd

AGES=np.arange(25,65,5);DAYS=365.25
RACES=['Non-Hispanic White','Non-Hispanic Black'];SEXES=['Male','Female']
ERAS=['pre','rec'];CAUSES=['C03','C04','C05','C06','C07','C08','C09','C10','C11','C12','C13','C14','C15','C16','C17','C18','C20','C22','C28','DRUG','OTHER_FIGURE']
LABELS={'C03':'Alcohol-induced causes','C04':'Heart disease','C05':'Cancer','C06':'Unintentional injuries','C07':'Cerebrovascular diseases','C08':'Chronic lower respiratory disease','C09':'Alzheimer disease','C10':'Diabetes','C11':'Influenza and pneumonia','C12':'Kidney disease','C13':'Chronic liver disease and cirrhosis','C14':'Suicide','C15':'Parkinson disease','C16':'Hypertensive disease','C17':'Septicemia','C18':'Nutritional deficiencies','C20':'Homicide','C22':'COVID-19','C28':'HIV disease','DRUG':'Drug-induced causes','OTHER_FIGURE':'All remaining causes'}

def value_gradient(m):
 m=np.asarray(m);den=1+2.5*m;q=5*m/den;p=1-q
 l=np.concatenate([np.ones(m.shape[:-1]+(1,)),np.cumprod(p,axis=-1)[...,:-1]],axis=-1)
 L=l*(5-2.5*q);future=np.cumsum(L[...,::-1],axis=-1)[...,::-1]-L
 grad=(-2.5*l-future/p)*5/den**2
 return L.sum(axis=-1),grad

def decompose(x,y,nodes=64):
 """Batched Horiuchi path integration; x,y (...,8 ages,21 causes)."""
 m0=x.sum(axis=-1);m1=y.sum(axis=-1)
 t,w=np.polynomial.legendre.leggauss(nodes);t=(t+1)/2;w=w/2
 path=m0[...,None,:]+t[:,None]*(m1-m0)[...,None,:]
 grad=(value_gradient(path)[1]*w[:,None]).sum(axis=-2)
 c=(y-x)*grad[..., :,None]
 delta=value_gradient(m1)[0]-value_gradient(m0)[0]
 error=float(np.max(abs(c.sum(axis=(-2,-1))-delta)))
 if error>1e-8:raise ArithmeticError(('decomposition closure',error))
 return c,delta,error

def prepare(root):
 B=Path(__file__).resolve().parents[2]
 src=B/'data/gap_decomposition/annual_cause_inputs.csv'
 frame=pd.read_csv(src).rename(columns={'race_ethnicity':'group'})
 frame=frame[frame.group.isin(RACES)&frame.sex.isin(SEXES)&frame.age_start.between(25,60)&(frame.year.le(2019)|frame.year.ge(2024))].copy()
 frame['era']=np.where(frame.year<=2019,'pre','rec')
 finalsrc=B/'results/older_age/racial_life_tables_race_annual_inputs.csv'
 final=pd.read_csv(finalsrc);final=final[final.group.isin(RACES)&final.sex.isin(SEXES)&final.age_start.between(25,60)&(final.year.le(2019)|final.year.ge(2024))]
 keys=['group','sex','year','age_start'];actual=frame.groupby(keys).agg(count=('analysis_deaths','sum'),population=('population_person_years','first')).reset_index()
 check=actual.merge(final[keys+['deaths','population_corrected']],on=keys,validate='one_to_one')
 ce=float(abs(check['count']-check.deaths).max());pe=float(abs(check.population-check.population_corrected).max())
 assert ce<1e-6 and pe<1e-6,(ce,pe)
 pooled=frame.groupby(['group','sex','era','age_start','cause_id'],as_index=False).agg(adjusted_deaths=('analysis_deaths','sum'),population_exposure=('population_person_years','sum'))
 pooled.to_csv(root/'pooled_cause_inputs.csv',index=False)
 return dict(annual_cause_source=str(src),final_allcause_source=str(finalsrc),annual_count_max_difference=ce,annual_exposure_max_difference=pe,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest())

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--draws',type=int,default=10000);parser.add_argument('--seed',type=int,default=20261129);parser.add_argument('--prepare',action='store_true');parser.add_argument('--nodes',type=int,default=64)
 args=parser.parse_args();root=Path(__file__).resolve().parents[2]/'results/gap_decomposition';root.mkdir(parents=True,exist_ok=True)
 provenance=prepare(root) if args.prepare else {}
 data=pd.read_csv(root/'pooled_cause_inputs.csv' if args.prepare else Path(__file__).resolve().parents[2]/'data/gap_decomposition/pooled_cause_inputs.csv');rng=np.random.default_rng(args.seed)
 point={};samples={};checks=[];started=time.perf_counter()
 for sex in SEXES:
  for race in RACES:
   counts=[];exposures=[]
   for era in ERAS:
    z=data[(data.sex==sex)&(data.group==race)&(data.era==era)]
    D=z.pivot(index='age_start',columns='cause_id',values='adjusted_deaths').reindex(index=AGES,columns=CAUSES).to_numpy()
    P=z.groupby('age_start').population_exposure.first().reindex(AGES).to_numpy()
    assert np.isfinite(D).all() and np.all(D>=0) and np.all(P>0)
    counts.append(D);exposures.append(P)
   rates=np.stack(counts)/np.stack(exposures)[...,None]
   c,delta,err=decompose(rates[0],rates[1],args.nodes);c128,_,_=decompose(rates[0],rates[1],128)
   node_error=float(abs(c-c128).max());assert node_error<1e-10
   point[race,sex]=dict(contribution=c.sum(axis=0)*DAYS,total=float(delta*DAYS),age_cause=c*DAYS)
   # Independent complex-step check of the analytical gradient.
   grad=value_gradient(rates[0].sum(axis=-1))[1]
   for age in range(8):
    perturb=rates[0].sum(axis=-1).astype(complex);perturb[age]+=1e-20j
    numerical=value_gradient(perturb)[0].imag/1e-20
    assert abs(numerical-grad[age])<1e-10
   cause=[];total=[];agecause=[];maxclosure=0.;drawnode=0.
   for start in range(0,args.draws,500):
    n=min(500,args.draws-start)
    draw=rng.poisson(np.stack(counts),size=(n,2,8,len(CAUSES))).astype(float)
    rr=draw/np.stack(exposures)[None,...,None]
    cc,dd,error=decompose(rr[:,0],rr[:,1],args.nodes);maxclosure=max(maxclosure,error)
    if start==0:
     test,_,_=decompose(rr[:25,0],rr[:25,1],128);drawnode=float(abs(test-cc[:25]).max());assert drawnode<1e-10
    cause.append(cc.sum(axis=1)*DAYS);total.append(dd*DAYS);agecause.append(cc*DAYS)
   samples[race,sex]=dict(contribution=np.concatenate(cause),total=np.concatenate(total),age_cause=np.concatenate(agecause))
   checks.append(dict(race=race,sex=sex,point_closure_years=err,point64_vs128_max_error_years=node_error,draw_closure_years=maxclosure,draw64_vs128_max_error_years=drawnode))
   print(f'{sex}, {race}: {args.draws:,} joint draws completed',flush=True)
 rows=[];key=[];individual=[];ageout=[]
 def ci(x):return np.quantile(x,[.025,.975]).tolist()
 for sex in SEXES:
  wp=point[RACES[0],sex];bp=point[RACES[1],sex];wd=samples[RACES[0],sex];bd=samples[RACES[1],sex]
  net=wp['total']-bp['total'];drawnet=wd['total']-bd['total'];gap=wp['contribution']-bp['contribution'];drawgap=wd['contribution']-bd['contribution']
  assert np.max(abs(drawgap.sum(axis=1)-drawnet))<1e-6
  assert np.min(drawnet)>0,('Net gap-change denominator crosses zero',sex,float(np.min(drawnet)))
  for j,cid in enumerate(CAUSES):
   shares=100*drawgap[:,j]/drawnet
   lo,hi=ci(drawgap[:,j]);sl,sh=ci(shares)
   rows.append(dict(sex=sex,cause_id=cid,cause=LABELS[cid],contribution_days=float(gap[j]),lower_days=lo,upper_days=hi,share_percent=float(100*gap[j]/net),lower_share_percent=sl,upper_share_percent=sh,draws=args.draws))
   for race,pp,ss in [(RACES[0],wp,wd),(RACES[1],bp,bd)]:
    l,u=ci(ss['contribution'][:,j]);individual.append(dict(race=race,sex=sex,cause_id=cid,cause=LABELS[cid],contribution_days=float(pp['contribution'][j]),lower_days=l,upper_days=u))
   for agegroup,aa in [('25-34',slice(0,2)),('35-49',slice(2,5)),('50-64',slice(5,8))]:
    ap=(wp['age_cause'][aa,j]-bp['age_cause'][aa,j]).sum();ad=(wd['age_cause'][:,aa,j]-bd['age_cause'][:,aa,j]).sum(axis=1);l,u=ci(ad)
    ageout.append(dict(sex=sex,age_group=agegroup,cause_id=cid,cause=LABELS[cid],contribution_days=float(ap),lower_days=l,upper_days=u))
  drug=next(r for r in rows if r['sex']==sex and r['cause_id']=='DRUG');l,u=ci(drawnet)
  key.append(dict(sex=sex,net_gap_widening_days=float(net),net_lower_days=l,net_upper_days=u,drug_contribution_days=drug['contribution_days'],drug_lower_days=drug['lower_days'],drug_upper_days=drug['upper_days'],drug_share_percent=drug['share_percent'],drug_share_lower_percent=drug['lower_share_percent'],drug_share_upper_percent=drug['upper_share_percent'],minimum_draw_denominator_days=float(drawnet.min()),nonpositive_denominator_draws=int((drawnet<=0).sum())))
 pd.DataFrame(rows).to_csv(root/'cause_contributions_and_shares_with_CIs.csv',index=False)
 pd.DataFrame(key).to_csv(root/'key_results_with_CIs.csv',index=False)
 pd.DataFrame(individual).to_csv(root/'race_specific_contributions_with_CIs.csv',index=False)
 pd.DataFrame(ageout).to_csv(root/'age_cause_gap_contributions_with_CIs.csv',index=False)
 pd.DataFrame(checks).to_csv(root/'numerical_checks.csv',index=False)
 # Validate all point contributions against the archived unrounded Table 3c.
 refpath=root/'Table3c_unrounded_reference.csv'
 if refpath.exists():
  ref=pd.read_csv(refpath);norm={'Diseases of heart':'Heart disease','Malignant neoplasms':'Cancer','Accidents (unintentional injuries)':'Unintentional injuries','Cerebrovascular diseases':'Cerebrovascular diseases','Chronic lower respiratory diseases':'Chronic lower respiratory disease','Diabetes mellitus':'Diabetes','Nephritis, nephrotic syndrome and nephrosis':'Kidney disease','Intentional self-harm (suicide)':'Suicide','Essential hypertension and hypertensive renal disease':'Hypertensive disease','Assault (homicide)':'Homicide','Human immunodeficiency virus (HIV) disease':'HIV disease'}
  ref['cause']=ref.Cause.map(lambda x:norm.get(x,x));ref=ref[ref.Population.isin(RACES)]
  merged=pd.DataFrame(individual).merge(ref,on=['sex','cause'],how='left') if False else pd.DataFrame(individual).merge(ref.rename(columns={'Population':'race','Sex':'sex'}),on=['race','sex','cause'],validate='one_to_one')
  referr=float(abs(merged.contribution_days-merged['Contribution (days)']).max());assert referr<1e-7,referr
 else:referr=None
 meta=dict(draws=args.draws,seed=args.seed,quadrature_nodes=args.nodes,interval='pointwise percentile 2.5th and 97.5th',population='White minus Black expected years lived from exact age 25 to 65, conditional on reaching 25',conditional_on='fixed population exposures, classification factors, race/suppression assignments, mutually exclusive cause definitions',simulation='independent Poisson adjusted cause-count intensities by race, sex, era, and five-year age; aggregate causes to all-cause within each draw; refit path gradient within each draw',ratio='cause contribution divided by net gap change in same draw; denominator covariance retained; no clipping',point_reference_max_difference_days=referr,seconds=time.perf_counter()-started,provenance=provenance)
 (root/'analysis_configuration.json').write_text(json.dumps(meta,indent=2))
 print(pd.DataFrame(key).to_string(index=False),flush=True)

if __name__=='__main__':main()
