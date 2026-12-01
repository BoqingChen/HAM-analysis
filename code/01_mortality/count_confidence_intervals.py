"""Conditional Poisson intervals with fixed calibrated exposures and closure ratios."""
import numpy as np
import pandas as pd
from life_tables_and_decomposition import OUT, INPUT, BASE, ROOT, ERAS, COMPS, SEXES, life_table, measures

DRAWS=10000
RNG=np.random.default_rng(20261123)

def rows_for_draws(scope,group,sex,ages,draws,pop,ratio=None):
    results=[]
    table=life_table(ages,draws/pop[None,:,:],np.asarray(ratio)[None,:] if ratio is not None else 1)
    vals=measures(ages,table)
    for metric,x in vals.items():
        for j,e in enumerate(ERAS):
            lo,hi=np.quantile(x[:,j],[.025,.975]);results.append(dict(scope=scope,group=group,sex=sex,measure=metric,kind='level',era_or_comparison=e,lower=lo,upper=hi))
        for comp,(a,b) in COMPS.items():
            v=x[:,list(ERAS).index(b)]-x[:,list(ERAS).index(a)]
            lo,hi=np.quantile(v,[.025,.975]);results.append(dict(scope=scope,group=group,sex=sex,measure=metric,kind='difference',era_or_comparison=comp,lower=lo,upper=hi))
    return results

def pooled(frame):
    return frame.groupby(['era','age_start'])[['deaths','population_corrected']].sum().reindex(pd.MultiIndex.from_product([list(ERAS),sorted(frame.age_start.unique())],names=['era','age_start']))

def simulate_sexes(frame):
    ages=sorted(frame.age_start.unique());a=[];p=[]
    for sex in ['Male','Female']:
        t=pooled(frame[frame.sex==sex]);a.append(t.deaths.to_numpy().reshape(3,len(ages)));p.append(t.population_corrected.to_numpy().reshape(3,len(ages)))
    mean=np.stack(a);pop=np.stack(p)
    draws=RNG.poisson(mean[None,:,:,:],size=(DRAWS,)+mean.shape).astype(float)
    return ages,draws,pop

def main():
    national=pd.read_csv(OUT/'national_annual_inputs.csv');rows=[]
    for sex in SEXES:
        t=pooled(national[national.sex==sex]);ages=sorted(national.age_start.unique());mean=t.deaths.to_numpy().reshape(3,len(ages));pop=t.population_corrected.to_numpy().reshape(3,len(ages))
        draws=RNG.poisson(mean[None,:,:],size=(DRAWS,)+mean.shape)
        rows+=rows_for_draws('national','US',sex,ages,draws,pop)
    pd.DataFrame(rows).to_csv(OUT/'national_life_tables_national_conditional_count_intervals.csv',index=False)
    print('National intervals complete',flush=True)
    ratios=pd.read_csv(INPUT/'inputs_closing_ratio_e85.csv').set_index(['sex','era']).ratio
    def ratio(sex):return ratios.reindex(pd.MultiIndex.from_product([[sex],list(ERAS)])).to_numpy()[None,:]
    # ratio's shape must broadcast over (draw,era,age) terminal cells.
    ratio_by_sex={s:ratios.reindex(pd.MultiIndex.from_product([[s],list(ERAS)])).to_numpy() for s in SEXES}
    ra=pd.read_csv(OUT/'racial_life_tables_race_annual_inputs.csv');rows=[]
    for group,g in ra.groupby('group'):
        for sex in SEXES:
            t=pooled(g[g.sex==sex]);ages=sorted(g.age_start.unique());mean=t.deaths.to_numpy().reshape(3,len(ages));pop=t.population_corrected.to_numpy().reshape(3,len(ages))
            draws=RNG.poisson(mean[None,:,:],size=(DRAWS,)+mean.shape)
            rows+=rows_for_draws('race',group,sex,ages,draws,pop,ratio_by_sex[sex])
    pd.DataFrame(rows).to_csv(OUT/'racial_life_tables_race_conditional_count_intervals.csv',index=False)
    print('Race intervals complete',flush=True)
    st=pd.read_csv(OUT/'geographic_life_tables_state_annual_inputs.csv');rows=[]
    for group,g in st.groupby('state'):
        ages,draw,pop=simulate_sexes(g)
        overall=pooled(g[g.sex=='Overall']).population_corrected.to_numpy().reshape(3,len(ages))
        for sex,d,p in [('Male',draw[:,0],pop[0]),('Female',draw[:,1],pop[1]),('Overall',draw.sum(axis=1),overall)]:
            rows+=rows_for_draws('state',group,sex,ages,d,p,ratio_by_sex[sex])
    pd.DataFrame(rows).to_csv(OUT/'geographic_life_tables_state_conditional_count_intervals.csv',index=False)
    print('State intervals complete',flush=True)

if __name__=='__main__':main()
