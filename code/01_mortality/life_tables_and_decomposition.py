"""Population correction, life tables, mortality comparisons and decomposition."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'data/mortality/population_correction'
BASE = ROOT / 'data/mortality/source_data'
OUT = ROOT / 'results/mortality'
OUT.mkdir(parents=True, exist_ok=True)
(ROOT / 'audit').mkdir(exist_ok=True)
ERAS = {'pre': list(range(2015, 2020)), 'pan': list(range(2020, 2024)), 'rec': [2024, 2025]}
COMPS = {'pan_vs_pre': ('pre', 'pan'), 'rec_vs_pan': ('pan', 'rec'), 'rec_vs_pre': ('pre', 'rec')}
SEXES = ['Overall', 'Male', 'Female']
CHECKS = []

def check(name, value, tolerance=1e-8):
    CHECKS.append({'check': name, 'maximum_error': float(value), 'tolerance': tolerance, 'passed': bool(value <= tolerance)})

def era(year):
    return 'pre' if year <= 2019 else 'pan' if year <= 2023 else 'rec'

def life_table(ages, rates, terminal_ratio=1.0):
    """Chiang table; supports (..., age) batches and complex derivatives."""
    ages = np.asarray(ages)
    rates = np.asarray(rates)
    widths = np.r_[np.diff(ages), 1.0]
    ax = widths / 2
    if ages[0] == 0:
        ax[0] = .1
        ax[1] = 2.0
    q = widths * rates / (1 + (widths - ax) * rates)
    q[..., -1] = 1
    survivors = np.concatenate([np.ones(rates.shape[:-1] + (1,)), np.cumprod(1 - q[..., :-1], axis=-1)], axis=-1)
    deaths = survivors * q
    person_years = widths * survivors - (widths - ax) * deaths
    person_years[..., -1] = survivors[..., -1] * terminal_ratio / rates[..., -1]
    remaining = np.cumsum(person_years[..., ::-1], axis=-1)[..., ::-1]
    return {'mx': rates, 'qx': q, 'lx': survivors, 'Lx': person_years, 'ex': remaining / survivors}

def measures(ages, table):
    ages = list(ages)
    m = {f'e{x}': table['ex'][..., ages.index(x)] for x in [0, 20, 65, 85]}
    m['working_age_25_65'] = table['Lx'][..., ages.index(25):ages.index(65)].sum(axis=-1) / table['lx'][..., ages.index(25)]
    return m

def contributions(ages, m0, m1, terminal_ratio=1.0, start=0, end=None, nodes=96):
    """Gauss-Legendre integration of complex-step rate derivatives."""
    ages = np.asarray(ages)
    t, w = np.polynomial.legendre.leggauss(nodes)
    path = np.asarray(m0)[None, :] + ((t+1)/2)[:, None] * (np.asarray(m1)-m0)[None, :]
    gradient = np.zeros_like(path)
    for j in range(len(ages)):
        z = path.astype(complex)
        z[:, j] += 1e-20j
        lt = life_table(ages, z, terminal_ratio)
        if end is None:
            result = lt['ex'][:, list(ages).index(start)]
        else:
            result = lt['Lx'][:, (ages >= start) & (ages < end)].sum(axis=1) / lt['lx'][:, list(ages).index(start)]
        gradient[:, j] = result.imag / 1e-20
    return (w[:, None] * gradient).sum(axis=0)/2

def export_levels(records, filename):
    frame = pd.DataFrame(records)
    frame.to_csv(OUT/filename, index=False)
    return frame

def national_life_tables():
    national = pd.read_csv(INPUT/'inputs_national_deaths_population_corrected.csv')
    national['era'] = national.year.map(era)
    factors = pd.read_csv(INPUT/'inputs_correction_factors.csv').set_index(['sex', 'year'])
    official = pd.read_csv(INPUT/'official_NCHS_complete_life_tables_2015_2024.csv')
    audit = []
    for row in national.itertuples():
        factor = factors.loc[(row.sex, row.year), f'age_{row.age_start}'] if row.age_start >= 80 else 1
        audit.append(abs(row.population_corrected-row.population_census*factor))
    check('Corrected national population equals Census times supplied factor', max(audit), 1e-7)
    errors=[]
    for (sex, year), g in official.groupby(['sex','year']):
        g=g.set_index('age')
        for a in [80,85,90,95,100]:
            m = g.loc[100,'l']/g.loc[100,'T'] if a==100 else (g.loc[a,'l']-g.loc[a+5,'l'])/(g.loc[a,'T']-g.loc[a+5,'T'])
            r=national[(national.sex==sex)&(national.year==year)&(national.age_start==a)].iloc[0]
            errors.append(abs(r.deaths/r.population_corrected-m))
    check('2015-2024 corrected rates reproduce NCHS older-age implied rates',max(errors))
    coarse=pd.read_csv(BASE/'Underlying/national_annual_sex_age19_allcause.csv')
    agg=national.assign(age_start=national.age_start.clip(upper=85)).groupby(['sex','year','age_start'])[['deaths','population_census']].sum()
    own=coarse.set_index(['sex','year','age_start'])
    check('National supplied deaths match own original 19-age inputs',np.max(np.abs(agg.deaths-own.deaths)),1e-6)
    check('National supplied Census exposures match own original inputs',np.max(np.abs(agg.population_census-own.population_person_years)),1e-6)
    levels=[];tables={};annual=[]
    for version in ['original','extended_census','corrected']:
        frame=coarse.rename(columns={'population_person_years':'pop'}).copy() if version=='original' else national.rename(columns={'population_corrected' if version=='corrected' else 'population_census':'pop'}).copy()
        frame['era']=frame.year.map(era)
        for (sex,year),g in frame.groupby(['sex','year']):
            g=g.sort_values('age_start');lt=life_table(g.age_start,g.deaths/g['pop'])
            for metric,value in measures(g.age_start,lt).items():annual.append(dict(version=version,sex=sex,year=year,measure=metric,estimate=float(value)))
        pooled=frame.groupby(['sex','era','age_start'])[['deaths','pop']].sum().reset_index()
        for (sex,e),g in pooled.groupby(['sex','era']):
            g=g.sort_values('age_start');ages=g.age_start.to_numpy();lt=life_table(ages,g.deaths/g['pop'])
            tables[(version,sex,e)]=(ages,lt,g)
            for metric,value in measures(ages,lt).items():levels.append(dict(version=version,sex=sex,era=e,measure=metric,estimate=float(value)))
    levels=export_levels(levels,'national_life_tables_national_era_levels.csv');export_levels(annual,'national_life_tables_national_annual_levels.csv')
    changes=[]
    for (v,s,m),g in levels.groupby(['version','sex','measure']):
        vals=g.set_index('era').estimate
        for c,(a,b) in COMPS.items():changes.append(dict(version=v,sex=s,measure=m,comparison=c,estimate=vals[b]-vals[a]))
    export_levels(changes,'national_life_tables_national_era_changes.csv')
    rows=[]
    for (v,s,e),(ages,lt,_) in tables.items():
        for i,age in enumerate(ages):rows.append(dict(version=v,sex=s,era=e,age_start=age,**{k:float(val[i]) for k,val in lt.items()}))
    export_levels(rows,'national_life_tables_pooled_life_tables.csv')
    r=pd.read_csv(INPUT/'inputs_pooled_era_life_tables_corrected.csv')
    mine=pd.DataFrame(rows).query("version=='corrected'").rename(columns={'sex':'population'}).merge(r,on=['population','era','age_start'],suffixes=('_own','_received'))
    check('National corrected pooled ex matches handoff',np.max(np.abs(mine.ex_own-mine.ex_received)))
    national.to_csv(OUT/'national_annual_inputs.csv',index=False)
    return national,tables,factors

def observed_expected_deaths(national):
    x=national[national.sex!='Overall'].copy()
    g=x.groupby(['era','sex','age_start'])[['deaths','population_corrected']].sum()
    base=(g.loc['pre'].deaths/g.loc['pre'].population_corrected).rename('baseline_rate')
    x=x.merge(base,on=['sex','age_start'])
    x['at_prepandemic_rates']=x.population_corrected*x.baseline_rate
    x['difference']=x.deaths-x.at_prepandemic_rates
    x['age_group']=pd.cut(x.age_start,[-1,19,34,49,64,79,200],labels=['0-19','20-34','35-49','50-64','65-79','80+']).astype(str)
    x.to_csv(OUT/'observed_expected_deaths_annual_age_sex_counterfactual.csv',index=False)
    annual=x.groupby('year')[['deaths','at_prepandemic_rates','difference']].sum().reset_index()
    annual.to_csv(OUT/'observed_expected_deaths_annual_observed_counterfactual.csv',index=False)
    grouped=x.groupby(['era','age_group'])[['deaths','at_prepandemic_rates','difference']].sum().reset_index()
    for c in ['deaths','at_prepandemic_rates','difference']:grouped['mean_annual_'+c]=grouped[c]/grouped.era.map({k:len(v) for k,v in ERAS.items()})
    grouped.to_csv(OUT/'observed_expected_deaths_era_age_counterfactual.csv',index=False)
    parts={}
    for e in ERAS:
        t=g.loc[e];pop=t.population_corrected/len(ERAS[e]);N=pop.sum();agepop=pop.groupby('age_start').sum();ash=agepop/N;sexshare=pop/agepop.reindex(pop.index.get_level_values('age_start')).to_numpy();rate=t.deaths/t.population_corrected
        parts[e]=(N,ash,sexshare,rate)
    def total(N,ash,ss,rate):return float((N*ash.reindex(ss.index.get_level_values('age_start')).to_numpy()*ss*rate).sum())
    rows=[]
    for comp,(a,b) in COMPS.items():
        n0,a0,s0,m0=parts[a];n1,a1,s1,m1=parts[b]
        seq=[total(n0,a0,s0,m0),total(n1,a0,s0,m0),total(n1,a1,s0,m0),total(n1,a1,s1,m0),total(n1,a1,s1,m1)]
        rows.append(dict(comparison=comp,population_growth=seq[1]-seq[0],age_structure=seq[2]-seq[1],sex_structure=seq[3]-seq[2],mortality_rates=seq[4]-seq[3],net=seq[4]-seq[0]))
    export_levels(rows,'observed_expected_deaths_demographic_decomposition.csv')

def life_expectancy_contributions(national,tables):
    c=pd.read_csv(INPUT/'inputs_national_deaths_by_cause_19_age_groups.csv')
    high=pd.read_csv(INPUT/'inputs_national_deaths_by_cause_ages_85_and_older.csv')
    # Audit each annual cause's 85+ margin before using the finer split.
    expected=c[c.age_start==85].set_index(['year','cause_id']).analysis_deaths
    got=high.groupby(['year','cause_id']).analysis_deaths.sum()
    check('Fine old-age causes preserve annual 85+ cause margins',np.max(np.abs(got-expected)),1e-5)
    fine=pd.concat([c[c.age_start<85][['year','age_start','cause_id','analysis_deaths']],high[['year','age_start','cause_id','analysis_deaths']]])
    fine['era']=fine.year.map(era)
    allc=national[national.sex=='Overall'].set_index(['year','age_start']).deaths
    check('Fine annual cause partition sums to independent all-cause',np.max(np.abs(fine.groupby(['year','age_start']).analysis_deaths.sum()-allc)),1e-5)
    rates=fine.groupby(['era','age_start','cause_id']).analysis_deaths.sum().unstack('cause_id',fill_value=0)
    pop=national[national.sex=='Overall'].groupby(['era','age_start']).population_corrected.sum()
    rates=rates.div(pop,axis=0)
    rows=[];agerecords=[]
    for comp,(a,b) in COMPS.items():
        ages,ta,_=tables[('corrected','Overall',a)];_,tb,_=tables[('corrected','Overall',b)]
        m0=rates.loc[a].loc[ages];m1=rates.loc[b].loc[ages]
        gradient=contributions(ages,m0.sum(axis=1).to_numpy(),m1.sum(axis=1).to_numpy())
        vals=(m1-m0).mul(gradient,axis=0)
        check(f'Cause decomposition closure {comp}',abs(vals.to_numpy().sum()-(tb['ex'][0]-ta['ex'][0])),1e-7)
        for age in ages:
            agerecords.append(dict(comparison=comp,age_start=age,contribution_years=vals.loc[age].sum()))
            for cid,val in vals.loc[age].items():rows.append(dict(comparison=comp,age_start=age,cause_id=cid,contribution_years=val))
    export_levels(rows,'life_expectancy_contributions_age_cause_contributions.csv');export_levels(agerecords,'life_expectancy_contributions_age_contributions.csv')
    pd.DataFrame(rows).groupby(['comparison','cause_id']).contribution_years.sum().reset_index().to_csv(OUT/'life_expectancy_contributions_cause_contributions.csv',index=False)

def corrected_group_inputs(factors):
    race=pd.read_csv(BASE/'Underlying/race_annual_sex_age19_allcause.csv').rename(columns={'population_person_years':'pop','race_ethnicity':'group'})
    race['era']=race.year.map(era)
    st=pd.read_csv(BASE/'Underlying/state_annual_sex_age19_allcause.csv',dtype={'state_fips':str}).rename(columns={'analysis_deaths':'deaths','population':'pop'})
    state_names={'01': 'Alabama', '02': 'Alaska', '04': 'Arizona', '05': 'Arkansas', '06': 'California', '08': 'Colorado', '09': 'Connecticut', '10': 'Delaware', '11': 'District of Columbia', '12': 'Florida', '13': 'Georgia', '15': 'Hawaii', '16': 'Idaho', '17': 'Illinois', '18': 'Indiana', '19': 'Iowa', '20': 'Kansas', '21': 'Kentucky', '22': 'Louisiana', '23': 'Maine', '24': 'Maryland', '25': 'Massachusetts', '26': 'Michigan', '27': 'Minnesota', '28': 'Mississippi', '29': 'Missouri', '30': 'Montana', '31': 'Nebraska', '32': 'Nevada', '33': 'New Hampshire', '34': 'New Jersey', '35': 'New Mexico', '36': 'New York', '37': 'North Carolina', '38': 'North Dakota', '39': 'Ohio', '40': 'Oklahoma', '41': 'Oregon', '42': 'Pennsylvania', '44': 'Rhode Island', '45': 'South Carolina', '46': 'South Dakota', '47': 'Tennessee', '48': 'Texas', '49': 'Utah', '50': 'Vermont', '51': 'Virginia', '53': 'Washington', '54': 'West Virginia', '55': 'Wisconsin', '56': 'Wyoming'}
    st.state_fips=st.state_fips.str.zfill(2)
    ov=st.groupby(['state_fips','year','era','age_start'])[['deaths','pop']].sum().reset_index();ov['sex']='Overall'
    st=pd.concat([st,ov],ignore_index=True)
    st['state']=st.state_fips.map(state_names)
    assert st.state.notna().all(), 'Unknown state FIPS code'
    st['group']=st.state
    for frame in [race,st]:
        frame['population_corrected']=frame['pop'].astype(float)
        for age,col in [(80,'age_80'),(85,'age_85plus')]:
            mask=frame.age_start==age
            frame.loc[mask,'population_corrected']=frame.loc[mask,'pop'].to_numpy()*factors.reindex(pd.MultiIndex.from_frame(frame.loc[mask,['sex','year']]))[col].to_numpy()
    race.to_csv(OUT/'racial_life_tables_race_annual_inputs.csv',index=False);st.to_csv(OUT/'geographic_life_tables_state_annual_inputs.csv',index=False)
    return race,st

def group_levels(frame,scope):
    ratios=pd.read_csv(INPUT/'inputs_closing_ratio_e85.csv').set_index(['sex','era']).ratio
    pooled=frame.groupby(['group','sex','era','age_start'])[['deaths','pop','population_corrected']].sum().reset_index()
    records=[];tab={}
    for (group,sex,e),g in pooled.groupby(['group','sex','era']):
        g=g.sort_values('age_start');ages=g.age_start.to_numpy()
        for version in ['original','corrected']:
            rates=g.deaths/g['population_corrected' if version=='corrected' else 'pop'];ratio=ratios.loc[sex,e] if version=='corrected' else 1
            lt=life_table(ages,rates,ratio);tab[(version,group,sex,e)]=(ages,lt,g)
            for metric,val in measures(ages,lt).items():records.append(dict(scope=scope,version=version,group=group,sex=sex,era=e,measure=metric,estimate=float(val)))
    levels=pd.DataFrame(records);changes=[]
    for (v,g,s,m),t in levels.groupby(['version','group','sex','measure']):
        t=t.set_index('era').estimate
        for c,(a,b) in COMPS.items():changes.append(dict(scope=scope,version=v,group=g,sex=s,measure=m,comparison=c,estimate=t[b]-t[a]))
    levels.to_csv(OUT/f'{scope}_era_levels.csv',index=False);export_levels(changes,f'{scope}_era_changes.csv')
    return tab

def mortality_ratios(frame,filename):
    # Includes all age/sex strata for each group. Both-sex ratios use the M/F schedules.
    x=frame[frame.sex!='Overall'].copy()
    pre=x[x.era=='pre'].groupby(['group','sex','age_start'])[['deaths','population_corrected']].sum()
    pre['baseline_rate']=pre.deaths/pre.population_corrected
    x=x.merge(pre.baseline_rate,on=['group','sex','age_start']);x['at_prepandemic_rates']=x.population_corrected*x.baseline_rate
    rows=[]
    for band,mask in [('all',x.age_start>=0),('65+',x.age_start>=65),('80+',x.age_start>=80),('65-79',x.age_start.between(65,79)),('50-64',x.age_start.between(50,64)),('20-34',x.age_start.between(20,34)),('35-49',x.age_start.between(35,49))]:
        selected=x[mask]
        for sex in SEXES:
            ss=selected if sex=='Overall' else selected[selected.sex==sex]
            y=ss.groupby(['group','era'])[['deaths','at_prepandemic_rates']].sum().reset_index();y['age_group']=band;y['sex']=sex;y['percentage_change']=100*(y.deaths/y.at_prepandemic_rates-1);rows.append(y)
    pd.concat(rows).to_csv(OUT/filename,index=False)

def geographic_life_tables(factors):
    race,st=corrected_group_inputs(factors)
    rt=group_levels(race,'racial_life_tables_race');stt=group_levels(st,'geographic_life_tables_state')
    mortality_ratios(race,'racial_life_tables_race_mortality_ratios.csv');mortality_ratios(st,'geographic_life_tables_state_mortality_ratios.csv')
    rows=[]
    for (version,g,s,e),(ages,lt,_) in rt.items():
        if version!='corrected':continue
        for i,a in enumerate(ages):rows.append(dict(group=g,sex=s,era=e,age_start=a,**{k:float(v[i]) for k,v in lt.items()}))
    export_levels(rows,'racial_life_tables_race_pooled_life_tables.csv')
    ag=[]
    for group in race.group.unique():
        for sex in SEXES:
            ages,t0,_=rt[('corrected',group,sex,'pre')];_,t1,_=rt[('corrected',group,sex,'rec')]
            # Closing ratio also changes between eras: hold its path explicit.
            r0=pd.read_csv(INPUT/'inputs_closing_ratio_e85.csv').set_index(['sex','era']).loc[(sex,'pre'),'ratio']
            r1=pd.read_csv(INPUT/'inputs_closing_ratio_e85.csv').set_index(['sex','era']).loc[(sex,'rec'),'ratio']
            t,w=np.polynomial.legendre.leggauss(96);vals=np.zeros(len(ages));rc=0.0
            for u,ww in zip((t+1)/2,w/2):
                rates=t0['mx']+u*(t1['mx']-t0['mx']);ratio=r0+u*(r1-r0)
                for j in range(len(ages)):
                    zz=rates.astype(complex);zz[j]+=1e-20j
                    vals[j]+=ww*life_table(ages,zz,ratio)['ex'][0].imag/1e-20*(t1['mx'][j]-t0['mx'][j])
                lt=life_table(ages,rates,ratio)
                rc+=ww*lt['lx'][-1]/rates[-1]*(r1-r0)
            vals[-1]+=rc
            check(f'Race age attribution closure {group} {sex}',abs(vals.sum()-(t1['ex'][0]-t0['ex'][0])),1e-7)
            for age,val in zip(ages,vals):ag.append(dict(group=group,sex=sex,age_start=age,contribution_years=val,closing_ratio_component=rc if age==85 else 0))
    export_levels(ag,'racial_life_tables_race_net_age_contributions.csv')
    return race,st,rt,stt

def health_expectancy(tables):
    profiles=pd.read_csv(BASE/'Underlying/Sullivan_input_annual_profiles.csv')
    cov=pd.read_csv(BASE/'Underlying/Sullivan_input_annual_covariance.csv')
    profiles=profiles[(profiles.population=='Overall')&(profiles.outcome=='multimorbidity_10')]
    cov=cov[(cov.population=='Overall')&(cov.outcome=='multimorbidity_10')]
    p={};v={};weights={};rows=[];byage=[]
    for e,yrs in ERAS.items():
        p[e]=profiles[profiles.year.isin(yrs)].groupby('broad_age').estimate.mean().reindex(range(5)).to_numpy()
        v[e]=cov[cov.year.isin(yrs)].groupby(['age_a','age_b']).covariance.sum().unstack().reindex(index=range(5),columns=range(5)).to_numpy()/len(yrs)**2
        ages,lt,_=tables[('corrected','Overall',e)]
        broad=np.searchsorted([35,50,65,80],ages,side='right');sel=ages>=20
        weights[e]=np.bincount(broad[sel],weights=lt['Lx'][sel],minlength=5)/lt['lx'][list(ages).index(20)]
        w=weights[e]
        for i,label in enumerate(['20-34','35-49','50-64','65-79','80+']):byage.append(dict(era=e,age_group=label,years_lived=w[i],years_free=w[i]*(1-p[e][i]),years_with=w[i]*p[e][i]))
        for name,estimate,var in [('total',w.sum(),0),('years_free',w@(1-p[e]),w@v[e]@w),('years_with',w@p[e],w@v[e]@w)]:rows.append(dict(kind='level',era_or_comparison=e,measure=name,estimate=estimate,lower=estimate-1.96*np.sqrt(var) if var else np.nan,upper=estimate+1.96*np.sqrt(var) if var else np.nan))
    def add(comp,measure,est,var):rows.append(dict(kind='difference',era_or_comparison=comp,measure=measure,estimate=est,lower=est-1.96*np.sqrt(max(0,var)),upper=est+1.96*np.sqrt(max(0,var))))
    for comp,(a,b) in COMPS.items():
        w0,w1=weights[a],weights[b];p0,p1=p[a],p[b];v0,v1=v[a],v[b]
        for name,mask in [('from20',np.ones(5)),('before65',np.array([1,1,1,0,0])),('at65plus',np.array([0,0,0,1,1]))]:
            x,y=w0*mask,w1*mask
            add(comp,'years_lived_'+name,y.sum()-x.sum(),0)
            add(comp,'years_free_'+name,y@(1-p1)-x@(1-p0),y@v1@y+x@v0@x)
        mw=(w1+w0)/2;dw=(w1-w0)/2
        prev=-mw@(p1-p0);surv=(w1-w0)@(1-(p1+p0)/2)
        add(comp,'prevalence_component',prev,mw@(v0+v1)@mw);add(comp,'survival_component',surv,dw@(v0+v1)@dw)
        check('Sullivan decomposition closure '+comp,abs(prev+surv-(w1@(1-p1)-w0@(1-p0))))
        if comp=='rec_vs_pre':
            mask=np.array([1,1,1,0,0]);den=w1@(1-p1)-w0@(1-p0);ratio=((w1*mask)@(1-p1)-(w0*mask)@(1-p0))/den
            g0=w0*(mask-ratio)/den;g1=-w1*(mask-ratio)/den
            add(comp,'percent_free_change_before65',100*ratio,1e4*(g0@v0@g0+g1@v1@g1))
    export_levels(rows,'health_expectancy_Sullivan_levels_changes_components.csv');export_levels(byage,'health_expectancy_Sullivan_by_age.csv')
    pframe=profiles.copy();pframe.to_csv(OUT/'health_expectancy_unchanged_survey_profiles.csv',index=False)

def main():
    national,tables,factors=national_life_tables();print('National life tables complete',flush=True)
    observed_expected_deaths(national);print('Mortality comparison complete',flush=True)
    life_expectancy_contributions(national,tables);print('Life expectancy decomposition complete',flush=True)
    geographic_life_tables(factors);print('Geographic life tables point estimates complete',flush=True)
    health_expectancy(tables);print('Health expectancy complete',flush=True)
    pd.DataFrame(CHECKS).to_csv(ROOT/'audit/calculation_checks.csv',index=False)
    print(pd.DataFrame(CHECKS).query('not passed').to_string(index=False),flush=True)

if __name__=='__main__':main()
