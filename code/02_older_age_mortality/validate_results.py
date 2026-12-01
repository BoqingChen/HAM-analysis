"""Finalize the formal result files; check essential accounting identities."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[2]/'results/older_age'
drop=['previous_population_corrected','previous_deaths','previous_adjusted_deaths','model_implied_deaths','model_implied_mean_annual_deaths']
for p in R.glob('*.csv'):
 d=pd.read_csv(p).drop(columns=drop,errors='ignore');d.to_csv(p,index=False)
ci=pd.read_csv(R/'racial_life_tables_race_conditional_count_intervals.csv')
assert (ci.lower<=ci.upper).all() and ci.estimate.notna().all()
key=ci[ci.group.isin(['Hispanic, any race','Non-Hispanic Asian'])][['group','sex','measure','kind','era_or_comparison','estimate','lower','upper']].copy()
for c in ['estimate','lower','upper']:key[c+'_days']=key[c]*365.25
key.to_csv(R/'older_age_key_results_with_CIs.csv',index=False)
level=pd.read_csv(R/'racial_life_tables_race_era_levels.csv');assert len(level)==180
assert set(level.group)=={'Hispanic, any race','Non-Hispanic Asian','Non-Hispanic White','Non-Hispanic Black'}
c=pd.read_csv(R/'racial_life_tables_current21_pooled_era_age_specific_cause_rates.csv');lt=pd.read_csv(R/'racial_life_tables_race_pooled_life_tables.csv')
z=c.groupby(['group','sex','era','age_start']).rate_per_100000.sum().reset_index().merge(lt,on=['group','sex','era','age_start'])
assert abs(z.rate_per_100000-z.mx*1e5).max()<1e-7
print('Formal results reproduced and accounting identities checked.')
