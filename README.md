# Health of Americans: analysis code

Mortality, life expectancy and population health analyses across the pre-pandemic (2015-2019), pandemic (2020-2023) and recovery (2024-2025) eras.

## Analysis steps

1. **Mortality and life tables** (`code/01_mortality/`): population correction; national and state life tables; observed versus expected deaths; age and cause decomposition; conditional count intervals.
2. **Older-age mortality** (`code/02_older_age_mortality/`): Hispanic and Asian relational models, corrected life tables and cause-specific rates.
3. **Morbidity and health expectancy** (`code/03_morbidity/`): survey-design covariance, standardized prevalence, Sullivan health expectancy and state logistic standardization.
4. **Black-White gap decomposition** (`code/04_gap_decomposition/`): cause contributions and joint confidence intervals.

## Setup and inputs

Install Python dependencies: `pip install -r requirements.txt`.

Place harmonized inputs under `data/` in the repository root:

- `mortality/population_correction/`: death and population inputs, correction factors and terminal closing ratios.
- `mortality/source_data/`: aggregate underlying mortality and cause data.
- `older_age/`: single-age counts and exposures, White reference schedules, classification factors and retained life-table inputs.
- `morbidity/respondents/`: annual harmonized respondent files (`2015.pkl.gz` through `2025.pkl.gz`).
- `morbidity/survey_design/`: annual survey-design files (`brfss_2015_core.pkl.gz` through `brfss_2025_core.pkl.gz`).
- `gap_decomposition/`: pooled age, sex, race and cause counts and exposures (`pooled_cause_inputs.csv`), or annual cause inputs (`annual_cause_inputs.csv`) for the optional preparation step.

Data are not included. File names and required columns are specified in each script. Numerical inputs must match the study's harmonization and correction specifications. Results are written under `results/`; the national module also writes accounting checks under `audit/`.

## Run

From the repository root:

```sh
python code/01_mortality/life_tables_and_decomposition.py
python code/01_mortality/count_confidence_intervals.py
python code/02_older_age_mortality/run_analysis.py
python code/03_morbidity/prevalence_and_health_expectancy.py
python code/03_morbidity/state_standardization.py
python code/04_gap_decomposition/cause_contributions_and_intervals.py
```

The older-age module supplies the Hispanic and Asian model corrections; unchanged White and Black estimates are retained as inputs. The shared survey module defines reference weights and design functions; the prevalence script defines the eight-condition outcome and separate seven- and nine-condition sensitivities. This repository contains analysis code; input extraction and figure formatting are outside its scope.
