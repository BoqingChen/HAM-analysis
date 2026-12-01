"""Run older-age life tables, cause-specific rates and accounting checks."""
from pathlib import Path
import subprocess
import sys
folder = Path(__file__).resolve().parent
for script in ['older_age_life_tables.py', 'cause_specific_rates.py', 'validate_results.py']:
    subprocess.run([sys.executable, str(folder / script)], check=True)
