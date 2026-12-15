# Stack the per-variant outputs of sensitivity_variants.py into one table (table S11).
import os, glob
import pandas as pd
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))   # run everything from the repository root
files = sorted(glob.glob('results/checks/variants/out_*.csv'))
pd.concat([pd.read_csv(f) for f in files]).to_csv('results/checks/sensitivity_all_variants_dry.csv', index=False)
print(len(files), 'variants combined')
