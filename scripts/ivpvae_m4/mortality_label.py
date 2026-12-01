import os
import pathlib

import pandas as pd


path_proj = pathlib.Path(os.getcwd()).parents[1]
path_mimic4 = path_proj/'data/mimic4'
path_processed = path_proj/'data/mimic4/processed'

mimic4_df = pd.read_csv(path_processed/'mimic4_full_dataset.csv', index_col='ID')

all_ids = pd.DataFrame(mimic4_df.index.unique(), columns=['ID'])

adm = pd.read_csv(path_mimic4/'raw/core/admissions.csv.gz', compression='gzip')

# Mortality label

tvt_mortality_labels = adm[adm['hadm_id'].isin(mimic4_df.index)][['hadm_id', 'hospital_expire_flag']].rename(columns={'hadm_id': 'ID', 'hospital_expire_flag': 'labels'})

tvt_mortality_labels.reset_index(drop=True).to_csv(path_processed/'mortality_labels.csv', index=False)
