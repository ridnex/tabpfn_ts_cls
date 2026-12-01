import os
import pathlib

p_project = str(pathlib.Path(os.getcwd()).parents[1])

import os
import pandas as pd
from datetime import datetime
import numpy as np

path_data = p_project + '/data/original/mimic4'
path_temp = p_project + '/data/mimic4'

fn = path_data + '/core/admissions.csv.gz'
adm = pd.read_csv(fn, compression='gzip')

#keep only patients present in patients data
patients_df=pd.read_csv(path_data + '/core/patients.csv.gz')
adm_dob=pd.merge(patients_df[['subject_id','anchor_age']], adm, on='subject_id')

#keep only patients present in ICU
icustay_df = pd.read_csv(path_data + '/icu/icustays.csv.gz', compression='gzip')
adm_icu = pd.merge(icustay_df[['hadm_id', 'los']], adm_dob, on='hadm_id')
adm_icu.rename(columns = {'los': 'icu_los'}, inplace = True)

adm_icu_selected=adm_icu.loc[(adm_icu['icu_los']<30) & (adm_icu['icu_los']>1)]
print('Number of patients remaining in the dataframe: ')
print(len(adm_icu_selected.index))

adm_icu_selected.head()

path_processed = path_temp + '/processed'
if not os.path.exists(path_processed):
    os.mkdir(path_processed)

adm_icu_selected.to_csv(path_processed + '/admissions_processed.csv')
