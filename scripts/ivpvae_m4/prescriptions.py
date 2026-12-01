import os
import pathlib

p_project = str(pathlib.Path(os.getcwd()).parents[1])

import pandas as pd
from datetime import datetime
import numpy as np

pd.set_option('display.max_rows', 50)
pd.set_option('display.max_columns', 300)

path_data = p_project + '/data/original/mimic4'
path_temp = p_project + '/data/mimic4'

adm = pd.read_csv(path_temp + '/processed/tables/admissions_processed.csv')

# only choose previously selected admission ids
presc=pd.read_csv(path_data + '/hosp/prescriptions.csv.gz')
adm_ids=list(adm['hadm_id'])
presc=presc.loc[presc['hadm_id'].isin(adm_ids)]

print('Number of patients remaining in the database: ')
print(presc['subject_id'].nunique())
presc.tail()

# take only the n most used items
n_best=20
pat_for_item=presc.groupby('drug')['subject_id'].nunique()
frequent_labels=pat_for_item.sort_values(ascending=False)[:n_best]

print(frequent_labels)

#Select entries whose drug name is in the list from the paper.
drugs_list=['Acetaminophen', 'Aspirin','Bisacodyl','Insulin','Heparin','Docusate Sodium','D5W','Potassium Chloride','Magnesium Sulfate','Metoprolol Tartrate','Sodium Chloride 0.9%  Flush','Pantoprazole']
presc2=presc.loc[presc['drug'].isin(drugs_list)]

print('Number of patients remaining in the database: ')
print(presc2['subject_id'].nunique())

print(presc2.groupby('drug')['dose_unit_rx'].value_counts())

#Units correction
presc2=presc2.drop(presc2.loc[presc2['dose_unit_rx'].isnull()].index).copy()
presc2=presc2.drop(presc2.loc[(presc2['drug']=='Acetaminophen')&(presc2['dose_unit_rx']!='mg')].index).copy()
presc2.loc[(presc2['drug']=='D5W')&(presc2['dose_unit_rx']=='ml'),'dose_unit_rx']='mL'
presc2=presc2.drop(presc2.loc[(presc2['drug']=='D5W')&(presc2['dose_unit_rx']!='mL')].index).copy()
presc2=presc2.drop(presc2.loc[(presc2['drug']=='Heparin')&(presc2['dose_unit_rx']!='UNIT')].index).copy()
presc2=presc2.drop(presc2.loc[(presc2['drug']=='Insulin')&(presc2['dose_unit_rx']!='UNIT')].index).copy()
presc2=presc2.drop(presc2.loc[(presc2['drug']=='Magnesium Sulfate')&(presc2['dose_unit_rx']!='gm')].index).copy()
presc2=presc2.drop(presc2.loc[(presc2['drug']=='Potassium Chloride')&(presc2['dose_unit_rx']!='mEq')].index).copy()
presc2.loc[(presc2['drug']=='Sodium Chloride 0.9%  Flush')&(presc2['dose_unit_rx']=='ml'),'dose_unit_rx']='mL'
presc2=presc2.drop(presc2.loc[(presc2['drug']=='Bisacodyl')&(presc2['dose_unit_rx']!='mg')].index).copy()
presc2=presc2.drop(presc2.loc[(presc2['drug']=='Pantoprazole')&(presc2['dose_unit_rx']!='mg')].index).copy()

presc2=presc2.drop(presc2.loc[(presc2['drug']=='Docusate Sodium')&(presc2['dose_unit_rx']!='mg')].index).copy()
presc2=presc2.drop(presc2.loc[(presc2['drug']=='Metoprolol Tartrate')&(presc2['dose_unit_rx']!='mg')].index).copy()

print(presc2.groupby('drug')['dose_unit_rx'].value_counts())

type(presc2["dose_val_rx"])

#We need to transform the value columns in float type.
original_num_entries=len(presc2.index)

presc2.dropna(subset=['dose_val_rx'], inplace=True)
presc2.drop(presc2.loc[presc2['dose_val_rx'].str.contains("'")].index, inplace=True)

#First transform the ranges (xx-yy) as the mean of the ranges.
range_df=presc2.loc[presc2["dose_val_rx"].str.contains("-")].copy()
range_df["First_digit"]=range_df["dose_val_rx"].str.split("-").str[0]
range_df.loc[range_df["First_digit"]=="",'First_digit'] = 0.0
range_df["First_digit"] = range_df["First_digit"].astype(float)
range_df["Second_digit"]=range_df["dose_val_rx"].str.split("-").str[1]
range_df.loc[range_df["Second_digit"]=="",'Second_digit']=range_df.loc[range_df["Second_digit"]=="",'First_digit']
range_df["Second_digit"]=range_df["Second_digit"].astype(float)
range_df["mean"]=(range_df["First_digit"]+range_df["Second_digit"])/2
range_df["dose_val_rx"]=range_df["mean"]
range_df.drop(columns=["First_digit","Second_digit","mean"],inplace=True)

#Now remove the entries with the - from the original df and force conversion to float.
presc3=presc2.drop(presc2.loc[presc2["dose_val_rx"].str.contains("-")].index).copy()
presc3["dose_val_rx"]=pd.to_numeric(presc2["dose_val_rx"], errors="coerce")
presc3.dropna(subset=["dose_val_rx"],inplace=True)

presc2=presc3.append(range_df)

print("Lost entries in the process : {}".format(original_num_entries-len(presc2.index)))

#To avoid confounding labels with labels from other tables, we add 'drug' to the name
presc2['charttime']=pd.to_datetime(presc2['starttime'], format='%Y-%m-%d %H:%M:%S')
presc2['drug']=presc2['drug']+' Drug'

presc2.head()

presc2.to_csv(path_temp + '/processed/tables/prescriptions_processed.csv')
