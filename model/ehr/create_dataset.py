
import pandas as pd
import numpy as np
import os
import logging
from pathlib import Path
import pickle
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score, precision_score, recall_score,
                             average_precision_score, recall_score, confusion_matrix, roc_curve)
import math
import sys
import json
from datasets import load_from_disk
import torch
base_data_path = '/deepia/inutero/efemeris/data/efemeris_text'
output_base_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/'
split_path = 'pregnancies.csv'
profiles_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/simple_txt_profilegeo_en.csv'
dataset_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/ds_full_eval_all_from_-30_to_56/'


# EFEMERIS LIGHT version
easy_dataset_path = '/deepia/inutero/efemeris/data/efemeris_text_journal/ds_easy_full_eval_all_from_-30_to_56/'
easy_split_path = 'pregnancies_easy.csv'


def read_csv(path_csv, dtypes=None):
    """Read CSV file with error handling and validation."""
    filepath = Path(path_csv)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    try:
        df = pd.read_csv(
            filepath,
            dtype=dtypes,
            sep= ';',
            encoding='ISO-8859-1',
            decimal=',',
        )
        return df
    except Exception as e:

        raise


from pyhealth.datasets import BaseEHRDataset
from pyhealth.data import Event, Visit, Patient
from pyhealth.datasets.utils import strptime
from tqdm import tqdm

from pyhealth.models import Transformer, RNN, RETAIN, GRASP
from pyhealth.trainer import Trainer
from pyhealth.datasets import get_dataloader
from pyhealth.metrics.binary import binary_metrics_fn
import argparse



def split_dataset(dataset, list_ids):
    train_ids, val_ids, test_ids = list_ids

    train_index = []
    val_index = []
    test_index = []

    all_numg = set()
    map_numg = {}
    for i in range(len(dataset)):
        pid = dataset[i]["visit_id"]
        all_numg.add(pid)
        map_numg[pid] = i

    # Iterate in natural order to preserve ordering for val/test
    for pid in train_ids:
        if pid in all_numg:
            train_index.append(map_numg[pid])

    for pos_idx, pid in enumerate(val_ids):
        if pid in all_numg:
            val_index.append(map_numg[pid])

    for pos_idx, pid in enumerate(test_ids):
        if pid in all_numg:
            test_index.append(map_numg[pid])

    train_dataset = torch.utils.data.Subset(dataset, train_index)
    val_dataset = torch.utils.data.Subset(dataset, val_index)
    test_dataset = torch.utils.data.Subset(dataset, test_index)
    return train_dataset, val_dataset, test_dataset


class EFEMERISLightDataset(BaseEHRDataset):
    def parse_tables(self):
        # patients is a dict of Patient objects indexed by patient_id
        patients = dict()
        # process patients and admissions tables
        patients = self.parse_basic_info(patients)

        # process clinical tables
        for table in self.tables:
            try:
                # use lower case for function name
                patients = getattr(self, f"parse_{table.lower()}")(patients)
            except AttributeError:
                raise NotImplementedError(
                    f"Parser for table {table} is not implemented yet."
                )
        return patients

    """ THE VERY FIRST FUNCTION: clean patient-visit structure

        Note: You will create an empty nested dictionary structrue
          - level 1: patients: patient_id -> Patient
          - level 2: Patient.visit: visit_id -> Visit
    """

    def parse_basic_info(self, patients):

        # load patients info
        patients_df = read_csv( os.path.join(self.root, easy_split_path), dtypes={'NUM_GROSSESSE':str, 'NUM_MERE': str} )
        patients_df = patients_df.sort_values(["DATE_LMP"], ascending=True)

        # load patients
        for p_id, p_info in tqdm(patients_df.groupby('NUM_MERE')    , desc="Parsing PATIENTS"):
            # check <pyhealth.data.Patient> in https://pyhealth.readthedocs.io/en/latest/api/data/pyhealth.data.Patient.html
            patient = Patient(
                patient_id=p_id,
                birth_datetime=None,
                death_datetime=None,
                gender=None,
                ethnicity=None,
            )

            # load visits
            for v_id, v_info in p_info.iterrows():
                # check <pyhealth.data.Patient> in https://pyhealth.readthedocs.io/en/latest/api/data/pyhealth.data.Visit.html
                visit = Visit(
                    visit_id=v_info['NUM_GROSSESSE'],
                    label=v_info['MALFO_MAJEURE'],
                    patient_id=p_id,
                    encounter_time=None,
                    discharge_time=None,
                    discharge_status=None,
                    fetal_sex='Male' if v_info['SEXE'] == 'M' else 'Female',
                    age=v_info['AGE'],
                    alcohol=v_info['ALCOOL'],
                    smoke=v_info['TABAC'],
                    pregnancies=v_info['GESTITE'],
                    hta=v_info['HTA_TOT'],
                    history_diabetes=v_info['ATCD_DIABETE'],
                    diabetes_gest=v_info['DIAB_GESTA'],
                    ald=v_info['ALD'],
                    geo_density=v_info['DENSITE_GEO'],
                    fdep=v_info['FDEP'],
                )
                # add visit
                patient.add_visit(visit)
            # add patient
            patients[p_id] = patient
        return patients

    """ PRESCRIPTIONS Process Function

        Note: You will insert the prescription info into each visit (pregnancy)
            - the function name is '_parse_' + lowercase(csv_table_name) 
    """

    def parse_prescriptions(self, patients):

        # the table name
        table = "prescriptions"

        prescriptions_df = read_csv(os.path.join(self.root, f"{table}.csv"),
                               dtypes={'NUM_GROSSESSE': str, 'NUM_MERE': str})

        prescriptions_df = prescriptions_df[
            (prescriptions_df['DELAI_PRESCRIPTION_SA'] >= -30) & (prescriptions_df['DELAI_PRESCRIPTION_SA'] <= 56)]

        pregnancies_df = read_csv(os.path.join(self.root, easy_split_path),
                                  dtypes={'NUM_GROSSESSE': str, 'NUM_MERE': str})

        prescriptions_df = prescriptions_df.merge(
            pregnancies_df[['NUM_GROSSESSE', 'NUM_MERE']],
            on='NUM_GROSSESSE',
            how='left'
        )
        prescriptions_df = prescriptions_df.sort_values(["DELAI_PRESCRIPTION_SA"], ascending=True)

        # iterate over each patient and visit
        for (p_id, v_id), v_info in tqdm(prescriptions_df.groupby(["NUM_MERE", "NUM_GROSSESSE"]), desc=f"Parsing {table}"):
            for code, delai, name, cip, quant, teratogen in zip(v_info["atc"], v_info['DELAI_PRESCRIPTION_SA'],
                                                                v_info['NOM'], v_info['CIP'], v_info['QUANT'], v_info['TERATOGENE']):
                # breakpoint()
                event = Event(
                    code=code,
                    table=table,
                    vocabulary="atc",
                    visit_id=v_id,
                    patient_id=p_id,
                    delai=delai,
                    name=name,
                    cip=cip,
                    # label=v_info['LIBELLE_ATC'],
                    quant=quant,
                    teratogen=teratogen,
                )
                # update patient-visit structure
                patients = self._add_event_to_patient_dict(patients, event)
        return patients



class EFEMERISDataset(BaseEHRDataset):
    def parse_tables(self):
        # patients is a dict of Patient objects indexed by patient_id
        patients = dict()
        # process patients and admissions tables
        patients = self.parse_basic_info(patients)

        # process clinical tables
        for table in self.tables:
            try:
                # use lower case for function name
                patients = getattr(self, f"parse_{table.lower()}")(patients)
            except AttributeError:
                raise NotImplementedError(
                    f"Parser for table {table} is not implemented yet."
                )
        return patients

    """ THE VERY FIRST FUNCTION: clean patient-visit structure

        Note: You will create an empty nested dictionary structrue
          - level 1: patients: patient_id -> Patient
          - level 2: Patient.visit: visit_id -> Visit
    """

    def parse_basic_info(self, patients):

        # load patients info
        patients_df = read_csv( os.path.join(self.root, split_path), dtypes={'NUM_GROSSESSE':str, 'NUM_MERE': str} )
        patients_df = patients_df.sort_values(["DATE_LMP"], ascending=True)
        breakpoint()

        # load patients
        for p_id, p_info in tqdm(patients_df.groupby('NUM_MERE')    , desc="Parsing PATIENTS"):
            # check <pyhealth.data.Patient> in https://pyhealth.readthedocs.io/en/latest/api/data/pyhealth.data.Patient.html
            patient = Patient(
                patient_id=p_id,
                birth_datetime=None,
                death_datetime=None,
                gender=None,
                ethnicity=None,
            )

            # load visits
            for v_id, v_info in p_info.iterrows():
                # check <pyhealth.data.Patient> in https://pyhealth.readthedocs.io/en/latest/api/data/pyhealth.data.Visit.html
                visit = Visit(
                    visit_id=v_info['NUM_GROSSESSE'],
                    label=v_info['MALFO_MAJEURE'],
                    patient_id=p_id,
                    encounter_time=None,
                    discharge_time=None,
                    discharge_status=None,
                    fetal_sex='Male' if v_info['SEXE'] == 'M' else 'Female',
                    age=v_info['AGE'],
                    alcohol=v_info['ALCOOL'],
                    smoke=v_info['TABAC'],
                    pregnancies=v_info['GESTITE'],
                    hta=v_info['HTA_TOT'],
                    history_diabetes=v_info['ATCD_DIABETE'],
                    diabetes_gest=v_info['DIAB_GESTA'],
                    ald=v_info['ALD'],
                    geo_density=v_info['DENSITE_GEO'],
                    fdep=v_info['FDEP'],
                )
                # add visit
                patient.add_visit(visit)
            # add patient
            patients[p_id] = patient
        return patients

    """ PRESCRIPTIONS Process Function

        Note: You will insert the prescription info into each visit (pregnancy)
            - the function name is '_parse_' + lowercase(csv_table_name) 
    """

    def parse_prescriptions(self, patients):

        # the table name
        table = "prescriptions"

        prescriptions_df = read_csv(os.path.join(self.root, f"{table}.csv"),
                               dtypes={'NUM_GROSSESSE': str, 'NUM_MERE': str})

        prescriptions_df = prescriptions_df[
            (prescriptions_df['DELAI_PRESCRIPTION_SA'] >= -30) & (prescriptions_df['DELAI_PRESCRIPTION_SA'] <= 56)]

        pregnancies_df = read_csv(os.path.join(self.root, split_path),
                                    dtypes={'NUM_GROSSESSE': str, 'NUM_MERE': str})

        prescriptions_df = prescriptions_df.merge(
            pregnancies_df[['NUM_GROSSESSE', 'NUM_MERE']],
            on='NUM_GROSSESSE',
            how='left'
        )
        prescriptions_df = prescriptions_df.sort_values(["DELAI_PRESCRIPTION_SA"], ascending=True)

        # iterate over each patient and visit
        for (p_id, v_id), v_info in tqdm(prescriptions_df.groupby(["NUM_MERE", "NUM_GROSSESSE"]), desc=f"Parsing {table}"):
            for code, delai, name, cip, quant, teratogen in zip(v_info["atc"], v_info['DELAI_PRESCRIPTION_SA'],
                                                                v_info['NOM'], v_info['CIP'], v_info['QUANT'], v_info['TERATOGENE']):
                # breakpoint()
                event = Event(
                    code=code,
                    table=table,
                    vocabulary="atc",
                    visit_id=v_id,
                    patient_id=p_id,
                    delai=delai,
                    name=name,
                    cip=cip,
                    # label=v_info['LIBELLE_ATC'],
                    quant=quant,
                    teratogen=teratogen,
                )
                # update patient-visit structure
                patients = self._add_event_to_patient_dict(patients, event)
        return patients


def major_congenital_malformation_prediction(patient):
    """
    patient is a <pyhealth.data.Patient> object
    """
    samples = []

    for visit in patient:
        atc_drugs = [x.code for x in visit.get_event_list(table='prescriptions')]
        cip_drugs = [str(x.attr_dict['cip']) for x in visit.get_event_list(table='prescriptions')]
        delai_drugs = [x.attr_dict['delai'] for x in visit.get_event_list(table='prescriptions')]
        # quant_drugs = [x.attr_dict['quant'] for x in visit.get_event_list(table='prescriptions')]
        teratogen_drugs = [str(int(x.attr_dict['teratogen'])) for x in visit.get_event_list(table='prescriptions')]


        # step 1: exclusion criteria: visits without drug
        # if len(atc_drugs) == 0: continue
        # Instead of ignoring, we add a fake code to indicate None meds
        if len(atc_drugs) == 0:
            atc_drugs = ['None']
            cip_drugs = ['None']

        # step 2: assemble the samples
        sex_fet = 1 if visit.attr_dict['fetal_sex'] == 'M' else 2
        samples.append(
            {
                "visit_id": visit.visit_id,
                "patient_id": patient.patient_id,
                "fetal_sex": visit.attr_dict['fetal_sex'],
                "age": visit.attr_dict['age'],
                "alcohol": visit.attr_dict['alcohol'],
                "smoke": visit.attr_dict['smoke'],
                "pregnancies": int(val) if not pd.isna(val := visit.attr_dict['pregnancies']) else 0,
                "hta": int(val) if not pd.isna(val := visit.attr_dict['hta']) else 0,
                "history_diabetes": int(val) if not pd.isna(val := visit.attr_dict['history_diabetes']) else 0,
                "diabetes_gest": int(val) if not pd.isna(val := visit.attr_dict['diabetes_gest']) else 0,
                "ald": int(val) if not pd.isna(val := visit.attr_dict['ald']) else 0,
                "geo_density": int(val) if not pd.isna(val := visit.attr_dict['geo_density']) else 0,
                "fdep": int(val) if not pd.isna(val := visit.attr_dict['fdep']) else 0,
                # the following keys can be the "feature_keys" or "label_key" for initializing downstream ML model
                "drugs": atc_drugs,
                "cip": cip_drugs,
                ## "quant": quant_drugs,
                # "teratogen": teratogen_drugs,
                # "delai": delai_drugs,
                "first_med": min(delai_drugs) if len(delai_drugs) > 0 else 0,
                "last_med": max(delai_drugs) if len(delai_drugs) > 0 else 0,
                "avg_med": (1.0*sum(delai_drugs))/(1.0*len(delai_drugs)) if len(delai_drugs) > 0 else 0,
                "demographics1": [[ sex_fet, visit.attr_dict['age'],visit.attr_dict['alcohol'],visit.attr_dict['smoke'],
                               int(val) if not pd.isna(val := visit.attr_dict['pregnancies']) else 0, int(val) if not pd.isna(val := visit.attr_dict['hta']) else 0,
                               int(val) if not pd.isna(val := visit.attr_dict['history_diabetes']) else 0, int(val) if not pd.isna(val := visit.attr_dict['diabetes_gest']) else 0,
                               int(val) if not pd.isna(val := visit.attr_dict['ald']) else 0, int(val) if not pd.isna(val := visit.attr_dict['geo_density']) else 0,
                               int(val) if not pd.isna(val := visit.attr_dict['geo_density']) else 0]],
                "demographics2": [[float(val) if not pd.isna(val := visit.attr_dict['fdep']) else 0,
                                 float(min(delai_drugs) if len(delai_drugs) > 0 else 0 ), float(max(delai_drugs) if len(delai_drugs) > 0 else 0),
                                 (1.0 * sum(delai_drugs)) / (1.0 * len(delai_drugs)) if len(delai_drugs) > 0 else 0 ]],
                "label": visit.attr_dict['label'],
            }
        )

    # breakpoint()
    return samples


def main(model_name, learninig_rate=1e-4, epochs=10):

    # prescriptions_df = read_csv('/deepia/inutero/efemeris/data/efemeris_journal/prescriptions.csv')
    # print(prescriptions_df.shape)
    # prescriptions_df = prescriptions_df[(prescriptions_df['DELAI_PRESCRIPTION_SA']>=30)&(prescriptions_df['DELAI_PRESCRIPTION_SA']<=56)]
    # profile_df = read_csv('/deepia/inutero/efemeris/data/efemeris_journal/pregnancies.csv')
    #
    # print(prescriptions_df.shape)
    # breakpoint()

    # Load dataset
    # exp_name = f"{model_name}_{learninig_rate}_{epochs}"
    # output_path = f"/data/expes_efemeris/ehr_models/{exp_name}"
    # efemeris_ds=  EFEMERISDataset(root="/deepia/inutero/efemeris/data/efemeris_journal/",
    #     tables=["PRESCRIPTIONS"],)

    exp_name = f"easy_{model_name}_{learninig_rate}_{epochs}"
    output_path = f"/data/expes_efemeris/ehr_models/{exp_name}"
    efemeris_ds = EFEMERISLightDataset(root="/deepia/inutero/efemeris/data/efemeris_journal/",
                                  tables=["PRESCRIPTIONS"], )



    print(efemeris_ds.stat())

    print(efemeris_ds.info())
    # Load task
    mcm_dataset = efemeris_ds.set_task(major_congenital_malformation_prediction)
    mcm_dataset.stat()

    # data split
    # ds_full = load_from_disk(dataset_path)
    ds_full = load_from_disk(easy_dataset_path)
    train_ids = list(pd.DataFrame(ds_full['train']).NUM_GROSSESSE.values)
    val_ids = list(pd.DataFrame(ds_full['val']).NUM_GROSSESSE.values)
    test_ids = list(pd.DataFrame(ds_full['test']).NUM_GROSSESSE.values)
    # ds_full['train']

    train_dataset, val_dataset, test_dataset = split_dataset(mcm_dataset, [train_ids, val_ids, test_ids])

    # create dataloaders (they are <torch.data.DataLoader> object)
    batch_size = 64
    train_loader = get_dataloader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = get_dataloader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = get_dataloader(test_dataset, batch_size=batch_size, shuffle=False)

    # RNN, Transformer, Retrain, Grasp
    if model_name=='transformer':
        # Model
        model = Transformer(
            dataset=mcm_dataset,
            # feature_keys=["fetal_sex", "age", "alcohol", "smoke", "pregnancies", "hta", "history_diabetes", "diabetes_gest",
            #               "ald", "geo_density", "fdep", "drugs", "cip", "first_med", "last_med", "avg_med"],
            feature_keys=["drugs", "cip", "demographics1", "demographics2"],
            label_key="label",
            mode="binary",
        )
    elif model_name=='rnn':

        # Model
        model = RNN(
            dataset=mcm_dataset,
            feature_keys=["drugs", "cip", "demographics1", "demographics2"],
            label_key="label",
            mode="binary",
        )

    elif model_name=='retain':

        # Model
        model = RETAIN(
            dataset=mcm_dataset,
            feature_keys=["drugs", "cip", "demographics1", "demographics2"],
            label_key="label",
            mode="binary",
        )
    elif model_name=='grasp':

        # Model
        model = GRASP(
            dataset=mcm_dataset,
            feature_keys=["drugs", "cip", "demographics1", "demographics2"],
            label_key="label",
            use_embedding=[True, True, False, False],
            mode="binary",
        )
    else:
        print("Model not recognized")
        return


    # Train
    trainer = Trainer(model=model,
                      metrics=["pr_auc", "roc_auc"],
                      output_path=output_path,
                      exp_name=exp_name,
                      )

    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        epochs=epochs,
        monitor="pr_auc",
        optimizer_params={"lr": learninig_rate},
    )

    # option 1: use our built-in evaluation metric
    # breakpoint()
    score = trainer.evaluate(test_loader)
    print(score)
    y_true, y_prob, loss = trainer.inference(test_loader)
    result = binary_metrics_fn(y_true, y_prob, metrics=["pr_auc", "roc_auc", "f1"])

    y_true = [int(x) for x in y_true]
    # Need to create a dataset with these columns
    # At least with split, true_label, predicted_proba, sample_idx
    # split,model,true_label,predicted_proba,predicted_label,sample_idx
    df = pd.DataFrame({
        'true_label': y_true,  # or y_true.flatten()
        'predicted_proba': y_prob.ravel(),  # or y_prob.flatten()
        'num_grossesse' : test_ids,
        'sample_idx': [i for i in range(len(test_ids))],
    })
    df['split'] = 'test'


    filepath = f"{output_path}_predictions.csv"
    df.to_csv(filepath, index=False)
    print(f"Saved predictions to {filepath}")

    print(result)



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="model name")
    parser.add_argument("lr", help="learning rate")
    parser.add_argument("epochs", help="epochs")

    args = parser.parse_args()
    print(f"Running configuration: model={args.model}, lr={args.lr}, epochs={args.epochs}")
    main(args.model, learninig_rate=float(args.lr), epochs=int(args.epochs))

    # main("transformer", learninig_rate=1e-4, epochs=1)
    # main("rnn", learninig_rate=1e-4, epochs=1)
    # main("retain", learninig_rate=1e-4, epochs=1)
    # main("grasp", learninig_rate=1e-4, epochs=1)
