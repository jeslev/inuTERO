# Script to evaluate results based on different malformation criteria
# Same that evaluate_results.py but without computing all diferent criteria
import os
import pandas as pd
import numpy as np
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score, precision_score, recall_score,
                             average_precision_score, recall_score, confusion_matrix, roc_curve)


base_path = '/deepia/inutero/efemeris/data/efemeris_journal'
# output_path = '/deepia/inutero/efemeris/expes_journal/g1_number_t30'
output_path = '/data/expes_efemeris/g1_number_t30'
test_set = 'pregnancies.csv'
malfo_details = 'malformations.csv'


input_files = ['']

map_filenames = dict()
# for label in ['3g','2g','1g']:
#     for presc_label in ['full', 'filter']:
#         for t in ['all', 'demo', 'socio', 'presc']:

# Default
# for label in ['3g', '2g']:
#     for presc_label in ['full']:
#         for t in ['all', 'presc']:
#             datapath = f"lgb_{label}_{presc_label}_{t}_test_preds.csv"
#             input_files.append(datapath)



def create_annotation_test():

    df = pd.read_csv(
                f"{base_path}/{test_set}",
                sep= ';',
                encoding='ISO-8859-1',
                decimal=',',
            )
    df_malfo = pd.read_csv(
                f"{base_path}/{malfo_details}",
                sep= ';',
                encoding='ISO-8859-1',
                decimal=',',
            )

    df = df[['ID','NUM_MERE','NUM_GROSSESSE', 'MALFO_MAJEURE', 'split']]
    df_malfo = df_malfo.groupby('ID').agg(
        total_malf=('CODE_ICD', 'count'),
        list_malf=('CODE_ICD', lambda x: ','.join(x.astype(str)))
    ).reset_index()

    # Merge with A, preserving A's row order and all rows
    main_df = df.merge(df_malfo, on='ID', how='left')
    # Fill NaN values for IDs that don't appear in B
    main_df['total_malf'] = main_df['total_malf'].fillna(0).astype(int)
    main_df['list_malf'] = main_df['list_malf'].fillna('')
    df = main_df.copy()

    # Get all unique malformation codes from training set
    train_df = df[df['split'] == 'train']
    train_malformations = set()

    for malfs in train_df['list_malf']:
        if pd.notna(malfs) and malfs != '':
            # Split by comma and add to set
            train_malformations.update(malfs.split(','))

    print(f"Total unique malformations in train set: {len(train_malformations)}")

    # Filter for test rows only
    test_df = df[df['split'] == 'test'].copy()


    # Function to check if any malformation in test appears in train
    def check_in_train(list_malf):
        if pd.isna(list_malf) or list_malf == '':
            return 0

        # Split the malformations
        test_malfs = list_malf.split(',')

        # Check if any of them appear in train set
        for malf in test_malfs:
            if malf in train_malformations:
                return 1

        return 0


    # Apply the function to create in_train column
    test_df['in_train'] = test_df['list_malf'].apply(check_in_train)
    test_df.loc[test_df['MALFO_MAJEURE'] == 0, 'in_train'] = 2
    return test_df



def optimal_threshold_youden(y_true, y_pred):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    J = tpr - fpr
    return thresholds[np.argmax(J)]

def compute_basic_metrics(y_pred, y_true,threshold = 0.5):
    """Compute basic classification metrics."""

    threshold = optimal_threshold_youden(y_true, y_pred)

    y_pred_binary = (y_pred > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # recall for positive class
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # recall for negative class

    return {
        'auroc': roc_auc_score(y_true, y_pred),
        'auprc': average_precision_score(y_true, y_pred),
        'sensitivity': sensitivity,
        'specificity': specificity,
        'minpse': np.min(np.abs(y_pred - y_true))  # Minimum prediction squared error
    }


def compute_bootstrap_stats(metrics_list):
    """Compute mean and std from bootstrap samples."""
    if not metrics_list:
        return {}

    result = {}
    for metric_name in metrics_list[0].keys():
        values = [m[metric_name] for m in metrics_list if metric_name in m]
        if values:
            result[metric_name] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'ci_lower': np.percentile(values, 2.5),
                'ci_upper': np.percentile(values, 97.5)
            }
    return result

def bootstrap_sample_single_task(predictions, labels, n_bootstrap=500):
    """Generate bootstrap samples and compute metrics for single task."""
    np.random.seed(42)
    metrics_list = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(len(predictions), len(predictions), replace=True)
        boot_preds = predictions[indices]
        boot_labels = labels[indices]

        # Skip if bootstrap sample has only one class
        if len(np.unique(boot_labels)) < 2:
            continue

        metrics = compute_basic_metrics(boot_preds, boot_labels)
        metrics_list.append(metrics)

    return metrics_list


def evaluate_bootstrap(df_results, n = 500):

    if len(df_results[df_results['MALFO_MAJEURE']==1])==0: # no positive cases
        return ("-","-")
    predicted_proba = df_results['predicted_proba'].values
    true_labels = df_results['true_label'].values

    metrics_list = bootstrap_sample_single_task(predicted_proba, true_labels, n_bootstrap=n)
    metrics_stats = compute_bootstrap_stats(metrics_list)
    return (f"{metrics_stats['auroc']['mean']*100:.2f} ({metrics_stats['auroc']['std']*100:.2f})",
            f"{metrics_stats['auprc']['mean']*100:.2f} ({metrics_stats['auprc']['std']*100:.2f})",
            f"{metrics_stats['sensitivity']['mean']*100:.2f} ({metrics_stats['sensitivity']['std']*100:.2f})",
            f"{metrics_stats['specificity']['mean']*100:.2f} ({metrics_stats['specificity']['std']*100:.2f})")


def get_total_malf(df):
    tot = df['MALFO_MAJEURE'].eq(1).sum()
    percentage = (df['MALFO_MAJEURE'].eq(1).mean() * 100)
    return f"{percentage:.2f} ({tot})"




def create_latex(my_results):
    df = pd.DataFrame(my_results)
    # Keep first row, sort the rest by AUC (descending)
    latex_table = df.to_latex(index=False, float_format="%.2f")
    return latex_table






def time_based_results(test_df):
    # Feature exploration based on time
    t0 = [-30, 0, 14]
    t0 = [-14, -7]
    t0 = [-30, -14, -7, 0]
    tf = [0, 14, 56, 62, 69, 76, 83, 90, 97]

    t0 = [-30, -14, -7, 0]
    tf = [0, 14, 21, 28, 35, 42, 49, 56, 62, 69, 76, 83, 90, 97]
    all_results_roc = []
    all_results_prc = []
    all_results_sensitivity = []
    all_results_specificity = []

    for prefix in ['xgb', 'lgb']:
        for t_ini in t0:
            tmp_results_roc, tmp_results_prc = [f'{prefix}_{t_ini}'],[f'{prefix}_{t_ini}']
            tmp_results_sensitivity, tmp_results_specificity = [f'{prefix}_{t_ini}'], [f'{prefix}_{t_ini}']
            for t_end in tf:
                print("Processing", t_ini, t_end)
                if t_end <= t_ini:
                    tmp_results_roc.append(-1)
                    tmp_results_prc.append(-1)
                    tmp_results_sensitivity.append(-1)
                    tmp_results_specificity.append(-1)
                    continue
                # datapath = f'{prefix}_time_from_{t_ini}_to_{t_end}_2g_full_presc_test_preds.csv'
                # datapath = f'{prefix}_time_from_{t_ini}_to_{t_end}_2g_full_all_test_preds.csv'
                # datapath = f'{prefix}_flag_time_from_{t_ini}_to_{t_end}_2g_full_all_test_preds.csv'


                datapath = f'{prefix}_flag_time_from_{t_ini}_to_{t_end}_presc_2g_full_all_test_preds.csv'
                datapath = f'{prefix}_flag_time_from_{t_ini}_to_{t_end}_presc_2g_full_presc_test_preds.csv'

                output_model = os.path.join(output_path, datapath)
                model_name = datapath.replace('_test_preds.csv', '').replace('_', ' ')
                df_results = pd.read_csv(output_model, sep=',', decimal='.')[['true_label', 'predicted_proba']]
                df_results['total_malf'] = test_df['total_malf'].values
                df_results['in_train'] = test_df['in_train'].values
                df_results['MALFO_MAJEURE'] = test_df['MALFO_MAJEURE'].values

                ### All
                my_results = df_results
                ### Total
                roc, prc, sensitivity, specificity = evaluate_bootstrap(my_results)
                tmp_results_roc.append(roc)
                tmp_results_prc.append(prc)
                tmp_results_sensitivity.append(sensitivity)
                tmp_results_specificity.append(specificity)
            all_results_roc.append(tmp_results_roc)
            all_results_prc.append(tmp_results_prc)
            all_results_sensitivity.append(tmp_results_sensitivity)
            all_results_specificity.append(tmp_results_specificity)



    # Make Latex table

    my_latex = create_latex(all_results_roc)
    print("ROC Table")
    print(my_latex)

    print("="*50)
    my_latex = create_latex(all_results_prc)
    print("PRC Table")
    print(my_latex)

    print("=" * 50)
    my_latex = create_latex(all_results_sensitivity)
    print("sensitivity Table")
    print(my_latex)

    print("=" * 50)
    my_latex = create_latex(all_results_specificity)
    print("specificity Table")
    print(my_latex)


def method_based_results(test_df):
    # Feature exploration based on time
    methods = ['variance', 'rfe', 'mi', 'mrmr']
    all_results_roc = []
    all_results_prc = []


    for method in methods:
        tmp_results_roc, tmp_results_prc = [f'{method}'], [f'{method}']
        for r in range(1,10): # 1..9
            for prefix in ['lgb']:
                print("Processing", method, r)

                datapath = f'{prefix}_{method}_{r}_2g_full_all_test_preds.csv'

                output_model = os.path.join(output_path, datapath)
                model_name = datapath.replace('_test_preds.csv', '').replace('_', ' ')

                df_results = pd.read_csv(output_model, sep=',', decimal='.')[['true_label', 'predicted_proba']]
                df_results['total_malf'] = test_df['total_malf'].values
                df_results['in_train'] = test_df['in_train'].values
                df_results['MALFO_MAJEURE'] = test_df['MALFO_MAJEURE'].values

                ### All
                my_results = df_results
                ### Total
                roc, prc = evaluate_bootstrap(my_results)
                tmp_results_roc.append(roc)
                tmp_results_prc.append(prc)
        all_results_roc.append(tmp_results_roc)
        all_results_prc.append(tmp_results_prc)

    # Make Latex table

    my_latex = create_latex(all_results_roc)
    print("ROC Table")
    print(my_latex)

    print("=" * 50)
    my_latex = create_latex(all_results_prc)
    print("PRC Table")
    print(my_latex)

if __name__ == '__main__':
    test_df = create_annotation_test()
    time_based_results(test_df)
    # method_based_results(test_df)