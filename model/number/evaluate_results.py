# Script to evaluate results based on different malformation criteria
import os
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score, average_precision_score


base_path = '/deepia/inutero/efemeris/data/efemeris_journal'
output_path = '/deepia/inutero/efemeris/expes_journal/g1_number_t30'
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

# Feature exploration based on time
t0 = [-30, 0, 14]
tf = [0, 14, 56, 62, 69, 76, 83, 90, 97]

for prefix in ['xgb', 'lgb']:
    for t_ini in t0:
        for t_end in tf:
            if t_end <= t_ini:
                continue
            # datapath = f'{prefix}_time_from_{t_ini}_to_{t_end}_2g_full_presc_test_preds.csv'
            datapath = f'{prefix}_time_from_{t_ini}_to_{t_end}_2g_full_all_test_preds.csv'
            # datapath = f'{prefix}_flag_time_from_{t_ini}_to_{t_end}_2g_full_all_test_preds.csv'
            input_files.append(datapath)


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


def compute_basic_metrics(y_pred, y_true,threshold = 0.5):
    """Compute basic classification metrics."""
    return {
        'auroc': roc_auc_score(y_true, y_pred),
        'auprc': average_precision_score(y_true, y_pred),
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
            f"{metrics_stats['auprc']['mean']*100:.2f} ({metrics_stats['auprc']['std']*100:.2f})")


def get_total_malf(df):
    tot = df['MALFO_MAJEURE'].eq(1).sum()
    percentage = (df['MALFO_MAJEURE'].eq(1).mean() * 100)
    return f"{percentage:.2f} ({tot})"




def create_latex(my_results):
    columns = ['Model', 'In-Single', 'In-Multiple', 'In-All', 'Out-Single', 'Tot-Single', 'Tot-Multiple', 'Tot-All']
    df = pd.DataFrame(my_results, columns=columns)
    # Keep first row, sort the rest by AUC (descending)
    first_row = df.iloc[[0]]
    sorted_rest = df.iloc[1:].sort_values(by="Tot-All", ascending=False)
    # Concatenate back together
    df_sorted = pd.concat([first_row, sorted_rest], ignore_index=True)
    latex_table = df_sorted.to_latex(index=False, float_format="%.2f")
    return latex_table


test_df = create_annotation_test()
# The goal is to create a table with columns
# Single | Multi | All, and for each one In|out|Total

all_results_roc = []
all_results_prc = []
for input_file in input_files:
    line_results_roc = []
    line_results_prc = []

    if input_file == '':
        model_name='baseline'
        line_results_roc = ['50.0']*9
        tmp_df = test_df[test_df['total_malf'] <= 1] # Single
        line_results_prc.append(get_total_malf(tmp_df[tmp_df['in_train'] != 0])) # 0
        line_results_prc.append(get_total_malf(tmp_df[tmp_df['in_train'] != 1])) # 1
        line_results_prc.append(get_total_malf(tmp_df)) #2

        tmp_df = test_df[test_df['total_malf'] != 1]  # Multiple
        line_results_prc.append(get_total_malf(tmp_df[tmp_df['in_train'] != 0])) # 3
        line_results_prc.append(get_total_malf(tmp_df[tmp_df['in_train'] != 1]))# 4
        line_results_prc.append(get_total_malf(tmp_df))# 5

        tmp_df = test_df # all
        line_results_prc.append(get_total_malf(tmp_df[tmp_df['in_train'] != 0])) # 6
        line_results_prc.append(get_total_malf(tmp_df[tmp_df['in_train'] != 1])) # 7
        line_results_prc.append(get_total_malf(tmp_df)) # 8

        # Change order
        # all_results_roc.append([model_name]+line_results_roc)
        # all_results_prc.append([model_name]+line_results_prc)
        all_results_roc.append([model_name,line_results_roc[0],line_results_roc[3],line_results_roc[6],
                               line_results_roc[1], line_results_roc[2],line_results_roc[5], line_results_roc[8]])
        all_results_prc.append([model_name, line_results_prc[0], line_results_prc[3], line_results_prc[6],
                                line_results_prc[1], line_results_prc[2], line_results_prc[5], line_results_prc[8]])

        continue

    output_model = os.path.join(output_path, input_file)
    model_name = input_file.replace('_test_preds.csv', '').replace('_', ' ')

    df_results = pd.read_csv(output_model, sep= ',', decimal='.')[['true_label', 'predicted_proba']]
    df_results['total_malf'] = test_df['total_malf'].values
    df_results['in_train'] = test_df['in_train'].values
    df_results['MALFO_MAJEURE'] = test_df['MALFO_MAJEURE'].values

    # Create different evaluation sets
    ## Single
    my_results = df_results[df_results['total_malf'] <= 1]
    ### In training
    roc, prc = evaluate_bootstrap(my_results[my_results['in_train'] != 0])
    line_results_roc.append(roc)
    line_results_prc.append(prc)
    ### Out training
    roc, prc = evaluate_bootstrap(my_results[my_results['in_train'] != 1])
    line_results_roc.append(roc)
    line_results_prc.append(prc)
    ### Total
    roc, prc = evaluate_bootstrap(my_results)
    line_results_roc.append(roc)
    line_results_prc.append(prc)


    ## Multiple
    my_results = df_results[df_results['total_malf'] != 1]
    ### In training
    roc, prc = evaluate_bootstrap(my_results[my_results['in_train'] != 0])
    line_results_roc.append(roc)
    line_results_prc.append(prc)
    ### Out training
    roc, prc = evaluate_bootstrap(my_results[my_results['in_train'] != 1])
    line_results_roc.append(roc)
    line_results_prc.append(prc)
    ### Total
    roc, prc = evaluate_bootstrap(my_results)
    line_results_roc.append(roc)
    line_results_prc.append(prc)

    ### All
    my_results = df_results
    roc, prc = evaluate_bootstrap(my_results)
    ### In training
    roc, prc = evaluate_bootstrap(my_results[my_results['in_train'] != 0])
    line_results_roc.append(roc)
    line_results_prc.append(prc)
    ### Out training
    roc, prc = evaluate_bootstrap(my_results[my_results['in_train'] != 1])
    line_results_roc.append(roc)
    line_results_prc.append(prc)
    ### Total
    roc, prc = evaluate_bootstrap(my_results)
    line_results_roc.append(roc)
    line_results_prc.append(prc)

    # all_results_roc.append([model_name] + line_results_roc)
    # all_results_prc.append([model_name] + line_results_prc)
    all_results_roc.append([model_name, line_results_roc[0], line_results_roc[3], line_results_roc[6],
                            line_results_roc[1], line_results_roc[2], line_results_roc[5], line_results_roc[8]])
    all_results_prc.append([model_name, line_results_prc[0], line_results_prc[3], line_results_prc[6],
                            line_results_prc[1], line_results_prc[2], line_results_prc[5], line_results_prc[8]])


# Make Latex table

my_latex = create_latex(all_results_roc)
print("ROC Table")
print(my_latex)

print("="*50)
my_latex = create_latex(all_results_prc)
print("PRC Table")
print(my_latex)
