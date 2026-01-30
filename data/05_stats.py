from collections import Counter
from datasets import load_from_disk


def analyze_dataset(dataset_dict):
    results = {}

    for split_name in ['train', 'val', 'test']:
        split = dataset_dict[split_name]

        unique_num_mere = len(set(split['NUM_MERE']))
        unique_num_grossesse = len(set(split['NUM_GROSSESSE']))

        label_counts = Counter(split['labels'])
        pct_label_1 = (label_counts[1] / len(split)) * 100

        at_counts = [text.count('- At:') for text in split['text']]
        min_at = min(at_counts)
        max_at = max(at_counts)
        avg_at = sum(at_counts) / len(at_counts)

        results[split_name] = {
            'unique_num_mere': unique_num_mere,
            'unique_num_grossesse': unique_num_grossesse,
            'pct_label_1': pct_label_1,
            'min_at_count': min_at,
            'max_at_count': max_at,
            'avg_at_count': avg_at
        }

    total_unique_num_mere = len(set(
        list(dataset_dict['train']['NUM_MERE']) +
        list(dataset_dict['val']['NUM_MERE']) +
        list(dataset_dict['test']['NUM_MERE'])
    ))
    total_unique_num_grossesse = len(set(
        list(dataset_dict['train']['NUM_GROSSESSE']) +
        list(dataset_dict['val']['NUM_GROSSESSE']) +
        list(dataset_dict['test']['NUM_GROSSESSE'])
    ))

    all_labels = list(dataset_dict['train']['labels']) + list(dataset_dict['val']['labels']) + list(
        dataset_dict['test']['labels'])
    total_label_counts = Counter(all_labels)
    total_pct_label_1 = (total_label_counts[1] / len(all_labels)) * 100

    results['total'] = {
        'unique_num_mere': total_unique_num_mere,
        'unique_num_grossesse': total_unique_num_grossesse,
        'pct_label_1': total_pct_label_1
    }

    for split_name, stats in results.items():
        print(f"\n{split_name.upper()}:")
        for key, value in stats.items():
            print(f"  {key}: {value:.2f}" if isinstance(value, float) else f"  {key}: {value}")

    return results



ds = load_from_disk('/deepia/inutero/efemeris/data/efemeris_text_journal/ds_easy_full_eval_all_from_-30_to_56/')
# ds = load_from_disk('/deepia/inutero/efemeris/data/efemeris_text_journal/ds_full_eval_all_from_-30_to_56/')
results = analyze_dataset(ds)