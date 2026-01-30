
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.metrics.pairwise import cosine_distances
import pandas as pd
from pathlib import Path
import re




model_name='distiluse-base-multilingual-cased-v1'
model = SentenceTransformer(model_name)

PHARMA_ABBREV_DICT = {
    # Dosage forms - Tablets/Pills
    'CPR': 'TABLET',
    'COMP': 'TABLET',
    'COMPR': 'TABLET',
    'COMPRI': 'TABLET',
    'COMPRIME': 'TABLET',
    'TB': 'TABLET',
    'TB80': 'TABLET',
    'GELULE': 'CAPSULE',
    'CAPS': 'CAPSULE',
    'CAPSULE': 'CAPSULE',
    'LYO': 'LYOPHILISATE',
    'LYOC': 'LYOPHILISATE',
    'LYOPHI': 'LYOPHILISATE',
    'LYOPHILISATE': 'LYOPHILISATE',
    'SUBL': 'SUBLINGUAL',
    'PELL': 'FILM COATED TABLET',
    'ORODISP': 'ORODISPERSIBLE TABLET',

    # Dosage forms - Liquids
    'SOL': 'SOLUTION',
    'SUSP': 'SUSPENSION',
    'SIRO': 'SYRUP',
    'SIROP': 'SYRUP',
    'SIR': 'SYRUP',
    'AMP': 'AMPOULE',
    'FL': 'BOTTLE',
    'FLAC': 'BOTTLE',
    'FLACON': 'BOTTLE',
    'BOUT': 'BOTTLE',
    'GTT': 'DROPS',
    'GOUTTES': 'DROPS',
    'DROP': 'DROPS',
    'BUV': 'DRINKABLE',
    'BOIR': 'DRINKABLE',
    'EMULS': 'EMULSION',
    'EMULSION': 'EMULSION',

    # Dosage forms - Injectable
    'INJ': 'INJECTION',
    'INJECTABLE': 'INJECTION',
    'PERF': 'INFUSION',
    'PERFUSION': 'INFUSION',
    'SER': 'SYRINGE',
    'SERINGUE': 'SYRINGE',
    'IV': 'INTRAVENOUS',
    'IM': 'INTRAMUSCULAR',
    'SC': 'SUBCUTANEOUS',
    'SQ': 'SUBCUTANEOUS',

    # Dosage forms - Topical
    'POM': 'OINTMENT',
    'POMMADE': 'OINTMENT',
    'OINTMENT': 'OINTMENT',
    'CRE': 'CREAM',
    'CREME': 'CREAM',
    'COLLYRE': 'EYE DROPS',
    'OV': 'OVULE',
    'OVA': 'OVULE',
    'OVULE': 'VAGINAL SUPPOSITORY',
    'SUPP': 'SUPPOSITORY',
    'SUPPO': 'SUPPOSITORY',
    'TUBE': 'TUBE',

    # Dosage forms - Inhalation
    'PULV': 'SPRAY',
    'AEROSOL': 'AEROSOL',
    'INH': 'INHALER',
    'INHAL': 'INHALER',
    'NEB': 'NEBULIZER',
    'TURBUHALER': 'TURBUHALER',
    'DISKUS': 'DISKUS',
    'FLEXPEN': 'FLEXPEN',

    # Body parts/Application sites
    'NASALE': 'NASAL',
    'NAS': 'NASAL',
    'GYNO': 'GYNECOLOGICAL',
    'OPH': 'OPHTHALMIC',
    'EYE': 'OPHTHALMIC',
    'EAR': 'AURICULAR',
    'RECTAL': 'RECTAL',
    'PR': 'RECTAL',

    # Units - Concentration/Activity (DO NOT include mg, g, ml, l, microg, etc.)
    'UI': 'IU',
    'IU': 'IU',
    'MUI': 'MILLION IU',
    'UNITE': 'UNIT',
    'U': 'UNIT',
    'PCT': 'PERCENT',
    'POUR': 'PERCENT',
    'MICROGRAMS': 'MICROGRAMS',  # Keep full word

    # Dosage forms - Powder/Granules
    'PDR': 'POWDER',
    'POUDRE': 'POWDER',
    'GRAN': 'GRANULES',
    'GRANULE': 'GRANULES',
    'GRANULES': 'GRANULES',
    'GRLS': 'GRANULES',
    'SACH': 'SACHET',
    'SACHET': 'SACHET',

    # Routes of administration
    'PO': 'ORAL',
    'ORAL': 'ORAL',
    'BUCC': 'BUCCAL',
    'RECT': 'RECTAL',
    'VAGIN': 'VAGINAL',
    'AURIC': 'AURICULAR',
    'OCUL': 'OCULAR',
    'DERM': 'DERMAL',
    'TRANSDERM': 'TRANSDERMAL',
    'LOCAL': 'TOPICAL',
    'APPLIED': 'TOPICAL',

    # Duration/Release
    'LP': 'ER',
    'LI': 'IR',
    'RETARD': 'SR',
    'MODIF': 'MR',

    # Packaging
    'BT': 'BOX',
    'BOITE': 'BOX',
    'BOX': 'BOX',
    'POCH': 'POUCH',
    'PLAQ': 'BLISTER',
    'BAG': 'BAG',
    'BGA': 'BAG',
    'BGR': 'BAG',
    'BDB': 'BAG',
    'BU': 'UNIT BOX',
    'DOSE': 'UNIT DOSE',
    'SINGLE': 'SINGLE DOSE',

    # Miscellaneous
    'ADH': 'ADHESIVE',
    'EFFERV': 'EFFERVESCENT',
    'EFF': 'EFFERVESCENT',
    'MAST': 'CHEWABLE',
    'GASTRO': 'GASTRO RESISTANT',
    'EXC': 'EXCIPIENT',
    'S/S': 'SUGAR FREE',
    'SS': 'SUGAR FREE',

    # Special formulations
    'TVC': 'VAGINAL TABLET',
    'TVS': 'VAGINAL SUPPOSITORY',
}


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


def calculate_intra_label_distance(embeddings, labels):
    """
    Calculate average distance between embeddings with the same label.
    Lower is better (phrases with same label are closer).

    Args:
        embeddings: Array of embeddings
        labels: List of labels

    Returns:
        Average intra-label distance
    """
    distances = cosine_distances(embeddings)
    unique_labels = set(labels)
    intra_distances = []

    for label in unique_labels:
        indices = [i for i, l in enumerate(labels) if l == label]
        if len(indices) > 1:
            # Get distances between all pairs with same label
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    intra_distances.append(distances[indices[i], indices[j]])

    return np.mean(intra_distances) if intra_distances else 0.0


def calculate_inter_label_distance(embeddings, labels):
    """
    Calculate average distance between embeddings with different labels.
    Higher is better (phrases with different labels are further apart).

    Args:
        embeddings: Array of embeddings
        labels: List of labels

    Returns:
        Average inter-label distance
    """
    distances = cosine_distances(embeddings)
    inter_distances = []

    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if labels[i] != labels[j]:
                inter_distances.append(distances[i, j])

    return np.mean(inter_distances) if inter_distances else 0.0


def calculate_separation_ratio(intra, inter):
    """
    Calculate the ratio of inter-label to intra-label distance.
    Higher is better (good separation between different labels).

    Args:
        embeddings: Array of embeddings
        labels: List of labels

    Returns:
        Separation ratio
    """
    if intra == 0:
        return float('inf') if inter > 0 else 0.0
    return inter / intra


def evaluate_representation(phrases, labels, transform_fn, transform_name):
    """
    Evaluate a specific text representation.

    Args:
        phrases: Original phrases
        labels: Labels for each phrase
        transform_fn: Transformation function to apply
        transform_name: Name of the transformation

    Returns:
        Dictionary with evaluation metrics
    """
    # Transform phrases
    transformed = [transform_fn(phrase) for phrase in phrases]
    print(transformed[:10])
    # Get embeddings
    embeddings = model.encode(transformed, convert_to_numpy=True)

    # Calculate metrics
    results = {
        'transformation': transform_name,
        'intra_label_distance': calculate_intra_label_distance(embeddings, labels),
        'inter_label_distance': calculate_inter_label_distance(embeddings, labels),
    }

    results['separation_ratio'] = calculate_separation_ratio(results['intra_label_distance'],
                                                             results['inter_label_distance'])
    return results


def analyze_atc_label(input_file):
    df = read_csv(input_file)
    mask = df['SPECIALITE'].isin(['CONTRACNE', 'TOCTINO'])
    df.loc[mask, 'ATCLIB'] = df.loc[mask, 'SPECIALITE']

    atc_codes = list(set(df['ATCLIB'].values))

    teratogenes = set(['TESTOSTERONE', 'MISOPROSTOL', 'MYCOPHENOLIC ACID', 'ISOTRETINOIN', 'DANAZOL', 'VALPROIC ACID',
                       'METHOTREXATE', 'ACITRETIN', 'ALITRETINOIN',
                       'CARBAMAZEPINE', 'WARFARIN',  'TOPIRAMATE', 'LITHIUM', 'CARBIMAZOLE', 'FLUINDIONE', 'ACENOCOUMAROL', 'PHENOBARBITAL',
                       'ALLOPURINOL', 'TRIMETHOPRIM', 'FLUCONAZOLE','TOCTINO', 'CONTRACNE' ])

    labels = [1 if code in teratogenes else 0  for code in atc_codes ]

    transformations = {
        'lowercase': lambda x: x.lower(),
        'uppercase': lambda x: x.upper(),
        'title_case': lambda x: x.title(),
        'capitalize': lambda x: x.capitalize(),
    }

    results = []
    for name, transform_fn in transformations.items():
        print(f"Evaluating: {name}")
        result = evaluate_representation(atc_codes, labels, transform_fn, name)
        results.append(result)

    df = pd.DataFrame(results)
    # Sort by separation ratio (higher is better)
    df = df.sort_values('separation_ratio', ascending=False)
    print(df)


def normalize_pharmaceutical_string(text, abbrev_dict=PHARMA_ABBREV_DICT):
    """
    Complete normalization pipeline:
    1. Separate numbers from letters (120MG -> 120 MG)
    2. Replace French abbreviations with English terms
    3. Preserve measurement units (mg, g, ml, l, microg)

    Args:
        text: Input string (e.g., "DOLIPRANE 500MG CPR")
        abbrev_dict: Dictionary of abbreviations

    Returns:
        Normalized string
    """
    # Step 1: Separate numbers and letters
    separated = re.sub(r'(\d)([A-Za-z])', r'\1 \2', text) # First, handle number followed by letter
    separated = re.sub(r'([A-Za-z])(\d)', r'\1 \2', separated) # Then, handle letter followed by number (but preserve / and -)
    # Step 2: Split into tokens
    tokens = separated.split()

    # Step 3: Replace abbreviations (but not measurement units or drug names)
    normalized_tokens = []
    for token in tokens:
        # Check if token is in dictionary
        if token in abbrev_dict:
            normalized_tokens.append(abbrev_dict[token])
        else:
            # Keep original (could be drug name, measurement, number, etc.)
            normalized_tokens.append(token)

    return ' '.join(normalized_tokens)

def analyze_prescription_label(input_file, issue_file):
    df = read_csv(input_file)
    df2 = read_csv(issue_file)

    all_cases_pos = set(df2[df2['MALFO_MAJEURE']==1]['NUM_GROSSESSE'].values.tolist())

    all_noms = df['NOM'].values.tolist()
    # Tranform names
    all_noms = [normalize_pharmaceutical_string(s) for s in all_noms]

    all_grossesse = df['NUM_GROSSESSE'].values.tolist()

    labels = [1 if c in all_cases_pos else 0 for c in all_grossesse]
    dict_label = {}
    for nom, label in zip(all_noms, labels):
        cur_label = dict_label.get(nom, -1)
        if cur_label == -1:
            dict_label[nom] = label
        else:
            dict_label[nom] = max(dict_label[nom],label) # Keep always 1 if present

    final_input, final_labels = [], []
    for k,v in dict_label.items():
        final_input.append(k)
        final_labels.append(v)

    # from collections import Counter
    # all_terms = Counter(term for nom in all_noms for term in nom.split(" "))
    # Print sorted by frequency
    # Write to file
    # with open('term_frequencies.txt', 'w', encoding='utf-8') as f:
    #     for term, count in all_terms.most_common():
    #         f.write(f"{term}: {count}\n")

    transformations = {
        'lowercase': lambda x: x.lower(),
        'uppercase': lambda x: x.upper(),
        'title_case': lambda x: x.title(),
        'capitalize': lambda x: x.capitalize(),
    }

    print(f"In total {len(final_input)} drug names")
    results = []
    for name, transform_fn in transformations.items():
        print(f"Evaluating: {name}")
        result = evaluate_representation(final_input, final_labels, transform_fn, name)
        results.append(result)

    df = pd.DataFrame(results)
    # Sort by separation ratio (higher is better)
    df = df.sort_values('separation_ratio', ascending=False)
    print(df)





atc_file = '/deepia/inutero/efemeris/data/EFEMERIS IRIT/thesaurus_pa_en.csv'
# analyze_atc_label(atc_file)

"""
Scores for paraphrase-multilingual-mpnet-base-v2 and ATC codes -> Chose capitalize
  transformation  intra_label_distance  inter_label_distance  separation_ratio
1     capitalize              0.598558              0.582240          0.972738
2     title_case              0.598044              0.581380          0.972136
3      uppercase              0.553489              0.535833          0.968101
4      lowercase              0.579937              0.560834          0.967061

Scores for distiluse-base-multilingual-cased-v1 and ATC codes -> Chose uppercase
  transformation  intra_label_distance  inter_label_distance  separation_ratio
1      uppercase              0.386537              0.393085          1.016941
2     capitalize              0.489636              0.478846          0.977963
3     title_case              0.492104              0.479488          0.974362
4      lowercase              0.431812              0.420521          0.973852


cap=2
up=4
ti=5
lo=9
Keep Capitalize

"""



prescription_file = '/deepia/inutero/efemeris/data/EFEMERIS IRIT/prescription_en.csv'
main_file = '/deepia/inutero/efemeris/data/EFEMERIS IRIT/issue.csv'
# analyze_prescription_label(prescription_file, main_file)

"""
Scores for paraphrase-multilingual-mpnet-base-v2  and drug names -> Chose uppercase
  transformation  intra_label_distance  inter_label_distance  separation_ratio
1      uppercase              0.396239              0.405003          1.022119
2      lowercase              0.425240              0.433451          1.019311
3     capitalize              0.432559              0.440482          1.018318
4     title_case              0.446750              0.454825          1.018077



Scores for distiluse-base-multilingual-cased-v1 and drug names -> Chose title_case
  transformation  intra_label_distance  inter_label_distance  separation_ratio
1     title_case              0.548107              0.561696          1.024794
2     capitalize              0.534608              0.546837          1.022874
3      lowercase              0.529305              0.541198          1.022470
4      uppercase              0.541931              0.551692          1.018011

cap=5
up=5
ti=5
lo=5

"""


##### This part is to explore (create) the forms for expert annotation
# We first explore demographics

def print_dataframe_summary(df):
    """
    Print a summary for each column showing:
    - Number of non-NaN patients
    - Distribution of values (range for numeric, counts for categorical/binary)
    """
    print("=" * 80)
    print("DATAFRAME SUMMARY")
    print("=" * 80)
    print(f"\nTotal patients: {len(df)}\n")

    for col in df.columns:
        print(f"\n{col}")
        print("-" * 40)

        # Count non-NaN values
        non_nan_count = df[col].notna().sum()
        non_nan_pct = (non_nan_count / len(df)) * 100
        print(f"Non-NaN patients: {non_nan_count} ({non_nan_pct:.1f}%)")

        if non_nan_count == 0:
            print("  No data available")
            continue

        # Get non-NaN values
        values = df[col].dropna()

        # Determine if column is numeric or categorical
        if pd.api.types.is_numeric_dtype(values):
            unique_count = values.nunique()

            # Binary numeric (0/1 or similar)
            if unique_count <= 2:
                print(f"  Type: Binary")
                for val in sorted(values.unique()):
                    count = (values == val).sum()
                    pct = (count / non_nan_count) * 100
                    print(f"    {val}: {count} ({pct:.1f}%)")
            else:
                # Continuous numeric
                print(f"  Type: Numeric")
                print(f"    Range: [{values.min():.2f}, {values.max():.2f}]")
                print(f"    Mean: {values.mean():.2f}")
                print(f"    Median: {values.median():.2f}")
                print(f"    Std: {values.std():.2f}")
        else:
            # Categorical
            unique_count = values.nunique()
            print(f"  Type: Categorical ({unique_count} unique values)")

            if unique_count <= 10:
                # Show all categories if <=10
                value_counts = values.value_counts()
                for val, count in value_counts.items():
                    pct = (count / non_nan_count) * 100
                    print(f"    {val}: {count} ({pct:.1f}%)")
            else:
                # Show top 5 for many categories
                print("  Top 5 values:")
                value_counts = values.value_counts().head(5)
                for val, count in value_counts.items():
                    pct = (count / non_nan_count) * 100
                    print(f"    {val}: {count} ({pct:.1f}%)")
                print(f"  ... and {unique_count - 5} more values")

    print("\n" + "=" * 80)


def analyze_columns_with_quartiles(df, columns=['AGE', 'GESTITE', 'DENSITE_GEO', 'FDEP']):
    """
    Analyze specific columns showing quartile-based ranges where each range
    contains approximately 25% of the data.
    """
    df = df[df['MALFO_MAJEURE'] == 1]
    print("=" * 80)
    print("COLUMN ANALYSIS WITH QUARTILE RANGES")
    print("=" * 80)
    print(f"\nTotal patients: {len(df)}\n")

    for col in columns:
        if col not in df.columns:
            print(f"\n{col}")
            print("-" * 40)
            print(f"  Column not found in DataFrame")
            continue

        print(f"\n{col}")
        print("-" * 40)

        # Count non-NaN values
        non_nan_count = df[col].notna().sum()
        non_nan_pct = (non_nan_count / len(df)) * 100
        print(f"Non-NaN patients: {non_nan_count} ({non_nan_pct:.1f}%)")

        if non_nan_count == 0:
            print("  No data available")
            continue

        # Get non-NaN values
        values = df[col].dropna()

        # Check if numeric
        if not pd.api.types.is_numeric_dtype(values):
            print(f"  Type: Categorical - skipping quartile analysis")
            unique_count = values.nunique()
            print(f"  Unique values: {unique_count}")
            if unique_count <= 10:
                value_counts = values.value_counts()
                for val, count in value_counts.items():
                    pct = (count / non_nan_count) * 100
                    print(f"    {val}: {count} ({pct:.1f}%)")
            continue

        # Calculate quartiles
        q1 = values.quantile(0.25)
        q2 = values.quantile(0.50)  # Median
        q3 = values.quantile(0.75)
        min_val = values.min()
        max_val = values.max()

        print(f"  Type: Numeric")
        print(f"  Overall range: [{min_val:.2f}, {max_val:.2f}]")
        print(f"  Mean: {values.mean():.2f}, Median: {q2:.2f}, Std: {values.std():.2f}")
        print(f"\n  Quartile-based ranges (each ~25% of data):")

        # Define ranges based on quartiles
        ranges = [
            (min_val, q1, "Q1 (lowest 25%)"),
            (q1, q2, "Q2 (25-50%)"),
            (q2, q3, "Q3 (50-75%)"),
            (q3, max_val, "Q4 (highest 25%)")
        ]

        for i, (lower, upper, label) in enumerate(ranges, 1):
            # Count values in this range
            if i == 1:
                # First range includes lower bound
                in_range = (values >= lower) & (values <= upper)
            elif i == 4:
                # Last range includes upper bound
                in_range = (values > lower) & (values <= upper)
            else:
                # Middle ranges: (lower, upper]
                in_range = (values > lower) & (values <= upper)

            count = in_range.sum()
            pct = (count / non_nan_count) * 100

            print(f"    Range {i} [{lower:.2f}, {upper:.2f}] - {label}")
            print(f"      Count: {count} ({pct:.1f}%)")

    print("\n" + "=" * 80)

demographics_patients = '/deepia/inutero/efemeris/data/efemeris_journal/pregnancies.csv'
df_demo = read_csv(demographics_patients)


# print_dataframe_summary(df_demo)
analyze_columns_with_quartiles(df_demo)
## Selected columns
# binary: SEXE, ALD, ALCOOL, TABAC, ATCDC_DIABETE, DIAB_GESTA, HTA_TOT
# non binary: AGE,  GESTITE,  DENSITE_GEO,
# breakpoint()