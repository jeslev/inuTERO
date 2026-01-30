"""
Script to create the EFEMERIS dataset.
- We filter out multiple pregnancies
- We filter out prescriptions in specific time window
"""

import pandas as pd
import numpy as np
import os
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from collections import Counter
import yaml
from tqdm import tqdm
import re
import pickle
# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


teratogenes = set(['TESTOSTERONE', 'MISOPROSTOL', 'MYCOPHENOLIC ACID', 'ISOTRETINOIN', 'DANAZOL', 'VALPROIC ACID',
                   'METHOTREXATE', 'ACITRETIN', 'ALITRETINOIN',
                   'CARBAMAZEPINE', 'WARFARIN',  'TOPIRAMATE', 'LITHIUM', 'CARBIMAZOLE', 'FLUINDIONE', 'ACENOCOUMAROL', 'PHENOBARBITAL',
                   'ALLOPURINOL', 'TRIMETHOPRIM', 'FLUCONAZOLE', 'TOCTINO', 'CONTRACNE'])


top_atc_correlations = 'top_270_atc_correlations.txt'
features_method_basepath = '/deepia/inutero/efemeris/data/efemeris_journal/{feature}/2g_full_all_feature_names_{percentage}.pkl'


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

def read_list_from_text(file_path):
    """Read a text file and return a list (one element per line)."""
    with open(file_path, 'r', encoding='utf-8') as file:
        return [line.strip() for line in file.readlines()]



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

    return ' '.join(normalized_tokens).title()

@dataclass
class Config:
    """Configuration class for EFEMERIS data processing."""
    root_db: str = '/deepia/inutero/efemeris/data/EFEMERIS IRIT'
    output_path: str = '/deepia/inutero/efemeris/data/efemeris_text_journal'

    # Processing mode: 'standard' or 'simple'
    processing_mode: str = 'standard'  # 'standard' for original, 'simple' for simplified

    # File paths
    files: Dict[str, str] = field(default_factory=lambda: {
        'issue': 'issue.csv',
        'hospit_mere': 'hospit_mere_en.csv',
        'interruption': 'interruption.csv',
        'malformation': 'malformation.csv',
        'naissance': 'naissance.csv',
        'pmsi_deces': 'pmsi_deces.csv',
        'thesaurus_icd10': 'thesaurus_icd10_en.csv',
        'thesaurus_pa': 'thesaurus_pa_en.csv',
        'indic_geo_precarite': 'indic_geo_precarite.csv',
        'prescription': 'prescription_en.csv'
    })

    # CSV reading parameters
    csv_params: Dict[str, Any] = field(default_factory=lambda: {
        'sep': ';',
        'encoding': 'ISO-8859-1',
        'decimal': ','
    })

    # Data processing parameters
    exclude_multiple_pregnancy: bool = True
    exclude_malformation_diagnostics: List[str] = field(default_factory=lambda: [
        'O35.0', 'O35.9', 'O35.8', 'O32.9'
    ])

    # Simple mode specific parameters
    simple_languages: List[str] = field(default_factory=lambda: ['en'])  # Only English for Simple
    simple_trimesters: List[int] = field(default_factory=lambda: [1, 3])  # Only t1 and t3
    simple_profile_columns: List[str] = field(default_factory=lambda: [
        'SEXE', 'AGE', 'DIAB_GESTA', 'ALCOOL', 'TABAC', 'ALD', 'ATCD_DIABETE', 'HTA_TOT', 'GESTITE', 'DIABETE_PRESC'])

    simple_prescription_columns: List[str] = field(default_factory=lambda: [
        'NOM', 'CIP', 'LIBELLE_FORME', 'LIBELLE_ATC'
    ])
    process_hospitalizations: bool = True  # Set to False for Simple mode
    feature_methods: List[str] = None

    @classmethod
    def from_yaml(cls, filepath: str) -> 'Config':
        """Load configuration from YAML file."""
        with open(filepath, 'r') as f:
            data = yaml.safe_load(f)
        return cls(**data)


    @classmethod
    def for_simple(cls, **overrides) -> 'Config':
        """Create configuration for simple format, skipping detailed information."""
        simple_config = {
            'processing_mode': 'simple',
            'simple_languages': ['en'],
            'feature_methods': [],
            # 'simple_trimesters': [-1, -2, -3, 1],#, 3], # We add the 'window' config, use to filtered prescription between -14/97 days
            'simple_trimesters': [-3, -4], # We add the 'window' config, use to filtered prescription between -30/97 days
            'process_hospitalizations': False,
            'simple_profile_columns': ['SEXE', 'AGE', 'ALCOOL', 'TABAC', 'GESTITE', 'HTA_TOT', 'ATCD_DIABETE', 'DIAB_GESTA', 'ALD', 'DENSITE_GEO','FDEP'],
            'simple_prescription_columns': ['DELAI_PRESCRIPTION_SA', 'NOM', 'CIP', 'LIBELLE_ATC', ]
        }
        simple_config.update(overrides)
        return cls(**simple_config)


class DataProcessor(ABC):
    """Abstract base class for data processors."""

    def __init__(self, config: Config):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    @abstractmethod
    def process(self) -> pd.DataFrame:
        """Process the data and return a DataFrame."""
        pass

    def read_csv(self, filename: str, dtypes: Optional[Dict] = None) -> pd.DataFrame:
        """Read CSV file with error handling and validation."""
        filepath = Path(self.config.root_db) / filename

        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        try:
            df = pd.read_csv(
                filepath,
                dtype=dtypes,
                **self.config.csv_params
            )
            self.logger.info(f"Successfully loaded {filename}: {df.shape}")
            return df
        except Exception as e:
            self.logger.error(f"Error reading {filename}: {e}")
            raise


class IssueProcessor(DataProcessor):
    """Processor for the main ISSUE table."""

    SELECTED_COLUMNS = [
        'GROSSESSE_MULTIPLE', 'SEXE', 'AGE', 'ALD', 'DATE_LMP', 'DEB_GROSSESSEBIS',
        'DEB_GROSSESSE', 'ECHO', 'HOSPIT', 'CAT_AGE', 'MALFO_MAJEURE', 'ALCOOL',
        'TABAC', 'ATCD_DIABETE', 'DIAB_GESTA', 'GESTITE', 'HTA_TOT', 'DIABETE_PRESC'
    ]

    ALIGNMENT_COLUMNS = ['ID', 'NUM_MERE', 'NUM_GROSSESSE']

    def __init__(self, config: Config):
        super().__init__(config)
        self.dtypes = {
            'GROSSESSE_MULTIPLE': 'Int64', 'SEXE': str, 'AGE': 'Int64', 'ALD': 'Int64',
            'ECHO': 'Int64', 'HOSPIT': 'Int64', 'CAT_AGE': str, 'MALFO_MAJEURE': 'Int64',
            'ALCOOL': 'Int64', 'TABAC': 'Int64', 'ATCD_DIABETE': 'Int64', 'DIAB_GESTA': 'Int64',
            'GESTITE': 'Int64', 'HTA_TOT': 'Int64', 'DIABETE_PRESC': 'Int64',
            'ID': 'Int64', 'NUM_MERE': 'Int64', 'NUM_GROSSESSE': str
        }

    def process(self) -> pd.DataFrame:
        """Process the ISSUE table."""
        df = self.read_csv(self.config.files['issue'], self.dtypes)

        # Convert date columns
        date_columns = ['DATE_LMP', 'DEB_GROSSESSEBIS', 'DEB_GROSSESSE']
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')

        # Fill missing values
        df['ALCOOL'] = df['ALCOOL'].fillna(0)
        df['TABAC'] = df['TABAC'].fillna(0)

        # Select columns
        columns_to_select = self.SELECTED_COLUMNS + self.ALIGNMENT_COLUMNS
        available_columns = [col for col in columns_to_select if col in df.columns]
        df = df[available_columns]

        # Filter out multiple pregnancies if configured
        if self.config.exclude_multiple_pregnancy and 'GROSSESSE_MULTIPLE' in df.columns:
            initial_shape = df.shape
            df = df[df['GROSSESSE_MULTIPLE'] == 0].drop(columns=['GROSSESSE_MULTIPLE'])
            self.logger.info(f"Filtered multiple pregnancies: {initial_shape} -> {df.shape}")

        return df


class PrecariteProcessor(DataProcessor):
    """Processor for geographic precarite data."""

    def __init__(self, config: Config):
        super().__init__(config)
        self.dtypes = {
            'NUM_GROSSESSE': str, 'POP': str, 'DENSITE_GEO': 'Int64',
            'FDEP': float, 'CMUACS': 'Int64'
        }

    def process(self) -> pd.DataFrame:
        """Process the precarite table."""
        df = self.read_csv(self.config.files['indic_geo_precarite'], self.dtypes)
        df = df.set_index('NUM_GROSSESSE')

        # Handle duplicates
        duplicates = df.index.duplicated().sum()
        if duplicates > 0:
            self.logger.warning(f"Found {duplicates} duplicate entries, keeping last")
            df = df.groupby(df.index).last()

        return df


class PrescriptionProcessor(DataProcessor):
    """Processor for prescription data."""

    def __init__(self, config: Config, language: str = 'en'):
        super().__init__(config)
        self.language = language
        self.dtypes = {
            'NUM_GROSSESSE': str, 'DATE_DEL': str, 'DELAI_PRESCRIPTION_SA': 'Int64',
            'PRESC_GROSSESSE_SA': 'Int64', 'TRIM_PRESCRIPTION_SA': 'Int64',
            'NOM': str, 'SPECIALITE': str, 'CIP': str, 'atc': str, 'FORME': 'Int64',
            'SPE_MEDECIN': 'Int64', 'QUANT': 'Int64', 'DATE_LMP': str,
            'LIBELLE_FORME': str, 'LIBELLE_SPECIALITE': str
        }

    def process(self) -> pd.DataFrame:
        """Process the prescription table."""
        filename = f'prescription_{self.language}.csv' if self.language != 'fr' else self.config.files['prescription']
        df = self.read_csv(filename, self.dtypes)
        df = df.set_index('NUM_GROSSESSE')

        # Convert date columns
        for col in ['DATE_LMP', 'DATE_DEL']:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')

        # Add ATC information
        df = self._add_atc_info(df)

        return df

    def _add_atc_info(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add ATC label information to prescriptions."""
        atc_file = f'thesaurus_pa_{self.language}.csv' if self.language != 'fr' else self.config.files['thesaurus_pa']

        try:
            df_atc = self.read_csv(atc_file)
            atc_dict = df_atc.groupby('SPECIALITE')['ATCLIB'].apply(list).to_dict()

            def map_atc(specialite):
                if specialite in atc_dict:
                    if specialite in ['TOCTINO', 'CONTRACNE']:
                        return specialite
                    try:
                        return ', '.join(atc_dict[specialite])
                    except Exception as e:
                        self.logger.warning(f"Error mapping ATC for {specialite}: {e}")
                        return None
                else:
                    self.logger.debug(f"ATC key not found: {specialite}")
                    return None

            df['LIBELLE_ATC'] = df['SPECIALITE'].apply(map_atc)

        except Exception as e:
            self.logger.error(f"Error adding ATC info: {e}")
            df['LIBELLE_ATC'] = None

        return df


class HospitalizationProcessor(DataProcessor):
    """Processor for hospitalization data."""

    def __init__(self, config: Config, language: str = 'en'):
        super().__init__(config)
        self.language = language
        self.dtypes = {
            'PMSI_HOSP_DIAG': str, 'PMSI_TYPE_DIAG': 'Int64',
            'PMSI_HOSP_DtEntree': str, 'PMSI_HOSP_Dtsortie': str,
            'DATE_ACC': str, 'PMSI_HOSP_Libelle_Diag': str,
            'NUM_GROSSESSE': str, 'NUM_MERE': str
        }

    def process(self) -> pd.DataFrame:
        """Process the hospitalization table."""
        filename = f'hospit_mere_{self.language}.csv' if self.language != 'en' else self.config.files['hospit_mere']
        df = self.read_csv(filename, self.dtypes)

        # Filter out malformation-related diagnostics
        if 'PMSI_HOSP_DIAG' in df.columns:
            initial_rows = len(df)
            df = df[~df['PMSI_HOSP_DIAG'].isin(self.config.exclude_malformation_diagnostics)]
            filtered_rows = initial_rows - len(df)
            if filtered_rows > 0:
                self.logger.info(f"Filtered {filtered_rows} malformation-related diagnostics")

        df = df.set_index('NUM_GROSSESSE')

        # Convert date columns
        date_columns = ['PMSI_HOSP_DtEntree', 'PMSI_HOSP_Dtsortie', 'DATE_ACC']
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')

        # Drop unnecessary columns
        if 'DATE_ACC' in df.columns:
            df = df.drop(columns=['DATE_ACC'])

        return df


class TextTemplateManager:
    """Manages text templates for different languages."""

    def __init__(self):
        self.templates = {
            'en': self._get_english_templates(),
            'fr': self._get_french_templates()
        }

    def get_templates(self, language: str, template_type: str) -> Dict[str, Callable]:
        """Get templates for a specific language and type."""
        if language not in self.templates:
            raise ValueError(f"Language {language} not supported")

        if template_type not in self.templates[language]:
            raise ValueError(f"Template type {template_type} not found for language {language}")

        return self.templates[language][template_type]

    def _get_english_templates(self) -> Dict[str, Dict[str, Callable]]:
        """Get English text templates."""
        return {
            'profile': {
                'SEXE': lambda
                    x: f"The fœtus is {'female' if x == 'F' else 'male' if x == 'M' else 'of unknown gender'}",
                'AGE': lambda x: f"The patient is {int(x)} years old",
                'DIAB_GESTA': lambda x: "The patient has gestational diabetes" if (not pd.isna(x)) and (
                            int(x) == 1) else "The patient does not have gestational diabetes",
                'ALD': lambda x: "The patient has a long-term illness" if (not pd.isna(x)) and (
                            int(x) == 1) else "The patient does not have a long-term illness" if (not pd.isna(x)) and (
                            int(x) == 0) else "No long-term illness known",
                'ATCD_DIABETE': lambda x: "The patient has a history of diabetes" if (not pd.isna(x)) and (
                            int(x) == 1) else "The patient does not have a history of diabetes",
                'ALCOOL': lambda x: "The patient declares she drinks alcohol" if int(
                    x) == 1 else "The patient declares she does not drink alcohol",
                'TABAC': lambda x: "The patient declares she smokes" if int(
                    x) == 1 else "The patient declares she does not smoke",
                'HTA_TOT': lambda x: "The patient has hypertension" if (not pd.isna(x)) and (
                            int(x) == 1) else "The patient does not have hypertension",
                'GESTITE': lambda
                    x: f"This is the patient's {x}{'st' if x == 1 else 'nd' if x == 2 else 'rd' if x == 3 else 'th'} pregnancy" if (
                                                                                                                                       not pd.isna(
                                                                                                                                           x)) and (
                                                                                                                                               int(x) > 0) else "",
                'DIABETE_PRESC': lambda x: "The patient is prescribed diabetes medication" if (not pd.isna(x)) and (
                            int(x) == 1) else "The patient is not prescribed diabetes medication",
                'CMUACS': lambda x: "The patient is covered by CMU/ACS health insurance" if (not pd.isna(x)) and (
                            int(x) == 1) else "The patient is not covered by CMU/ACS health insurance",
                'FDEP': lambda x: f"The socio-economic index (FDEP) is {x}" if str(x) != 'nan' else "",
                'DENSITE_GEO': lambda
                    x: f"The patient lives in an area classified as {self._get_density_label('en', x)}" if pd.notna(
                    x) else "",
                'POP': lambda
                    x: f'The patient lives in an area with a population density between {x.replace("a ", "and ").replace("et plus", "and more").replace("de", "").replace("à", "and")} inhabitants per square kilometer' if (
                            str(x) != 'nan' and pd.notna(x)) else "",
                'NB_JOURS_DEB': lambda x: f"The pregnancy started {x} days after the last period",
            },
            'profile_simple': {
                'SEXE': lambda
                    # x: f"The fœtus is {'female' if x == 'F' else 'male' if x == 'M' else 'of unknown gender'}",
                    x: f"- Fetal gender: {'female' if x == 'F' else 'male' if x == 'M' else 'of unknown'}",
                'AGE': lambda x: f"- Age: {int(x)}",
                'DIAB_GESTA': lambda x: "- Gestational diabetes: yes" if (not pd.isna(x)) and (
                            int(x) == 1) else "- Gestational diabetes: no",
                'ALD': lambda x: "- Long-term illness: yes" if (not pd.isna(x)) and (
                            int(x) == 1) else "- Long-term illness: no" if (not pd.isna(x)) and (
                            int(x) == 0) else "- Long-term illness: no",
                'ATCD_DIABETE': lambda x: "- History of diabetes: yes" if (not pd.isna(x)) and (
                            int(x) == 1) else "- History of diabetes: no",
                'ALCOOL': lambda x: "- Drink alcohol: yes" if int(x) == 1 else "- Drink alcohol: no",
                'TABAC': lambda x: "- Smoke: yes" if int(x) == 1 else "- Smoke: no",
                'HTA_TOT': lambda x: "- Hypertension: yes" if (not pd.isna(x)) and (
                            int(x) == 1) else "- Hypertension: no",
                'GESTITE': lambda
                    x: f"- Pregnancy: {int(x)}{('st' if int(x) == 1 else 'nd' if int(x) == 2 else 'rd' if int(x) == 3 else 'th')}" if ( not pd.isna(x)) and int(x) > 0 else "",

                'DIABETE_PRESC': lambda x: "- Prescribed diabetes medication: yes" if (not pd.isna(x)) and (
                            int(x) == 1) else "- Prescribed diabetes medication: no",
                'CMUACS': lambda x: "The patient is covered by CMU/ACS health insurance" if (not pd.isna(x)) and (
                            int(x) == 1) else "The patient is not covered by CMU/ACS health insurance",
                'FDEP': lambda x: f"- Socio-economic index (FDEP): {x}" if str(x) != 'nan' else "",
                'DENSITE_GEO': lambda
                    x: f"- Residential density: {self._get_density_label('en', x)}" if pd.notna(x) else "",
                'POP': lambda
                    x: f'note: lives in an area with a population density between {x.replace("a ", "and ").replace("et plus", "and more").replace("de", "").replace("à", "and")} inhabitants per square kilometer' if (
                            str(x) != 'nan' and pd.notna(x)) else "",
                'NB_JOURS_DEB': lambda x: f"The pregnancy started {x} days after the last period",
            },
            'prescription': {
                'NOM': lambda x: f"- {x}" if pd.notna(x) else "",
                'CIP': lambda x: f"CIP {x.split('.')[0]}" if pd.notna(x) else "",
                'LIBELLE_FORME': lambda x: f"As {x.lower()}" if pd.notna(x) else "",
                'SPECIALITE': lambda x: f"The specialty is {x.lower().title()}" if pd.notna(x) else "",
                'LIBELLE_ATC': lambda x: f"The active principle(s) are {x}" if pd.notna(x) else "",
                'atc': lambda x: f"ATC {x}" if pd.notna(x) else "",
                'QUANT': lambda x: f"{x} boxes prescribed" if pd.notna(x) else "At least 1 box was prescribed",
                'DELAI_PRESCRIPTION_SA': lambda x: f"The dispensation was at the {x} th day" if pd.notna(x) else "",
                'PRESC_GROSSESSE_SA': lambda
                    x: f"The dispensation was made during pregnancy" if x == 1 else "The dispensation was made before pregnancy",
                'TRIM_PRESCRIPTION_SA': lambda x: f"In trimester {x}" if x > 0 else "",
                'LIBELLE_SPECIALITE': lambda x: f"Prescribed by the {x}" if pd.notna(x) else "",
            },
            'prescription_simple': {
                'NOM': lambda x: f"Drug: {normalize_pharmaceutical_string(x)}" if pd.notna(x) else "",
                'CIP': lambda x: f"CIP: {x.split('.')[0]}" if pd.notna(x) else "",
                'LIBELLE_FORME': lambda x: f"As {x.lower()}" if pd.notna(x) else "",
                'SPECIALITE': lambda x: f"The specialty is {x.lower().title()}" if pd.notna(x) else "",
                # 'LIBELLE_ATC': lambda x: f"The active principle(s) are {x}" if pd.notna(x) else "",
                'LIBELLE_ATC': lambda x: (
                    (
                        f"Active principle{'s' if len([m for m in str(x).split(',') if m.strip()]) > 1 else ''}: "
                        f"{', '.join(m.strip().capitalize() for m in str(x).split(',') if m.strip())}"
                    )
                    + (
                        " - associated to teratogenic risk"
                        if any(m.strip() in teratogenes for m in str(x).split(',') if m.strip())
                        else ""
                    )
                ) if pd.notna(x) and str(x).strip() else "",
                'atc': lambda x: f"ATC {x}" if pd.notna(x) else "",
                'QUANT': lambda x: f"{x} boxes prescribed" if pd.notna(x) else "At least 1 box was prescribed",
                'DELAI_PRESCRIPTION_SA': lambda x: f"At: {x}th day{' (before conception)' if int(x)<0 else ' (after conception)'}" if pd.notna(x) else "",
                'PRESC_GROSSESSE_SA': lambda
                    x: f"The dispensation was made during pregnancy" if x == 1 else "The dispensation was made before pregnancy",
                'TRIM_PRESCRIPTION_SA': lambda x: f"In trimester {x}" if x > 0 else "",
                'LIBELLE_SPECIALITE': lambda x: f"Prescribed by the {x}" if pd.notna(x) else "",
            },
            'hospitalization': {
                'PMSI_TYPE_DIAG': lambda x: '- Main diagnostic' if int(x) == 1 else '- Associated diagnosis' if int(
                    x) == 2 else '- Related diagnosis',
                'PMSI_HOSP_DIAG': lambda x: f'CIM-10: {x}' if str(x) != 'nan' else "",
                'PMSI_HOSP_Libelle_Diag English': lambda x: f"{x}",
            }
        }

    def _get_french_templates(self) -> Dict[str, Dict[str, Callable]]:
        """Get French text templates."""
        return {
            'profile': {
                'SEXE': lambda
                    x: f"Le fœtus est {'féminin' if x == 'F' else 'masculin' if x == 'M' else 'de genre inconnu'}",
                'AGE': lambda x: f"La patiente a {int(x)} ans",
                'DIAB_GESTA': lambda x: "La patiente a un diabète gestationnel" if (not pd.isna(x)) and (
                            int(x) == 1) else "La patiente n'a pas de diabète gestationnel",
                'ALD': lambda x: "La patiente a une affection de longue durée" if (not pd.isna(x)) and (
                            int(x) == 1) else "La patiente n'a pas d'affection de longue durée" if (not pd.isna(
                    x)) and (int(x) == 0) else "Aucune affection de longue durée connue",
                'ATCD_DIABETE': lambda x: "La patiente as des antécédents de diabète" if (not pd.isna(x)) and (
                            int(x) == 1) else "La patient n'as pas des antécédents de diabète",
                'ALCOOL': lambda x: "La patiente déclare qu'elle boit d'alcool" if int(
                    x) == 1 else "la patiente déclare qu'elle ne boit pas d'alcool",
                'TABAC': lambda x: "la patiente déclare qu'elle fume" if int(
                    x) == 1 else "la patiente déclare qu'elle ne fume pas",
                'HTA_TOT': lambda x: "La patiente est hypertendue" if (not pd.isna(x)) and (
                            int(x) == 1) else "La patiente n'est pas hypertendue",
                'GESTITE': lambda x: f"C'est la {x}ᵉ grossesse de la patiente" if (not pd.isna(x)) and (
                            int(x) > 0) else "",
                'DIABETE_PRESC': lambda x: "La patiente est sous prescription de médicaments contre le diabète" if (
                                                                                                                       not pd.isna(
                                                                                                                           x)) and (
                                                                                                                               int(x) == 1) else "La patiente n'est pas sous prescription de médicaments contre le diabète",
                'CMUACS': lambda x: "La patiente bénéficie d'une aide à la couverture santé (CMU/ACS)" if (not pd.isna(
                    x)) and (
                                                                                                                      int(x) == 1) else "La patiente ne bénéficie pas d'une aide à la couverture santé (CMU/ACS)",
                'FDEP': lambda x: f"L'indice socio-économique (FDEP) est de {x}" if str(x) != 'nan' else "",
                'DENSITE_GEO': lambda
                    x: f"La zone est classée au niveau {self._get_density_label('fr', x)} de densité géographique" if pd.notna(
                    x) else "",
                'POP': lambda
                    x: f"Le patient vit dans une région dont la densité de population est comprise {x}" if str(
                    x) != 'nan' else "",
                'NB_JOURS_DEB': lambda x: f"La grossesse a débuté {x} jours après les dernières règles",
            },
            'prescription': {
                'NOM': lambda x: f"- {x}" if pd.notna(x) else "",
                'CIP': lambda x: f"CIP {x.split('.')[0]}" if pd.notna(x) else "",
                'LIBELLE_FORME': lambda x: f"Comme {x.lower()}" if pd.notna(x) else "",
                'SPECIALITE': lambda x: f"La specialité est {x.lower().title()}" if pd.notna(x) else "",
                'LIBELLE_ATC': lambda x: f"Le(s) principes active(s) {x}" if pd.notna(x) else "",
                'atc': lambda x: f"ATC {x}" if pd.notna(x) else "",
                'QUANT': lambda x: f"{x} boîtes fournies" if pd.notna(x) else "Au moins 1 boîte fournie.",
                'DELAI_PRESCRIPTION_SA': lambda x: f"La dispensation a eu lieu au {x}ᵉ jour" if pd.notna(x) else "",
                'PRESC_GROSSESSE_SA': lambda
                    x: f". La prescription a été faite pendant la grossesse" if x == 1 else ". La prescription a été faite avant la grossesse",
                'LIBELLE_SPECIALITE': lambda x: f"Prescrite par le {x}" if pd.notna(x) else "",
                'TRIM_PRESCRIPTION_SA': lambda x: f", au {x}ᵉ trimestre" if x > 0 else ", avant la grossesse",
            },
            'hospitalization': {
                'PMSI_TYPE_DIAG': lambda x: '- Diagnostic principal' if int(x) == 1 else '- Diagnostic associé' if int(
                    x) == 2 else '- Diagnostic relié',
                'PMSI_HOSP_DIAG': lambda x: f"CIM-10 {x}" if str(x) != 'nan' else "",
                'PMSI_HOSP_Libelle_Diag': lambda x: f"{x}",
            }
        }

    def _get_density_label(self, language: str, value: int) -> str:
        """Get density label for the given language."""
        density_labels = {
            'en': {1: "very dense", 2: "dense", 3: "not very dense", 4: "very sparse"},
            'fr': {1: "très dense", 2: "dense", 3: "peu dense", 4: "très peu dense"}
        }
        return density_labels.get(language, {}).get(value, "unknown")


class TextGenerator:
    """Generates text from data using templates."""

    def __init__(self, template_manager: TextTemplateManager, config: Config):
        self.template_manager = template_manager
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)

    def generate_profile_text(self, df: pd.DataFrame, language: str) -> pd.DataFrame:
        """Generate profile text from DataFrame."""
        if self.config.processing_mode == 'simple':
            return self._generate_profile_text_simple(df, language)
        else:
            return self._generate_profile_text_standard(df, language)

    def _generate_profile_text_standard(self, df: pd.DataFrame, language: str) -> pd.DataFrame:
        """Generate standard profile text."""
        templates = self.template_manager.get_templates(language, 'profile')

        build_columns = ['SEXE', 'AGE', 'DIAB_GESTA', 'ALD', 'ATCD_DIABETE', 'ALCOOL',
                         'TABAC', 'HTA_TOT', 'GESTITE', 'CMUACS', 'FDEP', 'DENSITE_GEO', 'POP']

        def create_text(row):
            sentences = []
            for col in build_columns:
                if col in row.index and col in templates:
                    try:
                        text = templates[col](row[col])
                        if text and len(text.strip()) > 0:
                            sentences.append(text)
                    except Exception as e:
                        self.logger.warning(f"Error processing {col} for row: {e}")
            return ". ".join(sentences) + "." if sentences else ""

        result_df = pd.DataFrame({
            'MALFO_MAJEURE': df.get('MALFO_MAJEURE', pd.Series()),
            'ID': df.get('ID', pd.Series()),
            'NUM_MERE': df.get('NUM_MERE', pd.Series()),
            'NUM_GROSSESSE': df.get('NUM_GROSSESSE', pd.Series()),
            'txt': df.apply(create_text, axis=1)
        })

        return result_df

    def _generate_profile_text_simple(self, df: pd.DataFrame, language: str) -> pd.DataFrame:
        """Generate simple style profile text."""
        templates = self.template_manager.get_templates(language, 'profile_simple')

        # Use configured columns for simple mode
        build_columns = self.config.simple_profile_columns

        def create_text(row):
            sentences = []
            for col in build_columns:
                if col in row.index and col in templates:
                    try:
                        text = templates[col](row[col])
                        if text and len(text.strip()) > 0:
                            sentences.append(text.strip())
                    except Exception as e:
                        self.logger.warning(f"Error processing {col} for row: {e}")
            return "\n".join(sentences) + "\n" if sentences else "\n"

        result_df = pd.DataFrame({
            'MALFO_MAJEURE': df.get('MALFO_MAJEURE', pd.Series()),
            'ID': df.get('ID', pd.Series()),
            'NUM_MERE': df.get('NUM_MERE', pd.Series()),
            'NUM_GROSSESSE': df.get('NUM_GROSSESSE', pd.Series()),
            'txt': df.apply(create_text, axis=1)
        })

        return result_df

    def generate_prescription_text(self, df: pd.DataFrame, language: str, trimester: int = -1) -> pd.DataFrame:
        """Generate prescription text from DataFrame."""
        if self.config.processing_mode == 'simple':
            return self._generate_prescription_text_simple(df, language, trimester)
        else:
            return self._generate_prescription_text_standard(df, language, trimester)

    def generate_prescription_text_feature(self, df: pd.DataFrame, language: str, trimester: int = -1, ft_method = None, perc = 10) -> pd.DataFrame:
        """Generate prescription text from DataFrame."""
        if self.config.processing_mode == 'simple':
            return self._generate_prescription_text_simple_method(df, language, trimester, ft_method, perc)
        else:
            return self._generate_prescription_text_standard(df, language, trimester)

    def _generate_prescription_text_standard(self, df: pd.DataFrame, language: str, trimester: int) -> pd.DataFrame:
        """Generate standard prescription text."""
        templates = self.template_manager.get_templates(language, 'prescription')

        # Filter by trimester
        filtered_df = self._filter_by_trimester(df, trimester)

        build_columns = ['NOM', 'CIP', 'LIBELLE_FORME', 'SPECIALITE', 'LIBELLE_ATC',
                         'atc', 'QUANT', 'DELAI_PRESCRIPTION_SA', 'PRESC_GROSSESSE_SA',
                         'TRIM_PRESCRIPTION_SA', 'LIBELLE_SPECIALITE']

        def create_text(row):
            sentences = []
            for col in build_columns:
                if col in row.index and col in templates:
                    try:
                        text = templates[col](row[col])
                        if text and len(text.strip()) > 0:
                            sentences.append(text)
                    except Exception as e:
                        self.logger.warning(f"Error processing {col} for row: {e}")
            return ". ".join(sentences) + "." if sentences else ""

        filtered_df_reset = filtered_df.reset_index()  # Clear index ambiguity
        text_df = pd.DataFrame({
            'NUM_GROSSESSE': filtered_df_reset['NUM_GROSSESSE'].values,
            'DELAI_PRESCRIPTION_SA': filtered_df_reset['DELAI_PRESCRIPTION_SA'].values,
            'txt': filtered_df_reset.apply(create_text, axis=1)
        })

        # Group by pregnancy and concatenate texts
        final_df = (text_df.sort_values('DELAI_PRESCRIPTION_SA')
                    .groupby('NUM_GROSSESSE')['txt']
                    .agg('\n'.join)
                    .reset_index())

        return final_df

    def _generate_prescription_text_simple(self, df: pd.DataFrame, language: str, trimester: int) -> pd.DataFrame:
        """Generate simple-style prescription text with bullet points."""
        templates = self.template_manager.get_templates(language, 'prescription_simple')

        # Filter by trimester
        filtered_df = self._filter_by_trimester(df, trimester)

        # Use configured columns for simple mode
        build_columns = self.config.simple_prescription_columns

        def create_text(row):
            sentences = []
            for col in build_columns:
                if col in row.index and col in templates:
                    try:
                        text = templates[col](row[col])
                        if text and len(text.strip()) > 0:
                            sentences.append(text)
                    except Exception as e:
                        self.logger.warning(f"Error processing {col} for row: {e}")
            return ". ".join(sentences) + "." if sentences else ""

        filtered_df_reset = filtered_df.reset_index()  # Clear index ambiguity
        text_df = pd.DataFrame({
            'NUM_GROSSESSE': filtered_df_reset['NUM_GROSSESSE'].values,
            'DELAI_PRESCRIPTION_SA': filtered_df_reset['DELAI_PRESCRIPTION_SA'].values,
            'txt': filtered_df_reset.apply(create_text, axis=1)
        })

        # Group by pregnancy and concatenate texts with bullet points (simple style)
        final_df = (text_df.sort_values('DELAI_PRESCRIPTION_SA')
                    .groupby('NUM_GROSSESSE')['txt']
                    .agg(lambda x: "\n".join(f"- {item.strip()}" for item in x) + "\n")
                    .reset_index())

        return final_df

    def _generate_prescription_text_simple_method(self, df: pd.DataFrame, language: str, trimester: int, ft_method=None, perc=None) -> pd.DataFrame:
        """Generate simple-style prescription text with bullet points."""
        templates = self.template_manager.get_templates(language, 'prescription_simple')

        # Filter by trimester
        filtered_df = self._filter_by_trimester(df, trimester)

        # Filter by feature
        if ft_method is not None and perc is not None:
            # Read feature method
            input_feature_file = features_method_basepath.format(feature=ft_method, percentage=perc,)
            feature_names = None
            with open(input_feature_file, 'rb') as f:
                feature_names = pickle.load(f)

            organo_codes = [re.search(r'EXPO_ORGANO_(.+)', x).group(1) for x in feature_names if
                            x.startswith('EXPO_ORGANO_')]
            t1_codes = [re.search(r'EXPO_T1_(.+)', x).group(1) for x in feature_names if x.startswith('EXPO_T1_')]

            mask_organo = (
                    filtered_df['atc'].isin(organo_codes)
                    & (filtered_df['DELAI_PRESCRIPTION_SA'].between(14, 56))
            )

            mask_t1 = (
                    filtered_df['atc'].isin(t1_codes)
                    & (
                            (filtered_df['DELAI_PRESCRIPTION_SA'].between(-30, 14)) |
                            (filtered_df['DELAI_PRESCRIPTION_SA'].between(56, 97))
                    )
            )

            filtered_df = filtered_df[mask_organo | mask_t1]
        ## End filter features

        # Use configured columns for simple mode
        build_columns = self.config.simple_prescription_columns

        def create_text(row):
            sentences = []
            for col in build_columns:
                if col in row.index and col in templates:
                    try:
                        text = templates[col](row[col])
                        if text and len(text.strip()) > 0:
                            sentences.append(text)
                    except Exception as e:
                        self.logger.warning(f"Error processing {col} for row: {e}")
            return ". ".join(sentences) + "." if sentences else ""

        filtered_df_reset = filtered_df.reset_index()  # Clear index ambiguity
        text_df = pd.DataFrame({
            'NUM_GROSSESSE': filtered_df_reset['NUM_GROSSESSE'].values,
            'DELAI_PRESCRIPTION_SA': filtered_df_reset['DELAI_PRESCRIPTION_SA'].values,
            'txt': filtered_df_reset.apply(create_text, axis=1)
        })

        # Group by pregnancy and concatenate texts with bullet points (simple style)
        final_df = (text_df.sort_values('DELAI_PRESCRIPTION_SA')
                    .groupby('NUM_GROSSESSE')['txt']
                    .agg(lambda x: "\n".join(f"- {item.strip()}" for item in x) + "\n")
                    .reset_index())

        return final_df



    def _filter_by_trimester(self, df: pd.DataFrame, trimester: int) -> pd.DataFrame:
        """Filter DataFrame by trimester."""
        if trimester == -1:
            # Window filter
            return df[(df['DELAI_PRESCRIPTION_SA'] >= -14) & (df['DELAI_PRESCRIPTION_SA'] <= 97)]
        if trimester == -2:
            # consider previous windows + filtering top ATC codes
            top_correlations = read_list_from_text(top_atc_correlations)
            top_correlations_lower = [x.lower() for x in top_correlations]
            tmp_df = df[df['atc'].str.lower().isin(top_correlations_lower)]
            return tmp_df[(tmp_df['DELAI_PRESCRIPTION_SA'] >= -14) & (tmp_df['DELAI_PRESCRIPTION_SA'] <= 97)]
        if trimester == -3:
            # Window filter
            return df[(df['DELAI_PRESCRIPTION_SA'] >= -30) & (df['DELAI_PRESCRIPTION_SA'] <= 97)]
        if trimester == -4:
            # consider previous windows + filtering top ATC codes
            top_correlations = read_list_from_text(top_atc_correlations)
            top_correlations_lower = [x.lower() for x in top_correlations]
            tmp_df = df[df['atc'].str.lower().isin(top_correlations_lower)]
            return tmp_df[(tmp_df['DELAI_PRESCRIPTION_SA'] >= -30) & (tmp_df['DELAI_PRESCRIPTION_SA'] <= 97)]
        if trimester >= 40 and trimester < 70 :
            t0 = [-30, -14, -7, 0]
            tf = [0, 14, 56, 62, 69, 76, 83, 90, 97]
            counter = 40
            code_map = {}
            for t_ini in t0:
                for t_end in tf:
                    if t_ini >= t_end:
                        continue
                    code_map[counter]= (t_ini, t_end)
                    counter +=1
            (ini_day, end_day) = code_map[trimester]
            return df[(df['DELAI_PRESCRIPTION_SA'] >= ini_day) & (df['DELAI_PRESCRIPTION_SA'] <= end_day)]
        if trimester >= 75:
            t0 = [-30, -14, -7, 0]
            tf = [21, 28, 35, 42, 49]
            counter = 75
            code_map = {}
            for t_ini in t0:
                for t_end in tf:
                    if t_ini >= t_end:
                        continue
                    code_map[counter]= (t_ini, t_end)
                    counter +=1
            (ini_day, end_day) = code_map[trimester]
            return df[(df['DELAI_PRESCRIPTION_SA'] >= ini_day) & (df['DELAI_PRESCRIPTION_SA'] <= end_day)]
        else:
            return df[df['TRIM_PRESCRIPTION_SA'] <= trimester]


class EfemerisPipeline:
    """Main pipeline for EFEMERIS data."""

    def __init__(self, config: Config):
        self.config = config
        self.template_manager = TextTemplateManager()
        self.text_generator = TextGenerator(self.template_manager, self.config)
        self.logger = logging.getLogger(self.__class__.__name__)

        # Ensure output directory exists
        Path(self.config.output_path).mkdir(parents=True, exist_ok=True)

    def process_profile_information(self):
        """Process and generate profile information."""
        self.logger.info(f"Processing profile information in {self.config.processing_mode} mode...")

        # Load data
        issue_processor = IssueProcessor(self.config)
        precarite_processor = PrecariteProcessor(self.config)

        df_issue = issue_processor.process()
        df_precarite = precarite_processor.process()

        # Merge data
        df_profile = df_issue.merge(df_precarite, on='NUM_GROSSESSE', how='left')
        self.logger.info(f"Merged profile data shape: {df_profile.shape}")

        # Compute additional features
        df_profile = self._compute_additional_features(df_profile)

        # Determine languages to process
        languages = self.config.simple_languages if self.config.processing_mode == 'simple' else ['en', 'fr']

        # Generate text for each language
        for language in languages:
            self.logger.info(f"Generating profile text for language: {language}")
            text_df = self.text_generator.generate_profile_text(df_profile, language)

            # Choose filename based on mode
            if self.config.processing_mode == 'simple':
                filename = f'simple_txt_profilegeo_{language}.csv'
            else:
                filename = f'txt_profilegeo_{language}.csv'

            output_path = Path(self.config.output_path) / filename
            text_df.to_csv(output_path, sep=';', index=False)
            self.logger.info(f"Saved profile text to: {filename}")

    def process_prescription_information(self):
        """Process and generate prescription information."""
        self.logger.info(f"Processing prescription information in {self.config.processing_mode} mode...")

        # Determine languages to process
        languages = self.config.simple_languages if self.config.processing_mode == 'simple' else ['en', 'fr']

        for language in languages:
            self.logger.info(f"Processing prescriptions for language: {language}")

            processor = PrescriptionProcessor(self.config, language)
            df_prescription = processor.process()

            # Remove unnecessary columns
            df_prescription = df_prescription.drop(columns=['DATE_LMP', 'DATE_DEL', 'ORGANO'], errors='ignore')

            # Determine trimesters to process
            trimesters = self.config.simple_trimesters if self.config.processing_mode == 'simple' else [ 1, 3]
            # We can further explore [-1, 1, 2, 3]

            # Process for different trimesters
            for trim in trimesters:
                self.logger.info(f"Processing trimester: {trim}")

                feat_methods = self.config.feature_methods if self.config.processing_mode == 'simple' else []

                if len(feat_methods) == 0: # Normal procedure
                    text_df = self.text_generator.generate_prescription_text(
                        df_prescription, language, trim
                    )

                    # Choose filename based on mode
                    if self.config.processing_mode == 'simple':
                        filename = f'simple_txt_prescriptions_t{trim}_{language}.csv'
                    else:
                        filename = f'cleaned_txt_prescriptions_t{"_window" if trim == -1 else trim}_{language}.csv'

                    output_path = Path(self.config.output_path) / filename
                    text_df.to_csv(output_path, sep=';', index=False)
                    self.logger.info(f"Saved prescription text to: {filename}")
                elif len(feat_methods) > 0:  # Process feature methods
                    for ft_method in feat_methods:
                        for perc in range(1,10):
                            text_df = self.text_generator.generate_prescription_text_feature(
                                df_prescription, language, trim, ft_method, perc
                            )
                            # Choose filename based on mode
                            if self.config.processing_mode == 'simple':
                                filename = f'simple_txt_prescriptions_t{trim}_{language}_ft_{ft_method}_{perc}.csv'
                            else:
                                filename = f'cleaned_txt_prescriptions_t{"_window" if trim == -1 else trim}_{language}_ft_{ft_method}_{perc}.csv'

                            output_path = Path(self.config.output_path) / filename
                            text_df.to_csv(output_path, sep=';', index=False)
                            self.logger.info(f"Saved prescription text to: {filename}")

    def process_hospitalization_information(self):
        """Process and generate hospitalization information."""
        # Skip hospitalization processing in simple mode
        if self.config.processing_mode == 'simple' and not self.config.process_hospitalizations:
            self.logger.info("Skipping hospitalization processing in simple mode")
            return

        self.logger.info("Processing hospitalization information...")

        for language in ['en', 'fr']:
            self.logger.info(f"Processing hospitalizations for language: {language}")

            hosp_processor = HospitalizationProcessor(self.config, language)
            df_hosp = hosp_processor.process()

            # Merge with main data to get DATE_LMP
            issue_processor = IssueProcessor(self.config)
            df_main = issue_processor.process()[['NUM_GROSSESSE', 'DATE_LMP']]
            df_hosp = df_hosp.merge(df_main, on='NUM_GROSSESSE', how='left')

            # Compute additional features
            df_hosp = self._compute_hospitalization_features(df_hosp)

            # Process for different trimesters
            for trim in [-1, 1, 2, 3]:
                self.logger.info(f"Processing hospitalization trimester: {trim}")

                filtered_df = self._filter_hospitalization_by_trimester(df_hosp, trim)
                text_df = self._generate_hospitalization_text(filtered_df, language)

                filename = f'cleaned_txt_hosp_t{"_window" if trim == -1 else trim}_{language}.csv'
                output_path = Path(self.config.output_path) / filename
                text_df.to_csv(output_path, sep=';', index=False)
                self.logger.info(f"Saved hospitalization text to: {filename}")

    def _compute_additional_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute additional features for profile data."""
        # Merge columns DEB_GROSSESSE and DEB_GROSSESSEBIS
        if 'DEB_GROSSESSE' in df.columns and 'DEB_GROSSESSEBIS' in df.columns:
            df['DEB_GROSSESSE'] = df['DEB_GROSSESSE'].fillna(df['DEB_GROSSESSEBIS'])

        # Compute days between start of pregnancy and LMP
        if 'DEB_GROSSESSE' in df.columns and 'DATE_LMP' in df.columns:
            total_days = df['DEB_GROSSESSE'] - df['DATE_LMP']
            df['NB_JOURS_DEB'] = total_days.dt.days.clip(lower=0)

        return dfmy_presc_path

    def _compute_hospitalization_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute additional features for hospitalization data."""
        # Compute hospital stay duration
        if 'PMSI_HOSP_Dtsortie' in df.columns and 'PMSI_HOSP_DtEntree' in df.columns:
            stay_duration = df['PMSI_HOSP_Dtsortie'] - df['PMSI_HOSP_DtEntree']
            df['DAYS_HOSP'] = stay_duration.dt.days

        # Compute delay from LMP to hospitalization
        if 'PMSI_HOSP_DtEntree' in df.columns and 'DATE_LMP' in df.columns:
            delay = df['PMSI_HOSP_DtEntree'] - df['DATE_LMP']
            df['DELAI_HOSP'] = delay.dt.days

        return df

    def _filter_hospitalization_by_trimester(self, df: pd.DataFrame, trimester: int) -> pd.DataFrame:
        """Filter hospitalization data by trimester."""
        if 'DELAI_HOSP' not in df.columns:
            return df

        if trimester == -1:
            return df[(df['DELAI_HOSP'] >= -31) & (df['DELAI_HOSP'] <= 97)]
        elif trimester == 1:
            return df[df['DELAI_HOSP'] <= 97]
        elif trimester == 2:
            return df[df['DELAI_HOSP'] <= 195]
        else:
            return df

    def _generate_hospitalization_text(self, df: pd.DataFrame, language: str) -> pd.DataFrame:
        """Generate hospitalization text."""
        templates = self.template_manager.get_templates(language, 'hospitalization')

        build_columns = {
            'en': ['PMSI_TYPE_DIAG', 'PMSI_HOSP_Libelle_Diag English', 'PMSI_HOSP_DIAG'],
            'fr': ['PMSI_TYPE_DIAG', 'PMSI_HOSP_Libelle_Diag', 'PMSI_HOSP_DIAG']
        }[language]

        def create_text(row):
            sentences = []
            for col in build_columns:
                if col in row.index and col in templates:
                    try:
                        text = templates[col](row[col])
                        if text and len(text.strip()) > 0:
                            sentences.append(text)
                    except Exception as e:
                        self.logger.warning(f"Error processing {col} for row: {e}")
            return ". ".join(sentences) + "." if sentences else ""

        # Create text DataFrame
        text_df = pd.DataFrame({
            'NUM_GROSSESSE': df['NUM_GROSSESSE'],
            'NUM_MERE': df.get('NUM_MERE', pd.Series()),
            'DELAI_HOSP': df.get('DELAI_HOSP', pd.Series()),
            'DAYS_HOSP': df.get('DAYS_HOSP', pd.Series()),
            'txt': df.apply(create_text, axis=1)
        })

        # Group and format text
        def format_group_text(group):
            delai = group.name[1] if isinstance(group.name, tuple) else group['DELAI_HOSP'].iloc[0]
            days = group.name[2] if isinstance(group.name, tuple) else group['DAYS_HOSP'].iloc[0]

            if language == 'en':
                header = f'* Hospital entry at {delai}th pregnancy day. Hospital stay during {days} days'
            else:
                header = f"* Entrée à l'hôpital au {delai}ᵉ jour de la grossesse. Séjour à l'hôpital pendant {days} jours."

            return header + ". ".join(group['txt'])

        final_df = (text_df.sort_values('DELAI_HOSP')
                    .groupby(['NUM_GROSSESSE', 'DELAI_HOSP', 'DAYS_HOSP'])
                    .apply(format_group_text)
                    .reset_index(name='txt')
                    .groupby('NUM_GROSSESSE')['txt']
                    .agg('\n'.join))

        return final_df.reset_index()

    def analyze_data(self):
        """Perform data analysis."""
        self.logger.info("Performing data analysis...")

        issue_processor = IssueProcessor(self.config)
        prescription_processor = PrescriptionProcessor(self.config)

        df_issue = issue_processor.process()
        df_prescription = prescription_processor.process()
        df_prescription = df_prescription.drop(columns=['DATE_LMP', 'DATE_DEL', 'ORGANO'], errors='ignore')

        # Analyze prescriptions
        self._analyze_prescriptions(df_prescription)
        self._analyze_prescription_stats(df_issue, df_prescription)

    def _analyze_prescriptions(self, df_prescription: pd.DataFrame):
        """Analyze prescription patterns."""
        if 'NOM' not in df_prescription.columns:
            return

        all_meds_names = df_prescription['NOM'].unique()

        # Analyze medication name patterns
        last_word_counter = Counter()
        second_last_counter = Counter()
        count_not_number = 0

        for med_name in tqdm(all_meds_names, desc="Analyzing medication names"):
            if pd.isna(med_name):
                continue

            words = str(med_name).split()
            if len(words) < 2:
                continue

            last_word = words[-1]
            second_last = words[-2]

            if not last_word.isdigit():
                count_not_number += 1
                continue

            last_word_counter[last_word] += 1
            second_last_counter[second_last] += 1

        self.logger.info(
            f"Second last word occurrences: {dict(sorted(second_last_counter.items(), key=lambda x: -x[1])[:10])}")
        self.logger.info(f"Total prescriptions: {len(all_meds_names)}")
        self.logger.info(f"Not finishing in a number: {count_not_number}")

    def _analyze_prescription_stats(self, df_issue: pd.DataFrame, df_prescription: pd.DataFrame):
        """Analyze prescription statistics."""
        full_prescription = df_issue.merge(df_prescription, on='NUM_GROSSESSE', how='left')

        total_atc = len(full_prescription['atc'].unique()) if 'atc' in full_prescription.columns else 0
        total_cip = len(full_prescription['CIP'].unique()) if 'CIP' in full_prescription.columns else 0

        self.logger.info(f"Total prescriptions in full dataset: {len(full_prescription)}")
        self.logger.info(f"Total ATC codes: {total_atc}, Total CIP codes: {total_cip}")

        if 'NOM' in full_prescription.columns:
            top_meds = full_prescription['NOM'].value_counts().head(5)
            self.logger.info(f"Top medications: {top_meds.to_dict()}")

        meds_per_patient = full_prescription.groupby('NUM_GROSSESSE').size()
        self.logger.info(f"Medications per patient - Max: {meds_per_patient.max()}, "
                         f"Min: {meds_per_patient.min()}, Mean: {meds_per_patient.mean():.2f}")

    def run(self):
        """Run the complete processing pipeline."""
        self.logger.info("Starting EFEMERIS data processing pipeline...")

        try:
            self.process_profile_information()
            self.process_prescription_information()
            # self.process_hospitalization_information()
            self.logger.info("Pipeline completed successfully!")

        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            raise


def main():
    """Main entry point."""
    # Standard processing mode
    # print("Running in standard mode...")
    # config_standard = Config()
    # processor_standard = EfemerisPipeline(config_standard)
    # processor_standard.run()

    #  Simple mode (simplified markdown-style processing)
    # print("\nRunning in SIMPLE mode...")
    # config_simple = Config.for_simple()
    # processor_simple = EfemerisPipeline(config_simple)
    # processor_simple.run()

    # Example: Custom SIMPLE configuration

    # Configuration use to create time-based intervals
    print("\nRunning custom mode...")
    selected_trimesters = [x for x in range(40, 75)] # All time windows
    selected_trimesters = [x for x in range(75, 95)]  # All time windows
    config_custom = Config.for_simple(
        simple_trimesters=selected_trimesters  # All time windows
    )
    processor_custom = EfemerisPipeline(config_custom)
    # processor_custom.process_profile_information() # We have already generated this one
    processor_custom.process_prescription_information()


    # Configuration used to create feature-based data
    # print("\nRunning custom mode...")
    # selected_trimesters = [-3]
    #
    # feature_methods = ['mi_method', 'mrmr_method', 'rfe_method', 'variance_method']
    # config_custom = Config.for_simple(
    #     simple_trimesters=selected_trimesters,  # All time windows
    #     feature_methods=feature_methods,
    # )
    # processor_custom = EfemerisPipeline(config_custom)
    # # processor_custom.process_profile_information() # We have already generated this one
    # processor_custom.process_prescription_information()


    # Example 2: Load from YAML with Simple overrides
    # config_yaml = Config.from_yaml('config.yaml')
    # config_yaml.processing_mode = 'simple'
    # processor_yaml = EfemerisPipeline(config_yaml)
    # processor_yaml.run()


if __name__ == '__main__':
    main()