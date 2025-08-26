# InuTERO

## Titre du projet :

Développement d’algorithmes de détection du risque de malformations congénitales chez les femmes enceintes basés sur l'analyse textuelle et l'apprentissage profond

## Auteurs : 

- Jesús Lovón-Melgarejo, IRIT Université de Toulouse (jesus.lovon@irit.fr)

Développement sous la direction de :
- Christine Damase-Michel (christine.damase-michel@utoulouse.fr)
- José G. Moreno (Jose.Moreno@irit.fr)
- Lynda Tamine (Lynda.Lechani@irit.fr) 


## Objectifs de l'algorithme :

Les algorithmes InuTERO permettent de détecter du risque des malformations congénitales majeures liées aux prescriptions médicamenteuses chez les femmes enceintes. L'analyse se concentre sur les données du premier trimestre de grossesse issues de la base EFEMERIS.

Les algorithmes comprennent deux composantes principales. D'abord, un module de création de cohortes transforme les données tabulaires d'EFEMERIS en texte anglais standardisé grâce à des templates fixes. Ensuite, différents modèles de prédiction exploitent diverses architectures NLP : des approches traditionnelles utilisant les représentations TF-IDF couplées à la régression logistique ou XGBoost, jusqu'aux modèles récents basés sur des transformateurs (encodeurs et décodeurs) adaptés à la classification binaire.

La création des cohortes génère des jeux de données d'entraînement, validation et test par échantillonnage stratifié. Les données tabulaires sont converties en texte à partir de trois fichiers EFEMERIS : issue.csv (issues de grossesse), prescriptions.csv (ordonnances) et hospitalizations.csv (hospitalisations).
Les modèles produisent une probabilité de risque de malformation pour chaque profil de patiente. L'évaluation s'appuie sur les métriques AUC-ROC et AUC-PRC pour comparer les performances des différentes architectures et identifier les approches les plus efficaces.

## Méthodologie :
Le projet InuTERO vise à exploiter les récentes avancées en traitement automatique du langage naturel afin d'améliorer la prédiction du risque de malformations congénitales à partir de la base de données EFEMERIS. Le projet répond aux défis liés à l'application des techniques modernes de traitement du langage naturel aux données médicales tabulaires pour l'évaluation des risques.

Deux défis principaux se posent lors de l'adaptation de ces modèles au cas EFEMERIS. Premièrement, EFEMERIS est principalement tabulaire, alors que les modèles NLP sont conçus pour des entrées de texte brut, nécessitant des stratégies de transformation des données. Deuxièmement, le domaine médical utilise un langage spécialisé, en particulier au niveau des prescriptions, avec des codes et des mesures qui ne sont pas bien représentés dans les modèles linguistiques généraux. 

Pour répondre au défi de conversion tabulaire-texte, nous avons commencé par analyser et nettoyer les données, étudier les types de malformations et effectuer une curation des caractéristiques avec la supervision d'experts du domaine afin d'éviter l'introduction de bruit dans la tâche de classification. Compte tenu de la nature privée d'EFEMERIS, nous avons validé nos approches de sérialisation à l'aide de l'ensemble de données publiques MIMIC [(article CL4Health 2024)](https://aclanthology.org/2024.cl4health-1.23/),   où nous avons testé plusieurs méthodes de conversion tableau-texte abordant divers défis des données tabulaires incluant l'hétérogénéité des caractéristiques, les variables longitudinales, et la haute dimensionnalité [(article ECIR 2025)](https://link.springer.com/chapter/10.1007/978-3-031-88711-6_10). Ces expériences préliminaires ont démontré la supériorité des modèles basés sur des transformateurs par rapport aux approches traditionnelles, car ils éliminent le besoin de prétraitement complexe, de filtrage des caractéristiques et de normalisation généralement requis par les méthodes conventionnelles. Nous avons ensuite analysé différentes granularités de caractéristiques pour la sérialisation afin de déterminer les stratégies optimales pour les modèles basés sur le texte.

Pour le défi du langage spécialisé au domaine, nous avons exploré l'ajustement fin de divers modèles basés sur des transformateurs en utilisant des couches de classification positionnées après la projection du token CLS pour les modèles encodeurs et du token EOS pour les modèles décodeurs. Nous avons employé des approches QLoRA pour optimiser les ressources computationnelles tout en suivant les pratiques établies pour la classification basée sur les transformateurs. Cette stratégie d'ajustement fin permet aux modèles de s'adapter au vocabulaire médical spécialisé et aux patterns de prescription présents dans la base EFEMERIS tout en maintenant l'efficacité computationnelle.


## Données utilisées :


Les algorithmes InuTERO sont spécifiquement conçus pour exploiter l'architecture de la base de données [EFEMERIS](http://www.efemeris.fr/medias/efemeris-lettre-du-pharmacologue-e670578-e1903440.pdf). Cette base contient des informations sur les médicaments remboursés prescrits et délivrés aux femmes enceintes, les dates de conception et les issues de grossesse, ainsi que les données relatives aux enfants incluant les anomalies congénitales et les pathologies néonatales.
Plus précisément, les algorithmes utilisent quatre fichiers principaux d'EFEMERIS : le fichier des prescriptions (prescriptions.csv) qui contient l'ensemble des ordonnances médicamenteuses, le thésaurus (thesaurus_pa.csv) qui fournit la nomenclature et la classification des principes actifs, le fichier des hospitalisations maternelles (hospit_mere.csv) qui recense les séjours hospitaliers des mères, et le fichier des issues de grossesse (issue.csv) qui documente les données demographics et générales de chaque grossesse.


## Validation : 

Voici les évaluations effectuées sur les données EFEMERIS après transformation des données tabulaires en format textuel. Les résultats présentés sont issus d'une recherche d'hyperparamètres pour trois types de modèles :

- Modèles traditionnels (génération 1) : régression logistique, XGBoost, LightGBM
- Modèles encodeurs (génération 2) : BioBERT, ModernBERT
- Modèles décodeurs (LLM) : Llama (résultats à venir)

Les scores moyens et écarts-types sont calculés via échantillonnage bootstrap avec remplacement sur 1000 itérations. Les métriques AUC-ROC et AUC-PRC permettent d'évaluer respectivement la capacité de discrimination globale et les performances sur la classe minoritaire.
Des travaux sont actuellement en cours pour compléter les résultats manquants dans ce tableau, notamment pour les modèles Random Forest et les architectures décodeurs.

#### Données jusqu'au premier trimestre avec tous les détails
En utilisant toutes les colonnes détails dans la table prescriptions.

**Génération 1**
| Modéle | AUC-ROC | AUC-PRC |
|---|---|---|
| **Generation 1** | | |
| Logistic Regression | 53,31 (±1,15) | 3,98 (±0,47) |
| XGBoost | 57,68 (±1,14) | 6,88 (±0,87) |
| LGBM | 52,81 (±1,14) | 5,80 (±0,80) |


**Génération 2**

| Modéle (lr)| AUC-ROC | AUC-PRC |
|---|---|---|
| BioBERT (2e_4) | 49,90 (±0,10) | 2,31 (±0,08) |
| BioBERT (2e_5) | 53,01 (±1,05) | 2,48 (±0,13) |
| BioBERT (2e_6) | 56,98 (±1,09) | 5,89 (±0,78) |
| ModernBERT (2e_4) | 58,41 (±1,15) | 6,50 (±0,85) |
| ModernBERT (2e_5) | 53,77 (±1,06) | 2,80 (±0,17) |
| ModernBERT (2e_6) | 52,71 (±1,08) | 2,51 (±0,13) |


#### Données jusqu'au premier troisième avec tous les détails
En utilisant toutes les colonnes détails dans la table prescriptions.

**Generation 1** 

| Modéle | AUC-ROC | AUC-PRC |
|---|---|---|
| Logistic Regression | 54,61 (±1,10) | 4,38 (±0,55) |
| XGBoost | 56,79 (±1,08) | 6,10 (±0,81) |
| LGBM | 54,41 (±1,07) | 5,16 (±0,71) |

**Generation 2** 

| Modéle (lr) | AUC-ROC | AUC-PRC |
|---|---|---|
| BioBERT (2e_4) | 51,49 (±0,86) | 2,38 (±0,10) |
| BioBERT (2e_5) | 50,88 (±1,12) | 5,05 (±0,72) |
| BioBERT (2e_6) | 50,00 (±1,09) | 5,43 (±0,79) |
| ModernBERT (2e_4) | 54,16 (±1,08) | 5,96 (±0,82) |
| ModernBERT (2e_5) | 51,78 (±1,07) | 2,58 (±0,16) |
| ModernBERT (2e_6) | 52,65 (±1,09) | 2,50 (±0,39) |


#### Données jusqu'au premier trimestre sans détails
En utilisant les colonnes : 'NOM', 'CIP', 'LIBELLE_FORME', 'LIBELLE_ATC' dans la table prescription.


**Génération 1**

| Modéle                  | AUC-ROC | AUC-PRC |
|----------------------------------------|---|---|
| Logistic Regression                    | 56,44 (±1,75) | 5,60 (±1,00) |
| XGBoost                                | 55,92 (±1,77) | 5,55 (±1,00) |
| LGBM                                   | 55,50 (±1,79) | 5,73 (±1,03) |


**Génération 2**

| Modéle (lr)     | AUC-ROC | AUC-PRC |
|-----------------|---|---|
| BioBERT (2e_4)    | 50,00 (±0,00) | 2,40 (±0,13) |
| BioBERT (2e_5)    | 57,43 (±1,61) | 5,03 (±0,86) |
| BioBERT (2e_6)    | 56,25 (±1,68) | 5,82 (±1,13) |
| ModernBERT (2e_4) | 56,11 (±1,65) | 5,14 (±1,00) |
| ModernBERT (2e_5) | 56,32 (±1,63) | 3,63 (±0,41) |
| ModernBERT (2e_6) | 52,38 (±1,65) | 2,59 (±0,20) |





## Date de dernière mise à jour :

Il s’agit de la version 1.0 pour l'implémentation Python : août 2025.


## Maintenance

Pas de maintenance


## Comment installer l'algorithme :


Suivez ces étapes pour configurer votre environnement de travail :
1. Créer l'environnement à partir du fichier .yml :
```bash
conda env create -f environment.yml
```
2. Activer l'environnement :
```bash
conda activate inutero
```
3. Installer les dépendances supplémentaires avec pip :
```bash
pip install -r requirements.txt
```


## Comment utiliser l'algorithme :

### Génération de texte à partir de tableaux

Pour créer les jeux de données textuels à partir de la base de données EFEMERIS, nous utilisons les scripts du dossier `data`, qui comprend 3 étapes :

1. Traitement des tableaux

```bash
cd data
python 01_processing_tables.py
```
Configuration : Mettez à jour la classe Config avec les bons chemins vers la base de données EFEMERIS et le répertoire de sortie. Vous pouvez également personnaliser les colonnes à utiliser et les fichiers à lire en modifiant les paramètres de cette même classe.

Exécution principale :

```python
config_standard = Config()
processor_standard = EfemerisPipeline(config_standard)
processor_standard.run()
```

2.  Préparation des divisions de données
Pour créer des sous-ensembles stratifiés pour l'entraînement et les tests, exécutez :


```bash
cd data
python 02_prepare_splits.py
```

Configuration : Comme précédemment, vous devez mettre à jour le chemin vers les tableaux prétraités et le répertoire de sortie. Ensuite, personnalisez la division des données via la configuration suivante :

```python
 # Configuration
config_custom = SplittingConfig(
    root_new_db='/path/to/text_efemeris',
    languages=['en'],
    trimesters=[1, 3],
    test_size=0.2,

)
pipeline_custom = EfemerisDatasetPipeline(config_custom)
pipeline_custom.run_complete_pipeline()
```

3. Création des jeux de données HuggingFace
Créez maintenant les Datasets :

```bash
cd data
python 03_create_datasets.py
```

Configuration du dataset :


```python
config_t1 = DatasetConfig(
    base_data_path='/path/to/text_efemeris',
    output_base_path='/path/to/dataset',
    variation='all',
    language='en',
    trimester=1,
    dataset_type='txt_presc',
    tokenizer_name='answerdotai/ModernBERT-base'
)
# Create and run pipeline
pipeline_t1 = DatasetPipeline(config_t1)
dataset, analysis = pipeline_t1.run_complete_pipeline(force_recreate=True)
```

> Pour reproduire nos données : Exécutez simplement les trois fichiers Python en configurant les chemins d'entrée et de sortie appropriés.

### Modèles de prédiction

Pour entraîner et évaluer les différents modèles, exécutez :


Pour la régression logistique, XGBoost et LightGBM :
```bash
cd model
python generation1.py --config config/file.yaml
```

Pour les modèles basés sur des encodeurs :
```bash
cd model
python generation2.py config/file.yaml
```

Pour les modèles basés sur des décodeurs :
```bash
cd model
python generation3.py config/file.yaml
```

Configuration : Chaque fichier YAML définit les hyperparamètres pour l'entraînement du modèle. Adaptez ces fichiers selon vos besoins spécifiques.

## Contributions :

Ouvert aux propositions et issues.


## License :

Apache 2.0


## Publications liées au projet :

ECIR 2025 - Article long
```
@inproceedings{lovon2025evaluating,
  title={Evaluating LLM Abilities to Understand Tabular Electronic Health Records: A Comprehensive Study of Patient Data Extraction and Retrieval},
  author={Lov{\'o}n-Melgarejo, Jes{\'u}s and Mouysset, Martin and Oleiwan, Jo and Moreno, Jose G and Damase-Michel, Christine and Tamine, Lynda},
  booktitle={European Conference on Information Retrieval},
  pages={153--168},
  year={2025}
}
```


CL4Health 2025 - Atélier
```
@inproceedings{moreno2025patientdx,
  title={PatientDx: Merging Large Language Models for Protecting Data-Privacy in Healthcare},
  author={Moreno, Jos{\'e} G and Lov{\'o}n-Melgarejo, Jes{\'u}s and Robin-Charlet, M’rick and Damase-Michel, Christine and Tamine, Lynda},
  booktitle={Proceedings of the Second Workshop on Patient-Oriented Language Processing (CL4Health)},
  pages={1--11},
  year={2025}
}
```


CL4Health 2024 - Atélier
```
@inproceedings{lovon2024revisiting,
  title={Revisiting the MIMIC-IV Benchmark: Experiments Using Language Models for Electronic Health Records},
  author={Lov{\'o}n-Melgarejo, Jes{\'u}s and Ben-Haddi, Thouria and Di Scala, Jules and Moreno, Jos{\'e} G and Tamine, Lynda},
  booktitle={Proceedings of the First Workshop on Patient-Oriented Language Processing (CL4Health)@ LREC-COLING 2024},
  pages={189--196},
  year={2024}
}
```


ECIR 2024 - Démonstration
```
@inproceedings{maachou2024eval,
  title={eval-rationales: An End-to-End Toolkit to Explain and Evaluate Transformers-Based Models},
  author={Maachou, Khalil and Lov{\'o}n-Melgarejo, Jes{\'u}s and Moreno, Jose G and Tamine, Lynda},
  booktitle={European Conference on Information Retrieval},
  pages={212--217},
  year={2024}
}
```
