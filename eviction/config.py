from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGIONS = {
    'philadelphia': {'label': 'Philadelphia County', 'state': '42', 'counties': ['42101'], 'expected': 408},
    'milwaukee': {'label': 'Milwaukee County', 'state': '55', 'counties': ['55079'], 'expected': 302},
    'columbus': {'label': 'Franklin County', 'state': '39', 'counties': ['39049'], 'expected': 328},
    'minneapolis': {'label': 'Hennepin and Ramsey Counties', 'state': '27', 'counties': ['27053', '27123'], 'expected': 472},
}
YEARS = {'train': 2023, 'validation': 2024, 'test': 2025}
SEED = 670
FEATURE_GROUPS = ['A_local', 'B_regional', 'C_neighbors']
DESIGN = {
    'label': {'reference_lag': 2, 'reference_months': 6, 'minimum_filings': 5, 'ratio': 1.5, 'minimum_increase': 3},
    'split_years': YEARS, 'main_delay': 1, 'delays': [0, 1, 2], 'top_fraction': 0.1,
    'algorithms': ['logistic', 'knn', 'random_forest'],
    'primary_selection': 'mean regional validation average precision',
    'external_validation': 'hold one region out of 2023 training and 2024 tuning; test that region in 2025',
    'external_features': 'C_neighbors fixed before external tuning',
    'label_availability_embargo_months': 2,
    'training_validation_months': list(range(1, 11)),
    'map_month': '2025-09-01', 'seed': SEED,
    'tuning': {'logistic_C': [0.1, 1.0, 10.0], 'knn_neighbors': [15, 45, 90],
               'forest': [{'max_depth': 8, 'min_samples_leaf': 10}, {'max_depth': None, 'min_samples_leaf': 5}]},
}
