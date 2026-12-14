# Predicting Neighborhood Eviction Filing Surges

Run from the repository root in a Python 3.12 virtual environment.

```sh
python -m pip install -r requirements-lock.txt
python -m unittest discover -s tests -v
python run.py all
```

The first run downloads public Eviction Lab and Census files. Check any source hash warnings against `data/source_manifest.json`. Tables and maps are in `results/`.

## Code credits

**Author.** Zixiang Wang (zixiangw), Team solow, SI 670 Applied Machine Learning, University of Michigan, Fall 2026.

**Original work.** I wrote more than 80% of the code in this repository, including all of the main files:

- `run.py`: pipeline entry point and stage order
- `eviction/config.py`: study design, label constants, split years, tuning grids and seed
- `eviction/data.py`: data download, source hash checks, cleaning, validation and the tract neighbor graph
- `eviction/features.py`: surge labels and the three feature groups for each reporting delay
- `eviction/experiments.py`: time-based splits, model tuning and selection, baselines, cross-region transfer and evaluation metrics
- `eviction/plots.py`: figures and maps
- `improve_ranking.py`: the follow-up gradient boosting model, threshold-aware features and outreach-budget comparison
- `tests/test_integrity.py`: leakage, label and ranking tests

I designed the research questions, the surge definition, the evaluation and the experiments.

**AI assistance.** I used ChatGPT 6 (OpenAI) as a coding assistant for some parts of the implementation. I reviewed, tested and integrated every AI-suggested change myself, and I am responsible for all of the final code and results.

**Third-party software.** The code uses open-source libraries and does not copy code from them: [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [scikit-learn](https://scikit-learn.org/), [SciPy](https://scipy.org/), [Matplotlib](https://matplotlib.org/), [joblib](https://joblib.readthedocs.io/), [threadpoolctl](https://github.com/joblib/threadpoolctl), [Shapely](https://shapely.readthedocs.io/) and [PyShp](https://github.com/GeospatialPython/pyshp). Exact versions are in `requirements-lock.txt`.

**Data.** Monthly tract-level eviction filings come from the [Eviction Lab Eviction Tracking System](https://evictionlab.org/eviction-tracking/). Tract boundaries come from the [U.S. Census Bureau 2020 Cartographic Boundary Files](https://www2.census.gov/geo/tiger/GENZ2020/shp/). Neither dataset is redistributed here; `run.py download` retrieves them, and `data/source_manifest.json` records the SHA-256 hash of each file used in the study.
