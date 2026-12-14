# Predicting Neighborhood Eviction Filing Surges

Run from the repository root in a Python 3.12 virtual environment.

```sh
python -m pip install -r requirements-lock.txt
python -m unittest discover -s tests -v
python run.py all
```

The first run downloads public Eviction Lab and Census files. Check any source hash warnings against `data/source_manifest.json`. Tables and maps are in `results/`.
