## Reproducibility

Python 3.13.15 was used during development.

Install the required packages:

```bash
pip install pandas numpy scikit-learn matplotlib
```

### Dataset setup

Download the following catalogues from the official [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/data.html):

- Kepler Objects of Interest (Cumulative)
- TESS Objects of Interest (TOI)

Create a `data/` directory in the repository root and place the downloaded CSV files there using these exact filenames:

- `cumulative_2026.09.22_21.11.48.csv`
- `TOI_2026.09.22_21.16.16.csv`

The evaluation script expects these exact filenames and paths.

Note: NASA catalogue data are periodically updated. Results may differ if newer catalogue snapshots are downloaded. The reported results were generated using the dataset snapshots listed above.

### Run the evaluation

From the repository root, execute:

```bash
python scripts/evaluation.py
```

The script generates evaluation outputs in the `reports/` directory.