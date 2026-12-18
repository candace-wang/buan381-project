# BUAN / ECON 381: Interactive Predictive Analytics

This project compares regression models for residential real-estate valuation and binary classification models for raisin variety. The single-file activity uses UCI datasets and runs directly in a modern browser, including offline. Open `index.html` or the published GitHub Pages site to explore Parts 0–9.

## Data and provenance

- [Real Estate Valuation](https://doi.org/10.24432/C5J30W), UCI Machine Learning Repository: 414 observations.
- [Raisin](https://doi.org/10.24432/C5660T), UCI Machine Learning Repository: 900 observations.

Both datasets are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The codebook documents creator attribution, collection details, modifications, variable roles, leakage checks, and data cleaning.

## Files

- `index.html`: self-contained activity, with both datasets and replication scripts embedded.
- `codebook.md`: data and cleaning record.
- `prompt-log.md`: AI prompt history and verification notes.
- `data/`: original CSVs, cleaned CSVs, default partition/fold exports, and page reference JSONs.
- `scripts/`: data cleaning and R/Python replication scripts.

## Reproduce the results

Run these commands from the repository's top-level folder. Default settings are seed 10, 70% training, and five folds. The files under `data/` include the exact default exports; there is no need to generate new partitions or task reference files.

With R 3.5 or later (base R; no additional packages):

    Rscript scripts/replication.R data

With Python 3.8 or later and NumPy and pandas installed:

    python3 -m pip install numpy pandas
    python3 scripts/replication.py data

Each script independently estimates the models, compares its calculations with the page references, prints the results, and writes its comparison CSV in `data/`. The verified run in each language compared 10,865 values and reported zero flagged differences.

To independently reproduce the cleaned data from the original CSVs, run:

    python3 scripts/prepare_data.py --raw-dir data --output-dir cleaned-check

The cleaning script validates raw data checksums and writes the cleaned CSVs to the separate output folder.

## GitHub Pages

The activity's home page is `index.html` at the root of the main branch. Enable GitHub Pages from the repository's Settings → Pages, with Deploy from a branch, main, and / (root). The page needs no server-side code or external libraries.
