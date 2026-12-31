# Sonar Data Analysis: Rock vs. Mine Classification

This project uses logistic regression to classify sonar measurements labelled as rocks (`R`) or mines (`M`). It is a small supervised-learning exercise with separate functions for loading data, exploring it, splitting the features and target, fitting the model and making a sample prediction.

## Files

- `sonar_analysis.py` — data loading, basic exploration, train/test split, logistic-regression training, evaluation and prediction.
- `tests/test_sonar_analysis.py` — tests for the data-splitting and model helper functions.
- `requirements.txt` — Python dependencies.

## Data

The sonar CSV is not included in the repository. The script currently expects a file named `Copy of sonar data.csv` in the working directory. Obtain the dataset from a permitted source and place it there before running the script.

## Run

```bash
pip install -r requirements.txt
python sonar_analysis.py
```

Run the tests with:

```bash
pytest
```

The tests use generated sample rows to check the functions; they do not measure how well the model classifies the original sonar dataset.

## Results and limitations

The previous README showed training and test accuracy from an earlier run. Since the source CSV is not included, those numbers cannot be reproduced from a fresh checkout and are not presented as verified results here. Run the script on the documented dataset and record the split, random seed and both metrics before publishing a score.

This is a learning exercise. A model trained on this dataset should not be used for real-world mine detection or safety decisions.
