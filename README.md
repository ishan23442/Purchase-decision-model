# Social Network Ads — KNN Classifier

A simple K-Nearest Neighbors model that predicts whether a user purchases a product based on their **Age** and **Estimated Salary**.

## Dataset

`Social_Network_Ads.csv` — 400 records, 3 columns:

| Column | Description |
|---|---|
| `Age` | Age of the user |
| `EstimatedSalary` | Estimated annual salary |
| `Purchased` | Target label (0 = No, 1 = Yes) |

## Pipeline

1. **Load data** with pandas (`Social_Network_Ads.csv`).
2. **Feature/target split** — `X = [Age, EstimatedSalary]`, `y = Purchased`.
3. **Train/test split** — 80/20, `random_state=42`.
4. **Scale features** with `StandardScaler` (fit on train, applied to test).
5. **Train KNN** (`KNeighborsClassifier`) and evaluate with accuracy and a confusion matrix.
6. **Tune k** — loop `k = 1..25`, plot accuracy vs. k to find the best value.
7. **Visualize the decision boundary** with a mesh grid + `contourf`/`scatter` plot over the two scaled features.

## Results

- Initial model (`k=17`, rule of thumb `√n`): **92.5% accuracy**, confusion matrix `[[48, 4], [2, 26]]`.
- After tuning, **`k=7`** gave the best accuracy: **93.75%**.

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
```

## Usage

1. Place `Social_Network_Ads.csv` in the same directory as the notebook.
2. Run all cells in `model.ipynb` top to bottom.
3. The final cells render the decision boundary plot for the tuned model.

## Notes / Possible Improvements

- The grid search for `k` re-trains the model in a loop but doesn't store the best model directly — consider using `GridSearchCV` for cleaner tuning.
- Only two features are used; adding `Gender` (with encoding) could improve performance.
- The last two cells in the notebook are currently empty.
