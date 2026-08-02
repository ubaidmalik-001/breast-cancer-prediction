# Breast Cancer Diagnosis Prediction

This is a machine learning project I built to predict whether a breast tumor is malignant or benign, using real diagnostic measurements. I picked this dataset because it's a classic starting point for classification problems, but I wanted to actually understand the full pipeline instead of just running someone else's notebook — so every step here (the EDA, why I scaled the data, why I compared three models instead of one) is something I worked through myself.

## The dataset

Wisconsin Breast Cancer Diagnostic Dataset — 569 patients, 30 features computed from digitized images of a tumor's cell nuclei (things like radius, texture, smoothness, concavity). Comes bundled with scikit-learn, so no messy downloads.

## Exploring the data first

Before touching any model, I wanted to see what I was working with.

**Class balance** — roughly 63% benign, 37% malignant. Not perfectly even, but close enough that I didn't need to worry about imbalance tricks.

![Diagnosis distribution](images/diagnosis_distribution.png)

**Correlation between features** — a lot of the "mean" features turned out to be strongly correlated with each other (radius, perimeter, and area all move together, which makes sense geometrically — they're all measuring size in different ways).

![Correlation heatmap](images/correlation_heatmap.png)

**Malignant vs benign, feature by feature** — this is where it got interesting. `mean concavity` showed a much cleaner separation between the two classes than `mean texture` did, which gave me a hint early on about which features would end up mattering most.

![Boxplot comparison](images/boxplots_comparison.png)

## Preprocessing

Split the data 80/20 (stratified, so the malignant/benign ratio stays consistent in both sets), then scaled the features with `StandardScaler`. This matters for Logistic Regression and SVM since they're sensitive to features being on wildly different scales — `mean area` is in the hundreds while `mean smoothness` is a small decimal. Random Forest doesn't need this, but scaling doesn't hurt it either.

## Training and comparing models

I trained three different classifiers instead of just picking one, since I wanted to actually see how they'd compare:

| Model | Accuracy |
|---|---|
| Logistic Regression | 98.25% |
| SVM (RBF kernel) | 98.25% |
| Random Forest | 95.61% |

Honestly I expected Random Forest to win — it usually gets treated as the "stronger" model — but Logistic Regression tied for the best score here. Turned out this dataset is largely linearly separable, so the simpler model didn't need the extra complexity to do well. That surprised me a bit and was a good reminder not to assume the fancier model always wins.

## How the best model actually performed

![Confusion matrix](images/confusion_matrix.png)

Out of 114 test patients, only 2 were misclassified — 1 false negative and 1 false positive. The false negative (an actual malignant case predicted as benign) is the one I paid the most attention to, since in a real diagnostic setting that's the costly mistake — missing a cancer case is far worse than flagging a healthy one for a second look.

## What actually drove the predictions

![Feature importance](images/feature_importance.png)

Pulled feature importances from the Random Forest model to see what it was actually keying off. The top features were all related to size and shape irregularity — `worst perimeter`, `worst area`, `worst concave points`. This lines up with what I noticed in the boxplots earlier, and with the general medical intuition that malignant cells tend to be larger and less uniformly shaped.

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn — all in a Jupyter notebook.

## Running it yourself

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook project.ipynb
```

## What I'd do next

- Use cross-validation instead of a single train/test split, for a more reliable accuracy estimate
- Try `GridSearchCV` to tune hyperparameters and see if there's more performance left on the table
- Look into why Random Forest underperformed here compared to the simpler models — could be worth tuning `n_estimators` or `max_depth`
