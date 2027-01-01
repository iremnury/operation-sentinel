# Operation Sentinel

A statistical analysis of staffing, classification and capacity planning in a fictional screening program. The [notebook](sentinel.ipynb) follows the problem from minute-by-minute arrivals to a monthly capacity decision.

The June forecast illustrates why the choice of interval matters. The point prediction of **68 cases** fits within the monthly capacity of 70. The 95% prediction interval reaches **80.51**, so covering its upper end would require capacity for 81 cases.

## Naive Bayes comparison

Both classifiers use the same stratified 80/20 split, with 1,200 training rows and 300 test rows. A false positive flags a human as AY-IH. A false negative misses an AY-IH case.

| Model | Accuracy | AY-IH recall | False positives | False negatives |
| --- | ---: | ---: | ---: | ---: |
| [Categorical Naive Bayes](task3a.py) | 95% | 85.71% | 7 | 8 |
| [Gaussian Naive Bayes](task3b.py) | 97% | 89.29% | 3 | 6 |

The Gaussian model made six fewer errors on this split. The models use different features, so this comparison alone cannot isolate the effect of the classifier. The analysis uses a 0.5 decision threshold under equal misclassification costs.

## Notebook guide

| Tasks | Question | Methods |
| --- | --- | --- |
| 1–2 | How many stations should operate? | Poisson arrivals and expected cost across ten staffing choices |
| 3 | Which observations help identify an AY-IH case? | Class priors, Laplace smoothing and Gaussian likelihoods |
| 4–5 | Do the scoring methods differ, and how are cases changing? | Welch’s t-test and simple linear regression |
| 6–7 | Can the system handle future demand? | CLT, goodness of fit, confidence and prediction intervals |

## Run locally

The seven course CSVs are stored locally in `Datasets/` and excluded from Git. A fresh checkout needs the same directory. The notebook retains tables and plots for reading without the data.

From the repository root, in a Python virtual environment, run the following commands. The two scripts reproduce Task 3 independently of Jupyter.

```bash
python3 -m pip install -r requirements.txt
python3 task3a.py
python3 task3b.py
jupyter lab sentinel.ipynb
```

## Credits

## Credits

İremnur Yıldız, Ceren Öztan and Yiğit Özel · Boğaziçi University · CMPE 343 · Fall 2026

İremnur implemented the Categorical and Gaussian Naive Bayes classifiers for Tasks 3A and 3B, including posterior probability calculations, Laplace smoothing and model performance evaluation.
