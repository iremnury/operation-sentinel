# Operation Sentinel

We used seven datasets from a fictional screening program to answer three questions. How many stations should open each minute? How reliably can the program distinguish humans from AY-IH androids? And how much capacity should it reserve for the coming months?

Our [analysis notebook](sentinel.ipynb) connects those decisions. For example, our forecast of **68 cases in June 2043** fits within the monthly capacity of 70. Allowing for month-to-month variation raises the planning figure to **81 places**.

## Staffing the screening stations

**Tasks 1 and 2.** We estimated an arrival rate of 4.496 people per minute from 10,080 one-minute intervals. The sample variance was 4.759, close to the mean. We fitted a Poisson model and estimated a 29.31% chance of more than ten arrivals in two minutes.

We then compared one to ten stations, charging two units per open station and five per person left waiting. **Five stations** minimized the expected cost at 13.092 units per minute. At six arrivals per minute, the optimum shifted to six stations. The calculation treats each minute independently, so a queue carried over from earlier minutes could change the staffing decision.

## Evaluating screening methods

**Task 3.** We trained two Naive Bayes classifiers on the same stratified split of 1,200 training subjects and 300 test subjects. We used Laplace smoothing for categorical features and fitted class-specific Normal distributions to continuous features. With equal costs for the two kinds of error, we used a posterior threshold of 0.5.

| Model | Accuracy | AY-IH recall | Humans flagged | AY-IH cases missed |
| --- | ---: | ---: | ---: | ---: |
| [Categorical Naive Bayes](task3a.py) | 95% | 85.71% | 7 | 8 |
| [Gaussian Naive Bayes](task3b.py) | 97% | 89.29% | 3 | 6 |

The Gaussian model made six fewer errors on this split. Since the models use different features, we cannot attribute that entire difference to the choice of classifier.

**Task 4.** We separately compared two scoring methods on independent samples of 120 confirmed AY-IH cases each. Welch’s t-test put Method A’s mean score 4.69 points above Method B’s, with a 95% confidence interval of 2.17 to 7.21 points for the difference. Neither sample included humans, so this test could not tell us which method would raise fewer false alarms.

## Forecasting demand and checking service time

| Task | What we measured | What we found |
| --- | --- | --- |
| 5 · Monthly trend | Linear regression on 36 months of confirmed cases | The fitted count rose by 0.90 cases per month. The model explained 74.1% of the observed variation. |
| 6 · Screening duration | Mean time across 400 observations and a chi-square goodness-of-fit test | The mean was 110.35 seconds. Its 95% confidence interval of 108.90–111.79 seconds fell below the 120-second target. |
| 7 · June 2043 capacity | A confidence interval for the mean and a prediction interval for one future month | The 95% intervals were 63.21–72.75 and 55.45–80.51 cases, respectively. |

The distinction between the intervals drove our recommendation. Staffing has to cover the actual June count, which can vary around the fitted mean. Rounding the upper prediction bound up to 81 gives **11 additional places** beyond current capacity. That estimate relies on the trend continuing beyond the observed period.

## Explore the analysis

The [notebook](sentinel.ipynb) includes the tables, plots and conclusions for all seven tasks. To rerun it, place the seven original course CSVs in `Datasets/` at the repository root. The datasets are excluded from Git.

In a Python virtual environment, run the following commands from the repository root.

```bash
python3 -m pip install -r requirements.txt
jupyter lab sentinel.ipynb
```

To reproduce just the classification comparison, run `python3 task3a.py` and `python3 task3b.py` from the same environment.

## Credits

İremnur Yıldız, Ceren Öztan and Yiğit Özel · Boğaziçi University · CMPE 343 · Group 09 · Fall 2026

We collaborated across all seven tasks, from formulating the statistical questions and implementing the models to checking the results and writing the final recommendations.
