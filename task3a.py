from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


# input file and features
DATA_PATH = Path(__file__).resolve().parent / "Datasets" / "categorical_characteristics.csv"
FEATURES = [
    "voice_pattern",
    "response_consistency",
    "reaction_pattern",
    "thermal_pattern",
    "movement_pattern",
    "memory_test",
]
CLASS_LABELS = ["Human", "AY-IH"]


def load_and_split_data():
    # read data and split 80/20 by class
    data = pd.read_csv(DATA_PATH)
    return train_test_split(
        data, test_size=0.20, random_state=42, stratify=data["true_class"]
    )


def fit_model(train_data):
    """learn probabilities from training data"""
    class_counts = train_data["true_class"].value_counts()
    priors = class_counts / len(train_data)
    raw_probs = {}
    conditional_probs = {}

    for feature in FEATURES:
        # count each feature value by class
        counts = pd.crosstab(train_data["true_class"], train_data[feature])
        category_count = len(counts.columns)
        raw_probs[feature] = counts.div(class_counts, axis=0)
        # add one to each count
        conditional_probs[feature] = (counts + 1).div(
            class_counts + category_count, axis=0
        )

    return priors, raw_probs, conditional_probs


def class_scores(person, priors, conditional_probs):
    # multiply the prior by feature probabilities
    scores = {}
    for class_name in priors.index:
        score = priors[class_name]
        for feature in FEATURES:
            score *= conditional_probs[feature].loc[class_name, person[feature]]
        scores[class_name] = score
    return pd.Series(scores)


def predict_posteriors(person, priors, conditional_probs):
    scores = class_scores(person, priors, conditional_probs)
    if scores.sum() <= 0:
        raise ValueError("Both class scores are zero; the posterior is undefined.")
    # make probabilities add up to one
    return scores / scores.sum()


def classify_individuals(test_data, priors, conditional_probs):
    # predict each test person's class
    results = []
    for _, person in test_data.iterrows():
        probabilities = predict_posteriors(person, priors, conditional_probs)
        results.append({
            "subject_id": person["subject_id"],
            "P(Human)": probabilities["Human"],
            "P(AY-IH)": probabilities["AY-IH"],
            "predicted_class": probabilities.idxmax(),
            "true_class": person["true_class"],
        })

    results = pd.DataFrame(results)
    # check predictions against true labels
    results["correct"] = results["predicted_class"] == results["true_class"]
    return results


def main():
    # load data and train the model
    train_data, test_data = load_and_split_data()
    priors, raw_probs, conditional_probs = fit_model(train_data)
    print("Task 3A - Categorical Naive Bayes")
    print("Training size:", len(train_data))
    print("Test size:", len(test_data))
    print("Stratified 80/20 split, random_state=42; only training data fit the model.")

    # q1: class probabilities
    print("\nQ1. Training class counts:")
    print(train_data["true_class"].value_counts())
    print("\nPrior probabilities P(C) = N_C / N:")
    print(priors)

    # q2: probabilities before and after smoothing
    print("\nQ2. Conditional probabilities P(X_j = value | C):")
    for feature in FEATURES:
        print(f"\n{feature} - empirical probabilities:")
        print(raw_probs[feature])
        print("Laplace-smoothed probabilities used by the classifier:")
        print(conditional_probs[feature])

    # q3: combine feature probabilities
    print("\nQ3. Assume features are conditionally independent given the class.")
    print("P(x | C) = product_j P(x_j | C).")
    print("score(C) = P(C) * product_j P(x_j | C).")
    print("P(C | x) = score(C) / [score(Human) + score(AY-IH)].")
    # q4: predict one test person
    person = test_data.iloc[0]
    scores = class_scores(person, priors, conditional_probs)
    posteriors = predict_posteriors(person, priors, conditional_probs)
    print("\nQ4. Example test subject:", person["subject_id"])
    print(person[FEATURES])
    print("\nUnnormalized scores:")
    print(scores)
    print("\nPosterior probabilities:")
    print(posteriors)
    print("Predicted class:", posteriors.idxmax())

    # q5: show 20 test predictions
    results = classify_individuals(test_data, priors, conditional_probs)
    examples = results.head(20)
    print("\nQ5. Classification results for 20 test individuals:")
    print("Choose the class with the larger posterior (equal error costs assumed).")
    print(examples.round(4).to_string(index=False))
    print("Correct predictions:", examples["correct"].sum(), "/", len(examples))

    # q6: show each feature's effect
    prior_odds = priors["AY-IH"] / priors["Human"]
    posterior_odds = prior_odds
    evidence_rows = []
    for feature in FEATURES:
        value = person[feature]
        probability_ayih = conditional_probs[feature].loc["AY-IH", value]
        probability_human = conditional_probs[feature].loc["Human", value]
        likelihood_ratio = probability_ayih / probability_human
        posterior_odds *= likelihood_ratio

        if likelihood_ratio > 1:
            supports = "AY-IH"
        elif likelihood_ratio < 1:
            supports = "Human"
        else:
            supports = "Neither"
        evidence_rows.append({
            "feature": feature,
            "observed_value": value,
            "P(value | AY-IH)": probability_ayih,
            "P(value | Human)": probability_human,
            "likelihood_ratio": likelihood_ratio,
            "supports": supports,
        })

    print("\nQ6. Evidence contributions for subject:", person["subject_id"])
    print(pd.DataFrame(evidence_rows).round(4).to_string(index=False))
    print("LR > 1 supports AY-IH; LR < 1 supports Human; LR = 1 is neutral.")
    print("Each LR multiplies the AY-IH/Human odds, not the posterior probability.")
    print(f"Prior odds: {prior_odds:.6f}")
    print(f"Posterior odds = prior odds * product of LRs: {posterior_odds:.6f}")
    print(f"P(AY-IH | x) = odds / (1 + odds): {posterior_odds / (1 + posterior_odds):.6f}")

    # q7: check for zero probabilities
    zero_cells = sum(int((table == 0).sum().sum()) for table in raw_probs.values())
    print("\nQ7. Zero conditional probabilities before smoothing:", zero_cells)
    if zero_cells == 0:
        print("No class-category combination has zero frequency in this training split.")
    print("A zero factor makes that class's entire Naive Bayes score zero,")
    print("even if other features favor that class. If both scores are zero,")
    print("normalization is undefined; it cannot produce a posterior probability.")

    # use made-up counts for the zero example
    toy_counts = pd.DataFrame(
        {"Stable": [4, 0], "Slightly_Variable": [1, 1], "Irregular": [0, 4]},
        index=CLASS_LABELS,
    )
    toy_totals = toy_counts.sum(axis=1)
    toy_priors = toy_totals / toy_totals.sum()
    toy_raw = toy_counts.div(toy_totals, axis=0)
    toy_smoothed = (toy_counts + 1).div(toy_totals + len(toy_counts.columns), axis=0)
    toy_raw_scores = toy_priors * toy_raw["Stable"]
    toy_smooth_scores = toy_priors * toy_smoothed["Stable"]
    print("\nHypothetical voice-pattern counts (the real dataset is unchanged):")
    print(toy_counts)
    print("For an individual with Stable voice, using this feature alone:")
    print(pd.DataFrame({
        "P(Stable | C), raw": toy_raw["Stable"],
        "P(Stable | C), smoothed": toy_smoothed["Stable"],
        "P(C | Stable), raw": toy_raw_scores / toy_raw_scores.sum(),
        "P(C | Stable), smoothed": toy_smooth_scores / toy_smooth_scores.sum(),
    }).round(6).to_string())

    # q8: explain add-one smoothing
    print("\nQ8. Laplace smoothing with alpha = 1:")
    print("P(X_j = value | C) = (N_C,j,value + 1) / (N_C + K_j).")
    print("K_j is the number of categories for feature j in the training vocabulary.")
    print("In the example, P(Stable | AY-IH) changes from 0/5 to 1/(5+3).")
    print("The resulting AY-IH posterior changes from 0 to 1/6.")
    if zero_cells == 0:
        print("Smoothing is not needed to fix a zero in the actual split, but we use")
        print("it consistently as a small regularization of all categorical estimates.")
    else:
        print("Smoothing removes the observed zero estimates; we apply it consistently")
        print("to all category counts so that each conditional distribution sums to 1.")
    print("It prevents zero estimates for categories missing within one class,")
    print("provided those categories belong to the model's category vocabulary.")

    # check all test predictions
    actual = results["true_class"]
    predicted = results["predicted_class"]
    accuracy = accuracy_score(actual, predicted)
    baseline_accuracy = (actual == priors.idxmax()).mean()
    matrix = confusion_matrix(actual, predicted, labels=CLASS_LABELS)
    print(f"\nEvaluation on all {len(test_data)} held-out test individuals:")
    print(f"Full test accuracy: {accuracy:.2%}")
    print(f"Majority-class baseline accuracy: {baseline_accuracy:.2%}")
    print("\nConfusion matrix:")
    print(pd.DataFrame(
        matrix,
        index=["Actual Human", "Actual AY-IH"],
        columns=["Predicted Human", "Predicted AY-IH"],
    ))
    print("\nClassification report:")
    print(classification_report(actual, predicted, labels=CLASS_LABELS,
                                digits=4, zero_division=0))
    # explain errors and limits
    print(f"Interpretation: {matrix[0, 1]} Humans were flagged as AY-IH and")
    print(f"{matrix[1, 0]} AY-IH individuals were missed at the chosen decision rule.")
    print("Reliability: this is one held-out split of fictional data. Conditional")
    print("independence may be imperfect, so posterior values are model estimates,")
    print("and high accuracy alone does not establish probability calibration.")
    print("Sentinel decision: use the model to prioritize verification, considering")
    print("both types of error before making a final decision about an individual.")


if __name__ == "__main__":
    main()
