import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# reuse the categorical model
from task3a import (
    CLASS_LABELS,
    FEATURES as CATEGORICAL_FEATURES,
    classify_individuals as classify_categorical,
    fit_model as fit_categorical_model,
    load_and_split_data as load_categorical_data,
)


# input file
DATA_PATH = Path(__file__).resolve().parent / "Datasets" / "continuous_characteristics.csv"


def load_and_split_data():
    # read data and split 80/20 by class
    data = pd.read_csv(DATA_PATH)
    return train_test_split(
        data, test_size=0.20, random_state=42, stratify=data["true_class"]
    )


def fit_model(train_data):
    """learn priors, means and variances"""
    # leave out ids and labels
    features = train_data.columns.drop(["subject_id", "true_class"]).tolist()
    priors = train_data["true_class"].value_counts(normalize=True)
    grouped = train_data.groupby("true_class")[features]
    # calculate values for each class
    means = grouped.mean()
    variances = grouped.var(ddof=1)
    if variances.isna().any().any() or (variances <= 0).any().any():
        raise ValueError("Each class-feature Normal model needs a positive variance.")
    return priors, means, variances


def normal_pdf(x, mean, variance):
    # calculate the normal density
    coefficient = 1 / math.sqrt(2 * math.pi * variance)
    exponent = -((x - mean) ** 2) / (2 * variance)
    return coefficient * math.exp(exponent)


def class_likelihood(person, class_means, class_variances):
    # multiply all feature densities
    likelihood = 1.0
    for feature in class_means.index:
        likelihood *= normal_pdf(
            person[feature], class_means[feature], class_variances[feature]
        )
    return likelihood


def predict_posteriors(person, priors, means, variances):
    # multiply each likelihood by its prior
    weights = pd.Series({
        class_name: priors[class_name] * class_likelihood(
            person, means.loc[class_name], variances.loc[class_name]
        )
        for class_name in priors.index
    })
    if weights.sum() <= 0:
        raise ValueError("Both numerical likelihoods are zero; use log-likelihoods.")
    # make probabilities add up to one
    return weights / weights.sum()


def classify_individuals(test_data, priors, means, variances, threshold=0.5):
    # predict classes using the threshold
    results = []
    for _, person in test_data.iterrows():
        probabilities = predict_posteriors(person, priors, means, variances)
        predicted_class = "AY-IH" if probabilities["AY-IH"] >= threshold else "Human"
        results.append({
            "subject_id": person["subject_id"],
            "P(Human)": probabilities["Human"],
            "P(AY-IH)": probabilities["AY-IH"],
            "predicted_class": predicted_class,
            "true_class": person["true_class"],
        })
    results = pd.DataFrame(results)
    # check predictions against true labels
    results["correct"] = results["predicted_class"] == results["true_class"]
    return results


def compare_approaches(train_data, test_data, continuous_results):
    # q7: compare both models
    categorical_train, categorical_test = load_categorical_data()
    # check that people and labels match
    for categorical, continuous in [
        (categorical_train, train_data), (categorical_test, test_data)
    ]:
        categorical_labels = categorical.set_index("subject_id")["true_class"].sort_index()
        continuous_labels = continuous.set_index("subject_id")["true_class"].sort_index()
        if not categorical_labels.equals(continuous_labels):
            raise ValueError("The comparison requires matching train/test subjects and labels.")

    # get categorical predictions
    priors, _, conditional_probs = fit_categorical_model(categorical_train)
    categorical_results = classify_categorical(categorical_test, priors, conditional_probs)
    example_ids = continuous_results.head(20)["subject_id"]
    # compare scores and errors
    comparison = {}
    for name, results in [
        ("Categorical", categorical_results), ("Continuous", continuous_results)
    ]:
        report = classification_report(
            results["true_class"], results["predicted_class"],
            labels=CLASS_LABELS, output_dict=True, zero_division=0,
        )
        matrix = confusion_matrix(
            results["true_class"], results["predicted_class"], labels=CLASS_LABELS
        )
        examples = results.set_index("subject_id").loc[example_ids]
        comparison[name] = {
            "Correct among the same 20 examples": int(examples["correct"].sum()),
            "Full test accuracy (%)": 100 * report["accuracy"],
            "AY-IH precision (%)": 100 * report["AY-IH"]["precision"],
            "AY-IH recall (%)": 100 * report["AY-IH"]["recall"],
            "AY-IH F1 (%)": 100 * report["AY-IH"]["f1-score"],
            "Human incorrectly flagged as AY-IH": int(matrix[0, 1]),
            "AY-IH incorrectly classified as Human": int(matrix[1, 0]),
        }

    comparison = pd.DataFrame(comparison)
    print("\nQ7. Categorical versus continuous approaches:")
    print("Both models are evaluated on the same held-out subjects and labels.")
    print(comparison.round(2).to_string())
    print(f"Categorical: {len(CATEGORICAL_FEATURES)} categorical features; estimate")
    print("probability masses from counts with Laplace smoothing.")
    feature_count = len(train_data.columns.drop(["subject_id", "true_class"]))
    print(f"Continuous: {feature_count} numerical features; estimate class-specific")
    print("Normal densities from means and variances, retaining numerical detail.")
    print("Both assume conditional independence. Only the continuous model assumes")
    print("within-class Normality; the categorical model requires category counts.")
    print("The feature sets differ, so the performance gap cannot be attributed")
    print("solely to the classifier type or to discretization of measurements.")

    # compare accuracy and explain the result
    accuracies = comparison.loc["Full test accuracy (%)"]
    difference = abs(accuracies["Continuous"] - accuracies["Categorical"])
    if difference > 0:
        preferred = accuracies.idxmax()
        print(f"{preferred} has {difference:.2f} percentage points higher accuracy on this split.")
        print(f"Sentinel decision: provisionally prefer the {preferred.lower()} model")
        print("for screening prioritization when its required measurements are available,")
        print("while considering both missed AY-IH cases and incorrectly flagged Humans.")
    else:
        print("The models have equal test accuracy; compare the two error types and")
        print("measurement requirements before selecting a screening model.")
    print("Reliability: one test split does not establish general superiority.")
    print("Dependent features or departures from Normality can affect the Gaussian")
    print("posterior estimates. High classification accuracy does not by itself")
    print("show that these probabilities are calibrated; uncertain cases need verification.")
    return comparison


def main():
    # load data and train the model
    train_data, test_data = load_and_split_data()
    priors, means, variances = fit_model(train_data)
    features = means.columns.tolist()
    print("Task 3B - Gaussian Naive Bayes")
    print("Training size:", len(train_data))
    print("Test size:", len(test_data))
    print("Stratified 80/20 split, random_state=42; only training data fit the model.")

    # q1 and q2: show class means and variances
    for question, class_name in [(1, "Human"), (2, "AY-IH")]:
        print(f"\nQ{question}. Feature parameters for {class_name}:")
        print(pd.DataFrame({
            "mean": means.loc[class_name],
            "sample_variance": variances.loc[class_name],
        }))
    print("Mean = sum(x_i)/n; sample variance = sum((x_i - mean)^2)/(n - 1).")
    print("We use the sample variance (ddof=1) to estimate each population variance.")

    # q3: explain the normal density
    print("\nQ3. For every feature j and class C, assume X_j | C ~ Normal(mu_C,j, var_C,j).")
    print("f_j(x | C) = exp(-(x - mu_C,j)^2 / (2*var_C,j)) / sqrt(2*pi*var_C,j).")
    print("Substitute each class-feature pair's estimated mean and variance above.")
    print("These are probability densities, not probabilities at an exact point;")
    print("for a continuous variable P(X = x) = 0, and interval probabilities are integrals.")
    # use the learned values for this example
    print("\nExample: reaction time = 250 ms")
    for class_name in CLASS_LABELS:
        density = normal_pdf(
            250, means.loc[class_name, "reaction_time_ms"],
            variances.loc[class_name, "reaction_time_ms"],
        )
        print(f"Density under {class_name}: {density:.10f}")

    # q4: calculate likelihoods for one person
    person = test_data.iloc[0]
    likelihoods = pd.Series({
        class_name: class_likelihood(person, means.loc[class_name], variances.loc[class_name])
        for class_name in priors.index
    })
    # q5: calculate final class probabilities
    weights = priors * likelihoods
    posteriors = predict_posteriors(person, priors, means, variances)
    print("\nQ4. First test subject:", person["subject_id"])
    print(person[features])
    print("Assume conditional independence: f(x | C) = product_j f_j(x_j | C).")
    print("\nClass-conditional likelihoods:")
    print(likelihoods.to_string(float_format=lambda value: f"{value:.8e}"))
    print("\nQ5. Class priors:")
    print(priors)
    print("P(C | x) = P(C)*f(x | C) / sum_k [P(k)*f(x | k)].")
    print("Unnormalized posterior weights:")
    print(weights.to_string(float_format=lambda value: f"{value:.8e}"))
    print("Posterior probabilities:")
    print(posteriors.to_string(float_format=lambda value: f"{value:.8f}"))
    print(f"Sum: {posteriors.sum():.8f}")

    # q6: choose and explain the threshold
    threshold = 0.5
    print(f"\nQ6. Classify as AY-IH when P(AY-IH | x) >= {threshold}.")
    print("No numerical misclassification costs are supplied, so we assume equal")
    print("costs for falsely flagging a Human and missing an AY-IH individual.")
    print("The 0.5 threshold then selects the larger posterior and minimizes")
    print("conditional expected error under the fitted model. Priors already")
    print("account for the class imbalance; the threshold was not tuned on test data.")
    print("If missing AY-IH is more costly, a lower threshold may be justified;")
    print("if falsely flagging a Human is more costly, a higher one may be justified.")
    # show 20 test predictions
    results = classify_individuals(test_data, priors, means, variances, threshold)
    examples = results.head(20)
    print("\nClassification results for 20 test individuals:")
    print(examples.to_string(index=False))
    print("Correct predictions:", examples["correct"].sum(), "/", len(examples))

    # check all test predictions
    actual = results["true_class"]
    predicted = results["predicted_class"]
    matrix = confusion_matrix(actual, predicted, labels=CLASS_LABELS)
    print(f"\nEvaluation on all {len(test_data)} held-out test individuals:")
    print(f"Full test accuracy: {accuracy_score(actual, predicted):.2%}")
    print(f"Majority-class baseline accuracy: {(actual == priors.idxmax()).mean():.2%}")
    print("\nConfusion matrix:")
    print(pd.DataFrame(
        matrix,
        index=["Actual Human", "Actual AY-IH"],
        columns=["Predicted Human", "Predicted AY-IH"],
    ))
    print("\nClassification report:")
    print(classification_report(actual, predicted, labels=CLASS_LABELS,
                                digits=4, zero_division=0))
    compare_approaches(train_data, test_data, results)


if __name__ == "__main__":
    main()
