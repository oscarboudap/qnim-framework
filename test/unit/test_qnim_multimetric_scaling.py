import numpy as np

from scripts.analyze_qnim_multimetric_scaling import _classification_metrics


def test_classification_metrics_report_perfect_multiclass_predictions():
    labels = np.repeat(np.arange(13), 2)
    probabilities = np.eye(13)[labels]

    metrics, per_class = _classification_metrics(labels, probabilities)

    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["matthews_correlation_coefficient"] == 1.0
    assert metrics["cohen_kappa"] == 1.0
    assert metrics["roc_auc_ovr_macro"] == 1.0
    assert metrics["pr_auc_macro"] == 1.0
    assert np.all(per_class["specificity"] == 1.0)
    assert np.all(per_class["true_negative"] == 24)


def test_class_metrics_keep_specificity_when_a_class_is_never_predicted():
    labels = np.repeat(np.arange(13), 2)
    probabilities = np.tile(
        np.asarray([0.9] + [0.1 / 12] * 12), (labels.size, 1)
    )

    metrics, per_class = _classification_metrics(labels, probabilities)

    assert metrics["accuracy"] == 1 / 13
    assert per_class["precision"][1] == 0.0
    assert per_class["recall"][1] == 0.0
    assert per_class["specificity"][1] == 1.0
    assert per_class["true_negative"][1] == 24
