"""Fail-closed feature-task admission for unmeasured Gradient Boosting fit peaks."""


def gradient_feature_fit_cap(pending_by_feature, config):
    """One active task when a queue can run classical GB, otherwise no new cap.

    Existing matrix estimates do not include the tree splitter, gradients, raw
    predictions, or retained models. No new concurrency is authorized here.
    Stacking may contain GB even when no independent GB task is pending.
    """
    settings = config.get('stacking', {})
    if settings.get('gradient_boosting_performance', {}).get('serialize_feature_workers_for_gb', True) is False:
        return None  # Explicit legacy operational fallback, not a validated speed mode.
    enabled = settings.get('enabled_classifiers')
    ensemble_may_use_gb = enabled is None or 'Gradient Boosting' in enabled
    for tasks in pending_by_feature.values():
        for task in tasks:
            name = task.get('classifier_name')
            if name == 'Gradient Boosting' or (name == 'StackingClassifier' and ensemble_may_use_gb):
                return 1
    return None
