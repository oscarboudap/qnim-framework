"""Parameter-shift circuit optimization with a frozen convex readout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize

from .convex_head import ConvexHead
from .exact_features import exact_features
from .mbrun_circuit import MBRunCircuit


@dataclass
class TrainingResult:
    optimizer: str
    initial_parameters: np.ndarray
    final_parameters: np.ndarray
    best_parameters: np.ndarray
    history: list[dict[str, float | None]]
    gradient_diagnostics: dict[str, float]
    circuit_evaluations: int
    optimizer_options: dict[str, Any]


def parameter_shift_gradient(
    backend: Any,
    built: MBRunCircuit,
    input_rows: np.ndarray,
    labels: np.ndarray,
    parameters: np.ndarray,
    head: ConvexHead,
    *,
    circuit_batch_size: int = 128,
) -> tuple[float, np.ndarray, int]:
    inputs = np.asarray(input_rows, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    theta = np.asarray(parameters, dtype=np.float64)
    n_parameters = len(theta)
    n_samples = len(inputs)
    if labels.shape != (n_samples,):
        raise ValueError("Batch labels do not match input rows")
    if n_samples < 1:
        raise ValueError("Cannot differentiate an empty batch")

    shifted_theta = np.tile(theta, (2 * n_parameters * n_samples, 1))
    shifted_inputs = np.tile(inputs, (2 * n_parameters, 1))
    for parameter_index in range(n_parameters):
        plus_start = (2 * parameter_index) * n_samples
        minus_start = plus_start + n_samples
        shifted_theta[plus_start : plus_start + n_samples, parameter_index] += np.pi / 2
        shifted_theta[minus_start : minus_start + n_samples, parameter_index] -= np.pi / 2

    shifted_features = exact_features(
        backend,
        built,
        shifted_inputs,
        shifted_theta,
        batch_size=circuit_batch_size,
    ).reshape(2 * n_parameters, n_samples, -1)
    jacobian = 0.5 * (shifted_features[0::2] - shifted_features[1::2])
    central = exact_features(
        backend,
        built,
        inputs,
        theta,
        batch_size=circuit_batch_size,
    )
    loss, grad_features = head.loss_gradient_features(central, labels)
    gradient = np.einsum("nf,pnf->p", grad_features, jacobian, optimize=True)
    if not np.isfinite(gradient).all():
        raise FloatingPointError("Parameter-shift gradient is not finite")
    return loss, gradient, 2 * n_parameters * n_samples + n_samples


def _diagnose_gradient_variance(
    backend: Any,
    built: MBRunCircuit,
    X: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    head: ConvexHead,
    circuit_batch_size: int,
) -> tuple[dict[str, float], int]:
    class_count = len(np.unique(y))
    half_per_class = max(1, len(X) // (2 * class_count))
    first, second = [], []
    for class_id in np.unique(y):
        indices = np.flatnonzero(y == class_id)
        first.extend(indices[:half_per_class].tolist())
        second.extend(indices[half_per_class : 2 * half_per_class].tolist())
    first = np.asarray(first, dtype=np.int64)
    second = np.asarray(second, dtype=np.int64)
    _, grad_a, eval_a = parameter_shift_gradient(
        backend, built, X[first], y[first], theta, head,
        circuit_batch_size=circuit_batch_size,
    )
    _, grad_b, eval_b = parameter_shift_gradient(
        backend, built, X[second], y[second], theta, head,
        circuit_batch_size=circuit_batch_size,
    )
    return (
        {
            "gradient_norm_batch_a": float(np.linalg.norm(grad_a)),
            "gradient_norm_batch_b": float(np.linalg.norm(grad_b)),
            "gradient_component_variance": float(
                np.var(np.stack((grad_a, grad_b), axis=0), axis=0, ddof=1).mean()
            ),
            "gradient_cosine_similarity": float(
                np.dot(grad_a, grad_b)
                / max(
                    np.linalg.norm(grad_a) * np.linalg.norm(grad_b),
                    np.finfo(np.float64).tiny,
                )
            ),
        },
        eval_a + eval_b,
    )


def train_profiled(
    backend: Any,
    built: MBRunCircuit,
    train_X: np.ndarray,
    train_y: np.ndarray,
    validation_X: np.ndarray,
    validation_y: np.ndarray,
    head: ConvexHead,
    initial_parameters: np.ndarray,
    *,
    optimizer: str,
    adam_steps: int = 8,
    lbfgs_steps: int = 4,
    batch_size: int = 26,
    learning_rate: float = 0.02,
    seed: int = 42,
    circuit_batch_size: int = 128,
) -> TrainingResult:
    train_X = np.asarray(train_X, dtype=np.float64)
    train_y = np.asarray(train_y, dtype=np.int64)
    validation_X = np.asarray(validation_X, dtype=np.float64)
    validation_y = np.asarray(validation_y, dtype=np.int64)
    initial = np.asarray(initial_parameters, dtype=np.float64).copy()
    if optimizer not in ("adam", "lbfgs"):
        raise ValueError("optimizer must be 'adam' or 'lbfgs'")
    if optimizer == "adam" and (adam_steps < 1 or batch_size < 1):
        raise ValueError("Adam steps and batch size must be positive")
    if optimizer == "lbfgs" and lbfgs_steps < 1:
        raise ValueError("L-BFGS steps must be positive")

    history: list[dict[str, float | None]] = []
    evaluations = 0
    gradient_diagnostics, diag_evaluations = _diagnose_gradient_variance(
        backend, built, train_X, train_y, initial, head, circuit_batch_size
    )
    evaluations += diag_evaluations
    validation_initial_features = exact_features(
        backend, built, validation_X, initial, batch_size=16
    )
    validation_initial_loss, _ = head.loss_gradient_features(
        validation_initial_features, validation_y
    )
    evaluations += len(validation_X)
    history.append(
        {
            "step": 0.0,
            "train_loss": None,
            "validation_loss": validation_initial_loss,
            "parameter_norm": float(np.linalg.norm(initial)),
        }
    )

    best_parameters = initial.copy()
    best_validation_loss = validation_initial_loss
    current = initial.copy()

    if optimizer == "adam":
        rng = np.random.default_rng(seed)
        classes = np.unique(train_y)
        per_class = max(1, batch_size // len(classes))
        class_batches = {
            class_id: np.flatnonzero(train_y == class_id) for class_id in classes
        }
        first_moment = np.zeros_like(current)
        second_moment = np.zeros_like(current)
        update = 0
        for step in range(1, adam_steps + 1):
            batch_parts = [
                rng.choice(rows, min(per_class, len(rows)), replace=False)
                for rows in class_batches.values()
            ]
            batch = np.concatenate(batch_parts)
            batch = batch[rng.permutation(len(batch))]
            train_loss, gradient, used = parameter_shift_gradient(
                backend, built, train_X[batch], train_y[batch], current, head,
                circuit_batch_size=circuit_batch_size,
            )
            evaluations += used
            update += 1
            first_moment = 0.9 * first_moment + 0.1 * gradient
            second_moment = 0.999 * second_moment + 0.001 * np.square(gradient)
            corrected_first = first_moment / (1.0 - 0.9**update)
            corrected_second = second_moment / (1.0 - 0.999**update)
            current -= learning_rate * corrected_first / (
                np.sqrt(corrected_second) + 1e-8
            )
            validation_features = exact_features(
                backend, built, validation_X, current, batch_size=16
            )
            validation_loss, _ = head.loss_gradient_features(
                validation_features, validation_y
            )
            evaluations += len(validation_X)
            history.append(
                {
                    "step": float(step),
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "parameter_norm": float(np.linalg.norm(current)),
                }
            )
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_parameters = current.copy()
    else:
        objective_cache: dict[str, Any] = {}

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal evaluations
            if (
                "parameters" in objective_cache
                and np.array_equal(objective_cache["parameters"], parameters)
            ):
                return objective_cache["loss"], objective_cache["gradient"]
            loss, gradient, used = parameter_shift_gradient(
                backend, built, train_X, train_y, parameters, head,
                circuit_batch_size=circuit_batch_size,
            )
            evaluations += used
            objective_cache.update(
                parameters=parameters.copy(), loss=loss, gradient=gradient
            )
            return loss, gradient

        def callback(parameters: np.ndarray) -> None:
            nonlocal best_parameters, best_validation_loss, evaluations
            validation_features = exact_features(
                backend, built, validation_X, parameters, batch_size=16
            )
            validation_loss, _ = head.loss_gradient_features(
                validation_features, validation_y
            )
            evaluations += len(validation_X)
            train_loss, _ = objective(parameters)
            history.append(
                {
                    "step": float(len(history)),
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "parameter_norm": float(np.linalg.norm(parameters)),
                }
            )
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_parameters = parameters.copy()

        result = minimize(
            objective,
            current,
            method="L-BFGS-B",
            jac=True,
            callback=callback,
            options={"maxiter": lbfgs_steps, "maxfun": lbfgs_steps + 1, "ftol": 1e-9},
        )
        current = np.asarray(result.x, dtype=np.float64)
        if not np.all(np.isfinite(current)):
            raise FloatingPointError("L-BFGS returned non-finite parameters")

    if not np.array_equal(initial, current) and np.array_equal(initial, best_parameters):
        # Preserve the best validation checkpoint, including the initial point.
        best_parameters = initial.copy()
    return TrainingResult(
        optimizer=optimizer,
        initial_parameters=initial,
        final_parameters=current,
        best_parameters=best_parameters,
        history=history,
        gradient_diagnostics=gradient_diagnostics,
        circuit_evaluations=evaluations,
        optimizer_options={
            "adam_steps": adam_steps if optimizer == "adam" else None,
            "lbfgs_steps": lbfgs_steps if optimizer == "lbfgs" else None,
            "batch_size": batch_size if optimizer == "adam" else len(train_y),
            "learning_rate": learning_rate if optimizer == "adam" else None,
            "l2_C": head.regularization_C,
            "parameter_shift": True,
            "validation_checkpoint_selection": True,
        },
    )
