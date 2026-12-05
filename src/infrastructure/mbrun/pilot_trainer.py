"""Compute-budget-matched Adam and L-BFGS pilot training."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .convex_head import ConvexHead
from .exact_features import exact_features
from .mbrun_circuit import MBRunCircuit
from .profiled_trainer import parameter_shift_gradient


class _ObjectiveBudgetExceeded(Exception):
    pass


class _ValidationPatienceReached(Exception):
    pass


@dataclass
class PilotTrainingResult:
    optimizer: str
    initial_parameters: np.ndarray
    final_parameters: np.ndarray
    best_parameters: np.ndarray
    initial_train_loss: float
    initial_validation_loss: float
    best_validation_loss: float
    history: list[dict[str, float | None]]
    gradient_norms: list[float]
    batch_indices: list[np.ndarray]
    circuit_evaluations: int
    elapsed_seconds: float
    optimizer_options: dict[str, Any]


def train_pilot_circuit(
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
    seed: int,
    adam_steps: int = 8,
    adam_batch_size: int = 52,
    learning_rate: float = 0.02,
    validation_every: int = 2,
    early_stopping_patience: int = 2,
    lbfgs_steps: int = 3,
    lbfgs_maxfun: int = 4,
    circuit_batch_size: int = 128,
) -> PilotTrainingResult:
    if optimizer not in ("adam", "lbfgs"):
        raise ValueError("optimizer must be 'adam' or 'lbfgs'")
    train_X = np.asarray(train_X, dtype=np.float64)
    train_y = np.asarray(train_y, dtype=np.int64)
    validation_X = np.asarray(validation_X, dtype=np.float64)
    validation_y = np.asarray(validation_y, dtype=np.int64)
    initial = np.asarray(initial_parameters, dtype=np.float64).copy()
    if train_X.ndim != 2 or train_X.shape[1] != built.state_circuit.num_qubits:
        raise ValueError("Training rows do not match the circuit width")
    if train_y.shape != (len(train_X),):
        raise ValueError("Training labels do not match training rows")
    if validation_X.ndim != 2 or validation_X.shape[1] != train_X.shape[1]:
        raise ValueError("Validation rows do not match the circuit width")
    if validation_y.shape != (len(validation_X),) or len(validation_X) == 0:
        raise ValueError("Validation labels do not match validation rows")
    if initial.shape != (len(built.quantum_parameters),):
        raise ValueError("Initial parameters do not match the pilot circuit")
    if min(adam_steps, adam_batch_size, validation_every, early_stopping_patience) < 1:
        raise ValueError("Adam and validation settings must be positive")
    if min(lbfgs_steps, lbfgs_maxfun, circuit_batch_size) < 1:
        raise ValueError("L-BFGS and batch settings must be positive")

    start_time = time.perf_counter()
    evaluations = 0
    history: list[dict[str, float | None]] = []
    gradient_norms: list[float] = []
    batch_indices: list[np.ndarray] = []
    initial_validation_features = exact_features(
        backend, built, validation_X, initial, batch_size=circuit_batch_size
    )
    initial_validation_loss, _ = head.loss_gradient_features(
        initial_validation_features, validation_y
    )
    evaluations += len(validation_X)
    best_parameters = initial.copy()
    best_validation_loss = initial_validation_loss
    initial_train_loss: float | None = None
    history.append(
        {
            "step": 0.0,
            "train_loss": None,
            "validation_loss": initial_validation_loss,
            "gradient_norm": None,
            "parameter_norm": float(np.linalg.norm(initial)),
        }
    )

    if optimizer == "adam":
        rng = np.random.default_rng(seed)
        classes = np.unique(train_y)
        if adam_batch_size % len(classes):
            raise ValueError("Adam batch size must be divisible by class count")
        per_class = adam_batch_size // len(classes)
        class_rows = {
            label: np.flatnonzero(train_y == label) for label in classes
        }
        if any(len(rows) < per_class for rows in class_rows.values()):
            raise ValueError("Adam batch exceeds the available class-balanced data")
        first_moment = np.zeros_like(initial)
        second_moment = np.zeros_like(initial)
        current = initial.copy()
        no_improvement = 0
        update = 0
        for step in range(1, adam_steps + 1):
            batch = np.concatenate(
                [
                    rng.choice(rows, per_class, replace=False)
                    for rows in class_rows.values()
                ]
            )
            batch = batch[rng.permutation(len(batch))]
            batch_indices.append(batch.copy())
            train_loss, gradient, used = parameter_shift_gradient(
                backend,
                built,
                train_X[batch],
                train_y[batch],
                current,
                head,
                circuit_batch_size=circuit_batch_size,
            )
            evaluations += used
            gradient_norm = float(np.linalg.norm(gradient))
            gradient_norms.append(gradient_norm)
            if initial_train_loss is None:
                initial_train_loss = train_loss
            update += 1
            first_moment = 0.9 * first_moment + 0.1 * gradient
            second_moment = 0.999 * second_moment + 0.001 * np.square(gradient)
            corrected_first = first_moment / (1.0 - 0.9**update)
            corrected_second = second_moment / (1.0 - 0.999**update)
            current -= learning_rate * corrected_first / (
                np.sqrt(corrected_second) + 1e-8
            )
            if step % validation_every == 0 or step == adam_steps:
                validation_features = exact_features(
                    backend,
                    built,
                    validation_X,
                    current,
                    batch_size=circuit_batch_size,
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
                        "gradient_norm": gradient_norm,
                        "parameter_norm": float(np.linalg.norm(current)),
                    }
                )
                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    best_parameters = current.copy()
                    no_improvement = 0
                else:
                    no_improvement += 1
                    if no_improvement >= early_stopping_patience:
                        break
        final_parameters = current.copy()
        optimizer_options = {
            "adam_steps_max": adam_steps,
            "adam_batch_size": adam_batch_size,
            "learning_rate": learning_rate,
            "balanced_batch_per_class": per_class,
            "validation_every": validation_every,
            "early_stopping_patience": early_stopping_patience,
            "gradient_variance_probe": False,
        }
    else:
        cache: dict[str, Any] = {}
        objective_evaluations = 0
        last_accepted_parameters = initial.copy()
        no_improvement = 0
        stopped_by_validation = False

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            nonlocal evaluations, initial_train_loss, objective_evaluations
            if "parameters" in cache and np.array_equal(
                cache["parameters"], parameters
            ):
                return cache["loss"], cache["gradient"]
            if objective_evaluations >= lbfgs_maxfun:
                raise _ObjectiveBudgetExceeded
            loss, gradient, used = parameter_shift_gradient(
                backend,
                built,
                train_X,
                train_y,
                parameters,
                head,
                circuit_batch_size=circuit_batch_size,
            )
            evaluations += used
            if initial_train_loss is None:
                initial_train_loss = loss
            objective_evaluations += 1
            batch_indices.append(np.arange(len(train_X), dtype=np.int64))
            cache.update(
                parameters=parameters.copy(),
                loss=loss,
                gradient=gradient,
            )
            return loss, gradient

        def callback(parameters: np.ndarray) -> None:
            nonlocal best_parameters, best_validation_loss, evaluations
            nonlocal last_accepted_parameters, no_improvement
            last_accepted_parameters = parameters.copy()
            validation_features = exact_features(
                backend,
                built,
                validation_X,
                parameters,
                batch_size=circuit_batch_size,
            )
            validation_loss, _ = head.loss_gradient_features(
                validation_features, validation_y
            )
            evaluations += len(validation_X)
            train_loss, gradient = objective(parameters)
            gradient_norm = float(np.linalg.norm(gradient))
            gradient_norms.append(gradient_norm)
            history.append(
                {
                    "step": float(len(history)),
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "gradient_norm": gradient_norm,
                    "parameter_norm": float(np.linalg.norm(parameters)),
                }
            )
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_parameters = parameters.copy()
                no_improvement = 0
            else:
                no_improvement += 1
                if no_improvement >= early_stopping_patience:
                    raise _ValidationPatienceReached

        try:
            result = minimize(
                objective,
                initial,
                method="L-BFGS-B",
                jac=True,
                callback=callback,
                options={
                    "maxiter": lbfgs_steps,
                    "maxfun": lbfgs_maxfun,
                    "ftol": 1e-8,
                },
            )
            final_parameters = np.asarray(result.x, dtype=np.float64)
            termination_message = str(result.message)
        except _ValidationPatienceReached:
            stopped_by_validation = True
            final_parameters = last_accepted_parameters
            termination_message = "selection-validation patience reached"
        except _ObjectiveBudgetExceeded:
            final_parameters = last_accepted_parameters
            termination_message = "strict objective-evaluation budget reached"
        if not np.isfinite(final_parameters).all():
            raise FloatingPointError("L-BFGS returned non-finite parameters")
        if not gradient_norms and "gradient" in cache:
            gradient_norms.append(float(np.linalg.norm(cache["gradient"])))
        optimizer_options = {
            "lbfgs_maxiter": lbfgs_steps,
            "lbfgs_maxfun": lbfgs_maxfun,
            "lbfgs_objective_evaluations": objective_evaluations,
            "full_batch_rows": len(train_X),
            "early_stopping_patience": early_stopping_patience,
            "stopped_by_validation": stopped_by_validation,
            "validation_checkpoint_selection": True,
            "gradient_variance_probe": False,
            "termination_message": termination_message,
        }

    if initial_train_loss is None:
        raise RuntimeError("The optimizer did not evaluate its training loss")
    return PilotTrainingResult(
        optimizer=optimizer,
        initial_parameters=initial,
        final_parameters=final_parameters,
        best_parameters=best_parameters,
        initial_train_loss=float(initial_train_loss),
        initial_validation_loss=float(initial_validation_loss),
        best_validation_loss=float(best_validation_loss),
        history=history,
        gradient_norms=gradient_norms,
        batch_indices=batch_indices,
        circuit_evaluations=evaluations,
        elapsed_seconds=time.perf_counter() - start_time,
        optimizer_options=optimizer_options,
    )
