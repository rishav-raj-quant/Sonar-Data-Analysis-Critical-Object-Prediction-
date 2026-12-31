#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unit tests for the sonar-analysis helper functions."""

import numpy as np
import pandas as pd
import pytest

from sonar_analysis import (
    evaluate_model,
    load_sonar_data,
    predict_object,
    prepare_data,
    train_model,
)


def test_load_data_success(monkeypatch):
    mock_data = pd.DataFrame({0: [0.02, 0.03], 1: [0.04, 0.05], 60: ["R", "M"]})
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: mock_data)

    result = load_sonar_data("sample.csv", header=None)

    assert result is not None
    assert result.shape == (2, 3)


def test_load_data_missing_file(monkeypatch):
    def raise_missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(pd, "read_csv", raise_missing)
    assert load_sonar_data("missing.csv", header=None) is None


@pytest.fixture
def sample_data():
    rng = np.random.default_rng(42)
    data = pd.DataFrame(rng.random((100, 61)))
    data[60] = ["R" if i % 2 == 0 else "M" for i in range(100)]
    return data


def test_prepare_data_split_and_stratification(sample_data):
    X_train, X_test, y_train, y_test = prepare_data(
        sample_data, target_column=60, test_size=0.2, random_state=42
    )

    assert X_train.shape == (80, 60)
    assert X_test.shape == (20, 60)
    assert 60 not in X_train.columns
    assert set(y_train) == {"R", "M"}
    assert set(y_test) == {"R", "M"}
    assert set(X_train.index).isdisjoint(set(X_test.index))


def test_train_and_evaluate_model(sample_data):
    X_train, X_test, y_train, y_test = prepare_data(
        sample_data, target_column=60, test_size=0.2, random_state=42
    )
    model = train_model(X_train, y_train)

    train_accuracy, test_accuracy = evaluate_model(
        model, X_train, y_train, X_test, y_test
    )

    assert 0.0 <= train_accuracy <= 1.0
    assert 0.0 <= test_accuracy <= 1.0


def test_predict_object_accepts_list_and_tuple(sample_data):
    X_train, X_test, y_train, y_test = prepare_data(
        sample_data, target_column=60, test_size=0.2, random_state=42
    )
    model = train_model(X_train, y_train)

    assert predict_object(model, tuple(np.random.default_rng(1).random(60))) in {"Rock", "Mine"}
    assert predict_object(model, list(np.random.default_rng(2).random(60))) in {"Rock", "Mine"}
