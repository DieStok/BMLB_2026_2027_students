"""Use a Keras model as a scikit-learn classifier (BMLB course).

Why this file exists: scikit-learn tools (Pipeline, cross_val_score, GridSearchCV,
RandomizedSearchCV) only accept objects with scikit-learn's methods: fit, predict,
predict_proba, get_params and set_params. This small class gives a Keras model
exactly those methods. It replaces the `scikeras` package, which is no longer
maintained and silently breaks with scikit-learn >= 1.6 (e.g. roc_auc scores of nan).

How to use it:

    def build_neural_net(input_shape, n_classes, hidden_units=32, learning_rate=1e-3):
        model = keras.Sequential([
            keras.Input(shape=input_shape),
            keras.layers.Dense(hidden_units, activation="relu"),
            keras.layers.Dense(n_classes, activation="softmax"),
        ])
        model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    clf = KerasClassifier(build_fn=build_neural_net, epochs=10, batch_size=32, random_state=42)
    search = GridSearchCV(clf, {"hidden_units": [16, 64], "learning_rate": [1e-3, 1e-2]}, cv=3)

Rules for build_fn:
* Its first two arguments are `input_shape` (the shape of one sample, e.g. (20,) or
  (28, 28, 1)) and `n_classes`. The wrapper fills these in from the data.
* Every other argument must have a default value. Each one automatically becomes a
  hyperparameter you can tune ("hidden_units" above, or "model__hidden_units" when
  the classifier is the step called "model" in a Pipeline).
* It returns a compiled model whose last layer is Dense(n_classes, activation="softmax")
  with loss="sparse_categorical_crossentropy". (A single sigmoid output unit with
  loss="binary_crossentropy" also works for two classes.)

Set os.environ["KERAS_BACKEND"] = "torch" before keras is imported anywhere.
Note: random_state=42 makes runs repeatable by re-seeding the GLOBAL random number
generators of Python, NumPy and torch at the start of every fit.
"""

import inspect

import keras
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data


# ClassifierMixin must come BEFORE BaseEstimator: that is how scikit-learn knows this is a
# classifier (stratified CV folds, roc_auc via predict_proba). scikeras got this order wrong.
class KerasClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, build_fn=None, epochs=10, batch_size=32, validation_split=0.0,
                 callbacks=None, verbose=0, random_state=None, **build_params):
        self.build_fn = build_fn
        self.epochs = epochs
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.callbacks = callbacks
        self.verbose = verbose
        self.random_state = random_state
        clash = set(self._build_fn_defaults()) & {"build_fn", "epochs", "batch_size", "validation_split",
                                                  "callbacks", "verbose", "random_state"}
        if clash:
            raise TypeError(f"rename these build_fn arguments, KerasClassifier already uses the names: {sorted(clash)}")
        unknown = set(build_params) - set(self._build_fn_defaults())
        if unknown:
            raise TypeError(f"build_fn has no argument(s) with a default called {sorted(unknown)}")
        for name, value in {**self._build_fn_defaults(), **build_params}.items():
            setattr(self, name, value)

    def _build_fn_defaults(self):
        """The arguments of build_fn that have a default value: these are the tunable hyperparameters."""
        if self.build_fn is None:
            return {}
        return {p.name: p.default for p in inspect.signature(self.build_fn).parameters.values()
                if p.default is not inspect.Parameter.empty and p.name not in ("input_shape", "n_classes")}

    def get_params(self, deep=True):
        params = super().get_params(deep=False)  # build_fn, epochs, batch_size, ...
        params.update({name: getattr(self, name, default)
                       for name, default in self._build_fn_defaults().items()})
        return params

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype="float32", allow_nd=True)
        check_classification_targets(y)
        self.classes_, y_int = np.unique(y, return_inverse=True)  # any labels -> 0..n_classes-1
        if self.random_state is not None:
            # seeds Python's, NumPy's and torch's global random numbers (initial weights, dropout, shuffling)
            keras.utils.set_random_seed(self.random_state)
        hyperparams = {name: getattr(self, name) for name in self._build_fn_defaults()}
        # a fresh, untrained model on every fit, so CV folds never share weights
        self.model_ = self.build_fn(input_shape=X.shape[1:], n_classes=len(self.classes_), **hyperparams)
        self.history_ = self.model_.fit(
            X, y_int, epochs=self.epochs, batch_size=self.batch_size,
            validation_split=self.validation_split, callbacks=self.callbacks, verbose=self.verbose,
        ).history  # loss (and val_loss) per epoch, handy for plotting learning curves
        return self

    def predict_proba(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, dtype="float32", allow_nd=True, reset=False)
        proba = np.asarray(self.model_.predict(X, verbose=0))
        if proba.shape[1] == 1:  # single sigmoid unit: P(class 1) -> [P(class 0), P(class 1)]
            proba = np.hstack([1 - proba, proba])
        if proba.shape[1] != len(self.classes_):
            raise ValueError(f"the model outputs {proba.shape[1]} probabilities but y has {len(self.classes_)} classes: "
                             "end build_fn with Dense(n_classes, activation='softmax')")
        return proba

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.non_deterministic = True  # neural network training is random
        return tags
