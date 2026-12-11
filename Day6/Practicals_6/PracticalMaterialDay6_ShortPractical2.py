# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["ipython==9.16.1", "ipywidgets==8.1.8", "keras==3.15.1", "marimo==0.23.16", "matplotlib==3.10.0", "numpy==2.3.5", "pandas==2.3.3", "scikit-learn==1.9.0", "seaborn==0.13.2"]
# ///

import marimo

__generated_with = "0.23.16"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Morning practical 2 day 6

    Here you'll be burying the traumatic experience of training your own neural networks by doing it _much_ more easily using Keras. We'll work on the same MNIST dataset as before. First run the two code cells below.
    """)
    return


@app.cell
def _():
    #run this cell to set things up
    import ipywidgets as widgets, numpy as np, pandas as pd
    from numpy.random import default_rng
    # '%matplotlib notebook' command supported automatically in marimo
    import matplotlib.pyplot as plt
    import math
    import seaborn as sns
    from IPython.display import display, Markdown
    import sklearn
    from sklearn.datasets import make_blobs, make_classification
    import itertools
    ##IF YOU HAVE TENSORFLOW
    #import tensorflow as tf
    #from tensorflow import keras
    ##I don't know why, but for some people these 2 extra imports are necessary for Keras to work
    #from tensorflow.keras.models import Sequential
    #from tensorflow.keras.layers import Dense,Dropout,Activation, Flatten, Conv2D, MaxPooling2D
    # make it so you can use exactly the code from the tutorial
    #from tensorflow.keras import layers

    import os
    os.environ["KERAS_BACKEND"] = "torch"
    import keras
    from keras import layers
    from keras.models import Sequential
    from keras.layers import Dense,Dropout,Activation, Flatten, Conv2D, MaxPooling2D

    # marimo port: pre-wire the full teaching name set (incl. `layers`) so the
    # answer cells can use every name the tutorial exercises need without
    # students having to edit this return statement. Unused returns are inert.
    return Dense, Dropout, Flatten, Sequential, keras, layers, np, os, pd, plt, Activation, Conv2D, MaxPooling2D, default_rng, math, sns, sklearn, display, Markdown, make_blobs, make_classification, itertools, widgets


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Note beforehand (2024):
    I asked you to install Keras with the PyTorch backend, but the wrapper for Keras seems to require TensorFlow. We'll see how it goes. Worst-case scenario you need a separate environment with tensorflow (see installation instructions here: https://docs.anaconda.com/free/working-with-conda/applications/tensorflow/ )

    ## Getting a grip on the Keras functional API

    We want to remake our fully-connected neural network that we made last week in Keras as a first step. So, let's make sure you understand the Keras functional API. To do so, follow along with [this link](https://keras.io/guides/functional_api/) up to and until Training, evaluation, and inference.

    **NOTE: TO BE ABLE TO SHOW THE DIAGRAM, YOU NEED TO RUN `conda install pydot` IN CONDA (IN YOUR COURSE ENVIRONMENT)**
    """)
    return


@app.cell
def _():
    #optional:
    #!conda install pydot

    # your code from following along here. Or if you want it spread over cells, add new ones with esc+b
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Remaking our model from last week

    You now basically have all the ingredients to remake your model. In fact, you already made a larger model above. Now, try to do the same thing for the neural network architecture that we used last week, which looked like this:
    ![NeuralNetworkImage](NeuralNetwork.PNG)
    We will use one Hidden Layer with 25 units, and one output layer with 10 units. Use the sigmoid activation that we've used before. See [here](https://keras.io/api/layers/activations/) if you are lost on how to use the sigmoid.
    """)
    return


@app.cell
def _(mo):
    import pathlib

    # marimo port: render the NeuralNetwork figure via mo.image (markdown image
    # syntax keeps a relative src that marimo does not rewrite)
    return mo.image(str(pathlib.Path(__file__).parent / "NeuralNetwork.PNG"))



@app.cell
def _():
    # your answer here
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you should see

    For one layer and about 80 neurons less you lose 5 percentage points of accuracy. Our simple network is still not too bad.

    ## Using the softmax function and ReLUs

    Until now, we've been allowing the outputs of our network to sum up to more than one. That's fine for predictions, since we just pick the node with the highest activation and take that as our predicted class. Still, it might be nice, at least for interpretability, if we compress the sum of all these outputs to 1. Then we can interpret each output as a probability of being that class.

    What's more, sigmoid neurons have some problems, and Rectified Linear Units (linear, except for negative values which become 0) have been shown to work very well in deep neural networks. Note that they are nonlinear for data < 0, and otherwise linear. That's why they still count as nonlinear activation functions. See [this](https://stats.stackexchange.com/a/510818) or [this](https://www.youtube.com/watch?v=68BZ5f7P94E) for more info (**optional**).

    Over to you: use the same network you just trained, only switch to ReLUs and use a softmax output layer! Also, train for 4 instead of 2 epochs (4 full passes over the training data)
    """)
    return


@app.cell
def _():
    # your answer here
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you see

    If all goes well, you should see you get a slightly better outcome in this way. This is only due to the ReLUs and/or a different initialisation. I ran it 3 times, and got a worse performance once and a better performance twice. Remember, neural networks get random initialisations to break the symmetry that otherwise occurs in the errors of neurons (causing everything to update the exact same way).

    ## Training a convolutional neural network
    Using Keras we are not beholden to simple dense networks. We can quite easily train a convolutional neural network. Let's do that now and see its performance. Go [here](https://keras.io/examples/vision/mnist_convnet/) and follow the instructions. **Make sure you understand what each layer does, so quickly look up Dropout and Flatten to see what they might do!**. For a few different dropout explanations, see [here](https://towardsdatascience.com/5-perspectives-to-why-dropout-works-so-well-1c10617b8028). Note that this tutorial doesn't use the functional API but the `Sequential()` syntax. It leads to the same thing, and it is good for you to see that these two different ways of defining Keras models exist!

    **Beware: training this network for 15 epochs takes quite some time. Reduce it to 8 epochs instead of the 15 in the example for speed**
    """)
    return


@app.cell
def _():
    # your answer here
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you should see

    You should see that there is indeed an accuracy of ~99% on the test set. For fewer epochs it might be more ~98%, but still. _Pretty nifty_ for a few lines of code.

    Do note that, if you were to run this code on real handwritten digits, you still need to solve the problem of segmenting out the digits in an image. Also note that in this dataset all the ones look like | and not so much like 1. So a 1 might register as a 7. The point is that this classifier works fine for the narrow task you gave it, so it will perform nigh-on perfectly on classifying MNIST digits, but add a little noise or a small difference, and there's still a problem. It generalises well to the _specific_ problem of MNIST data, but certainly not _as well_ to the actual problem of digit recognition. It is still just a toy classifier. See [here](https://matteo-a-barbieri.medium.com/why-mnist-is-the-worst-thing-that-has-ever-happened-to-humanity-49fd053f0f66) for more info.

    ## Finally: integrating neural networks with scikit-learn for (nested) cross-validation

    What we _want_ to do is to be able to take a neural network and use the tools you have learned for cross-validation to improve it. Ideally, you'd use a scikit-learn Pipeline with a StandardScaler, and then perhaps a dimension reduction step if necessary, and then a neural network, all with tunable hyperparameters, which could all be tuned at once with the pipeline and GridSearchCV or RandomSearchCV.

    Luckily, this is possible. We just need to do two things:
    1. Make a _function_ that constructs a Keras neural network model, that takes arguments which are parameters we might want to change. Say, the learning rate, size of Hidden Layer 1, and size of Hidden Layer 2.

    This is not too difficult. An example of building such a function and instantiating a model is shown below. Make sure you understand the steps: making a model-building function in Keras, wrapping that function in a call that lets it behave as a scikit-learn classifier, and then hyperparameter tuning as normal (here without nested cross-val for speed).

    **Note: RandomisedSearchCV depends on random numbers, so your outcome will be slightly different.**
    """)
    return


@app.cell
def _(Dense, Dropout, Flatten, Sequential, keras, np, os):
    os.environ["KERAS_BACKEND"] = "torch"
    from sklearn.model_selection import RandomizedSearchCV #rather than trying all combos, try a few random samples
    from bmlb_keras_wrapper import KerasClassifier  # the file bmlb_keras_wrapper.py next to this notebook

    from keras.layers import InputLayer

    # Fixed seed for reproducibility (data subsampling + CV sampling)
    randomNumberMaker = np.random.default_rng(seed=42)

    # Load MNIST
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = (x_train.astype("float32") / 255)[..., None]   # (N, 28, 28, 1)
    x_test  = (x_test.astype("float32")  / 255)[..., None]

    # Subsample
    idx_tr = randomNumberMaker.integers(0, len(x_train), 3000)
    idx_te = randomNumberMaker.integers(0, len(x_test), 200)
    x_train, y_train = x_train[idx_tr], y_train[idx_tr]
    x_test,  y_test  = x_test[idx_te],  y_test[idx_te]


    # --------------------------------------------------------------------
    # build_neural_net: returns a compiled Keras model.
    # Think of this like your "hypothesis function + loss + optimizer"
    # bundled together. KerasClassifier will call this to create a fresh model
    # for each training run/fold during cross-validation.
    #
    # - input_shape, n_classes: filled in by KerasClassifier from the data
    #   (here (28, 28, 1) and 10).
    # - All other arguments need a default value: they are the hyperparameters
    #   you can tune.
    # - Flatten: reshapes 28×28 images -> 784-length vectors (no learning here).
    # - Dense(..., relu): standard fully-connected layers for feature learning.
    # - Dropout: randomly zeroes a fraction of activations at train time
    #   (a simple regularizer; analogous to adding noise to reduce overfitting).
    # - Final Dense(n_classes, softmax): class probabilities (one row of a softmax).
    # - Loss "sparse_categorical_crossentropy": expects integer class labels
    #   (0..9), so we don’t need to one-hot encode y.
    # - Optimizer Adam(lr): gradient-based update rule (adaptive step sizes),
    #   similar in spirit to SGD you coded, but with adaptive moments.
    # --------------------------------------------------------------------
    def build_neural_net(input_shape, n_classes, hiddenLayerOne=784, hiddenLayerTwo=256, learnRate=0.01):
        model = Sequential()
        model.add(InputLayer(shape=input_shape))
        model.add(Flatten())
        model.add(Dense(hiddenLayerOne, activation="relu"))
        model.add(Dropout(0.3))
        model.add(Dense(hiddenLayerTwo, activation="relu"))
        model.add(Dropout(0.3))
        model.add(Dense(n_classes, activation="softmax"))
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learnRate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model


    # --------------------------------------------------------------------
    # Wrap the Keras model so it behaves like a scikit-learn estimator.
    # KerasClassifier (open bmlb_keras_wrapper.py: it is short) gives you:
    # - .fit(X, y), .predict(X), .predict_proba(X), .score(X, y) methods
    # - compatibility with Pipeline / CV / hyperparameter search
    #
    # Training settings (epochs, batch_size, ...) are set here, and the
    # hyperparameters of the build function are set by their name.
    # --------------------------------------------------------------------
    clf = KerasClassifier(
        build_fn=build_neural_net,   # KerasClassifier calls this to build/compile a model
        verbose=0,
        epochs=5,
        batch_size=128,
        random_state=42,             # seeds the network's initial weights
    )


    # --------------------------------------------------------------------
    # Hyperparameter search space.
    # Every name is a parameter of KerasClassifier:
    # - hiddenLayerOne, hiddenLayerTwo, learnRate -> arguments of build_neural_net(...)
    #   (controls architecture/optimizer hyperparameters)
    # - epochs, batch_size -> the training loop
    # (Inside a Pipeline you would add the step name, e.g. "model__learnRate".)
    #
    # We keep this tiny so it runs quickly; in practice you’d explore more.
    # --------------------------------------------------------------------
    param_distributions = {
        "hiddenLayerOne": [5, 10, 50],
        "hiddenLayerTwo": [5, 10, 50],
        "learnRate": [1e-2, 1e-3],
        "epochs": [3, 5],
        "batch_size": [64, 128],
    }


    # --------------------------------------------------------------------
    # RandomizedSearchCV:
    # - Draws random combinations of hyperparameters (n_iter samples)
    # - For each combo, does K-fold CV (here cv=3): splits data into 3 folds,
    #   trains on 2 folds, validates on 1, rotates; averages the scores.
    #   (Because KerasClassifier is a classifier, the folds are stratified.)
    # - scoring="accuracy": uses classifier’s accuracy on the validation folds.
    # - n_jobs=1: train one network at a time (Keras already uses several CPU cores);
    #   random_state fixes the draw of combos.
    #
    # Under the hood, for each CV split, KerasClassifier builds a *fresh* Keras model
    # by calling build_neural_net(...) with the hyperparameters for that run,
    # then trains it with that run's epochs and batch_size.
    # --------------------------------------------------------------------
    search = RandomizedSearchCV(
        estimator=clf,
        param_distributions=param_distributions,
        scoring="accuracy",
        cv=3,
        n_iter=5,
        n_jobs=1,
        random_state=42,
    )


    # --------------------------------------------------------------------
    # Run the search: this triggers multiple model trainings (one per
    # hyperparameter draw × CV fold). Best params are chosen by mean CV score.
    # --------------------------------------------------------------------
    searchResults = search.fit(x_train, y_train)
    print("Best CV score: {:.2f}% with params {}".format(
        searchResults.best_score_ * 100, searchResults.best_params_)
    )


    # --------------------------------------------------------------------
    # Evaluate the best discovered model on the held-out test set.
    # - best_estimator_ is a refit model trained on the full training set
    #   using the best hyperparameters (default refit=True).
    # - .score uses accuracy for classifiers.
    # --------------------------------------------------------------------
    bestModel = searchResults.best_estimator_
    test_acc = bestModel.score(x_test, y_test)
    print("Test accuracy: {:.2f}%".format(test_acc * 100))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What I want you to remember here

    There is of course a lot more nuance and power in Keras, this is just the tip of the iceberg. But the practical skills you need to take from here:
    * You know how to build and train a neural network model using Keras (both Dense and Convolutional models).
    * You know how to wrap a Keras model in a constructor function, and instantiate it as a sklearn model, so that you can use it with sklearn for hyperparameter optimalisation

    ## The end

    With that, the course content is done. All that's left is to apply ML to an example dataset using your understanding of the fundamentals of what's _really_ going on, and the high-level high-powered libraries that you can now command.

    ## Survey
    [Click me, click me. Oh, oh, oh click me!](https://docs.google.com/forms/d/e/1FAIpQLScURtN2iRNJrLGHqYLxOOZ8Fz8xjoqsIcC_lGzfwuukRvZ0Ew/viewform?usp=sf_link) - after Donkey (on the Shrek DVD main menu)
    """)
    return


if __name__ == "__main__":
    app.run()
