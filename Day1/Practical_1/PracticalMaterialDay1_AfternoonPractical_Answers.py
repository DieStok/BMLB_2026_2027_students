# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["ipython==9.16.1", "ipywidgets==8.1.8", "marimo==0.23.16", "matplotlib==3.10.0", "numpy==2.3.5", "pandas==2.3.3", "pandas-plink==2.2.9", "scikit-learn==1.9.0", "scipy==1.16.3", "seaborn==0.13.2", "xarray==2026.7.0"]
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
    # **Afternoon practical day 1** <br>
    Welcome to the afternoon practical. Here, you're going to write a function to use cross-validation rather than training on all data. After that, you'll implement multivariate linear regression with linear algebra using numpy. Finally, you'll run it on a small dataset of SNPs, thereby performing an elementary GWAS analysis.
    """)
    return


@app.cell
def _():
    # run this cell to set things up
    import ipywidgets as widgets, numpy as np, pandas as pd
    import matplotlib.pyplot as plt
    from mpl_toolkits import mplot3d
    import seaborn as sns
    from IPython.display import display, Markdown
    from sklearn.decomposition import PCA
    import scipy
    import random as rand
    from pathlib import Path

    # '%matplotlib widget' command supported automatically in marimo
    import crossValFunction

    return crossValFunction, np, pd, plt, rand, scipy, Path


@app.cell
def _(np, Path):
    def _univariateHypothesis(x, thetas):
        predict = thetas[0] + thetas[1] * x
        return predict

    def multiHypothesis(x, thetas, printit=False):
        one_to_add = np.array([1])
        if printit:
            print(x)
            print(one_to_add)
            print(x.shape)
            print(one_to_add.shape)
        x = np.concatenate((one_to_add, x))
        if printit:
            print(x)
        if not len(x) == len(thetas):
            print('Error, x and theta should have equal length!')
            return
        prediction = sum([curr_x * curr_theta for curr_x, curr_theta in zip(x, thetas)])
        if printit:
            print(x)
            print(thetas)
        prediction = np.sum(x * thetas)
        return prediction

    def MyMSE(x, y, thetas):
        totalSumSquares = 0
        for index, val in enumerate(x):
            prediction = multiHypothesis(val, thetas)
            squareError = (prediction - y[index]) ** 2
            totalSumSquares = totalSumSquares + squareError
        meanSquaredError = totalSumSquares / len(x)
        return meanSquaredError

    def gradientDescent(x, y, thetas, alpha):
        m = len(x)
        total_error_thetas = np.zeros_like(thetas)
        for index, row in enumerate(x):
            hypothesis_outcome = multiHypothesis(row, thetas)
            row_with_one = np.concatenate((np.array([1]), row))
            errors_this_sample = (hypothesis_outcome - y[index]) * row_with_one
            total_error_thetas = total_error_thetas + errors_this_sample
        final_thetas = thetas - alpha / m * total_error_thetas
        return final_thetas

    def makePolynomialFeatures(x, power=2, printit=False):
        _data = []
        for _i in range(1, power + 1):
            _data.append(x ** _i)
        if printit:
            print(_data)
        finalArray = np.vstack(tuple(_data)).T
        if printit:
            print(finalArray)
        return finalArray

    def createNormalisedFeatures(featureArray, mode='range', printit=False):
        if printit:
            print(featureArray)
        featureMeans = np.mean(featureArray, axis=0, keepdims=True)
        if printit:
            print(featureMeans)
        if printit:
            print(featureArray - featureMeans)
        if mode == 'range':
            featureRanges = np.max(featureArray, axis=0, keepdims=True) - np.min(featureArray, axis=0, keepdims=True)
            normalisedFeatures = (featureArray - featureMeans) / featureRanges
            return [normalisedFeatures, featureMeans, featureRanges]
        elif mode == 'SD':
            featureSDs = np.std(featureArray, axis=0, keepdims=True)
            normalisedFeatures = (featureArray - featureMeans) / featureSDs
            return [normalisedFeatures, featureMeans, featureSDs]
    _data = np.loadtxt(Path(__file__).parent / 'sampleDataLinearRegression.csv', delimiter=',')
    _x_data, y_data = (_data[:, 0], _data[:, 1])
    _featuresHP = makePolynomialFeatures(_x_data, power=2)
    normalisedFeaturesHP, _featureMeansHP, _featureRangesHP = createNormalisedFeatures(_featuresHP, mode='range')
    return (
        MyMSE,
        createNormalisedFeatures,
        gradientDescent,
        makePolynomialFeatures,
        multiHypothesis,
        normalisedFeaturesHP,
        y_data,
    )


@app.cell
def _(normalisedFeaturesHP):
    normalisedFeaturesHP
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Using cross-validation
    So far, we've only been fitting on all the data. That's not great for knowing about how we will generalise, as we have discussed, and we don't know whether we might be overfitting. Here, I show you an example of a cross-validated linear regression. I have supplied a function that does cross-validation (cv), and show you the outcome for a 9-fold cross-validation on the sample linear regression data we have been using all along. At the end of the practical, writing your own cross-validation function (i.e. a function that splits data into k folds and returns those) is an _optional_ extra thing to do. Ten folds are often used (10-fold cross-validation), although that's not because it is universally optimal. See here: https://stats.stackexchange.com/a/357749 and here: https://stats.stackexchange.com/a/264721 for more info. It comes down to the bias-variance trade-off that you have heard about. And maybe to the monkey see monkey do-mindset that is rather more pervasive in science than one might like to admit. That is: everybody uses 10-fold cross-validation so we do it too (to be comparable). <br> For now, let's set that discussion aside, and focus on how cross-validation looks for the case where we fit a quadratic equation to linear data (for some arcane reason). You can scan through the code below, but the gist of it is: it splits the data into 9 folds, fits a linear regression (with two features, one quadratic) on training data, then applies it to the test data, and plots how that looks, along with the MSE.
    """)
    return


@app.cell
def _(
    MyMSE,
    createNormalisedFeatures,
    crossValFunction,
    gradientDescent,
    multiHypothesis,
    normalisedFeaturesHP,
    np,
    plt,
    y_data,
):
    normalised_y_data, _, _ = createNormalisedFeatures(y_data[:, np.newaxis])
    shuffledFeatureArray, shuffledLabels, trainSetIndices, testSetIndices = crossValFunction.makeCrossValData(normalisedFeaturesHP, normalised_y_data, 9)
    print('List of training set indices to use: \n')
    print(trainSetIndices)
    print('--------')
    print('List of test set indices to use: \n')
    print(testSetIndices)
    stepsGradDescent = 40
    _alpha = 0.2
    _startThetas = [0, 0, 0]
    thetaValuesDuringDescent = []
    MSEDuringDescent = []
    testMSE = []
    figCrossVal, axsCrossVal = plt.subplots(nrows=3, ncols=3, figsize=(10, 10))
    for _i in range(0, 9):
        trainSubset = shuffledFeatureArray[trainSetIndices[_i], :]
        trainSubsetLabels = shuffledLabels[trainSetIndices[_i]]
        testSubset = shuffledFeatureArray[testSetIndices[_i], :]
        testSubsetLabels = shuffledLabels[testSetIndices[_i]]
        thetaValuesDuringDescent.append([])
        MSEDuringDescent.append([])
        thetasNow = _startThetas.copy()
        for steps in range(0, stepsGradDescent):
            oneStep = gradientDescent(trainSubset, trainSubsetLabels, thetasNow, _alpha)
            thetaValuesDuringDescent[-1].append(oneStep)
            thetasNow = oneStep
            MSEDuringDescent[-1].append(MyMSE(trainSubset, trainSubsetLabels, thetasNow))
        testMSE.append(MyMSE(testSubset, testSubsetLabels, thetasNow))
    counterPlotting = 0
    for plotY in range(0, 3):
        for plotX in range(0, 3):
            axsCrossVal[plotX, plotY].scatter(shuffledFeatureArray[trainSetIndices[counterPlotting], 0], shuffledLabels[trainSetIndices[counterPlotting], -1], color='blue', label='training data')
            axsCrossVal[plotX, plotY].scatter(shuffledFeatureArray[testSetIndices[counterPlotting], 0], shuffledLabels[testSetIndices[counterPlotting], -1], color='red', label='test data')
            axsCrossVal[plotX, plotY].scatter(shuffledFeatureArray[testSetIndices[counterPlotting], 0], [multiHypothesis(x_vals, thetaValuesDuringDescent[counterPlotting][-1]) for x_vals, y_vals in zip(shuffledFeatureArray[testSetIndices[counterPlotting], :], shuffledLabels[testSetIndices[counterPlotting]])], color='green', label='test data predictions')
            xValuesToPlotHere = shuffledFeatureArray[trainSetIndices[counterPlotting], 0]
            fittedValuesToPlotHere = [multiHypothesis(x_vals, thetaValuesDuringDescent[counterPlotting][-1]) for x_vals, y_vals in zip(shuffledFeatureArray[trainSetIndices[counterPlotting], :], shuffledLabels[trainSetIndices[counterPlotting]])]
            zippedTogether = list(zip(xValuesToPlotHere, fittedValuesToPlotHere))
            sortedZipped = sorted(zippedTogether, key=lambda x: x[0])
            unzippedXAndFitted = list(zip(*sortedZipped))
            xValuesToPlotHere = unzippedXAndFitted[0]
            fittedValuesToPlotHere = unzippedXAndFitted[1]
            axsCrossVal[plotX, plotY].plot(xValuesToPlotHere, fittedValuesToPlotHere, color='black', label='fitted line', linestyle='dashed')
            axsCrossVal[plotX, plotY].legend(fontsize='small')
            stringToAdd = 'thetas: ' + str(np.round(thetaValuesDuringDescent[counterPlotting][-1], 2))
            axsCrossVal[plotX, plotY].text(0.95, 0.01, stringToAdd, verticalalignment='bottom', horizontalalignment='right', transform=axsCrossVal[plotX, plotY].transAxes, color='black', fontsize=7)
            stringToAdd = 'MSE on test data: ' + str(np.round(testMSE[counterPlotting], 2))
            axsCrossVal[plotX, plotY].text(0.95, 0.1, stringToAdd, verticalalignment='bottom', horizontalalignment='right', transform=axsCrossVal[plotX, plotY].transAxes, color='black', fontsize=7)
            counterPlotting = counterPlotting + 1
    print('Average test set error: ' + str(np.round(np.mean(testMSE), 2)))
    figCrossVal
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Cross-validated polynomial fitting outcome and real-life complications for cross-validation

    Unsurprisingly, you'll see that the prediction performance is abysmal, and also varies a lot per cross-validation. This is because the polynomial function actually doesn't fit the data as it is linear, and there is extremely little data. Hence, it matters a lot which data points are in the test set and which aren't. The scale makes the MSE seem small, but you'll agree that the fit is not good. <br>
    Still, it's a good illustration of the power of cross-validation: by seperating our data and training on subsets, we can get a better idea of the generalisation performance, i.e. how well our model will perform on real-world data. If we'd have had a good model rather than a toy one, we could now decide to train the final model on **all** training data, and then publish it and put it to use. <br>

    There is a catch: cross-validation in k folds assumes that the data we will be predicting on in the real world will be very much _like_ the data we are training the model on. The assumption is called IID, that data is Independent and Identically Distributed. This is often simply not true. The ML field is having a reckoning with this. See for example [this](https://arxiv.org/abs/2210.07242) or [this](https://openaccess.thecvf.com/content/ICCV2021/html/Hendrycks_The_Many_Faces_of_Robustness_A_Critical_Analysis_of_Out-of-Distribution_ICCV_2021_paper.html), or [here, under A. OBSTACLES TO ACHIEVING SAFETY, ROBUSTNESS, AND RELIABILITY](https://ieeexplore.ieee.org/abstract/document/9783196). As an example superhuman classifiers trained on ImageNet fail completely when you show them images from China, because, say, kitchens in China can look vastly different from what has been learned as a kitchen in datasets biased towards European or American images. That might seem an easy solve: just include images from everywhere. Do note: covering every possibility is hard if not impossible.

    However, consider a hospital setting: you train a classifier on 200 patients' gene expression data to predict whether or not they should have resection of part of their large intestine when they get cancer. This works great, you validate, everything is fine. But shift starts to occur: maybe the gene expression profiling platform changes, the hospital gets a new machine, clinical procedures change, some upstream decision means that the patient population that is screened with your classifier changes, etc. We call this _dataset shift_. It is basically inevitable that you will ask your classifier to work on samples that differ in subtle and not-so-subtle ways from what was seen during training, and that is dangerous. For this reason, more realistic cross-validation procedures are designed, that give a view on generalisation potential under data shift. If you are predicting protein-protein interactions, train on the database containing data up to and until 2018, and then predict on the new data up to 2022. If you are training on gene expression data, leave all expression from a specific study or specific countries or medical centres out, and see how well you generalise on those. There's also ways to monitor whether a sample is very different from all others, but this is a very active field of study.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Linear algebra exercises

    Until now, you've been working with for loops and lists, looping over the theta values and corresponding features, multiplying them, then summing these and thereby obtaining the final predictions. For gradient descent, too, we have been working with iteration. As you've been told in the lectures, the language of machine learning is linear algebra. We're now going to focus on implementing what you've done so far in linear algebra. Before we move on, if you're still a little bit unsure about some of what we've done until now, please watch some of the videos given in the course reader, for example on linear regression, the bias-variance trade-off, or cross-validation.

    Let's get a bit of a feel for working with matrices. To do that, we'll do some pen-and-paper exercises:
    * Go [here](https://www.algebrapracticeproblems.com/matrix-multiplication-product-multiplying-matrices/), read the text and do the first 3 practice problems. You can check your solutions on the site. Be sure to read through the procedures and properties of matrix multiplication so you're sure about your understanding.
    * After that's done, do the 3 problems below: <br> <br> <br>

    1. $\begin{bmatrix} 6 & -2 & 5 \\ 1 & 6 & 2 \\ -3 & 4 & 7 \end{bmatrix} \cdot \begin{bmatrix} -4 \\ 8 \\ 3 \end{bmatrix}$ <br> <br>
    2. $\begin{bmatrix} 2 & -6 & 11 \end{bmatrix} \cdot \begin{bmatrix} -16 \\ -5 \\ 2 \end{bmatrix}$ <br> <br>
    3. $\begin{bmatrix} 2 & -6 & 11 \end{bmatrix} \cdot \begin{bmatrix} 2 \\ -6 \\ 11 \end{bmatrix}$

    <br> <br> <br> <br>

    Note that problem 3 is the same as summing the element-wise squares of the vector entries. In other words: squaring vector elements and summing them is equal to $V^t*V$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Checking your answers with numpy

    Instead of supplying answers for the above, how's about you check it yourself using numpy? Use the following commands:

    * `np.array([[6, 12, 3], [4, 5, 6]])` will result in $\begin{bmatrix} 6 & 12 & 3 \\ 4 & 5 & 6 \end{bmatrix}$
    * `A = np.array([[6, 12, 3], [4, 5, 6]])` <br>`B = np.array([[3, 4], [-2, 8], [8, 9]])` <br> `A @ B` <br>
    will result in $\begin{bmatrix} 6 & 12 & 3 \\ 4 & 5 & 6 \end{bmatrix} \cdot \begin{bmatrix} 3 & 4 \\ -2 & 8 \\ 8 & 9 \end{bmatrix} = \begin{bmatrix} 18 & 147 \\ 50 & 110 \end{bmatrix}$ <br>
    * `A.transpose()` or `A.T` will yield $\begin{bmatrix} 6 & 4 \\ 12 & 5 \\ 3 & 6 \end{bmatrix}$ (useful for the 3rd problem so you don't repeat yourself)

    Check your answers for the three final questions above using these commands in the code cell below.
    """)
    return


@app.cell
def _(np):
    # answers
    # 1.
    A = np.array([[6, -2, 5], [1, 6, 2], [-3, 4, 7]])
    B = np.array([[-4], [8], [3]])
    ans1 = A @ B
    print(f"Answer 1 : \n {ans1} \n")

    # 2.
    C = np.array([2, -6, 11])
    D = np.array([-16, -5, 2])
    ans2 = C @ D
    print(f"Answer 2 : \n {ans2} \n")

    # 3
    ans3 = C.T @ C
    print(f"Answer 3 : \n {ans3} \n")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Rewriting the univariate and multivariate regression function with linear algebra

    In the code cell below, you've been given working examples of the regression hypothesis functions you've been working with. Your job is to make just one function `linAlgRegHypothesis(data, thetas)` that can perform linear regression for any number of features, using linear algebra . To do this, remember the following:
    * You can just prepend 1 to a feature vector to make the multiplication of a theta-vector with those features incredibly straightforward.
    * You don't need to loop: you can just calculate all predicted values at once using matrix-vector multiplication.
    * Use `np.array(normalisedFeaturesHP.loc[:, ["xtoPower1", "xtoPower2"]])` for testing. You'll probably have to use the transpose function.
    * To add a column of ones to a feature matrix, use `np.c_[arrayOfOnes, featureArrayOrMatrix]` They should of course have the same length (number of rows).

    If you have trouble grappling with numpy, read [this](https://numpy.org/doc/stable/user/absolute_beginners.html) and use [the numpy documentation](https://numpy.org/doc/stable/reference/index.html).
    """)
    return


@app.cell
def _(np):
    def _univariateHypothesis(x, thetas):
        predict = thetas[0] + thetas[1] * x
        return predict

    def multiHypothesis_1(x, thetas, printit=False):
        one_to_add = np.array([1])
        if printit:
            print(x)
            print(one_to_add)
        x = np.concatenate((one_to_add, x))
        if not len(x) == len(thetas):
            print('Error, x and theta should have equal length!')
            return
        prediction = sum([curr_x * curr_theta for curr_x, curr_theta in zip(x, thetas)])
        prediction = np.sum(x * thetas)
        return prediction

    def linAlgRegHypothesis(data, thetas):
        if not isinstance(data, np.ndarray):
            data = np.array(data)
        oneFeatToAdd = np.ones(len(data))
        newFeatArray = np.c_[oneFeatToAdd, data]
        predictions = newFeatArray @ thetas
        return predictions

    return linAlgRegHypothesis, multiHypothesis_1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Let's compare the two functions for a given theta vector
    """)
    return


@app.cell
def _(
    createNormalisedFeatures,
    linAlgRegHypothesis,
    makePolynomialFeatures,
    multiHypothesis_1,
    np,
):
    _data = np.loadtxt(Path(__file__).parent / 'sampleDataLinearRegression.csv', delimiter=',')
    _x_data, y_data_1 = (_data[:, 0], _data[:, 1])
    _featuresHP = makePolynomialFeatures(_x_data, power=2)
    normalisedFeaturesHP_1, _featureMeansHP, _featureRangesHP = createNormalisedFeatures(_featuresHP, mode='range')
    thetas = np.array([12, 3, 5])
    oldFuncOutput = np.array([multiHypothesis_1(row, thetas) for row in normalisedFeaturesHP_1])
    newFuncOutput = linAlgRegHypothesis(normalisedFeaturesHP_1, thetas)
    print('Old output: \n')
    print(str(oldFuncOutput) + '\n')
    print('New output: \n')
    print(str(newFuncOutput))
    print(np.isclose(oldFuncOutput, newFuncOutput))
    return normalisedFeaturesHP_1, y_data_1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Making a mean-squared error function and gradient descent with linear algebra

    Now that you've performed this feat for the hypothesis function, let's do the same for the myMSE function and gradient descent. Start with the Mean-Squared error function.

    So:

    * Rewrite the `myMSE` function (call it `linAlgMSE`) to use linear algebra to immediately calculate the MSE for all samples given the current thetas (rather than looping over them). Also make it use the new `linAlgRegHypothesis` function you defined above!
    * Test that it works using the data provided in the cell below (normalisedFeaturesHP, y_data, and thetas). The answer MSE should be ~327.

    Hints:

    * Make sure that the shape of the predictions made with `linAlgRegHypothesis` and of `y` are the same when subtracting. i.e. make them both row-vectors or column-vectors. To make the predictions a column vector, use `np.reshape(predictions, (len(predictions), 1)`.
    """)
    return


@app.cell
def _(
    linAlgRegHypothesis,
    multiHypothesis_1,
    normalisedFeaturesHP_1,
    np,
    y_data_1,
):
    # data to use for testing
    print(normalisedFeaturesHP_1[0:3, :])
    print(y_data_1[0:3])
    thetas_1 = np.array([50, -48, 155])

    def MyMSE_1(x, y, thetas):
    # old function
        totalSumSquares = 0
        for index, val in enumerate(x):
            prediction = multiHypothesis_1(val, thetas)
            squareError = (prediction - y[index]) ** 2
            totalSumSquares = totalSumSquares + squareError
        meanSquaredError = totalSumSquares / len(x)
        return meanSquaredError

    def linAlgMSE(x, y, thetas):
        predictions = linAlgRegHypothesis(x, thetas)
    # your answer here
        if not predictions.shape == (len(predictions), 1):
            predictions = np.reshape(predictions, (len(predictions), 1))
    # answer
        if not y.shape == (len(y), 1):
            y = np.reshape(y, (len(y), 1))
        ySubtractedPred = predictions - y
        meanSquareDifferences = ySubtractedPred.T @ ySubtractedPred * (1 / len(predictions))
        return meanSquareDifferences
    testOutcomeMSE = linAlgMSE(normalisedFeaturesHP_1, y_data_1, thetas_1)
    print(testOutcomeMSE)  # equivalent to y = y[:, np.newaxis]  # print((predictions-y).T @ (predictions-y) * (1/len(predictions)))
    return MyMSE_1, linAlgMSE, thetas_1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Comparison with old myMSE
    Let's compare your outcomes with the old way of doing things. Run the cell below to see the results.
    """)
    return


@app.cell
def _(MyMSE_1, linAlgMSE, normalisedFeaturesHP_1, thetas_1, y_data_1):
    oldMSEResults = MyMSE_1(normalisedFeaturesHP_1, y_data_1, thetas_1)
    newMSEResults = linAlgMSE(normalisedFeaturesHP_1, y_data_1, thetas_1)
    print('Old function result: ')
    print(str(oldMSEResults) + '\n')
    print('New function result: ')
    print(newMSEResults)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Moving on to gradient descent

    Now do the same thing for gradient descent. Below I give you the old gradient descent function and some Numpy arrays to reiterate how they work. Call the function you make  `linAlgGradientDescent`. It should have arguments `(x, y, thetas, alpha)`. You can use [this link](https://medium.com/analytics-vidhya/vectorized-implementation-of-gradient-descent-in-linear-regression-12a10ea37210) if you want to get a bit more insight. The basic things to realise are:

    * If you add 1 as the first feature (as in calculation of the predictions), then the partial derivative for the intercept will automatically just be multiplied by 1.
    * You can calculate the predictions with the new `linAlgRegHypothesis` you made.
    * Watch out that your arrays are the same shape and in the correct column form. To get a column array from a normal (1D) numpy array, use `oneDArray[:, np.newaxis]`. To check array shapes, use `.shape`. If used on a 1D array like `np.array([15, 20, 30]).shape`, it will return `(3,)`. If used on a 2D column vector array like `np.array([[1],[5],[18]]).shape` it will return `(3,1)`. See the example below. You can also use the `.ndim` attribute. If it is 1, it is a 1D array, if 2 a 2D array, etc.
    """)
    return


@app.cell
def _(multiHypothesis_1, np):
    def gradientDescent_1(x, y, thetas, alpha):
        m = len(x)
        total_error_thetas = np.zeros_like(thetas)
        for index, row in enumerate(x):
            hypothesis_outcome = multiHypothesis_1(row, thetas)
            row_with_one = np.concatenate((np.array([1]), row))
            errors_this_sample = (hypothesis_outcome - y[index]) * row_with_one
            total_error_thetas = total_error_thetas + errors_this_sample
        final_thetas = thetas - alpha / m * total_error_thetas
        return final_thetas
    aOneDArray = np.array([15, 20, 30])
    print('1D Array: \n')
    print(aOneDArray)
    print('Its shape attribute: \n')
    print(aOneDArray.shape)
    print('---------')
    print('2D Array (column vector) \n')
    aTwoDArray = np.array([[1], [5], [18]])
    print(aTwoDArray)
    print('Its shape attribute: \n')
    print(aTwoDArray.shape)
    print('\n')
    print('Subtracting 2D array from 1D array results in a matrix: \n')
    print(aOneDArray - aTwoDArray)
    print('\n')
    print('You can transform the 1D array into a 2D one using reshape: \n')
    columnVectorOneDArray = np.reshape(aOneDArray, (len(aOneDArray), 1))
    print(columnVectorOneDArray)
    print(columnVectorOneDArray.shape)
    print('You can also transform a 1D array into a 2D one using np.newaxis: \n')
    print(aOneDArray[:, np.newaxis])
    print('Now you get a simple subtraction to get a new vector: \n')
    print(columnVectorOneDArray - aTwoDArray)
    print('Number of dimensions: ' + str((columnVectorOneDArray - aTwoDArray).ndim))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Make your new function here:
    """)
    return


@app.cell
def _(linAlgRegHypothesis, np):
    # answer
    def linAlgGradientDescent(x, y, thetas, alpha, printit=False):
        """Performs gradient descent using linear algebra. The .ndims and [:, np.newaxis] commands are to make sure that
        you are always operating on column vectors (i.e. 2D arrays). If you are lost on a specific step, uncomment the
        print command(s) you need to see what's going on."""
        m = len(x)
        if printit:
            print(x)
            print(y)
            print(thetas)
            print(alpha)
        if thetas.ndim != 2:
            thetas = thetas[:, np.newaxis]
        preds = linAlgRegHypothesis(x, thetas)
        if printit:
            print(preds)
            print(thetas)
        if preds.shape != (m, 1):
            preds = preds[:, np.newaxis]
        if y.ndim != 2:
            y = y[:, np.newaxis]
        errors = preds - y
        gradientSummation = errors.T @ np.c_[np.ones(len(errors)), x]
        finalGradientSteps = alpha / m * gradientSummation
        if printit:
            print(thetas)
            print(finalGradientSteps)
        _newThetas = thetas - finalGradientSteps.T
        if printit:
            print(_newThetas)
        return _newThetas

    return (linAlgGradientDescent,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Testing your new gradient descent function
    Now let's test your new function. Let's use just the x1 feature (i.e. search for optimal parameters for univariate linear regression on the test data set). Note the use of `np.newaxis` to make sure that selecting just one column of the feature array doesn't result in a 1D array.
    """)
    return


@app.cell
def _(
    linAlgGradientDescent,
    linAlgMSE,
    linAlgRegHypothesis,
    normalisedFeaturesHP_1,
    np,
    plt,
    y_data_1,
):
    singleFeatData = normalisedFeaturesHP_1[:, 0][:, np.newaxis]
    print(f'Features (range-normalised): {singleFeatData}\n')
    trueValues = y_data_1[:, np.newaxis]
    trueValues = (trueValues - np.mean(trueValues)) / np.std(trueValues)
    print(f'True values (range-normalised): {trueValues}\n')
    stepsToTake = 30
    _alpha = 0.9
    _startThetas = np.array([[1], [0]])
    thetasDuringDescent = [_startThetas.copy()]
    JsGradientDescent = [linAlgMSE(singleFeatData, trueValues, np.ravel(thetasDuringDescent[-1].T))]
    for _step in range(0, stepsToTake):
        _currentThetas = thetasDuringDescent[-1]
        _newThetas = linAlgGradientDescent(singleFeatData, trueValues, _currentThetas, _alpha)
        newJ = linAlgMSE(singleFeatData, trueValues, _newThetas)
        thetasDuringDescent.append(_newThetas)
        JsGradientDescent.append(newJ)
    figGradDescent, axGradDescent = plt.subplots(nrows=1, ncols=2, figsize=(9, 5.5))
    colors = ['b', 'g', 'm', 'c', 'orange']
    axGradDescent[0].scatter(singleFeatData, trueValues, marker='x', s=40, color='k')
    axGradDescent[0].set_ylabel('y')
    axGradDescent[0].set_xlabel('x')
    theta0Vals = np.linspace(-5, 5, 200)
    theta1Vals = np.linspace(-5, 5, 200)
    X, Y = np.meshgrid(theta0Vals, theta1Vals)
    JVals = np.zeros(np.shape(X))
    for _i in range(0, len(theta0Vals)):
        for j in range(0, len(theta1Vals)):
            JVals[_i, j] = float(linAlgMSE(singleFeatData, trueValues, np.array([X[_i, j], Y[_i, j]]))[0, 0])
    contours = axGradDescent[1].contour(X, Y, np.round(JVals, 1), levels=10)
    axGradDescent[1].clabel(contours)
    axGradDescent[1].set_xlabel('$\\theta_0$')
    axGradDescent[1].set_ylabel('$\\theta_1$')
    minimum = axGradDescent[1].scatter(X[JVals == np.min(JVals)], Y[JVals == np.min(JVals)], color='blue', label='minimum', marker='x', s=30)
    colors = colors * int(np.ceil(stepsToTake / len(colors)))
    axGradDescent[0].plot(singleFeatData, linAlgRegHypothesis(singleFeatData, _startThetas), color=colors[0], lw=2, linestyle='dashed', label='$\\theta_0 = {:.3f}, \\theta_1 = {:.3f}$'.format(_startThetas[0, 0], _startThetas[1, 0]))
    for j in range(1, stepsToTake):
        axGradDescent[1].annotate('', xy=np.ravel(thetasDuringDescent[j]), xytext=np.ravel(thetasDuringDescent[j - 1]), arrowprops={'arrowstyle': '->', 'color': 'r', 'lw': 1}, va='center', ha='center')
        axGradDescent[0].plot(singleFeatData, linAlgRegHypothesis(singleFeatData, thetasDuringDescent[j]), color=colors[j], lw=1.5, alpha=0.6, linestyle='dashed', label=list(map('$\\theta_0 = {:.3f}, \\theta_1 = {:.3f}$'.format, *thetasDuringDescent[j])))
    pointColors = colors.copy()
    pointColors.insert(0, 'black')
    axGradDescent[1].scatter(*zip(*thetasDuringDescent), c=pointColors[0:len(thetasDuringDescent)], s=40, lw=0)
    axGradDescent[1].set_xlabel('$\\theta_0$')
    axGradDescent[1].set_ylabel('$\\theta_1$')
    axGradDescent[1].set_title('Cost function')
    axGradDescent[0].set_title('Data and fit')
    axbox = axGradDescent[0].get_position()
    figGradDescent
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What I want you to remember here
    * You need to understand the logic behind k-fold cross-validation and why we do it: by subdividing our data into training folds and test folds, we have a number of estimates for how well our classifier will perform on unseen data. In other words: how well it will _generalise_. You don't, in the end, _use_ any of the classifiers you train during cross-validation: your final classifier would be trained on all your training data, and then published or shared with people. This means that your cross-validation estimates are even slightly pessimistic: more training data usually increases performance, and with cross-validation you always train on slightly less data than you have!
    * How matrix-vector and matrix-matrix multiplication works, i.e. how to do it and how to code it with numpy. You should be able to perform some simple linear algebra multiplications by hand.
    * How we use these types of multiplication to streamline and (especially for large datasets) speed up our implementations of ML algorithms, and specifically how you can implement linear regression and gradient descent using it. (Note: I don't expect you to know the exact implementations by heart, but I do want you to know the gist of the multiplications you're doing).
    * That with these humble beginnings, you can already implement (a facsimile of) a GWAS procedure: relating a continuous variable to the nr. of alternative alleles you have at certain SNP locations (this you can try your hand at in the optional part below, or you just believe me). Pretty neat!

    ## The end

    Congratulations, you've mastered linear regression using gradient descent and linear algebra.

    ## Survey
    Did you like this practical? Did you hate it with a burning passion? Fill out [this survey](https://docs.google.com/forms/d/e/1FAIpQLSeJXmTlxMXUyCAndmuWVG4FhdFzNm4DEsy1nwswP7SAhOQwoA/viewform?usp=sf_link) and let us know (yes I became an us just now)!

    ## Start of the optional part

    An earlier course installment made it clear that I was _ever so slightly_ too optimistic about what is achievable in one day while you are being hit with an onslaught of Numpy programming,partial derivatives and linear algebra left and right. So here are optional materials. This means you don't have to do them. Just in case you missed it: you can skip the below optional materials.

    However, what you _cannot_ skip is filling out the survey on what you thought of this practical. It's right up there ^
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # OPTIONAL: Making a function that splits your training data into k folds for cross-validation

    Now it's up to you to make a function `makeCrossValData(x, y, k=10)` that can take our data and create k folds from it for cross-validation.

    So, what we want it to use as input and give as output:
    * It takes in an array with features and with labels.
    * It should return four things total:
    1. It should return two lists of length k. One list (trainSet) contains the row indices for the training data for a certain fold, the other (testSet) contains the row indices of the test data for a certain fold. This means that these lists are lists of lists: `trainSet[0]` should return something like `[3, 9, 14, 15, 20, 34]`, which are all the indices of the training samples to train on for the first cross-validation fold.
    2. It should return the shuffled x and y arrays. <br> <br>
    So, in sum, the return statement should look like `return shuffled_features, shuffled_labels, train_indices, test_indices`, where train_indices and test_indices are lists of length k.

    What we want it to do:
    * It first shuffles the data. You want to shuffle both the features and the labels/true values in the same way. You can use `np.random.permutation()` for this.
    * It then makes k splits of the data. Note: you probably can't split the data exactly equally. Hence, use something like `int(np.floor(m/k))` , where m = # of samples, to determine the size of the equal splits you can make. And/Or use the modulo operator (`%`) to see the remainder after division by k (i.e. `9 % 4` = 1, because 2\*4 = 8, and then 1 is left).
    * Make sure to identify the samples that remain because they can't be divided equally among the folds, and assign them to random folds.

    Hints:
    * This is somewhat difficult, requiring a bit of looping and checking to make sure that you first make proper-sized folds, then adding the remaining samples to random folds, and then outputting a correct list.
    * If you need it: `[item for sublist in listWithSublists for item in sublist]` will take a list that looks like this: `[[25, 12, 3], [18, 33, 21], [1, 13, 5]]` and turn it into `[25, 12, 3, 18, 33, 21, 1, 13, 5]`. This is called a [list comprehension](https://www.datacamp.com/community/tutorials/python-list-comprehension) and is very powerful (but can also be somewhat unclear, and remember that one of the main purposes of code should be to be intelligible to humans that have to read and/or maintain it!).
    """)
    return


@app.cell
def _(np):
    def makeCrossValData(featureArray, y, k=10):
        """function to make splits into training and validation sets.
        Outputs two lists of length k, where each element is the indices of samples to train on for that fold,
        and the indices of samples to test on for that fold, respectively."""
        m = len(featureArray)
        shuffled_indices = np.random.permutation(m)
        shuffled_features = featureArray[shuffled_indices, :]
        shuffled_labels = y[shuffled_indices]
        dataPerSplit = int(np.floor(m / k))
        dataPartitions = []
        counter = 0
        for _i in range(0, k):
            dataPartitions.append(list(range(counter, counter + dataPerSplit)))
            counter = counter + dataPerSplit
        samplesEquallySplit = k * dataPerSplit
        if not samplesEquallySplit == m:
            toDivide = m - samplesEquallySplit
            for extraSampleIndex in range(counter, counter + toDivide):
                currentSubsetSizes = np.array([len(subset) for subset in dataPartitions])
                assignTo = np.random.choice(np.where(currentSubsetSizes == np.min(currentSubsetSizes))[0])
                dataPartitions[assignTo].append(extraSampleIndex)
        testSet = []
        trainSet = []
        for validationSetIndex in range(0, k):
            testSet.append(dataPartitions[validationSetIndex])
            trainSet.append(dataPartitions.copy())
            trainSet[validationSetIndex].pop(validationSetIndex)
            trainSet[validationSetIndex] = [item for sublist in trainSet[validationSetIndex] for item in sublist]
        return (shuffled_features, shuffled_labels, trainSet, testSet)

    return (makeCrossValData,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## OPTIONAL: moving on to a GWAS(-like) analysis

    Hopefully, it's a success! If not, be sure to check the shape of your arrays with `.shape` and `.ndim`, and try to figure out what inputs are going awry. <br> <br> <br> Now let's move on to some (very limited) GWAS analysis, based on data from [here](https://github.com/MareesAT/GWA_tutorial/). Below, we load in some example data and explore it. Before this can be done, do the following:

    * Open an Anaconda prompt, activate the environment you use for the course (if using), and type `conda install -c conda-forge pandas-plink`
    * You should have done this already in the pre-course setup but it's understandable if you missed it!
    """)
    return


@app.cell
def _(Path):
    from pandas_plink import read_plink1_bin  # if missing: re-run `uv sync` (added to the course deps)

    euroGWASData = read_plink1_bin(
        str(Path(__file__).parent / "HapMap_3_r3_1.bed"),
        str(Path(__file__).parent / "HapMap_3_r3_1.bim"),
        str(Path(__file__).parent / "HapMap_3_r3_1.fam"),
        verbose=True,
    )
    print(euroGWASData)
    print(euroGWASData.sel(sample="NA06989"))
    print(euroGWASData.sel(sample="NA06989").values)
    return (euroGWASData,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Questions about the GWAS dataset
    The print-out of this data is rather complicated. That's because it is a read-in of binary datafiles in PLINK format, a command-line programme that is often used for GWAS analysis. The data is saved in an xarray, which is a specialised datatype that we won't go into here. Note that the rows have samples, and the columns contain features (here: 0, 1 or 2 for a certain SNP). Do the following:

    * Go [here](https://pandas-plink.readthedocs.io/en/latest/usage.html) and read the entry under Genotype (ignore the Kinship matrix part). After that, read [this](https://pandas-plink.readthedocs.io/en/latest/api/pandas_plink.read_plink1_bin.html)

    Answer these questions:

    1. How many SNPs are in this data?
    2. How many SNPs are on chromosome 11?
    3. How many male genomes are in this dataset? (see [this](https://www.cog-genomics.org/plink/1.9/formats#fam))
    4. How many genomes lack gender annotation?
    """)
    return


@app.cell
def _(euroGWASData):
    # answer
    # 1. 1457897
    print(len(euroGWASData.sel(sample="NA06989").values))
    # 2. 72993
    chromElevenData = euroGWASData.where(euroGWASData.chrom == "11", drop=True)
    print(chromElevenData.shape[1])
    # 3. 80/165
    maleNumber = euroGWASData.where(euroGWASData.gender == "1", drop=True).shape
    print("Number of males: " + str(maleNumber[0]))
    # 4. None
    genderLess = euroGWASData.where(euroGWASData.gender == "0", drop=True).shape
    print("No gender known: " + str(genderLess[0]))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # SNP analysis on chromosome eleven subset.
    Let's continue with only SNPs on chromosome eleven, and 'only' 200 SNPs there. That's still plenty of data. As you've been told, a GWAS simply trains a linear model on the #of alles you have for a certain SNP: if A is normal at a location and you have 2* A, you have 0. If you have a T in 1 copy of that gene, you have 1. If you are homozygously different from A (2 Ts), you have a 2. In contrast to more complex algorithms, SNPs are supposed to have additive effects: we simply tally the effect of one SNP on having the outcome measure with all others, and the total would be the expected effect of your genetic make-up on some outcome like BMI. Within SNPs, too, we generally assume an additive model: that having 2 alternative alleles at a SNP location has twice the effect of having 1. In reality, of course, there can be epistasis, or one allele could do nothing but having 2 mutations has a very large effect (All this is simplifying the field of GWAS, of course, there's a _lot_ of nuance we're leaving out for the purpose of brevity).

    The cell immediately below makes sure that there is a simulated quantitative outcome measure (BMI), and that a few SNPs on chromosome eleven influence this trait. You can just run it and move on to the next cell to run linear regressions on those SNPs using your own functions. Below are the well-known Manhattan plots of GWAS, which require p-values for the associations in the linear regressions. We haven't talked about how to get those.
    ![Manhattan plots](ManhattanPlot.jpg)

    It's outside of the scope here to go all-in on explaining this, but you can calculate the standard error of a regression slope. The formula for it is: $$\sqrt{\frac{1}{m-2} \cdot \frac{\sum_{i=1}^m(y_i-\hat{y}_i)^2}{\sum_{i=1}^m(x_i - x_{mean})^2}}$$
    Here, $m$ is the number of samples, the top calculates sum of square errors, and the bottom calculates the sum of squares of the features (since we mean-center our features the mean should be 0). The upshot is that this formula calculates how much, on average, the real values differ from the predicted values. For further info, see [this StatQuest video](https://www.youtube.com/watch?v=XNgt7F6FqDU) and [this web page](https://www.statology.org/standard-error-regression/).

    With this formula in hand, we can calculate a t-statistic, and with a t-statistic, we can perform significance testing, i.e. we can say what the chance is that a result this strong or stronger could have occured just by chance (Although of course significance testing and/or hypothesis testing has received a lot of flak, and rightly so, see: [1](https://arbital.com/p/likelihoods_not_pvalues/?l=4xx), [2](https://arbital.com/p/likelihoods_not_pvalues/), and [3](https://sci-hub.se/https://doi.org/10.17763/haer.48.3.t490261645281841). For a zealous account, see [4](https://sci-hub.se/https://doi.org/10.5153%2Fsro.3857)). Still, that discussion is not the focus here. Calculating the t-statistic is extremely simple: it's just $t = \frac{\theta_1}{SE(\theta_1)}$

    Intuitively, you can understand that the right plot below has lower standard error, so we are more sure of our estimated slope of the regression line than we are on the left, where it feels like the slope might be very different if we had more samples. We can codify this with a p-value, as is done in GWAS (although see the above _strong condemnations_ of p-values).
    ![plotSERegression](ExampleSERegression.PNG)

    I supply functions to calculate the p-value from the linear regressions you fit, then we'll look at the 20 lowest p-values.

    That was a lot of text. Summary:
    * Run the cell below. It results in data that has 200 SNP positions on chromosome 11, of which 20 have an effect on BMI.
    * Move on to the cell below that to get to work doing the linear regressions you need to do
    * Use the supplied functions to calculate the p-value for the slope of each regression.
    """)
    return


@app.cell(hide_code=True)
def _(mo, Path):
    mo.image(Path(__file__).parent / "ManhattanPlot.JPG", width=500)
    return


@app.cell(hide_code=True)
def _(mo, Path):
    mo.image(Path(__file__).parent / "ExampleSERegression.png", width=500)
    return


@app.cell
def _(euroGWASData, np, rand):
    import random
    random.seed(42)
    gwasRng = np.random.default_rng(42)
    downsizedData = euroGWASData.where(euroGWASData.chrom == '11', drop=True)
    downsizedData = downsizedData[:, rand.sample(range(0, downsizedData.shape[1]), 200)]
    columnsWithoutVariation = np.all(downsizedData.values == downsizedData.values[0, :], axis=0)
    downsizedData = downsizedData[:, np.invert(columnsWithoutVariation)]
    SNPsForSignal = np.array(rand.sample(range(0, downsizedData.shape[1]), 20))
    newArray = np.zeros(len(downsizedData.trait))
    downsizedDataNew = downsizedData.drop_vars('trait')
    newArray = gwasRng.normal(22.5, 1, len(newArray))
    downsizedDataNew['BMI'] = ('sample', newArray)
    protectiveSNPs = np.array(rand.sample(list(SNPsForSignal), 5))
    diseaseSNPs = np.array([_i for _i in SNPsForSignal if _i not in protectiveSNPs])
    protectiveEffect = 3
    for protSNPCoord in protectiveSNPs:
        twoAlleles = np.where(downsizedDataNew[:, protSNPCoord].values == 2.0)
        oneAllele = np.where(downsizedDataNew[:, protSNPCoord].values == 1.0)
        noMuts = np.where(downsizedDataNew[:, protSNPCoord].values == 0.0)
        newArray[twoAlleles] = newArray[twoAlleles] - gwasRng.normal(protectiveEffect, 0.1, len(twoAlleles))
        newArray[oneAllele] = newArray[oneAllele] - gwasRng.normal(protectiveEffect / 2, 0.1, len(oneAllele))
    obesityEffect = 3.87
    for disSNPCoord in diseaseSNPs:
        twoAlleles = np.where(downsizedDataNew[:, disSNPCoord].values == 2.0)
        oneAllele = np.where(downsizedDataNew[:, disSNPCoord].values == 1.0)
        noMuts = np.where(downsizedDataNew[:, disSNPCoord].values == 0.0)
        newArray[twoAlleles] = newArray[twoAlleles] + gwasRng.normal(obesityEffect, 0.1, len(twoAlleles))
        newArray[oneAllele] = newArray[oneAllele] + gwasRng.normal(obesityEffect / 2, 0.1, len(oneAllele))
    downsizedData['BMI'] = ('sample', newArray)
    return SNPsForSignal, downsizedData, newArray


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Doing your analysis
    Okay, the data is all set up. There is just one thing: there are missing data in this GWAS dataset: SNPs that were not measured for certain people. For now, we'll just replace these NaNs with 0, assuming they are the most common genotype. In fact, there's two things: the second one is that there are SNPs where every person in the dataset has either 0, 1, or 2: we can't say anything there. I've prefiltered those columns out for you in the code cell above. Now to run the linear regressions as used in GWAS:
    * Loop over the columns of the `downsizedData`. Each column contains data for a single SNP. To get at this data, use `downsizedData[:, columnNr].values`
    * This SNP data is your feature. Run linear regression on this feature, using the BMI as the outcome. Don't forget to add the intercept feature which is just an array of ones (or alternatively, this might be incorporated into your linAlgGradientDescent function already).
    * To run linear regression:
        * Make sure you normalise the feature and the BMI.
        * Initialise thetas (done for you).
        * Run gradient descent for a number of steps (nSteps = 20 below)
        * Save the resulting theta values in a list or array, so that you get, per SNP in the data, the two thetas.

    After this is done, we'll worry about calculating the p-values.
    """)
    return


@app.cell
def _(
    createNormalisedFeatures,
    downsizedData,
    linAlgGradientDescent,
    newArray,
    np,
):
    # set-up. Set mean BMI as start value for intercept.
    _startThetas = np.array([[np.mean(newArray)], [0]])
    nSteps = 20
    outcome = downsizedData['BMI'].values
    # Normalise the outcome measure!
    _alpha = 0.3
    listThetasForEachSNP = []
    for SNPIndex in range(0, downsizedData.shape[1]):
        values = downsizedData[:, SNPIndex].values
        values[np.isnan(values)] = 0
    # up to you: use gradient descent to find the thetas, save these thetas in a list after all nSteps are done.
    # don't forget to normalise BMI and the features!
        for _step in range(0, nSteps):
            break  # replace np.nan with 0
        break
    _outcomeNorm, _outcomeMean, _outcomeSD = createNormalisedFeatures(outcome, mode='SD')
    for SNPIndex in range(0, downsizedData.shape[1]):
        _features = downsizedData[:, SNPIndex].values
        _features[np.isnan(_features)] = 0
        _featuresNorm, _mean, _SD = createNormalisedFeatures(_features, mode='SD')
        _currentThetas = _startThetas
        for _step in range(0, nSteps):
    # Answer
            _newThetas = linAlgGradientDescent(_featuresNorm, _outcomeNorm, _currentThetas, _alpha)
            _currentThetas = _newThetas
        listThetasForEachSNP.append(_currentThetas)
    return listThetasForEachSNP, outcome


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Functions to get the p-values for each regression

    Run the cell below to get the function you need. Note: you separately fit a regression for each SNP, and this function works on the theta parameters (here, only $\theta_1$) for each of these regressions.
    """)
    return


@app.cell
def _(linAlgRegHypothesis, np, pd, scipy):
    def calcPValuesRegSlope(X, y, thetas):
        """Skips calculation for the significance of the intercept (i.e. it being sig. different from 0,
        as it's the relation between BMI and the SNP we are interested in. Assumes theta as a vector (2D numpy array) of
        n_thetas by 1 (so 2 rows, 1 column for univariate linear regression)"""
        m = len(X)
        thetasToCalc = thetas[1:, :]
        preds = linAlgRegHypothesis(X, thetas)
        # print(preds)
        # print(y)
        if not y.ndim > 1:
            y = y[:, np.newaxis]
        # print(X)

        sumSquareErrorsPred = np.sum(np.square(np.array(preds) - y))
        stdErrors = []
        tStats = []
        pVals = []
        for index, theta in enumerate(thetasToCalc):
            # print(theta) ;print(index)
            sumSquaresFeature = np.sum(np.square(X - np.mean(X)))
            stdError = np.sqrt((1 / (m - 2)) * (sumSquareErrorsPred / sumSquaresFeature))
            tStat = theta / stdError
            pVal = 2 * scipy.stats.t.sf(abs(tStat), m - 2)  # two-sided p-value
            stdErrors.append(stdError)
            tStats.append(tStat)
            pVals.append(pVal)

        df = pd.DataFrame(np.vstack([stdErrors, tStats, pVals]))
        df.set_index(
            pd.Index(["standard errors", "t statistics", "p-values"]), inplace=True
        )
        return [pVals, df]

    return (calcPValuesRegSlope,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Getting the p-values

    The below code will get you p-values for every SNP. All you need to do is give it a list of thetas to work on. That list of thetas should have n_SNPs entries, and each entry is, in this case, a 2 by 1 2D array, containing $\theta_0$ and $\theta_1$ for the linear regression of BMI against # of alternative alleles for that SNP. Up to you to:

    * **Replace listThetasForEachSNP in `enumerate(listThetasForEachSNP)` with your name for a list with the 2 thetas for each of the 200 linear regressions you trained**
    * Inspect the p-values. How many are less than 0.05? How many would you expect?
    """)
    return


@app.cell
def _(
    calcPValuesRegSlope,
    createNormalisedFeatures,
    downsizedData,
    listThetasForEachSNP,
    np,
    outcome,
):
    pValsPerSNP = []
    listDFs = []
    _outcomeNorm, _outcomeMean, _outcomeSD = createNormalisedFeatures(outcome, mode='SD')
    dataWithoutNA = downsizedData.values
    dataWithoutNA[np.isnan(dataWithoutNA)] = 0
    dataNorm, dataMeans, dataSDs = createNormalisedFeatures(dataWithoutNA, mode='SD')
    for _SNPindex, thetas_2 in enumerate(listThetasForEachSNP):
        pVal, dfInfo = calcPValuesRegSlope(dataNorm[:, _SNPindex], _outcomeNorm, thetas_2)
        pValsPerSNP.append(pVal[0])
        listDFs.append(dfInfo)
    pValuesPerSNPFinal = np.ravel(np.hstack(pValsPerSNP))
    print(pValuesPerSNPFinal)
    print('# of locations where p <= 0.05: ' + str(len(np.where(pValuesPerSNPFinal <= 0.05)[0])))
    return (pValuesPerSNPFinal,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Checking the regression values you obtained

    Now, let's take the 20 lowest p-values values and see whether these correspond to the signal we put into the BMI values. Remember, I added signal to 20 SNPs so you would find it easily in this _very small_ practice dataset. Of course, in normal GWAS procedure they use very stringent genome-wide p-value thresholds, much lower than 0.05, or they do some other sort of multiple testing correction, and often the SNPs are validated later. For our simple purposes here, though, let's just take the 20 lowest p-values, i.e. the SNPs where the chance that this regression slope or a more extreme one was found by simple chance/noise is lowest.
    """)
    return


@app.cell
def _(SNPsForSignal, np, pValuesPerSNPFinal):
    lowestPValues = np.argsort(pValuesPerSNPFinal)[0:20]
    # check whether this is the signal I put in
    matches = np.isin(SNPsForSignal, lowestPValues)
    nMatches = sum(matches)
    print(
        "SNPs with top 20 lowest p-values which are indeed of the 20 to which I added signal: "
        + str(nMatches)
    )
    return (matches,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Result

    If things are similar on your side, you'll get that about half (I had 12/20) were indeed the SNPs where I put signal in. This shows that correction for spurious hits is a big deal in GWAS: even though I _added_ a lot of over-the-top signal, we still didn't retrieve all of them. Of course, our sample size is very low, which makes spurious results easier. Below we plot the regressions you fitted for the SNPs that had actual business being found as significant.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Plotting the linear regressions for SNPs with large effect sizes

    The below plots the linear regression plots for those SNPs that have actual signal. **Again, replace listThetasForEachSNP with the correct name for your list of theta parameters for each linear regression**.
    """)
    return


@app.cell
def _(
    SNPsForSignal,
    createNormalisedFeatures,
    downsizedData,
    linAlgRegHypothesis,
    listThetasForEachSNP,
    matches,
    np,
    outcome,
    pValuesPerSNPFinal,
    plt,
):
    import warnings
    SNPsWithLowPValues = SNPsForSignal[matches]
    # '%matplotlib inline' command supported automatically in marimo
    _outcomeNorm, _outcomeMean, _outcomeSD = createNormalisedFeatures(outcome, mode='SD')
    neededData = downsizedData[:, SNPsWithLowPValues]
    for _SNPindex, SNPlocation in enumerate(SNPsWithLowPValues):
        thetasHere = listThetasForEachSNP[SNPlocation]
        _features = neededData.values[:, _SNPindex]
        _features[np.isnan(_features)] = 0
        _featuresNorm, _mean, _SD = createNormalisedFeatures(_features, mode='SD')
        SNPsPresentInData = np.isin(np.array([0.0, 1.0, 2.0]), _features)
        if not np.all(SNPsPresentInData):
            continue  # twentyLargestThetaOnes.iloc[0:2, np.where(twentyLargestThetaOnes.columns == SNPlocation)[0][0]]
        normalAllele = neededData['a0'].values[_SNPindex]  # maybe return to normal coordinates
        alternativeAllele = neededData['a1'].values[_SNPindex]
        xLabels = [normalAllele * 2, normalAllele + alternativeAllele, alternativeAllele * 2]
        xLabels = np.array(xLabels)[np.where(np.isin(np.array([0.0, 1.0, 2.0]), _features))]
        SNPName = neededData['snp'].values[_SNPindex]
        uniqueAlleleNr = np.sort(np.unique(_featuresNorm))  # skip SNPs where not all 3 genotypes are present, complicates plotting considerably
        predictions = linAlgRegHypothesis(uniqueAlleleNr, thetasHere)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(_featuresNorm, _outcomeNorm * _outcomeSD + _outcomeMean, edgecolors='black')
        ax.set_xticks(np.unique(_featuresNorm))
        ax.set_xlabel('SNP genotype')
        ax.set_xticklabels(xLabels.tolist())
        ax.set_ylabel('BMI')
        ax.set_title(SNPName + '; p-value (uncorrected for multiple testing): ' + str(np.round(pValuesPerSNPFinal[SNPlocation], 4)) + '; $\\theta_1$: ' + str(np.round(np.ravel(thetasHere)[1], 3)))
        ax.plot(uniqueAlleleNr, predictions * _outcomeSD + _outcomeMean, color='red')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pass  # only predict once for each possible feature value  # print(predictions)  # print(predictions * SD + mean)
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## You are here. Did you bring your towel?

    Darn, what a rush. I hadn't expected anyone after all this optionality. Well, congrats. If you're reading this you're either a) capable of scrolling all the way down in a Jupyter Notebook (no easy feat for sure), or b) went ahead and made your own cross-validation function and did a faux-GWAS analysis. Wow!

    I'd like to stress once more that the 'GWAS' we've done here is a parody of the real thing. There's familial relations to take into account (you share many SNPs with parents and grandparent), sex assignment to check, missing data to impute or otherwise correct for, etc. Nevertheless, the principle of running a linear regression for each SNP is the same. At the end of the week, we'll be able to correct a GWAS for population covariance in SNPs which will already bring us closer to the real deal.
    """)
    return


if __name__ == "__main__":
    app.run()
