# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["ipython==9.16.1", "ipywidgets==8.1.8", "marimo==0.23.16", "matplotlib==3.10.0", "numpy==2.3.5", "pandas==2.3.3", "scikit-learn==1.9.0", "seaborn==0.13.2"]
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
    # Morning practical 2:

    In the first practical, you worked on getting the basics of hypothesis functions and gradient descent down. This was probably somewhat difficult, but extending this towards polynomial regression will be relatively easier now that you have the basis. Let's move towards polynomial regression. First, run the two code cells below, then move on. <br>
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
    from pathlib import Path

    # '%matplotlib widget' command supported automatically in marimo
    return display, np, plt, sns, Path


@app.cell
def _(np, Path):
    # necessary functions you defined before:
    def univariateHypothesis(x, thetas):
        predict = thetas[0] + thetas[1] * x
        return predict

    def MyMSE(x, y, thetas):
        totalSumSquares = 0
        for index, val in enumerate(x):
            prediction = univariateHypothesis(val, thetas)
            squareError = (prediction - y[index]) ** 2
            totalSumSquares = totalSumSquares + squareError
        meanSquaredError = totalSumSquares / len(x)
        return meanSquaredError

    def gradientDescent(x, y, thetas, alpha):
        m = len(x)
        totalErrorThetaZero = 0
        totalErrorThetaOne = 0
        for index, x_val in enumerate(x):  # print("m: "); print(m)
            errorThetaZero = univariateHypothesis(x_val, thetas) - y[index]
            errorThetaOne = (univariateHypothesis(x_val, thetas) - y[index]) * x_val
            totalErrorThetaZero = totalErrorThetaZero + errorThetaZero
            totalErrorThetaOne = totalErrorThetaOne + errorThetaOne
        thetaZeroStep = thetas[0] - alpha * (1 / m) * totalErrorThetaZero
        thetaOneStep = thetas[1] - alpha * (1 / m) * totalErrorThetaOne
        return np.array([thetaZeroStep, thetaOneStep])
    data = np.loadtxt(Path(__file__).parent / 'sampleDataLinearRegression.csv', delimiter=',')
    # sample data
    x_data, y_data = (data[:, 0], data[:, 1])
    return data, x_data, y_data


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Making some dummy polynomial features
    For polynomial regression, we first need some polynomial data. To get that, we give you this function called `makePolynomialFeatures` that takes in a feature column and an argument `power`, that returns a `numpy.ndarray` with a number of columns equal to power, where each column contains the original feature column raised to a power in `range(1, power+1)`. So `makePolynomialFeatures(np.array(featureColumn = [3,4,5], power = 3)` returns: <br>
    \[3; 9 ; 27\] <br>
    \[4; 16; 64\] <br>
    \[5; 25; 125\] <br>
    <br>

    Run the below cell to see it in action and move on to normalising the data.
    """)
    return


@app.cell
def _(display, np, x_data):
    def makePolynomialFeatures(x, power=2, printit=False):
        data = []
        for i in range(1, power + 1):
            data.append(x**i)
        if printit:
            print(data)
        finalArray = np.vstack(tuple(data)).T
        if printit:
            print(finalArray)
        return finalArray


    testPolynomial = makePolynomialFeatures(x=x_data, power=3)
    print(testPolynomial.shape)
    print(type(testPolynomial))
    # TODO Just give the normalisation function and do it for them, or leave it out.
    # TODO see here: https://developers.google.com/machine-learning/crash-course/numerical-data/normalization
    testPolynomial
    return (makePolynomialFeatures,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---
    ## Making a function for data normalisation
    Good. You've seen in **Exercise 1** and in the lectures that the features should be normalised to make gradient descent work well. High time to write a function to normalise these features. Call it `createNormalisedFeatures`. The function should have two arguments: `featureArray` that accepts a 2D numpy array where columns are features, and `mode` that accepts two inputs, 'SD' and 'range'. For 'SD', the normalisation should return:
    * the mean of each feature.
    * the standard deviation of each feature.
    * the normalised feature itself, using the formula: <br> $$\frac{(feature\ values - feature\ mean)}{feature\ standard\  deviation}$$ <br>

    For 'range' as input the normalisation should return:
    * the mean of each feature.
    * the range of each feature (max - min).
    * the normalised feature itself, using the formula:
    $$\frac{(feature\ values - feature\ mean)}{(feature\ max - feature\ min)}$$

    After you are done, test your function on a Numpy array with a linear and a quadratic feature (i.e. made with `power = 2` in `makePolynomialFeatures`) using `mode = 'range'`. Code to plot the features in this space has been provided below.

    ##### Why do we need the means and std. dev./range saved?

    We need these saved so if we want to predict for an unseen data point, we can transform its features in the same way we do with our training data: by subtracting the means of the training data and dividing by the std.dev./range as we do in our normalisations.

    ##### Why these different normalisations? <br>
    The SD normalisation brings features to *approximately* the \[-1,1\] range, however outliers still go slightly above or below this: we normalise based on the standard deviation or average difference of the data from the mean, so points that are far from this mean will have larger values. In other words: this assumes a normal distribution of data, and shrinks that distribution to have mean 0 and *most* of its observations in the \[-1,1\] range. <br>
    The range normalisation brings everything to a \[-1,1\] range outright, no exceptions. Do note that if you have huge outliers, most data will be compressed to a tiny range, with the outliers being close to 1 or -1. Which is better? Truth be told, I don't know, and it probably depends. <br>
    <br>
    <b> Hints </b>
    * To return multiple values in one function, simply put them in a list: `return [thing1,thing2,ChickenLittle]`. In this case, order the return values like so: `[normalisedFeatures, featureMeans, featureSD/featureRanges]` <br>
    * `np.mean()`, and `np.std()` are your friends here. Be sure to set the right axis!
    * Run into broadcasting issues? Check out the `keepdims` argument.

    ---
    """)
    return


@app.cell
def _(makePolynomialFeatures, np, plt, x_data, y_data):
    # '%matplotlib inline' command supported automatically in marimo
    # your answer here


    # answer


    def createNormalisedFeatures(featureArray, mode="range", printit=False):
        if printit:
            print(featureArray)
        featureMeans = np.mean(featureArray, axis=0, keepdims=True)
        if printit:
            print(featureMeans)
        if printit:
            print(featureArray - featureMeans)
        if mode == "range":
            featureRanges = np.max(featureArray, axis=0, keepdims=True) - np.min(
                featureArray, axis=0, keepdims=True
            )
            # broadcasting in action:
            normalisedFeatures = (featureArray - featureMeans) / featureRanges
            return [normalisedFeatures, featureMeans, featureRanges]
        elif mode == "SD":
            featureSDs = np.std(featureArray, axis=0, keepdims=True)
            # broadcasting in action:
            normalisedFeatures = (featureArray - featureMeans) / featureSDs
            return [normalisedFeatures, featureMeans, featureSDs]


    # for pandas, would look like:
    # def createNormalisedFeatures(dataFrame, mode = "range"):
    #     featureMeans = dataFrame.mean()
    #     if mode == "range":
    #         featureRanges = dataFrame.max() - dataFrame.min()
    #         normalisedFeatures = (dataFrame - featureMeans)/featureRanges
    #         return [normalisedFeatures, featureMeans, featureRanges]
    #     elif mode == "SD":
    #         featureSDs = dataFrame.std()
    #         normalisedFeatures = (dataFrame - featureMeans)/featureSDs
    #         return [normalisedFeatures, featureMeans, featureSDs]


    # plotting code
    runOnPowerTwoData = createNormalisedFeatures(
        makePolynomialFeatures(x_data, power=2), mode="range"
    )

    print(runOnPowerTwoData)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xlim([-1, 1])
    ax.set_ylim([0, 100])
    ax.scatter(runOnPowerTwoData[0][:, 0], y_data, label="linear feature")
    ax.plot(
        [np.mean(runOnPowerTwoData[0][:, 0]), np.mean(runOnPowerTwoData[0][:, 0])],
        [0, 100],
        linestyle="dashed",
        linewidth=1,
        color="red",
        label="mean linear feature",
    )
    ax.scatter(runOnPowerTwoData[0][:, 1], y_data, label="quadratic feature")
    ax.plot(
        [np.mean(runOnPowerTwoData[0][:, 1]), np.mean(runOnPowerTwoData[0][:, 1])],
        [0, 100],
        linestyle="dotted",
        linewidth=1,
        color="blue",
        label="mean quadratic feature",
    )
    ax.legend()
    return (createNormalisedFeatures,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Plotting different data normalisations
    Run the below cell to see its effects on the sample linear regression data with only the normal feature (`data_x`). Note how every normalisation has slightly different characteristics (note the axis scales!).
    <br>

    ---
    """)
    return


@app.cell
def _(createNormalisedFeatures, np, plt, sns, x_data, y_data):
    # '%matplotlib inline' command supported automatically in marimo
    # set up a figure
    (
        figNormPlot,
        ((ax1NormPlot, ax2NormPlot, ax3NormPlot), (ax4NormPlot, ax5NormPlot, ax6NormPlot)),
    ) = plt.subplots(2, 3, figsize=(15, 6.15))
    figNormPlot.tight_layout()

    # create normal scatterplot
    ax1NormPlot.set_title("Untransformed data")
    scatter = ax1NormPlot.scatter(x_data, y_data)
    (regressionLine,) = ax1NormPlot.plot(
        x_data, 0.31 + 1.05 * x_data, color="red", linestyle="dashed"
    )

    # range-normalised plot
    ax2NormPlot.set_title("Range transformed (mean-normalised) data")
    featsRange, featsRangeMean, featsRangeRange = createNormalisedFeatures(
        x_data, mode="range"
    )
    scatter = ax2NormPlot.scatter(featsRange, y_data)
    ax2NormPlot.set_xlim([-1, 1])

    # st.dev.-normalised plot
    ax3NormPlot.set_title("St.Dev. transformed data")
    featsSD, featsSDMean, featsSDSD = createNormalisedFeatures(x_data, mode="SD")
    scatter = ax3NormPlot.scatter(featsSD, y_data)
    ax3NormPlot.set_xlim([-2.5, 2.5])

    # distribution plots. They all look the same, but note that the axis limits vary!
    sns.kdeplot(data=np.array(x_data), ax=ax4NormPlot)
    sns.kdeplot(data=np.array(featsRange), ax=ax5NormPlot)
    sns.kdeplot(data=np.array(featsSD), ax=ax6NormPlot)
    ax4NormPlot.hist(x_data, bins=10, edgecolor="black", linewidth=1.2, density=True)
    ax5NormPlot.hist(featsRange, bins=10, edgecolor="black", linewidth=1.2, density=True)
    ax6NormPlot.hist(featsSD, bins=10, edgecolor="black", linewidth=1.2, density=True)

    # show all plots
    figNormPlot
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Towards multivariate linear regression: updating the hypothesis function

    Okay, now let's put it all together. First, update the hypothesis function to accomodate any number of features and parameters. It should take in the features for one sample, so a 1D array with features of length *n*, and a 1D array of thetas with length *n*, calculate $\theta_0, \theta_1 * x_1, ..., \theta_n * x_n$ and return the predicted value for the data point. Call it `multiHypothesis`. <br> <br>

    <b> Hints </b>
    * Loop over the thetas, and multiply each with the corresponding element in x. <br>
    * In the function, you can prepend 1 to the features that the function takes in. By adding this feature that is 1, $\theta_0$ is multiplied by 1 when you use a for loop. To do this, you can use `np.concatenate()` with `np.array([1])` as one of the arrays to be concatenated.
    * Actually you don't need the loop if you use Numpy so feel free to do it in the faster way.

    ---
    """)
    return


@app.cell
def _(np):
    test_array_multi = np.array([5, 10, 25])
    test_thetas_multi = np.array([0.3, 4, 2, 8])  # theta_0 means one more.

    # your answer here


    # answer
    def multiHypothesis(x, thetas, printit=False):
        # add a 1 to x as the first 'feature'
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
            print("Error, x and theta should have equal length!")
            return
        prediction = sum([curr_x * curr_theta for curr_x, curr_theta in zip(x, thetas)])
        # faster way
        if printit:
            print(x)
            print(thetas)
        prediction = np.sum(x * thetas)
        return prediction


    # test, answer should be 240.3
    print(np.array([1]))
    multiHypothesis(test_array_multi, test_thetas_multi)
    return (multiHypothesis,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Towards multivariate regression: running gradient descent with `multiHypothesis`

    Armed with this glorious function, we'll take the following steps:
    * Use the `makePolynomialFeatures` function with `power = 2` to make features.
    * Normalise the features using `createNormalisedFeatures`, with `mode = 'range'`.
    * Use this normalised data in a linear regression with 2 variables by using gradient descent with this new hypothesis function. To do this, we need to change the `MyMSE` and `gradientDescent` functions to use the new `multiHypothesis` function to calculate cost. The new `MyMSE` function has been supplied as an example below. <br>
    * <b> You need to change the `gradientDescent` function to use `multiHypothesis`! </b> <br> <br>

    <b> Hints </b>
    * You can assume that there are only two features. <br>
    * `gradientDescent` should now return 3 values, for $\theta_0$ , $\theta_1$, and $\theta_2$. Do this in a 1D Numpy array, as before.

    ---
    """)
    return


@app.cell
def _(
    createNormalisedFeatures,
    data,
    display,
    makePolynomialFeatures,
    multiHypothesis,
    np,
    x_data,
):
    # start things off
    startThetasHP = np.array([0, 0, 0])
    featuresHP = makePolynomialFeatures(x_data, power=2)
    normalisedFeaturesHP, featureMeansHP, featureRangesHP = createNormalisedFeatures(featuresHP, mode='range')
    y_data_1 = data[:, 1]

    def MyMSE_1(x, y, thetas):
        totalSumSquares = 0
        for index, val in enumerate(x):
            prediction = multiHypothesis(val, thetas)
            squareError = (prediction - y[index]) ** 2
    # change in MyMSE
            totalSumSquares = totalSumSquares + squareError
        meanSquaredError = totalSumSquares / len(x)
        return meanSquaredError
    exampleMSE = MyMSE_1(normalisedFeaturesHP, y_data_1, startThetasHP)
    # sample usage:
    # now it's up to you to change gradientDescent in a similar way in the cell below!
    print('MSE for thetas ' + np.array2string(startThetasHP) + ': ' + str(exampleMSE))
    normalisedFeaturesHP
    return MyMSE_1, exampleMSE, normalisedFeaturesHP, startThetasHP, y_data_1


@app.cell
def _(multiHypothesis, np):
    # answer
    # (KEEP - intentional didactic design, course owner 2026-08-04: this first version is the
    # simple, step-by-step loop-based implementation for ease of understanding; the second
    # definition below is the vectorized version for efficiency. Both are kept deliberately.)
    # Note: This one is quite Numpy-free. You can for sure do smarter things here! See below.
    def gradientDescent_1(x, y, thetas, alpha):
        m = len(x)
        totalErrorThetaZero = 0
        totalErrorOtherThetas = [0] * (len(thetas) - 1)
        for index, row in enumerate(x):
            hypothesisOutcome = multiHypothesis(row, thetas)  # needed for all thetas, calculate the prediction only once.
            errorThetaZero = hypothesisOutcome - y[index]
            totalErrorThetaZero = totalErrorThetaZero + errorThetaZero  # calculate partial derivative theta zero.
            for otherThetasIndex in range(0, len(totalErrorOtherThetas)):
                errorThisTheta = (hypothesisOutcome - y[index]) * x[index, otherThetasIndex]
                totalErrorOtherThetas[otherThetasIndex] = totalErrorOtherThetas[otherThetasIndex] + errorThisTheta  # theta zero partial derivative calculated. Now loop over all remaining thetas:
        finalThetas = []
        partialDerivativesAllThetas = totalErrorOtherThetas
        partialDerivativesAllThetas.insert(0, totalErrorThetaZero)
        for index, theta in enumerate(partialDerivativesAllThetas):  # now take a step for every theta
            finalThetas.append(float(thetas[index]) - alpha / m * partialDerivativesAllThetas[index])
        return finalThetas

    def gradientDescent_1(x, y, thetas, alpha):  # loop over all thetas, subtracting alpha/m * its partial derivative from what was put into the function.
        m = len(x)
        total_error_thetas = np.zeros_like(thetas)
        for index, row in enumerate(x):
            hypothesis_outcome = multiHypothesis(row, thetas)
            row_with_one = np.concatenate((np.array([1]), row))
            errors_this_sample = (hypothesis_outcome - y[index]) * row_with_one
            total_error_thetas = total_error_thetas + errors_this_sample
        final_thetas = thetas - alpha / m * total_error_thetas
        return final_thetas  # add in ones (after hypothesis because hypothesis also does this)

    return (gradientDescent_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Running your very own multivariate linear regression algorithm
    All done? Great! You've made it through Mean-Squared Error functions, gradient descent implementations, polynomial feature generation and gradient descent that works for >1 feature. Let's see this brand spankin' new set-up in action. Of course, the underlying data is actually linear, so the quadratic equation we're fitting here will not be the best fit. But it will improve thanks to your gradient descent function-writing prowess. Run the cell below and marvel (and/or feel slightly underwhelmed) at the results!

    ---
    """)
    return


@app.cell
def _(
    MyMSE_1,
    exampleMSE,
    gradientDescent_1,
    multiHypothesis,
    normalisedFeaturesHP,
    np,
    plt,
    startThetasHP,
    y_data_1,
):
    thetaValuesDuringDescent = []
    MSEDuringDescent = []
    thetasNow = startThetasHP.copy()
    stepsGradDecent = 20
    alpha = 0.2  # matches the call below (was 0.8 - dead)
    for i in range(0, stepsGradDecent):
        oneStep = gradientDescent_1(normalisedFeaturesHP, y_data_1, thetasNow, alpha=alpha)
        thetaValuesDuringDescent.append(oneStep)
        thetasNow = oneStep
        MSEDuringDescent.append(MyMSE_1(normalisedFeaturesHP, y_data_1, thetasNow))
    # print(thetaValuesDuringDescent)
    fig10, ax10 = plt.subplots(figsize=(10, 10))
    scatter10One = ax10.scatter(normalisedFeaturesHP[:, 0], y_data_1)
    regressionLine10, = ax10.plot(normalisedFeaturesHP[:, 0], [multiHypothesis(row, startThetasHP) for row in normalisedFeaturesHP], color='red', linestyle='dashed', label='start thetas: ' + str(startThetasHP) + ' ; MSE: ' + str(np.round(exampleMSE, 1)))
    colors = ['b', 'g', 'm', 'c', 'orange']
    colors = colors * int(np.ceil(len(thetaValuesDuringDescent) / 5))
    for i in range(0, len(thetaValuesDuringDescent)):
        ax10.plot(normalisedFeaturesHP[:, 0], [multiHypothesis(row, thetaValuesDuringDescent[i]) for row in normalisedFeaturesHP], color=colors[i], linestyle='dashed', alpha=0.8, label='thetas: ' + str(np.round(thetaValuesDuringDescent[i], 1)) + ' ; MSE: ' + str(np.round(MSEDuringDescent[i])))
    ax10.legend(bbox_to_anchor=(0, 1), loc='upper left', borderaxespad=0, fontsize='small')
    # repeat colours if more steps
    # show for all gradient steps
    fig10
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Final words

    "Aaarghh". But also: well done! Time for one more lecture, in which we'll dive into using linear algebra to make our calculations (and hopefully also our function definitions) easier, and/or further explore the bias-variance trade-off.

    Note: linear regression actually has an algebraically defined minimum of the cost function, which can also be approached via something called the Normal Equation (given tractable data size). Hence, linear regression libraries will probably make use of this method if feasible, and many other speed ups and other features. Still, doing it yourself is an achievement!

    ## What I'd like you to remember here:
    * Extending linear regression to multinomial (and polynomial, i.e. with exponents) regression is relatively straightforward once you have the basic routine down.
    * How to normalise data. Especially the mean-centering and scaling to unit variance (data-mean(data))/std(data) is used very often.
    * Why normalising data is important: that otherwise you get gradients operating at different scales, messing up your gradient steps, and costs which are much higher for the polynomial variables than for the others. To avoid this, we normalise. You'll be using normalisation prodigiously throughout the rest of the course. Note that also, features that are on different scales would otherwise weigh differently in cost calculations etc. Squares of a feature that can have up to 10.000 as a value can become much higher than one that goes up only until 100.
    * That running polynomial regression on a linear relationship is a bit bonkers (but illustrative, nonetheless)

    ## Survey
    Hi it's me again, the incessant reminder that you fill out the survey. Boy, surveys huh, who doesn't love 'em!? Great minds think alike, [here you go](https://docs.google.com/forms/d/e/1FAIpQLScoqJtzOclzOl8DrXnoukfySI3HAdfJNeGw_Gxplas09KdEDw/viewform?usp=sf_link)!
    """)
    return


@app.cell
def _(makePolynomialFeatures, multiHypothesis, x_data):
    # TDD anchors (plan C-S2C/C-S2D): polynomial feature shape + multiHypothesis value
    def test_polynomial_features_contract():
        assert makePolynomialFeatures(x_data, power=3).shape == (21, 3)
    return


@app.cell
def _(multiHypothesis, np):
    # TDD anchor (plan C-S2D): "answer should be 240.3"
    def test_multiHypothesis_contract():
        test_array_multi = np.array([5, 10, 25])
        test_thetas_multi = np.array([0.3, 4, 2, 8])
        assert np.isclose(multiHypothesis(test_array_multi, test_thetas_multi), 240.3)
    return


if __name__ == "__main__":
    app.run()
