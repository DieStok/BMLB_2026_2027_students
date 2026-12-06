# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["ipython==9.16.1", "ipywidgets==8.1.8", "marimo==0.23.16", "matplotlib==3.10.0", "numpy==2.3.5", "pandas==2.3.3", "seaborn==0.13.2"]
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
    # **Morning Practical 1**
    Welcome to the practical exercises. Here, you're going to define your own hypothesis, mean-squared error, and gradient descent functions. First, run the cell below to set things up.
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
    from pathlib import Path

    # '%matplotlib widget' command supported automatically in marimo
    return np, pd, plt, widgets, Path


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Two multiple choice questions
    Let's start things off with 2 multiple choice questions. Run each code cell below in turn to get the questions
    """)
    return


@app.cell
def _(mo):
    # reworked from: %run -i InteractiveQuestion1.py  (ipywidgets -> mo.ui; strings verbatim)
    answ1 = mo.ui.checkbox(label="You want to know whether you can predict blood glucose level from gene expression data, and have samples of gene expression data for patients with different blood glucose levels.")
    answ2 = mo.ui.checkbox(label="You've measured the transcriptome of single cells in a certain tissue and want to find out how many different cell types there are.")
    answ3 = mo.ui.checkbox(label="You've got data on formation of 3D DNA structures of interacting DNA and the chromatin marks along the DNA and want to predict 3D DNA structure formation.")
    answ4 = mo.ui.checkbox(label="You've got labeled data of the number of seals in aerial pictures of sand banks and try to train a convolutional neural network to automatically count the number of seals")
    form = mo.ui.array([answ1, answ2, answ3, answ4]).form(label="Submit your answer")
    mo.md("Which of the below best characterises an unsupervised learning problem?")
    form
    return form, answ1, answ2, answ3, answ4


@app.cell
def _(form, mo):
    if form.value is None:
        feedback = mo.md("")
    else:
        checks = list(form.value)
        n = sum(checks)
        if n >= 2:
            feedback = mo.md("You should only select one option!")
        elif n == 0:
            feedback = mo.md("")
        elif checks[1]:
            feedback = mo.md("Correct. Here you don't know the true cell types and want to cluster in the multidimensional gene expression space on some distance metric!")
        else:
            feedback = mo.md("Incorrect, this is a supervised learning approach!")
    feedback
    return feedback


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    During the lectures, we have shown that gradient descent can minimise the cost function. Of course, that assumes that the minimum is reachable. We won't have to worry about this today, because linear functions always have a global minimum. What do you think would happen if you tried gradient descent in the picture on the right below? <br>
    ![gradientDescentImage.jpg](gradientDescentImage.jpg) [source](https://blog.paperspace.com/intro-to-optimization-in-deep-learning-gradient-descent/)
    """)
    return


@app.cell(hide_code=True)
def _(mo, Path):
    mo.image(Path(__file__).parent / "gradientDescentImage.jpg", width=400)
    return


@app.cell
def _(mo):
    # reworked from: %run -i InteractiveQuestion2.py  (ipywidgets -> mo.ui; strings verbatim)
    answ5 = mo.ui.checkbox(label="On the right, as on the left, gradient descent will converge on a very good fit. It just takes more iterations.")
    answ6 = mo.ui.checkbox(label="You will need a higher alpha value on the right partial derivative landscape than on the left one, due to local minima on the right.")
    answ7 = mo.ui.checkbox(label="Gradient descent cannot find good values for the parameters on the right landscape.")
    answ8 = mo.ui.checkbox(label="Gradient descent can find a good set of parameters, but only if you run it multiple times, each with a different random initialisation and compare performance. This is computationally costly.")
    form2 = mo.ui.array([answ5, answ6, answ7, answ8]).form(label="Submit your answer")
    mo.md("What do you think would happen if you tried gradient descent in the picture on the right above?")
    form2
    return form2, answ5, answ6, answ7, answ8


@app.cell
def _(form2, mo):
    if form2.value is None:
        feedback2 = mo.md("")
    else:
        checks2 = list(form2.value)
        n2 = sum(checks2)
        if n2 >= 2:
            feedback2 = mo.md("You should only select one option!")
        elif n2 == 0:
            feedback2 = mo.md("")
        elif checks2[3]:
            feedback2 = mo.md("Correct. Gradient descent is blind to the landscape, and normally we don't even know how the landscape looks (and it is highly multidimensional). However, given multiple random initialisations, gradient descent will find a rather good fit, although we won't know if it is the globally optimal fit.")
        else:
            feedback2 = mo.md("Incorrect, think again!")
    feedback2
    return feedback2


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Loading sample data
    Let's load some sample data and visualise it. We use matplotlib, numpy, and pandas to do this. Pandas is used to make so-called DataFrames, which are tables that usually have observations in the rows and features or properties in the columns. Unlike matrices, they can contain many data types (i.e. one column is a descriptive string, the other is numeric, etc.). Numpy is a library for working with numbers in Python. It comes with a data type called arrays, which can also have rows and columns. Numpy will be used to perform calculations for fitting ML models when necessary. Numpy and Pandas both have great documentation ([Numpy](https://numpy.org/doc/stable/user/absolute_beginners.html), [Pandas](https://pandas.pydata.org/docs/user_guide/index.html)), so be sure to search online when you need to use functions from these packages during the exercises and it isn't working out.
    """)
    return


@app.cell
def _(np, pd, plt, Path):
    data = pd.read_csv(Path(__file__).parent / 'sampleDataLinearRegression.csv', header=None)
    data = np.loadtxt(Path(__file__).parent / 'sampleDataLinearRegression.csv', delimiter=',')
    # data.columns = ["x", "y"]
    startTheta = np.array([2, 2])
    _fig, ax = plt.subplots(num='linearRegressionPlot')
    # use if not showing:
    # %matplotlib inline
    _scatter = ax.scatter(data[:, 0], data[:, 1])
    _regressionLine, = ax.plot(data[:, 0], startTheta[0] + startTheta[1] * data[:, 0], color='red', linestyle='dashed')
    plt.title('Univariate Linear Regression Example')
    _fig
    return (data,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Writing your own MSE function
    During the lectures you just saw, we discussed a widely-used cost function, the mean-squared error or MSE. Write your own MSE function. It should take a DataFrame with observations in the rows and features/outcomes in the columns, and an array of thetas. Assume univariate linear regression, that is, there is only $\theta_0$ and $\theta_1$ to worry about. Call the function `MyMSE()`.
    * Hint: you can use `def FunctionName(arg1, arg2, arg3):` to define a function. In this case, use `def MyMSE(x, y, thetas):`.
    * Hint: loop over all x values, calculating the prediction for each using the thetas that you also supply as an argument. Then simply take the square difference with the corresponding y value. You can use something like `for index, val in enumerate(dataArray)` or `for x, y in zip(dataArray,labels)`.
    * Hint: Don't forget to take the mean.
    """)
    return


@app.cell
def _(np):
    test_x = np.array([12, 5, 28])
    test_y = np.array([48, 39, 108])
    startTheta_1 = np.array([2, 2])

    def MyMSE(x, y, thetas):
    # answer
        totalSumSquares = 0
        for index, val in enumerate(x):
            prediction = thetas[0] + thetas[1] * val
            squareError = (prediction - y[index]) ** 2
            totalSumSquares = totalSumSquares + squareError
        meanSquaredError = totalSumSquares / len(x)
        return meanSquaredError
    # end answer
    # apply to test arrays
    # Outcome should be 1237.67
    print('MyMSE test outcome:', MyMSE(test_x, test_y, startTheta_1))  # TDD anchor (plan C-S1C)
    MyMSE(test_x, test_y, startTheta_1)
    return MyMSE, startTheta_1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Applying your MSE function
    Now let's use your MSE function to calculate the MSE for different $\theta_0$ and $\theta_1$ values and see the corresponding regression line and contour plot of the cost function. Complete the code in the cell below by replacing all instances of `MyMSE()` with your MSE function name if you decided to be cheeky and <i> not </i> name it `MyMSE()`. Drag the sliders to see what values lead to the lowest mean-squared error. <br> <br>
    Note: since the cost function is calculated many times for many different thetas to make a contour plot, this will take some time!
    """)
    return


@app.cell
def _(MyMSE, mo, np, startTheta_1):
    # reworked from widgets.FloatSlider/interact: sliders -> mo.ui.slider (bounds/steps/values verbatim)
    thetaZero = mo.ui.slider(start=-5, stop=15, step=0.25, value=startTheta_1[0], label="$θ_0$")
    thetaOne = mo.ui.slider(start=-5, stop=5, step=0.1, value=startTheta_1[1], label="$θ_1$")
    mo.hstack([thetaZero, thetaOne])
    return thetaZero, thetaOne


@app.cell
def _(MyMSE, data, mo, np):
    # 120x120 cost grid precomputed once (mo.cache): slider moves only redraw
    @mo.cache
    def contour_grid():
        theta0Vals = np.linspace(-20, 20, 120)
        theta1Vals = np.linspace(0, 2, 120)
        X, Y = np.meshgrid(theta0Vals, theta1Vals)
        JVals = np.zeros(np.shape(X))
        for _i in range(0, len(theta0Vals)):
            for _j in range(0, len(theta1Vals)):
                JVals[_i, _j] = MyMSE(data[:, 0], data[:, 1], np.array([X[_i, _j], Y[_i, _j]]))
        return theta0Vals, theta1Vals, X, Y, JVals

    theta0Vals, theta1Vals, X, Y, JVals = contour_grid()
    return theta0Vals, theta1Vals, X, Y, JVals


@app.cell
def _(JVals, MyMSE, X, Y, data, np, plt, thetaOne, thetaZero, theta0Vals, theta1Vals):
    currentMSE = MyMSE(data[:, 0], data[:, 1], np.array([thetaZero.value, thetaOne.value]))
    _fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(10, 6.15))
    _scatter = ax1.scatter(data[:, 0], data[:, 1])
    _regressionLine, = ax1.plot(data[:, 0], thetaZero.value + thetaOne.value * data[:, 0], color='red', linestyle='dashed')
    ax1.text(0, 100, 'Mean-Squared Error: ' + str(round(currentMSE, 4)))
    ax1.set_xlim([-10, 110])
    ax1.set_ylim([-10, 110])
    ax1.set_xlabel('$x$')
    ax1.set_ylabel('$y$')
    ax1.set_title('Scatterplot with regression line')
    ax2.set_ylabel('$θ_1$')
    ax2.set_xlabel('$θ_0$')
    ax2.set_title('Contour plot of cost function')
    ax2.set_ylim([np.min(theta1Vals), np.max(theta1Vals)])
    ax2.set_xlim([np.min(theta0Vals), np.max(theta0Vals)])
    _minimum = ax2.scatter(X[JVals == np.min(JVals)], Y[JVals == np.min(JVals)], color='blue', label='minimum', marker='x', s=30)
    thetaCoordinate = ax2.plot(thetaZero.value, thetaOne.value, color='black', label='current cost', linestyle='', marker='o')
    contour = ax2.contour(theta0Vals, theta1Vals, JVals, levels=[300, 500, 1000, 1500, 2000, 2500, 5000])
    ax2.clabel(contour)
    ax2.legend()
    print('currentMSE:', currentMSE)  # TDD anchor (plan C-S1B): 1809.857142857143 at default sliders
    _fig
    return currentMSE


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3D surface plot of the cost function
    Besides the contour plot, you can also look at a surface plot of the cost function. This will show the surface along which we use gradient descent, with its calculation of partial derivatives, to find the direction of steepest descent at any point along our path. Have a look at the surface below. You can rotate it by dragging with the mouse, and change the current cost by changing the theta parameters as above!
    <br> <br>
    """)
    return


@app.cell
def _(mo):
    # reworked from widgets.FloatSlider/interactive: sliders -> mo.ui.slider (bounds/steps/values verbatim)
    thetaZeroSurf = mo.ui.slider(start=-5, stop=15, step=1, value=5, label="$θ_0$")
    thetaOneSurf = mo.ui.slider(start=0.5, stop=3.5, step=0.5, value=2.0, label="$θ_1$")
    mo.hstack([thetaZeroSurf, thetaOneSurf])
    return thetaZeroSurf, thetaOneSurf


@app.cell
def _(JVals, MyMSE, X, Y, data, np, plt, thetaOneSurf, thetaZeroSurf):
    # Create the figure and axes once outside the update function
    # '%matplotlib widget' command supported automatically in marimo
    fig3 = plt.figure(figsize=(10, 8))
    ax3 = fig3.add_subplot(111, projection="3d")

    # Initial surface plot
    surface = ax3.plot_surface(X, Y, JVals, cmap="viridis", edgecolor="none", alpha=0.5)
    ax3.set_title("Surface plot")
    ax3.set_xlabel("theta0")
    ax3.set_ylabel("theta1")
    ax3.set_zlabel("Mean-squared error \n (J($θ_0,θ_1$))")
    ax3.set_zlim([0, 5000])
    ax3.set_xlim([-15, 15])
    ax3.set_ylim([0, 3.5])

    # Scatter point at the current slider position (re-rendered on slider change)
    current_mse = MyMSE(data[:, 0], data[:, 1], np.array([thetaZeroSurf.value, thetaOneSurf.value]))
    ax3.scatter([thetaZeroSurf.value], [thetaOneSurf.value], [current_mse], color="red", s=100)

    fig3
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Defining a separate univariate hypothesis function
    Now that you've seen how the cost function works, let's get to programming it in a more modular way. First, we'll update the MSE function to call a specific hypothesis function. This provides extendability: later on we'll make sure that the MSE function works with any hypothesis function, and then you can simply supply the hypothesis function you'll be using as an argument! For now, though, just do the below:
    * Write the univariate regression hypothesis as a function that takes in a data point x  and an array or list of two thetas and returns the predicted value. Call this function `univariateHypothesis`.
    * Update the MSE function to use this hypothesis.

    <br>
    <b> Hints </b>

    * Updating `MyMSE` requires only a small change: the prediction step, which should not hardcode the hypothesis function but just call the pre-defined `univariateHypothesis` function. <br>
    """)
    return


@app.cell
def _():
    # Answer:
    def univariateHypothesis(x, thetas):
        predict = thetas[0] + thetas[1] * x
        return predict

    def MyMSE_1(x, y, thetas):
        totalSumSquares = 0
        for index, val in enumerate(x):
            prediction = univariateHypothesis(val, thetas)
            squareError = (prediction - y[index]) ** 2
            totalSumSquares = totalSumSquares + squareError
        meanSquaredError = totalSumSquares / len(x)
    # end answer
        return meanSquaredError

    return MyMSE_1, univariateHypothesis


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <br>
    Now, on to a simple implementation of gradient descent so that we can automatically determine the theta values:

    * Write a gradient descent function called `gradientDescent` that takes in a DataFrame (that contains x and y values, i.e. features and the corresponding values of some variable to predict),  thetas, and alpha, and calculates the new thetas for one gradient descent step: `def gradientDescent(dataframe, thetas, alpha): `. Assume univariate linear regression, i.e. you only need to calculate 2 partial derivatives. Use your `univariateHypothesis` function to calculate the predictions. Have this `gradientDescent` function return the thetas as a numpy array, i.e. `np.array([thetaZeroStep, thetaOneStep])` or similar. <br> <br>

    For your convenience, here are the relevant formulae from the lecture:
    ![PartialDerivativeUnivariateRegressionImage.JPG](PartialDerivativeUnivariateRegressionImage.JPG)
    <br>
    ![GradientDescentStepUnivariateRegressionImage.JPG](GradientDescentStepUnivariateRegressionImage.JPG)

    <b> Hint </b>
    * The gradient descent function contains a sum term, so loop over every row, calculate the partial derivative with respect to $\theta_0$ and $\theta_1$ and add it to a running total. After that is done, you can take the step by doing something like `newThetaZero = currentThetaZero - alpha/m * runningTotalPartDerivThetaZero`. <br> <br>
    """)
    return


@app.cell(hide_code=True)
def _(mo, Path):
    mo.image(Path(__file__).parent / "PartialDerivativeUnivariateRegressionImage.JPG", width=400)
    return


@app.cell(hide_code=True)
def _(mo, Path):
    mo.image(Path(__file__).parent / "GradientDescentStepUnivariateRegressionImage.JPG", width=400)
    return


@app.cell
def _(np, univariateHypothesis):
    # answer
    def gradientDescent(x, y, thetas, alpha):
        m = len(x)
        totalErrorThetaZero = 0  # print("m: "); print(m)
        totalErrorThetaOne = 0
        for index, x_val in enumerate(x):
            errorThetaZero = univariateHypothesis(x_val, thetas) - y[index]
            errorThetaOne = (univariateHypothesis(x_val, thetas) - y[index]) * x_val
            totalErrorThetaZero = totalErrorThetaZero + errorThetaZero
            totalErrorThetaOne = totalErrorThetaOne + errorThetaOne
        thetaZeroStep = thetas[0] - alpha * (1 / m) * totalErrorThetaZero
        thetaOneStep = thetas[1] - alpha * (1 / m) * totalErrorThetaOne
        return np.array([thetaZeroStep, thetaOneStep])

    def gradientDescent2(x, y, thetas, alpha):
        m = len(x)
        thetaZeroStep = thetas[0] - alpha * (1 / m) * sum([univariateHypothesis(x_val, thetas) - y[index] for index, x_val in enumerate(x)])
    # shorter function:
        thetaOneStep = thetas[1] - alpha * (1 / m) * sum([(univariateHypothesis(x_val, thetas) - y[index]) * x_val for index, x_val in enumerate(x)])
    # end answer
        return np.array([thetaZeroStep, thetaOneStep])

    return (gradientDescent,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Putting your gradient descent function to the test
    Now, let's use your gradient descent function to calculate better parameters from some initial values. We do this here for both normalised/transformed data and non-transformed data. You will learn more about this normalisation in the coming lecture. We run 5 iterations of gradient descent, and show the updated regression lines and position on the contour plot of the cost function. Simply execute the cell and see the result below!  <br>
    """)
    return


@app.cell
def _(
    JVals,
    MyMSE_1,
    X,
    Y,
    data,
    gradientDescent,
    np,
    plt,
    univariateHypothesis,
):
    alphaXNotNormalised = 0.0005
    stepsToTakeXNotNormalised = 5
    alphaNormalised = 0.6
    stepsToTakeNormalised = 5
    startThetas = [[0, 0]]
    figGradDescent, axGradDescent = plt.subplots(nrows=2, ncols=2, figsize=(10, 12.3))
    colors = ['b', 'g', 'm', 'c', 'orange']
    axGradDescent[0, 0].scatter(data[:, 0], data[:, 1], marker='x', s=40, color='k')
    axGradDescent[0, 0].set_ylabel('y')
    axGradDescent[0, 0].set_xlabel('x')
    contours = axGradDescent[0, 1].contour(X, Y, JVals, levels=15)
    axGradDescent[0, 1].clabel(contours)
    axGradDescent[0, 1].set_xlabel('$\\theta_0$')
    axGradDescent[0, 1].set_ylabel('$\\theta_1$')
    _minimum = axGradDescent[0, 1].scatter(X[JVals == np.min(JVals)], Y[JVals == np.min(JVals)], color='blue', label='minimum', marker='x', s=30)
    thetasXNotNorm = startThetas.copy()
    JsGradientDescentXNotNorm = [MyMSE_1(data[:, 0], data[:, 1], thetasXNotNorm[-1])]
    for step in range(0, stepsToTakeXNotNormalised):
        currentThetas = thetasXNotNorm[-1]
        newThetas = np.array(gradientDescent(data[:, 0], data[:, 1], currentThetas, alphaXNotNormalised))
        newJ = MyMSE_1(data[:, 0], data[:, 1], newThetas)
        thetasXNotNorm.append(newThetas)
        JsGradientDescentXNotNorm.append(newJ)
    colors = colors * int(np.ceil(stepsToTakeXNotNormalised / len(colors)))
    axGradDescent[0, 0].plot(data[:, 0], [univariateHypothesis(x_val, thetasXNotNorm[0]) for x_val in data[:, 0]], color=colors[0], lw=2, linestyle='dashed', label='$\\theta_0 = {:.3f}, \\theta_1 = {:.3f}$'.format(thetasXNotNorm[0][0], thetasXNotNorm[0][1]))
    for _j in range(1, stepsToTakeXNotNormalised):
        axGradDescent[0, 1].annotate('', xy=thetasXNotNorm[_j], xytext=thetasXNotNorm[_j - 1], arrowprops={'arrowstyle': '->', 'color': 'r', 'lw': 1}, va='center', ha='center')
        axGradDescent[0, 0].plot(data[:, 0], [univariateHypothesis(x_val, thetasXNotNorm[_j]) for x_val in data[:, 0]], color=colors[_j], lw=1.5, alpha=0.6, linestyle='dashed', label='$\\theta_0 = {:.3f}, \\theta_1 = {:.3f}$'.format(*thetasXNotNorm[_j]))
    pointColors = colors.copy()
    pointColors.insert(0, 'black')
    axGradDescent[0, 1].scatter(*zip(*thetasXNotNorm), c=pointColors, s=40, lw=0)
    axGradDescent[0, 1].set_xlabel('$\\theta_0$')
    axGradDescent[0, 1].set_ylabel('$\\theta_1$')
    axGradDescent[0, 1].set_title('Cost function')
    axGradDescent[0, 0].set_title('Data and fit')
    axbox = axGradDescent[0, 0].get_position()
    if not stepsToTakeXNotNormalised > 10:
        axGradDescent[0, 0].legend(fontsize='small')
    mean = np.mean(data)
    std = np.std(data)
    transformedData = (data - mean) / std
    theta0Vals1 = np.linspace(-5, 5, 55)
    theta1Vals1 = np.linspace(-2, 2, 55)
    X1, Y1 = np.meshgrid(theta0Vals1, theta1Vals1)
    JVals1 = np.zeros((len(theta0Vals1), len(theta1Vals1)))
    for _i in range(0, len(theta0Vals1)):
        for _j in range(0, len(theta1Vals1)):
            JVals1[_i, _j] = MyMSE_1(transformedData[:, 0], transformedData[:, 1], np.array([X1[_i, _j], Y1[_i, _j]]))
    axGradDescent[1, 0].scatter(transformedData[:, 0], transformedData[:, 1], marker='x', s=40, color='k')
    axGradDescent[1, 0].set_ylabel('y')
    axGradDescent[1, 0].set_xlabel('x')
    contours = axGradDescent[1, 1].contour(X1, Y1, JVals1, levels=15)
    axGradDescent[1, 1].clabel(contours)
    axGradDescent[1, 1].set_xlabel('$\\theta_0$')
    axGradDescent[1, 1].set_ylabel('$\\theta_1$')
    _minimum = axGradDescent[1, 1].scatter(X1[JVals1 == np.min(JVals1)], Y1[JVals1 == np.min(JVals1)], color='blue', label='minimum', marker='x', s=30)
    thetasNorm = [[-2, 0]]
    JsGradientDescentNorm = [MyMSE_1(transformedData[:, 0], transformedData[:, 1], thetasNorm[-1])]
    for step in range(0, stepsToTakeNormalised):
        currentThetas = thetasNorm[-1]
        newThetas = np.array(gradientDescent(transformedData[:, 0], transformedData[:, 1], currentThetas, alphaNormalised))
        newJ = MyMSE_1(transformedData[:, 0], transformedData[:, 1], newThetas)
        thetasNorm.append(newThetas)
        JsGradientDescentNorm.append(newJ)
    colors = colors * int(np.ceil(stepsToTakeNormalised / len(colors)))
    axGradDescent[1, 0].plot(transformedData[:, 0], [univariateHypothesis(x_val, thetasNorm[0]) for x_val in transformedData[:, 0]], color=colors[0], lw=2, linestyle='dashed', label='$\\theta_0 = {:.3f}, \\theta_1 = {:.3f}$'.format(thetasNorm[0][0], thetasNorm[0][1]))
    for _j in range(1, stepsToTakeNormalised):
        axGradDescent[1, 1].annotate('', xy=thetasNorm[_j], xytext=thetasNorm[_j - 1], arrowprops={'arrowstyle': '->', 'color': 'r', 'lw': 1}, va='center', ha='center')
        axGradDescent[1, 0].plot(transformedData[:, 0], [univariateHypothesis(x_val, thetasNorm[_j]) for x_val in transformedData[:, 0]], color=colors[_j], lw=1.5, alpha=0.6, linestyle='dashed', label='$\\theta_0 = {:.3f}, \\theta_1 = {:.3f}$'.format(*thetasNorm[_j]))
    pointColors = colors.copy()
    pointColors.insert(0, 'black')
    axGradDescent[1, 1].scatter(*zip(*thetasNorm), c=pointColors, s=40, lw=0)
    axGradDescent[1, 1].set_xlabel('$\\theta_0$')
    axGradDescent[1, 1].set_ylabel('$\\theta_1$')
    axGradDescent[1, 1].set_title('Cost function')
    axGradDescent[1, 0].set_title('Normalised data and fit')
    axbox = axGradDescent[1, 0].get_position()
    if not stepsToTakeNormalised > 10:
        axGradDescent[1, 0].legend(fontsize='small')
    figGradDescent
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    What you can see above is that for non-normalised data (top row), gradient descent is having a hard time quickly finding a good estimate, and is jumping back and forth along the path to a good theta1. The new value for $\theta_1$ found by a gradient descent step is dependent on x, which is on a scale from 0-100, while $\theta_0$ is just dependent on the errors, which are on a much smaller scale. Because of this, $\theta_0$ almost doesn't change whereas $\theta_1$ quickly jumps all over the place if you don't normalise. Therefore, we are also forced to use a very low alpha (0.0005), and even then it's not perfect, as you still see jumps back and forth. <br> <br>

    In the normalised case, this problem is much reduced, and with an alpha of 0.6 we quickly step towards the minimum of the cost function.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What I'd like you to remember here:
    * That you can implement ML requirements in Python yourself, and how to do it: this practical was chiefly focussed on implementing linear regression and gradient descent yourself. I hope it's given you an appreciation that this is not some mystical thing libraries do for you but something you can just _do yourself_.
    * The partial derivatives we use in linear regression (and how we get them).
    * That you're trying to minimise a cost function by evaluating it using training data, and then using its partial derivatives to take small steps in the direction of steepest descent of the cost function, and doing this until converging.
    * How a contour plot or surface plot visualises the cost.

    ## The end
    One practical down, many to go! Use your exuberant joy at having finished this practical to fill out the survey below!

    ## Survey
    Did you like this practical? Did you hate it with a burning passion? Fill out [this survey](https://docs.google.com/forms/d/e/1FAIpQLSdTuTS3hZbQLprNO0DStD5v4xjP6JogbJPglMQ5xfNfZwMpkQ/viewform?usp=sf_link) and let us know!
    """)
    return


@app.cell
def _(MyMSE, np):
    # TDD anchor (plan C-S1C): "Outcome should be 1237.67"
    def test_myMSE_contract():
        test_x = np.array([12, 5, 28])
        test_y = np.array([48, 39, 108])
        startTheta_1 = np.array([2, 2])
        result = MyMSE(test_x, test_y, startTheta_1)
        assert np.isclose(result, 3713 / 3), f"MyMSE = {result}, expected 1237.666..."
    return


@app.cell
def _(currentMSE, data, np, startTheta_1):
    # TDD anchor (plan C-S1B): contour cell at default slider values matches startTheta_1 MSE
    def test_currentMSE_contract():
        expected = MyMSE(data[:, 0], data[:, 1], startTheta_1)
        assert np.isclose(currentMSE, expected), f"currentMSE = {currentMSE}, expected {expected}"
    return


if __name__ == "__main__":
    app.run()
