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
    ## Afternoon practical day 5

    Welcome to the final practical of today. We'll do a few things:
    * Use K-means clustering to reduce the dimensionality of images (compression)
    * Use PCA to get some insight into a high-dimensional dataset
    * Use PCA together with linear regression to get a more proper GWAS
    """)
    return


@app.cell
def _():
    # run this cell to set things up
    import ipywidgets as widgets, numpy as np, pandas as pd
    from numpy.random import default_rng

    # '%matplotlib notebook' command supported automatically in marimo
    import matplotlib.pyplot as plt
    import math
    import random
    import seaborn as sns
    from IPython.display import display, Markdown
    from scipy.optimize import fmin_bfgs, fmin_cg, fmin
    import sklearn
    from sklearn.cluster import KMeans
    from sklearn.datasets import make_classification
    import itertools
    import xarray
    import scipy
    from pandas_plink import read_plink1_bin
    from pathlib import Path

    return (
        KMeans,
        Path,
        display,
        itertools,
        make_classification,
        np,
        pd,
        plt,
        random,
        read_plink1_bin,
        scipy,
        xarray,
    )


@app.cell
def _(display, itertools, np, pd, plt):
    def calcEucliDist(vectorOne, vectorTwo):
        return np.linalg.norm(vectorOne - vectorTwo, axis=1)

    def calcAbsDist(vectorOne, vectorTwo):
        return np.linalg.norm(vectorOne - vectorTwo, ord=1, axis=1)

    def makeKMeanClusters(X, k, funName='calcEucliDist', maxIter=50, nClusteringsToPerform=20):
        if k <= 0:
            print('K must be greater than 0!')
            return None
        if k > len(X):
            print('K cannot be larger than the # of samples in your data!')
            return None
        if maxIter <= 0:
            print('Cannot have negative or 0 iterations!')
            return None
        resultToReturn = [None, None, None, None]
        bestDistortion = np.inf
        for clusteringIndex in range(0, nClusteringsToPerform):
            print('Random initialisation: ' + str(clusteringIndex + 1))
            initialCentroids = X[np.random.choice(X.shape[0], k, replace=False), :]
            if len(initialCentroids) != k:
                print('Centroids lost!')
            centroids = initialCentroids
            threeLastCentroids = []
            for i in range(0, maxIter):
                print('iteration ' + str(i + 1))
                threeLastCentroids.append(np.round(centroids, 4))
                distancesToCentroids = np.vstack([globals()[funName](centroids, datapoint) for datapoint in X])
                closestCentroidsPerDataPoint = distancesToCentroids == np.amin(distancesToCentroids, axis=1)[:, np.newaxis]
                for _index, _row in enumerate(closestCentroidsPerDataPoint):
                    if np.sum(_row) > 1:
                        coords = np.where(_row == True)[0]
                        randomChoiceAssignCentroid = np.random.choice(coords, replace=False)
                        closestCentroidsPerDataPoint[_index, 0:len(_row)] = False
                        closestCentroidsPerDataPoint[_index, randomChoiceAssignCentroid] = True
                closestCentroid = np.where(closestCentroidsPerDataPoint)[1]
                centroids = np.vstack([np.mean(X[np.where(closestCentroid == clusterNum)], axis=0) for clusterNum in np.unique(closestCentroid)])
                if i > 2:
                    threeLastCentroids.pop(0)
                    if np.array_equal(threeLastCentroids[-1], threeLastCentroids[-2]) and np.array_equal(threeLastCentroids[-2], threeLastCentroids[-3]):
                        print('No changes in cluster centroids detected in last 3 iterations. Finished at iteration ' + str(i + 1) + '.')
                        break
            squareDistancesPerPoint = []
            for _index, centroid in enumerate(closestCentroid):
                squareDistancesPerPoint.append(np.square(centroids[centroid, :] - X[_index, :]))
            distortion = 1 / len(X) * np.sum(np.array(squareDistancesPerPoint))
            if distortion < bestDistortion:
                bestDistortion = distortion
                resultToReturn = [centroids, closestCentroid, initialCentroids, bestDistortion]
        return resultToReturn

    def hierarCluster(X, distanceFunc='calcEucliDist', linkageMethod='average', displayDistMatrix=False):
        if linkageMethod not in ['average', 'complete', 'single']:
            print('Error, please input a valid linkage method!')
            return None
        if distanceFunc not in globals().keys():
            print('Error, please input a valid distance function name!')
        distanceMatrix = np.zeros(shape=(len(X), len(X)))
        distanceMatrix.fill(np.nan)
        initialList = [[_index] for _index, _ in enumerate(X)]
        clusterList = initialList.copy()
        clusteringOverIterations = []
        clusteringOverIterations.append(initialList)
        clusterIndicesMergedList = []
        for rowIndex, _row in enumerate(distanceMatrix):
            for _colIndex, cellValue in enumerate(_row):
                if _colIndex == rowIndex:
                    continue
                if _colIndex < rowIndex:
                    continue
                distanceMatrix[rowIndex, _colIndex] = globals()[distanceFunc](X[rowIndex, :][np.newaxis, :], X[_colIndex, :][np.newaxis, :])
        if displayDistMatrix:
            display(pd.DataFrame(distanceMatrix))
        for i in range(0, len(X) - 1):
            lowestDistDatapoints = None
            distToCluster = np.inf
            for combo in itertools.combinations(clusterList, 2):
                distance = 0
                distanceSingleLink = np.inf
                toIterate = [j for i in [list(zip([elem] * len(combo[1]), combo[1])) for elem in combo[0]] for j in i]
                for indicesTwoDatapoints in toIterate:
                    indicesTwoDatapoints = sorted(indicesTwoDatapoints)
                    if linkageMethod == 'average':
                        distance = distance + distanceMatrix[indicesTwoDatapoints[0], indicesTwoDatapoints[1]]
                    if linkageMethod == 'complete':
                        if distanceMatrix[indicesTwoDatapoints[0], indicesTwoDatapoints[1]] > distance:
                            distance = distanceMatrix[indicesTwoDatapoints[0], indicesTwoDatapoints[1]]
                    if linkageMethod == 'single':
                        if distanceMatrix[indicesTwoDatapoints[0], indicesTwoDatapoints[1]] < distanceSingleLink:
                            distanceSingleLink = distanceMatrix[indicesTwoDatapoints[0], indicesTwoDatapoints[1]]
                if linkageMethod == 'average':
                    totalAvgDistance = distance / (len(combo[0]) * len(combo[1]))
                    if totalAvgDistance < distToCluster:
                        distToCluster = totalAvgDistance
                        dataPointsToCluster = combo
                if linkageMethod == 'complete':
                    if distance < distToCluster:
                        distToCluster = distance
                        dataPointsToCluster = combo
                if linkageMethod == 'single':
                    if distanceSingleLink < distToCluster:
                        distToCluster = distanceSingleLink
                        dataPointsToCluster = combo
            clusterIndicesMergedList.append(dataPointsToCluster)
            clusterList = clusterList.copy()
            for _index, elem in enumerate(clusterList):
                if elem == dataPointsToCluster[0]:
                    clusterList[_index] = clusterList[_index] + dataPointsToCluster[1]
                if elem == dataPointsToCluster[1]:
                    clusterList.pop(_index)
            clusteringOverIterations.append(clusterList)
        return [clusteringOverIterations, pd.DataFrame(distanceMatrix), clusterIndicesMergedList]

    def drawHierarchicalClustering(hierarClusterOutcome, figsize=(25, 8), title='Plot', labels=None):
        clusterListX = hierarClusterOutcome[0]
        clusteredPerStepX = hierarClusterOutcome[2]
        xLabels = np.array(list(itertools.chain(*clusterListX[-1])))
        _fig, _ax = plt.subplots(figsize=figsize)
        _ax.set_xticks(range(0, len(xLabels)))
        if not labels is None:
            labels = np.array(labels)
            if len(labels) == len(xLabels):
                labels = labels[xLabels]
                _ax.set_xticklabels(labels, rotation=90)
            else:
                print('Labels supplied should be of same length as the amount of data points!')
                return None
        else:
            _ax.set_xticklabels(xLabels)
        _ax.margins(y=0)
        heightPerDataPointPreviousStep = np.array([0] * len(xLabels))
        for i, clusterStep in enumerate(clusteredPerStepX):
            pos1Positions = np.array([np.where(xLabels == elem)[0] for elem in clusterStep[0]])
            pos1Avg = np.mean(pos1Positions)
            pos1ClustSize = len(pos1Positions)
            pos2Positions = np.array([np.where(xLabels == elem)[0] for elem in clusterStep[1]])
            pos2Avg = np.mean(pos2Positions)
            pos2ClustSize = len(pos2Positions)
            heightEnd = max(pos1ClustSize, pos2ClustSize)
            _ax.plot([pos1Avg, pos1Avg], [heightPerDataPointPreviousStep[pos1Positions[0][0]], heightEnd], color='black')
            _ax.plot([pos2Avg, pos2Avg], [heightPerDataPointPreviousStep[pos2Positions[0][0]], heightEnd], color='black')
            _ax.plot([pos1Avg, pos2Avg], [heightEnd, heightEnd], color='black')
            heightPerDataPointPreviousStep[np.ravel(pos1Positions)] = heightPerDataPointPreviousStep[np.ravel(pos1Positions)] + (heightEnd - heightPerDataPointPreviousStep[pos1Positions[0][0]])
            heightPerDataPointPreviousStep[np.ravel(pos2Positions)] = heightPerDataPointPreviousStep[np.ravel(pos2Positions)] + (heightEnd - heightPerDataPointPreviousStep[pos2Positions[0][0]])
        _ax.set_ylim(0, max(heightPerDataPointPreviousStep) + 1)
        _fig.suptitle(title)
        return _fig

    def linAlgRegHypothesis(data, thetas):
        data = np.array(data)
        oneFeatToAdd = np.ones(len(data))
        newFeatArray = np.c_[oneFeatToAdd, data]
        predictions = newFeatArray @ thetas
        return predictions

    def linAlgGradientDescent(x, y, thetas, alpha):
        m = len(x)
        if thetas.ndim != 2:
            thetas = thetas[:, np.newaxis]
        preds = linAlgRegHypothesis(x, thetas)
        if preds.shape != (m, 1):
            preds = preds[:, np.newaxis]
        if y.ndim != 2:
            y = y[:, np.newaxis]
        errors = preds - y
        gradientSummation = errors.T @ np.c_[np.ones(len(errors)), x]
        finalGradientSteps = alpha / m * gradientSummation
        newThetas = thetas - finalGradientSteps.T
        return newThetas

    return calcAbsDist, calcEucliDist, drawHierarchicalClustering, hierarCluster, linAlgGradientDescent, linAlgRegHypothesis, makeKMeanClusters


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## K-means for image compression

    It is not so that dimension reduction and clustering are entirely unrelated. If you have 100 samples with 10 features each, and you believe (after the iterative clustering workflow) that you can really cluster the data clearly into, say, 3 clusters, then you can use the cluster centroids to represent the data and in principle can thus compress the differences you are interested in into these three clusters.

    A nice visual way of looking at this is image compression using K-means clustering. Pixels in images all have 3 features, their R, G and B values, which normally range between 0 and 255 inclusive. If we cluster all these pixels into, say, 32 clusters, we can then replace each pixel with the value of the centroid of the cluster it belongs to. This can really compress an image while still showing the most important features.

    Below, I load in an image of a cat, show it, and show a 3D plot of (some of the >3 million) pixel values. Go to the next cell to read what you need to do.
    """)
    return


@app.cell
def _(np, plt, random):
    catPic = plt.imread(str(Path(__file__).parent / 'CatImage.jpg'))
    plt.imshow(catPic)
    rValues = np.ravel(catPic[:, :, 0])[:, np.newaxis]
    gValues = np.ravel(catPic[:, :, 1])[:, np.newaxis]
    bValues = np.ravel(catPic[:, :, 2])[:, np.newaxis]
    featMatCat = np.hstack([rValues, gValues, bValues])
    _fig = plt.figure(figsize=(10, 10))
    _ax = _fig.add_subplot(projection='3d')
    random.seed(42)
    indicesToPlot = random.sample(range(0, len(featMatCat)), len(featMatCat))
    _ax.scatter(featMatCat[indicesToPlot, 0], featMatCat[indicesToPlot, 1], featMatCat[indicesToPlot, 2], alpha=0.5)
    _ax.set_xlabel('Red')
    _ax.set_xlim((0, 255))
    _ax.set_ylabel('Green')
    _ax.set_ylim((0, 255))
    _ax.set_zlabel('Blue')
    _ax.set_zlim((0, 255))
    _catImgFig = plt.gcf()
    return catPic, featMatCat, _catImgFig, _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Doing compression with K-means
    Okay, now it's up to you to:
    * Perform K-means clustering on the data, using K = 32, and using K = 16. I recommend you use sklearn's implementation: `KMeans`(see [here](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)). I did it with our own K-means implementation, but that really drove home the point of how K-means for large datasets requires 1. a _very_ efficient implementation and 2. a smart way of picking the initial centroids. Otherwise it takes a **_long_** time. Don't do what I did, use sklearn!
    * Make a new `featMatCat` (call it whatever you want). Here, replace each pixel value with the value of its closest centroid.
    * Now, [reshape](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html#) this new matrix in the shape of `catPic`.
    * Then, use `np.round(yourMatrix).astype(int)`. This makes sure you get integers between 0-255. The centroid coordinates are often floats, but a pixel intensity of 55.675 is not defined, for instance!
    * Finally, use `plt.imshow()` and `plt.show()` to show the compressed picture.
    """)
    return


@app.cell
def _(KMeans, catPic, featMatCat, np, plt):
    # '%matplotlib inline' command supported automatically in marimo
    # your answer here

    # answer
    # KMeansOutcome32 = makeKMeanClusters(featMatCat, 32, funName = "calcEucliDist", maxIter = 20, nClusteringsToPerform = 5)
    # KMeansOutcome16 = makeKMeanClusters(featMatCat, 16, funName = "calcEucliDist", maxIter = 20, nClusteringsToPerform = 5)
    kMeans16 = KMeans(n_clusters=16).fit(featMatCat)
    kMeans32 = KMeans(n_clusters=32).fit(featMatCat)
    featMatCat32 = kMeans32.cluster_centers_[kMeans32.labels_, :]
    reshapedFeatMat32 = np.reshape(featMatCat32, catPic.shape)
    plt.imshow(np.round(reshapedFeatMat32).astype(int))
    _fig32 = plt.gcf()
    featMatCat16 = kMeans16.cluster_centers_[kMeans16.labels_, :]
    reshapedFeatMat16 = np.reshape(featMatCat16, catPic.shape)
    plt.figure()
    plt.imshow(np.round(reshapedFeatMat16).astype(int))
    _fig16 = plt.gcf()
    return _fig32, _fig16


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you see
    If all goes well, you'll see that the image becomes more gray, and the background colours become more blurry and chaotic, but that otherwise much of the detail is kept. If you were to save this to disk, you'd need a dictionary with the 16 or 32 centroid values, and then each pixel would just refer to one of those values. That could change the file size by a factor ~6 for the 16 colour case, which is pretty nice if you want to store thousands of images. You can probably imagine that, nevermind the compression, if we want to train a neural network to differentiate between cats and dogs, images compressed like this would still be plenty good enough to train it. But you'd have 6 times less disk space usage!
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Functionalising PCA and projecting back

    In the morning practical you got some familiarity with PCA. Now, let's implement it as a function ourselves, and also project data points back from the reduced PCA space to the original space. We won't be using svd, just `np.linalg.eig`.
    Up to you to:
    * Define a function called `doPCA` that takes in a **normalised** data matrix.
    * Have it calculate the covariance matrix using $X^T \cdot X$
    * It should return a list of 1. ordered eigenvalues (high to low), 2. ordered eigenvectors (in the order of the eigenvalues) and 3. The PCA projection of that data matrix, without reducing the dimensions (so just the rotation of the full space, i.e. all the PCs).
    * Test it on X supplied below.
    * Plot a 3D scatterplot of the original data and the PCA data.

    Hints:
    * For 3D plotting, just copy the code from above and change it.
    * Use the `argsort` trick from the short practical to sort correctly.
    """)
    return


@app.cell
def _(make_classification, np, plt):
    # '%matplotlib notebook' command supported automatically in marimo
    _X, _y = make_classification(n_samples=100, n_features=3, n_informative=2, n_redundant=0, n_classes=2, hypercube=False, random_state=42)
    XStd = np.std(_X)
    XMean = np.mean(_X)
    XNorm = (_X - XMean) / XStd

    def doPCA(XNorm):
        np.testing.assert_almost_equal(np.mean(XNorm), np.array([0] * np.shape(XNorm)[1]), decimal=2, err_msg='Data should be mean-centered!', verbose=True)
        covMat = XNorm.T @ XNorm
        eigenvalues, eigenvectors = np.linalg.eig(covMat)
        indicesForSorting = eigenvalues.argsort()[::-1]
        eigenvalues = eigenvalues[indicesForSorting]
        eigenvectors = eigenvectors[:, indicesForSorting]
    # your answer here
        projectedData = XNorm @ eigenvectors
        return [eigenvalues, eigenvectors, projectedData]
    # answer
    _eigVals, eigVecs, projData = doPCA(XNorm)
    _fig = plt.figure(figsize=(10, 10))  # check that this is really mean-centered data
    _ax = _fig.add_subplot(projection='3d')
    _fig.suptitle('Original Data')
    _ax.scatter(XNorm[:, 0], XNorm[:, 1], XNorm[:, 2])
    _ax.set_xlabel('Feat 1')
    _ax.set_ylabel('Feat 2')
    _ax.set_zlabel('Feat 3')
    _figOrig = plt.gcf()
    _fig = plt.figure(figsize=(10, 10))
    _ax = _fig.add_subplot(projection='3d')
    _fig.suptitle('Projected Data')  ##this (arg)sorts in descending order. See: https://stackoverflow.com/questions/16486252/is-it-possible-to-use-argsort-in-descending-order
    _ax.scatter(projData[:, 0], projData[:, 1], projData[:, 2])
    _ax.set_xlabel('PC 1')
    _ax.set_ylabel('PC 2')
    _ax.set_zlabel('PC 3')
    # making a 3D plot
    return XNorm, doPCA, eigVecs, projData, _figOrig, _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Projecting back and reducing the dimensionality

    What you might see in the 3D plots is...that you can't quite know whether this is the same data. It is, but you can't see it.

    We'd like to be able to go back from the PCA projection to the original data. If you keep all the PCs, then of course the data you get back is exactly the same: all you've done is rotated the data, making new axes that follow a certain recipe of linear combinations of the old axes. If you've reduced the dimensions, then there will be errors: you removed dimensions along which there can be variance. In the 3D case here, you map from 3D to a 2D plane, and if you try to map back to 3D then..well..there's no variation along the 3rd dimension in your reconstruction, while there might have been some in the actual data.

    The idea, or goal in reality of course is that, while yes, you may lose 5% of the variance, if that allows you to remove 50 of 100 dimensions, that's a _pretty darn good_ deal. So, let's get to it. You need to make two functions:

    1. `dimReducePCA()` which takes in `projectedData`, `eigenvectors`, and `nDims`, and returns only the nDims first dimensions from the projected data, and the first nDims eigenvectors (PC recipes) corresponding to it.

    2. `reconstructPCA()` which takes in `projectedData` and `eigenVectors`, and returns $(eigenVectors \cdot projectedData^T)^T$. This gives you back your original coordinates. Note: this is linear algebra, so use @.

    * Finally, run `reconstructPCA` on the unaltered output features from your `doPCA` function. Check that the output is equal to `XNorm` using `numpy.allclose` [click](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html).
    """)
    return


@app.cell
def _(XNorm, eigVecs, np, projData):
    # your answer here


    # answer
    def dimReducePCA(projectedData, eigenVectors, nDims):
        if nDims <= 0:
            print("Error: should select at least 1 dimension!")
            return None

        return [projectedData[:, 0:nDims], eigenVectors[:, 0:nDims]]


    def reconstructPCA(projectedData, eigenVectors):
        return (eigenVectors @ projectedData.T).T


    print(np.allclose(reconstructPCA(projData, eigVecs), XNorm))
    # print(reconstructPCA(projData, eigVecs))
    # print(XNorm)
    return dimReducePCA, reconstructPCA


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Reconstructing from 2D and 1D

    So how are we doing when we actually do what we want to use PCA for: reducing dimensions? Let's (visually) find out!
    * Use `dimReducePCA` with `nDims=2` on the output of your `doPCA` function.
    * Then, perform `reconstructPCA` on this reduced data.
    * Finally, plot a 3D plot with the original data in blue, and the reconstructed data in red. Visually, how are you doing?
    * Do the same for dimension reduction for just one dimension, and plot these points in orange.

    Hints:
    * If you are confused about this reconstruction magic, read [this](https://stats.stackexchange.com/a/229093).
    * Again, copy the 3D-plotting code from above, just add a second call to `ax.scatter`.
    """)
    return


@app.cell
def _(XNorm, dimReducePCA, eigVecs, plt, projData, reconstructPCA):
    # your answer here
    projDataReduce, eigVecsReduce = dimReducePCA(projData, eigVecs, nDims=2)
    reconstruct2D = reconstructPCA(projDataReduce, eigVecsReduce)
    # answer
    projDataReduce1D, eigVecsReduce1D = dimReducePCA(projData, eigVecs, nDims=1)
    reconstruct1D = reconstructPCA(projDataReduce1D, eigVecsReduce1D)
    _fig = plt.figure(figsize=(10, 10))
    _ax = _fig.add_subplot(projection='3d')
    _fig.suptitle('Real and projected data')
    _ax.scatter(XNorm[:, 0], XNorm[:, 1], XNorm[:, 2], c='blue', label='actual data')
    # plot
    _ax.scatter(reconstruct2D[:, 0], reconstruct2D[:, 1], reconstruct2D[:, 2], c='red', label='reconstructed data from 2 PCs')
    _ax.scatter(reconstruct1D[:, 0], reconstruct1D[:, 1], reconstruct1D[:, 2], c='orange', label='reconstructed data from 1 PC')
    _ax.set_xlabel('Feat 1')
    _ax.set_ylabel('Feat 2')
    _ax.set_zlabel('Feat 3')
    _ax.legend()
    return _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you'll see

    You'll see that the red points you make all lie on a 2D hyperplane within the space. This is logical: we removed a PC from the data, so we can't get that third dimension back. If we look at this hyperplane from the side, it should look something like this: ![example](exampleDimRed.png).
    With 1D projection included, you get this, with a line through the 3D space: ![example2](exampleDimRed2.png)

    ## What we want
    With this knowledge, we can think about what we want from our PCA. We want a compression into fewer dimensions that keeps as much of the variation as possible. For each of the reconstructed points, we can calculate how wrong it is: this is just the sum of square (Euclidean) distances. So the average error of all the reconstructed points is:
    $$
    \frac{1}{m}\cdot \sum_{i=1}^m||x^{(i)}-x^{(i)}_{reconstructed}||^2
    $$

    The total variance in the data is just the average of the sum of the distance from each point to zero:
    $$
    \frac{1}{m}\cdot \sum_{i=1}^m||x^{(i)}||^2
    $$

    Usually we say something like: 'we want to keep 90% of the variance in the data'. So what does that translate to? Well, the reconstruction error _is_ the part of the variance that you now no longer capture: it's the variance you have lost because you have reduced your dimensions. So if you want to keep 90% of the variance, that comes out to:
    $$
    \frac{\frac{1}{m}\cdot \sum_{i=1}^m||x^{(i)}-x^{(i)}_{reconstructed}||^2}{\frac{1}{m}\cdot \sum_{i=1}^m||x^{(i)}||^2} <= 0.10
    $$
    Or in words: I want to choose my # of dimensions to keep _k_, _such that_ I don't lose more than 10% of the variance.

    Written like this, it seems like you'd have to calculate this quantity for every k, until the criterion is satisfied. Luckily for us, and as you know, this is not the case. We can simply divide the eigenvalue for a principal component (eigenvector) by the sum of eigenvalues. Then we cumulatively sum the %variance explained and choose the #PCs k such that it's >= 90%.

    In the code cell below, calculate the cumulative % variance explained by the 3 PCs in this sample data. [Hint](https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html).
    """)
    return


@app.cell(hide_code=True)
def _(mo, Path):
    mo.image(str(Path(__file__).parent / "exampleDimRed.png"), width=400)
    mo.image(str(Path(__file__).parent / "exampleDimRed2.png"), width=400)
    return


@app.cell
def _(XNorm, doPCA, np):
    _eigVals, eigVecs_1, projData_1 = doPCA(XNorm)
    eigValTotal = np.sum(_eigVals)
    varianceExpPerPC = [elem / eigValTotal * 100 for elem in _eigVals]
    np.cumsum(varianceExpPerPC)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Application of PCA to ecological data

    Now, let's apply PCA to some ecological data. Below, I load in data describing vegetation plots in an Alpine location. See [here](https://www.davidzeleny.net/anadat-r/doku.php/en:data:aravo) for more info, if you want. Now, in these vegetation plots, many different species of plant can be present. As well, certain characteristics of the plot are logged: day of snowfall and incline, for instance.

    It is up to you to:
    * Do PCA on the data (don't forget to normalise!)
    * Plot the 2D reconstruction of the data, complete with variance explained on each PC.
    * Deduce which factors explain most of the variance in this data. For this, look into the eigenvectors of PC1 and PC2: the absolute max element(s) of these eigenvectors are apparently the variables in the original data that most contribute to the separation of these datapoints along these axes! For our purposes here, take the 2 largest values (negative or positive) in each eigenvector and see what this tells you.

    Hints:
    * If you want np.arrays, use `np.array(df.to_numpy(), np.float64)`. To get columns: `df.columns`. To get the sample names, use `df.iloc[:,0]`
    * If you want to exclude the column with plot names, use something like `df.iloc[:,1:]`.
    * If you can't crack how to look in the eigenvectors for the maximum absolute elements, then look in the answers.
    """)
    return


@app.cell
def _(dimReducePCA, display, doPCA, np, pd, plt):
    ecoData = pd.read_csv(Path(__file__).parent / 'EcologicalData.csv')
    # I need to remove the many 0 entries, otherwise the matrix becomes noninvertible and you get complex eigenvectors
    # Don't concern yourself with this further! However, it goes to show that PCA doesn't like sparse matrices. For that
    # you need sparse PCA. Won't go into that here. See: https://medium.com/principal-component-analysis-on-a-high-dimensional/https-medium-com-pcasparsematrix-545d18efff0a
    ecoData.iloc[:, 1:] = ecoData.iloc[:, 1:] + 1
    display(ecoData.head())
    values = np.array(ecoData.to_numpy()[:, 1:], np.float64)
    # your answer here
    means = np.mean(values, axis=0)
    std = np.std(values, axis=0)
    valNorm = (values - means) / std
    eigValsEco, eigVecsEco, projDataEco = doPCA(valNorm)
    dimRedProjDataEco, dimRedEigVecsEco = dimReducePCA(projDataEco, eigVecsEco, nDims=2)
    _fig, _ax = plt.subplots(figsize=(8, 8))
    _ax.scatter(dimRedProjDataEco[:, 0], dimRedProjDataEco[:, 1])
    xVar = eigValsEco[0] / np.sum(eigValsEco) * 100
    yVar = eigValsEco[1] / np.sum(eigValsEco) * 100
    _ax.set_xlabel('PC1 ' + str(np.round(xVar, 2)) + '% variance explained')
    _ax.set_ylabel('PC2 ' + str(np.round(yVar, 2)) + '% variance explained')
    for i in range(0, dimRedEigVecsEco.shape[1]):
        eigVec = dimRedEigVecsEco[:, i]
        sorting = np.argsort(np.abs(eigVec))[::-1]
        maxOneIndex = sorting[0]
        maxOneName = ecoData.iloc[:, 1:].columns[maxOneIndex]
    # loop over the eigenvectors, which are the columns.
        maxOneValue = eigVec[maxOneIndex]
        secondMaxIndex = sorting[1]
        secondMaxName = ecoData.iloc[:, 1:].columns[secondMaxIndex]
        secondMaxValue = eigVec[secondMaxIndex]
        print('PC' + str(i + 1))
        print(maxOneName + ' : ' + str(maxOneValue))
        print(secondMaxName + ' : ' + str(secondMaxValue))
    return _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Outcome

    If all goes well, you should see that PC1 mainly concerns itself with the day of snow melting and a plant called Kobresia myosuroides (Vill.) Fiori, which looks like this: ![image](Kobresia.jpg).

    PC2 concerns itself with Geum montanum L. and Potentilla aurea L. The upshot here is that the eigenvectors are not just 'things you need to use to project the data to lower dimensions', but that these recipes to make the new linear combinations can tell you things. In a gene expression context, they could show you the genes whose expressions vary most among your experimental conditions (and which might thus be related), in behavioural contexts you could see in what (combinations) of behaviours chimpanzees differ most from each other, etc. The loadings (eigenvectors) are an important part of getting insight from PCA.

    Note that, for this data, the 2 axes certainly don't capture that much of the variance so you'd want a lot more PCs in actual data for ML.
    """)
    return


@app.cell
def _(mo, Path):
    mo.image(str(Path(__file__).parent / "Kobresia.jpg"), width=400)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## A close relative of PCA: MDS

    Before we move on to applying PCA in a GWAS, I want to introduce you to a close relative of PCA that we could now also easily implement. PCA works on the covariance matrix: it says how features/dimensions in your data vary by themselves (their spread) on the diagonal, and how they vary with others (all off-diagonal entries). Multi-dimensional scaling (MDS) works on a distance matrix. Other than that, it is **exactly the same**. So, just like PCA, you take the distance matrix, and calculate eigenvalues and eigenvectors, and project down to fewer dimensions. Thus, whereas PCA makes new linear combinations of the old dimensions, where every dimension has the maximum of variance and is not correlated with each other PCA axis, so MDS works on a _distance matrix_ and tries to preserve high-dimensional distances in lower-dimensional space. It works linearly, however, unlike the graph-based and highly impressive UMAP. It turns out that **for Euclidian distance, PCA and MDS are the same**. But for other distance measures, they are distinct.

    * Watch the end of [this video by StatQuest](https://youtu.be/GEn-_dAyYME?t=409)
    * Read the beginning of [this Wikipedia article](https://en.wikipedia.org/wiki/Multidimensional_scaling) (i.e. only the introduction).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## When to use what

    So why would you use PCA or MDS? Well, PCA gives you uncorrelated dimensions that capture most of the variance, and works on the covariance matrix. MDS works on the basis of pairwise distances, and tries to make a geometric embedding such that these distances are preserved. We'll do PCA and MDS on some spatial data, specifically, European cities and their coordinates. Below, I perform MDS. Your job is to perform PCA on the data and compare. Up to you to:

    * Take the 2 features (latitude and longitude) and perform PCA on them and plot the cities in these new dimensions.
    * As labels of the points, use the city names. Use `ax.annotate` [here](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.annotate.html?highlight=annotate#matplotlib.axes.Axes.annotate) instead of `ax.scatter`.
    """)
    return


@app.cell
def _(display, doPCA, np, pd, plt):
    cityDataEurope = pd.read_csv(Path(__file__).parent / 'Cities.csv')
    display(cityDataEurope.head())
    from sklearn.manifold import MDS
    latLongDataOnly = cityDataEurope.iloc[:, 2:4].to_numpy()
    cityNames = cityDataEurope.loc[:, 'city'].to_numpy()
    embedding = MDS(n_components=2)
    embeddedCities = embedding.fit_transform(latLongDataOnly)
    _fig, _ax = plt.subplots(figsize=(15, 15))
    _ax.set_xlim((np.min(embeddedCities[:, 0]), np.max(embeddedCities[:, 0])))
    _ax.set_ylim((np.min(embeddedCities[:, 1]), np.max(embeddedCities[:, 1])))
    for _index, _row in enumerate(embeddedCities):
        _ax.annotate(cityNames[_index], (_row[0], _row[1]))
    _fig.suptitle('MDS projection. You sort of see the geography of Europe, though flipped in a way')
    _figMDS = plt.gcf()
    _fig, _ax = plt.subplots(figsize=(15, 15))
    europeMap = plt.imread(str(Path(__file__).parent / 'map-of-europe-with-capitals.jpg'))
    _fig.suptitle('Map of Europe with capitals')
    _ax.imshow(europeMap)
    _figMap = plt.gcf()
    latLongDataMean = np.mean(latLongDataOnly, axis=0)
    latLongDataStd = np.std(latLongDataOnly)
    normLocData = (latLongDataOnly - latLongDataMean) / latLongDataStd
    eigVal, EigVec, projData_2 = doPCA(normLocData)
    _fig, _ax = plt.subplots(figsize=(15, 15))
    for _index, _row in enumerate(projData_2):
        _ax.annotate(cityNames[_index], (_row[0], _row[1]))
    _ax.set_xlim((np.min(projData_2[:, 0]), np.max(projData_2[:, 0])))
    _ax.set_ylim((np.min(projData_2[:, 1]), np.max(projData_2[:, 1])))
    _fig.suptitle('PCA plot')
    return MDS, cityDataEurope, cityNames, latLongDataOnly, _figMDS, _figMap, _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you see

    It might not look it, but these are equivalent ways of showcasing the pairwise distances in two dimensions. A hint that they're the same is, for instance, that Graz is in the middle in both maps. Of course, it doesn't look like reality, but that's because we're doing this only based on distances or correlations, not on other properties, like how it relates to the rest of the world, or from which side we usually look at our map projections and find it logical to think about them.

    Now PCA stays PCA, but for MDS we could make a map that shows something else. For example, say that you're a purist who only wants to travel in straight lines (we're assuming that the Earth is flat for now, emphasis on _assuming_ and not _believing_) in the 4 cardinal directions. Then we could use the L1 norm or absolute distance. Let's do that and see how close different cities are then:
    """)
    return


@app.cell
def _(
    MDS,
    calcAbsDist,
    cityDataEurope,
    cityNames,
    itertools,
    latLongDataOnly,
    np,
    plt,
):
    distMatEuropeCities = np.zeros(shape=(len(cityDataEurope), len(cityDataEurope)))
    for rowIndex, _colIndex in itertools.product(list(range(0, len(distMatEuropeCities))), repeat=2):
        distMatEuropeCities[rowIndex, _colIndex] = float(np.ravel(calcAbsDist(latLongDataOnly[rowIndex, :][np.newaxis, :], latLongDataOnly[_colIndex, :][np.newaxis, :]))[0])
    embeddingLOne = MDS(n_components=2, dissimilarity='precomputed')
    manhattanMDS = embeddingLOne.fit_transform(distMatEuropeCities)  # print(latLongDataOnly[rowIndex,:][:,np.newaxis])
    _fig, _ax = plt.subplots(figsize=(15, 15))
    _ax.set_xlim((np.min(manhattanMDS[:, 0]), np.max(manhattanMDS[:, 0])))
    _ax.set_ylim((np.min(manhattanMDS[:, 1]), np.max(manhattanMDS[:, 1])))
    for _index, _row in enumerate(manhattanMDS):
        _ax.annotate(cityNames[_index], (_row[0], _row[1]))
    _fig.suptitle('MDS projection. Now with absolute distances')
    return _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Result

    It looks somewhat different, but not too much. In the end, what you need to remember is that there are more (linear) methods than just PCA. PCA is or making uncorrelated dimensions that keep most variance, and so perfect for something like machine learning. MDS, on the other hand, is better when you want to make a projection to fewer dimensions that respects high-dimensional distances. The hot newcomer algorithm on the scene for that (which is non-linear) is [UMAP](https://pair-code.github.io/understanding-umap/), which we won't go into. Something else to look into might be [ivis](https://bering-ivis.readthedocs.io/en/latest/).

    For now, however, let's return to PCA.

    ## PCA and GWAS

    In our mini-GWAS on Monday, I noted that there were many simplifications and liberties used. Not only did I add _very strong_ signal manually and trim the dataset drastically, I also had a dataset that included only people of European descent. For more power and/or generalisability, ideally you have samples from many ethnic groups. However, as you might imagine, this leads to issues: when we are looking at SNPs and their effect on BMI, if a certain subpopulation is overrepresented in _cases_ (i.e. people with high BMI), then we might get spurious hits: SNPs that are just more present in that subpopulation due to genetic ancestry, but have nothing to do with the condition. The text in box 4 from [this 2006 review paper](https://www.nature.com/articles/nrg1916) explains:

    ![PS](PopStruct.PNG)

    What do we expect for these subgroups? They will have rather large variance in SNPs among them: it's logical that people from South America will, on average, differ quite a lot in alleles they have at SNP sites from people from North-East Russia or Japan. With PCA, we have in our hands a technique that can easily create the dimensions along which samples vary most. Do you see where I am going with this? If we perform PCA, and include the PCA in our linear regressions in addition to the value for the actual SNP at hand (something like $\theta_0 \cdot 1 + \theta_1 \cdot PC1 + \theta_2 \cdot PC2 + \theta_3 \cdot PC3 + \theta_4 \cdot PC4 + \theta_5 \cdot SNP_{count}$), then we can fit our linear regressions _while correcting for the dominant population structure in the data_.

    Of course, in that case we don't care about the magnitude of $\theta_1$ until $\theta_4$, we are still only interested in how the numerical trait (BMI) increases or decreases with the number of opposite alleles at a certain SNP location (0,1 or 2), which is $\theta_5$. But by including the other parameters, we can know that there's an effect of this SNP even when correcting for population structure. Newer methods may exist, so in real research situations you should search those out and/or use Plink. [Here](https://www.nature.com/articles/ng1847) is the 2006 paper that proposed this method of using PCs.

    In fact, population stratification is a bit of a misnomer: this will happen also if you just sequence people from some village in the vicinity of Graz versus those in, say, Utrecht. Anytime there's this shared ancestry, that confounds the generality. So we should also use something to correct for that in a European population:

    ![image](popStructComment.png)
    """)
    return


@app.cell
def _(mo, Path):
    mo.image(str(Path(__file__).parent / "popStructComment.PNG"), width=500)
    return


@app.cell
def _(mo, Path):
    mo.image(str(Path(__file__).parent / "PopStruct.PNG"), width=500)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data provenance

    I took the same data as I used on Monday, but rather than putting synthetic signal into random SNPs, I put signal into 20 real SNPs known to influence BMI and obesity, chief of which is the FTO gene. I got these top 20 SNPs from [a 2020 paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7720118/) analysing the applicability of SNPs found to influence BMI in the general European population (specifically, the Hungarian general population) to the Roma subpopulation in Hungary.

    ## Assignment

    Below, I generate data that has signal in ~20 SNPs, out of ~200. It is up to you to:
    * Eliminate NaNs using by setting them to have the reference allele (i.e. 0).
    * Perform PCA on the feature matrix of SNPs (`X`). Plot a PCA plot of the projection of all samples (people) into 2D. Label the axes with the %variance explained. Do there seem to be clumped subpopulations of people?
    * Keep the 2 first principal components. You will use these as extra variables in your multivariate linear regression.
    * Do the linear regression for each SNP and save the resulting thetas. Don't forget normalisation. You can use the function `linAlgGradientDescent(x, y, thetas, alpha)`. You should include the PCs in the feature matrix!
    * Calculate the standard error and the p-value using the function supplied, order by magnitude (small to large) and see whether the top 14 SNPs you get are indeed the signal put in. Hopefully you should do slightly better than Monday because we are now correcting for some covariates (though not, unfortunately, for age or ...). However, if the population is very homogeneous, then that affect won't be there.
    """)
    return


@app.cell
def _(display, pd, read_plink1_bin):
    plinkBase = Path(__file__).parent.parent.parent / "Day1" / "Practical_1"
    euroGWASData = read_plink1_bin(
        str(plinkBase / "HapMap_3_r3_1.bed"),
        str(plinkBase / "HapMap_3_r3_1.bim"),
        str(plinkBase / "HapMap_3_r3_1.fam"),
        verbose=True,
    )

    BMISNPs = pd.read_csv(Path(__file__).parent / "TwentyTopBMIAssociatedSNPs.csv")
    display(BMISNPs)
    return BMISNPs, euroGWASData


@app.cell
def _(BMISNPs, display, euroGWASData, np, random, xarray):
    random.seed(42)
    downsizedData = euroGWASData[:, random.sample(range(0, euroGWASData.shape[1]), 200)]
    columnsWithoutVariation = np.all(downsizedData.values == downsizedData.values[0, :], axis=0)
    downsizedData = downsizedData[:, np.invert(columnsWithoutVariation)]
    newArray = np.zeros(len(downsizedData.trait))
    downsizedDataNew = downsizedData.drop_vars('trait')
    newArray = np.random.default_rng(seed=42).normal(22.5, 1, len(newArray))
    BMISNPsInEuroData = np.where(np.isin(euroGWASData.snp, BMISNPs.SNP.values))[0]
    subsetSNPsForSignal = euroGWASData[:, BMISNPsInEuroData]
    print('SNP information Euro cohort for SNPs in the top 20 BMI-associated SNPs:')
    display(subsetSNPsForSignal)
    importantSNPsInSampleData = np.isin(BMISNPs.SNP.values, euroGWASData.snp)
    BMISNPsSubsetInEuroData = BMISNPs.iloc[importantSNPsInSampleData, :]
    print('SNPs out of the top 20 that are in the data: ')
    display(BMISNPsSubsetInEuroData)
    downsizedDataNew = xarray.concat([downsizedDataNew, subsetSNPsForSignal], dim='variant')
    print('Original random BMI values:')
    print(newArray)
    for _colIndex in range(0, subsetSNPsForSignal.shape[1]):
        currentSNPName = subsetSNPsForSignal[:, _colIndex].snp
        SNPEffect = BMISNPsSubsetInEuroData.loc[BMISNPsSubsetInEuroData.SNP == currentSNPName, ['Beta_HG']].values
        SNPEffect = np.ravel(SNPEffect)
        twoAlleles = np.where(subsetSNPsForSignal[:, _colIndex].values == 2.0)
        oneAllele = np.where(subsetSNPsForSignal[:, _colIndex].values == 1.0)
        noMuts = np.where(subsetSNPsForSignal[:, _colIndex].values == 0.0)
        newArray[twoAlleles] = newArray[twoAlleles] + np.random.default_rng().normal(SNPEffect * 2, 0.1, len(twoAlleles))
        newArray[oneAllele] = newArray[oneAllele] + np.random.default_rng().normal(SNPEffect, 0.1, len(oneAllele))
    downsizedDataNew['BMI'] = ('sample', newArray)
    print('Final BMI values with SNP effects:')
    print(downsizedDataNew['BMI'])
    _X = downsizedDataNew.values
    _y = downsizedDataNew['BMI'].values
    return BMISNPsSubsetInEuroData, downsizedDataNew


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Below, write your code. Repeat of coding part of assignment:
    Above, I have generated BMI values (`y`) and SNP counts (`X`). It is up to you to:
    * Eliminate NaNs using by setting them to have the reference allele (i.e. 0).
    * Perform PCA on the feature matrix of SNPs (`X`). Plot a PCA plot of the projection of all samples (people) into 2D. Label the axes with the %variance explained. Do there seem to be clumped subpopulations of people?
    * Keep the 2 first principal components. You will use these as extra variables in your multivariate linear regression.
    * Do the linear regression for each SNP and save the resulting thetas. Don't forget normalisation. You can use the function `linAlgGradientDescent(x, y, thetas, alpha)`. You should include the PCs in the feature matrix!
    * Calculate the standard error and the p-value using the function supplied, order by magnitude (small to large) and see whether the top 14 SNPs you get are indeed the signal put in. Hopefully you should do slightly better than Monday because we are now correcting for some covariates (though not, unfortunately, for age or ...). However, if the population is very homogeneous, then that affect won't be there.

    Hints:
    * `linAlgGradientDescent` uses `linAlgRegHypothesis`, which automatically appends a column of 1s to the front. So you don't need to do anything for $\theta_0$ to be correctly multiplied with 1.
    * Take it in parts. First simply do the PCA like you did before. Then, make the features you'd need for 1 SNP to do the linear regression. Then implement this in the gradient descent loop (of which you are given a part) to actually perform it.
    * When using the PCs as features, make sure to normalise them as well: they too should have unit variance and mean 0! (just use `(data - np.mean(data, axis = 0))/np.std(data, axis = 0)`).
    * Look what you did on the afternoon of day 1. This is very similar. As always, if you're stuck, check the answers!
    """)
    return


@app.cell
def _(
    BMISNPsSubsetInEuroData,
    dimReducePCA,
    display,
    doPCA,
    downsizedDataNew,
    linAlgGradientDescent,
    linAlgRegHypothesis,
    np,
    pd,
    plt,
    scipy,
):
    # note: since you'll be doing multivariate linear regression, you need to specify where in the theta vector
    # the beta (slope) is.
    # For example, if you do your linear regression as:
    # 1 * theta0 + SNPcount * theta1 + PC1 * theta2 + PC3 * theta3, then the posBeta should be 1.
    # If you don't fill this in, you'll get p-values for the 2 PCs too. Also fine, just need to select the appropriate ones later.
    _X = downsizedDataNew.values
    SNPNames = downsizedDataNew.snp.values
    _y = downsizedDataNew['BMI'].values
      # the #SNPs each person has at each position, 165 people by ~192 SNPs
    def calcPValuesRegSlope(X, y, thetas, posBeta=None):  # name for each column of X
        """Skips calculation for the significance of the intercept (i.e. it being sig. different from 0,  # BMI values for each person, (165,) (1D-array)
        as it's the relation between BMI and the SNP we are interested in. Assumes theta as a vector (2D numpy array) of
        n_thetas by 1 (so 2 rows, 1 column for univariate linear regression)"""
        m = len(X)
        if posBeta is None:
            thetasToCalc = thetas[1:, :]
            featureOffset = 0
        else:
            thetasToCalc = thetas[posBeta:posBeta + 1, :]
            featureOffset = posBeta - 1  # calculate p-values for every theta except the intercept
        preds = linAlgRegHypothesis(X, thetas)
        if not y.ndim > 1:
            y = y[:, np.newaxis]
        sumSquareErrorsPred = np.sum(np.square(np.array(preds) - y))  # keep 2-D so enumerate yields rows
        stdErrors = []
        tStats = []
        pVals = []  # print(preds)
        for _index, theta in enumerate(thetasToCalc):  # print(y)
            featureCol = X[:, _index + featureOffset]
            sumSquaresFeature = np.sum(np.square(featureCol - np.mean(featureCol)))
            stdError = np.sqrt(1 / (m - len(thetas)) * (sumSquareErrorsPred / sumSquaresFeature))  # print(X)
            tStat = (theta / stdError)[0]
            pVal = 2 * scipy.stats.t.sf(abs(tStat), m - len(thetas))
            stdErrors.append(stdError)
            tStats.append(tStat)
            pVals.append(pVal)
        df = pd.DataFrame(np.vstack([stdErrors, tStats, pVals]))
        df.set_index(pd.Index(['standard errors', 't statistics', 'p-values']), inplace=True)  # print(theta) ;print(index)
        return [pVals, df]  # per-feature sum of squares: X has one column per predictor (SNP + PCs;
    startThetas = np.array([[0], [0], [0], [0]])  # the intercept is added inside linAlgRegHypothesis), so the j-th slope
    nSteps = 30  # coefficient uses the j-th feature column directly
    alpha = 0.3
    listThetasForEachSNP = []
    for SNPIndex in range(0, _X.shape[1]):
        valsThisSNP = _X[:, SNPIndex]
        currentThetas = startThetas  # two-sided, df = m-p-1
        for step in range(0, nSteps):
            break
        break
    _X[np.isnan(_X)] = 0  # print(stdErrors)
    meanSNPs = np.mean(_X, axis=0)  # print(tStats)
    stdSNPs = np.std(_X, axis=0)  # print(pVals)
    normSNPCounts = (_X - meanSNPs) / stdSNPs
    meanBMI = np.mean(_y)
    stdBMI = np.std(_y)
    normBMI = (_y - meanBMI) / stdBMI
    eigValSNP, eigVecSNP, projDataSNP = doPCA(normSNPCounts)
    projDataSNPRed, eigVecRed = dimReducePCA(projDataSNP, eigVecSNP, nDims=2)
    varExplained = [elem / np.sum(eigValSNP) * 100 for elem in eigValSNP]
    # your answer here
    _fig, _ax = plt.subplots(figsize=(8, 8))
    _ax.scatter(projDataSNPRed[:, 0], projDataSNPRed[:, 1])
    # start for fitting the data with linear regression
    _ax.set_xlabel('PC1 (' + str(np.round(varExplained[0], 2)) + '% variance explained)')
    _ax.set_ylabel('PC2 (' + str(np.round(varExplained[1], 2)) + '% variance explained)')
    # Normalise the outcome measure!
    _ax.set_title('PCA plot of SNP counts for 165 European GWAS samples')
    meanPCs = np.mean(projDataSNPRed, axis=0)
    stdPCs = np.std(projDataSNPRed, axis=0)
    normPCs = (projDataSNPRed - meanPCs) / stdPCs
    for SNPIndex in range(0, _X.shape[1]):
        valsThisSNP = normSNPCounts[:, SNPIndex]
        valsThisSNP = np.c_[valsThisSNP, normPCs]
        currentThetas = startThetas
        for step in range(0, nSteps):  # do something
            newThetas = linAlgGradientDescent(valsThisSNP, normBMI, currentThetas, alpha)
            currentThetas = newThetas
        listThetasForEachSNP.append(currentThetas)
    thetasTogether = np.hstack(listThetasForEachSNP)
    # answer
    dataFrameThetas = pd.DataFrame(thetasTogether)
    # remove NaNs
    dataFrameThetas.columns = SNPNames
    dataFrameThetas.set_index(pd.Index(['Theta0', 'Theta1', 'Theta2', 'Theta3']), inplace=True)
    # normalise
    print('fitted parameters for each SNP:')
    display(dataFrameThetas)
    pValsPerSNP = []
    listDFs = []
    for SNPindex, thetas in enumerate(listThetasForEachSNP):
        pVal, dfInfo = calcPValuesRegSlope(np.c_[normSNPCounts[:, SNPindex], normPCs], normBMI, thetas)
        pValsPerSNP.append(pVal)
    # perform PCA and reduce dims
        listDFs.append(dfInfo)
    pValSlopesOnly = [pValList[0] for pValList in pValsPerSNP]
    addPValsToDf = pd.DataFrame(np.array(pValSlopesOnly)[np.newaxis, :])
    # get % variance explained
    addPValsToDf.columns = SNPNames
    addPValsToDf.set_index(pd.Index(['pValTheta1']), inplace=True)
    # make PCA plot
    print('fitted parameters for each SNP with p-values for theta 1 (slope):')
    display(pd.concat([dataFrameThetas, addPValsToDf]))
    indicesTopFourteenContenders = np.argsort(np.array(pValSlopesOnly))[0:14]
    # Note on plot:
    # There's not really separate subclusters, but there are some clear outliers. You see that the ethnic heterogeneity is low:
    # only small percentages of variance are explained on each axis.
    # normalise the PCs
    # showcase the thetas we get for each SNP
    # get p-values
    # we're only really interested in the p-values for the slopes. For me that is theta 1, which is the first element of
    # the pVal list you get as output from calcPValuesRegSlope
    # You'll see there's a lot of spurious hits. You would expect something like 24 'significant' p-values, but there's 68 (for me).
    # I don't know why this is, exactly. It's not important for now: in reality only very significant hits are taken into account
    # in GWAS. So let's look at the top 14 ones.
    print('SNPs with 14 top p-values where signal was put in: ' + str(np.sum(np.isin(SNPNames[indicesTopFourteenContenders], BMISNPsSubsetInEuroData.SNP.values))))  # DataFrame.append removed in pandas 2.0
    return _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Results

    In the end, you don't perform _that_ much better, or perhaps not even better at all because in this small sample data the effect of population genotypic variation/clustering due to shared descent in different groups is not strong at all. However, what you _have_ done is combined your knowledge of gradient descent, linear regression, and unsupervised learning to make a more methodically sound (although, on the whole, still  _a good deal less sound_ than real GWAS studies, it needs be said) GWAS analysis of SNPs influencing BMI.

    Of course, PCA has many more uses in the ML context rather than only removing covariates in GWAS. Its chief use is decreasing dimensionality, as you have seen. This is a very important function, guarding against overfitting, and making visualisations possible. In fact, more advanced tools like t-SNE and UMAP can benefit from first reducing the dimensionality to, say, 100 dimensions using PCA, and _then_ using them. PCA is not outdated! For a nice slide deck on PCA, t-SNE and UMAP, see [here](https://www.bioinformatics.babraham.ac.uk/training/10XRNASeq/Dimension%20Reduction.pdf).

    ## What I'd like you to remember here
    * That clustering can also be used for compression, particularly of images. However, you could also imagine data that is, for your purposes, pretty well described by just the values for 20 clusters of points, rather than the full feature matrix of 100 features for 1000 samples each, let's say. This is a relatively minor point though. The real star is:
    * How PCA works: normalising data, calculating the covariance matrix, rotating the full data to new axes which are linear combinations of the old dimensions. This minimises the projection error, and maximises the variance in each axis. Under the hood, this is done with eigenvectors and eigenvalues, or SVD.
    * That a user can then subselect any number of dimensions he or she wishes to keep, often using a cut-off of a certain % of variance kept in the data.
    * That the eigenvectors (also called loadings) inform you how much the values on each of the original dimensions contribute to the values on the new PCA axes. Features with high values here are worth looking into: apparently it's variance in them that mostly define certain PCs, so you might be able to get insights into your data!
    * That MDS is something that, you know, _exists_, and that its slight twist on PCA is that it works on a distance matrix, which allows you to use different distances that are then best preserved in lower dimensions (rather than just focussing on getting the linearly independent axes that hold most of the variance as in PCA). You could imagine that there's many different distance measures you could use between the gene expressions of 2 cells, and each would result in a different MDS plot (that can give you a different look at your data).
    * The nice possible use of PCA in GWAS (though there are other methods). GWAS focuses on many independent linear regressions (or logistic regressions for things like obese/not obese) on extremely large cohorts of people, with cases and controls. If some cases are more related, and have had similar _environmental_ exposure that caused increases in BMI (say unhealthy eating habits) that could cause spurious associations of SNPs they share with BMI. PCA, by catching the largest variations, can be used to correct for the largest variations, which are caused by changes in ancestry, removing these spurious hits.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The end

    Wow, you survived for a whole week. Given that you make about 2-3 million red blood cells per second, you went and generated between 865 and 1259 billion red blood cells during this time. Way to go! Compared to that, the achievement of learning quite a lot about ML seems somewhat minor. But you did that at _the same time_. Go you!

    As you all know, after preppyness comes the deathly serious task of filling out the

    ## Survey
    That's right, [get it while it's hot!](https://docs.google.com/forms/d/e/1FAIpQLSfJpOWtftiPXv_Q6QpaLZ6BVt3aE5DD1MuxBCXM11mPyyxrSA/viewform?usp=sf_link)
    """)
    return


if __name__ == "__main__":
    app.run()
