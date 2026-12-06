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
    ## Morning practical 1 day 4

    You'll implement your own Euclidean and absolute distance functions, and then use those to perform K-means clustering.
    """)
    return


@app.cell
def _():
    #run this cell to set things up
    import ipywidgets as widgets, numpy as np, pandas as pd
    from numpy.random import default_rng
    # '%matplotlib inline' command supported automatically in marimo
    import matplotlib.pyplot as plt
    import math
    import seaborn as sns
    from IPython.display import display, Markdown
    import sklearn
    from sklearn.datasets import make_blobs
    from pathlib import Path
    np.random.seed(42)
    return Path, default_rng, make_blobs, np, pd, plt, sns


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Defining our own Euclidean distance function

    Below, I define some sample data for you to work with. This data clearly has 3 clusters. Let's first work on implementing your own Euclidean distance function on these data points. In the code block below:

    * Define a function `calcEucliDist()` that takes two vectors as an argument.
    * Subtract the vectors from each other
    * Use `np.linalg.norm()` on the subtraction to calculate the Euclidean distance. Set `axis = 1` (we'll need that later).
    * See [here](https://kawahara.ca/what-does-the-l2-or-euclidean-norm-mean/) to understand why taking this L2-norm is indeed calculating the Euclidean distance
    * Use this function on the test vectors. The correct outcome should be $\sqrt8$.
    """)
    return


@app.cell
def _(make_blobs, np, pd, sns):
    X, _y = make_blobs(n_samples=100, n_features=2, centers=3, cluster_std=1.0, center_box=(-10.0, 10.0), shuffle=True, random_state=42, return_centers=False)
    dataFrameForPlot = pd.DataFrame(np.c_[X, _y])
    dataFrameForPlot.columns = ['Feature 1', 'Feature 2', 'Class']
    _scatterPlot = sns.scatterplot(x='Feature 1', y='Feature 2', hue='Class', palette='tab10', data=dataFrameForPlot)
    _vectorOneTest = np.array([[1, 2]])
    _vectorTwoTest = np.array([[3, 4]])

    def calcEucliDist(vectorOne, vectorTwo):
        return np.linalg.norm(vectorOne - vectorTwo, axis=1)
    #answer
    calcEucliDist(_vectorOneTest, _vectorTwoTest)
    return X, calcEucliDist, _scatterPlot


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Defining an absolute distance function

    Define a function called `calcAbsDist()` below. Have it return the absolute differences between two vectors (data points). I think you can work this out yourself now. Instead of taking the L2 norm, you simply take the sum of the absolute differences (L1-norm). This is equal to the Manhattan distance: <br> ![ManhattanVersusEuclidean](ManhattanVersusEuclidean.GIF) <br>

    Hint:
    * `np.sum()` and `np.abs()` (or give the correct argument to the `linalg.norm` function)
    """)
    return


@app.cell
def _(mo, Path):
    mo.image(str(Path(__file__).parent / "ManhattanVersusEuclidean.gif"), width=400)
    return


@app.cell
def _(np):
    _vectorOneTest = np.array([[1, 2]])
    _vectorTwoTest = np.array([[3, 4]])

    #Answer
    def calcAbsDist(vectorOne, vectorTwo):
        return np.linalg.norm(vectorOne - vectorTwo, ord=1, axis=1)  #using linalg.norm:
    calcAbsDist(_vectorOneTest, _vectorTwoTest)  #other way:  #return np.sum(np.abs((vectorOne-vectorTwo)))
    return (calcAbsDist,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Calculating distances between points and cluster centroids

    To perform K-means clustering, you want to calculate distances from all samples to the K (initial) centroids, and then assign the point to the centroid closest to it, before calculating that centroid anew, etc. As a first step, say I have 5 centroids to start with. Calculate the Euclidean distance and Manhattan distance from `X[0,:]` to the 5 centroids and print them. Check one of them manually for each metric to make sure this is done correctly!
    """)
    return


@app.cell
def _(X, calcAbsDist, calcEucliDist, np):
    _centroids = np.array([[0, 0], [1, 5], [3, 3], [-8, -5], [6, 2.5]])
    print(X[0, :])
    #answer
    print(calcEucliDist(_centroids, X[0, :]))
    print(calcAbsDist(_centroids, X[0, :]))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## First step towards K-means

    Before asking you to implement K-means outright, I want you to assign points to the closest centroid. Below, you get some random centroids and random points. Up to you to calculate the centroid each point belongs to.

    So:
    * Loop through the data points, calculating the Euclidean distance of each to all the centroids. Save this in a list. So you get a list of length n_points with 5 values for each element in the list: the distance to each of the 5 centroids.
    * Use `np.vstack()` to get a matrix of n_points by n_centroids
    * Use `np.argmin()` to find the index of the smallest distance for each point. That is: the centroid it belongs to.
    * Print this centroid assignment. Do you agree with the assignment of the final point?
    """)
    return


@app.cell
def _(calcEucliDist, np):
    _centroids = np.array([[0, 0], [1, 5], [3, 3], [-8, -5], [6, 2.5]])
    sample_data_points = np.array([[4, -3], [8, 12], [5, 2], [-20, -20], [8, 42], [0.5, 2.5]])
    dists_to_centroid_per_point = []
    #your answer here
    for data_point in sample_data_points:
    #answer 
        dists_to_centroid_per_point.append(calcEucliDist(_centroids, data_point))
    stack = np.vstack(dists_to_centroid_per_point)
    print(stack)
    # the final point is actually equidistant from 3 centroids. The default behaviour of np.argmin() is to then return the first element. 
    # That is not entirely fair, but it is also not wrong per se. Just something to keep in mind.
    print(np.argmin(stack, axis=1))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Implementing K-means clustering

    We are already set to implement K-means clustering ourselves using the functions you defined above. In the code cell below, do the following:

    * Define a function `makeKMeanClusters()` that takes in an array X, a number (>0, <len(X)) k, a distance calculating function name, and a number maxIter that you set to 50 unless changed. So `makeKMeanClusters(X, k, funName = "calcEucliDist", maxIter = 50)`.
    * Check that k is valid. If not, throw a warning message and return `None`.
    * Sample k random data points from the array X. These will be your initial cluster centroids. Use `X[np.random.choice(X.shape[0], k, replace=False), :]`.
    * Loop over the points (or use a list comprehension) and apply your distance function. Gather the distance of each data point to each centroid in an array (matrix) of n_datapoints by n_centroids.
    * Assign each point a number from 0 to k-1, indicating to which cluster centroid it is closest. You can use `np.argmin()` for this.
    * Calculate the mean of the data points belonging to each centroid. Use `axis = 0` to calculate the mean by column.
    * Set the centroid coordinates to this mean for each centroid.
    * Calculate distances again, etc until the number of iterations is up, or the centroids are not changing anymore (you can save a list with the previous 3 iterations' centroids, and if they are the same (to 4 decimals), you know you can stop. Use `np.array_equal`)
    * Return a list with the final cluster centroids as the first element, the centroid each data point is assigned to as the second element, and the initial centroids as the third element.

    Hints:
    * If you have trouble, first do a 'dry run' without putting things in a function: define the arguments as variables locally (just assign `k=3`, for instance) and walk through all the steps you want to perform.
    """)
    return


@app.cell
def _(X, calcAbsDist, calcEucliDist, default_rng, np):
    rng = default_rng(42)

    def makeKMeanClusters(X, k, funName='calcEucliDist', maxIter=50):
    # answer
        if k <= 0:
            print('K must be greater than 0!')
            return None
        if k > len(X):
            print('K cannot be larger than the # of samples in your data!')
            return None
        if maxIter <= 0:
            print('Cannot have negative or 0 iterations!')
            return None
        initialCentroids = X[np.random.choice(X.shape[0], k, replace=False), :]
        if len(initialCentroids) != k:
            print('Centroids lost!')
        _centroids = initialCentroids
        threeLastCentroids = []
        for i in range(0, maxIter):
            threeLastCentroids.append(np.round(_centroids, 4))
            if funName == 'calcEucliDist':  #print(centroids)
                distancesToCentroids = np.vstack([calcEucliDist(_centroids, datapoint) for datapoint in X])
            elif funName == 'calcAbsDist':
                distancesToCentroids = np.vstack([calcAbsDist(_centroids, datapoint) for datapoint in X])
            else:
                print('Error, unsupported distance function! Returning None')
                return None
            closestCentroid = np.argmin(distancesToCentroids, axis=1)
            _centroids = np.vstack([np.mean(X[np.where(closestCentroid == clusterNum)], axis=0) for clusterNum in np.unique(closestCentroid)])
            if i > 2:
                threeLastCentroids.pop(0)
                if np.array_equal(threeLastCentroids[-1], threeLastCentroids[-2]) and np.array_equal(threeLastCentroids[-2], threeLastCentroids[-3]):  ## you could even skip the np.where with np.argmin
                    print('No changes in cluster centroids detected in last 3 iterations. Finished at iteration ' + str(i + 1) + '.')
                    break
        return [_centroids, closestCentroid, initialCentroids]
    makeKMeanClusters(X, 5)
    return (makeKMeanClusters,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Plotting your K-means outcome

    Let's visualise a clustering into 3 clusters on the data above. Remember, we need multiple iterations of K-means to be able to find a good clustering. We'll work on updating the K-means function to do this automatically below. For now, let's just run the function 20 times and plot all of the outcomes.

    Up to you to:
    * Make a loop that runs 20 times, within it:
        * Calculate K-means clusters using your function. Set k to 3. Use Euclidean distance.
        * Save the final cluster centroids and the cluster assignments of each point in a list
    * Then, make a new figure with matplotlib (`figCluster, axCluster = plt.subplots(5, 4)`).
    * Finally, loop over the rows and columns in axCluster, and use `sns.scatterplot` to plot the points in X on it, as well as the cluster centroids, and make sure to colour the points with the cluster they belong to. Here is an example function call: `sns.scatterplot(x = X[:,0], y = X[:,1],hue = finalClusterAssignmentPerIteration[counter], ax = axCluster[row, col], palette = "Set2")`
    * Do you see any type of unfortunate clustering that's suboptimal?
    """)
    return


@app.cell
def _(X, makeKMeanClusters, plt, sns):
    #answer 
    finalCentroidsPerIteration = []
    finalClusterAssignmentPerIteration = []
    for i in range(0, 20):
        outcome = makeKMeanClusters(X, 3)
        finalCentroidsPerIteration.append(outcome[0])
        finalClusterAssignmentPerIteration.append(outcome[1])
    figCluster, axCluster = plt.subplots(5, 4, figsize=(20, 20))
    counter = int(0)
    for row in range(0, 5):
        for col in range(0, 4):
            sns.scatterplot(x=X[:, 0], y=X[:, 1], hue=finalClusterAssignmentPerIteration[counter], ax=axCluster[row, col], palette='Set2')
            axCluster[row, col].scatter(x=finalCentroidsPerIteration[counter][:, 0], y=finalCentroidsPerIteration[counter][:, 1], label='cluster centroids', c='black')
            axCluster[row, col].legend()
            counter = counter + 1  #axCluster[row, col].scatter(x = X[:,0], y = X[:,1], c = finalClusterAssignmentPerIteration[counter])
    figCluster


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Pimping the K-means function

    As you've probably experienced by now, K-means can return some suboptimal clusterings (given a certain value for K). We could detect this using the distortion. So, it would be nice to have the function return the distortion of the clustering as well. In fact, it might be nice to have the function run clustering _n_ times internally, and return the best clustering. Let's change it to do that. The steps we'll have to take:
    1. Calculate the distortion (average squared distance from every datapoint to its cluster's centroid, summed over all centroids)
    2. Make a loop in the function, so that it performs clustering, say, 20 times for a given k, and only reports the clustering with the lowest distortion.

    Okay, let's get to work. Up to you to:
    * Copy the function from above and add an extra argument `nClusteringsToPerform` that's set to 20 by default
    * Calculate the distortion: the average square distance of every point to its centroid
    * Add an outer loop (`range(0, nClusteringsToPerform)`), in it:
        * Perform everything the function did before and calculate the distortion
        * Compare this distortion with that of the previous clustering that you saved
        * If it is lower, then accept the new clustering as better.
    * Finally, you output the clustering with the lowest distortion. Add the distortion to the end of the list you return.

    Hints:
    * This might be somewhat difficult. You can do something like `for index, centroidNr in enumerate(yourListOfClusterAssignments)`, then for each point, you can calculate `np.square(yourCentroids[centroidNr,:] - X[index, :])`. You can sum these up and multiply with 1 over m to get your result.
    * If you can't figure it out after ~10 minutes, feel free (as always) to peek at the answers!
    """)
    return


@app.cell
def _(X, calcAbsDist, calcEucliDist, np, plt, sns):
    def makeKMeanClusters_1(X, k, funName='calcEucliDist', maxIter=50, nClusteringsToPerform=20):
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
            initialCentroids = X[np.random.choice(X.shape[0], k, replace=False), :]
            if len(initialCentroids) != k:
                print('Centroids lost!')
            _centroids = initialCentroids
            threeLastCentroids = []
            for i in range(0, maxIter):
                threeLastCentroids.append(np.round(_centroids, 4))
                if funName == 'calcEucliDist':
                    distancesToCentroids = np.vstack([calcEucliDist(_centroids, datapoint) for datapoint in X])
                elif funName == 'calcAbsDist':
                    distancesToCentroids = np.vstack([calcAbsDist(_centroids, datapoint) for datapoint in X])
                else:
                    print('Error, unsupported distance function! Returning None')
                    return None
                closestCentroid = np.argmin(distancesToCentroids, axis=1)
                _centroids = np.vstack([np.mean(X[np.where(closestCentroid == clusterNum)], axis=0) for clusterNum in np.unique(closestCentroid)])
                if i > 2:
                    threeLastCentroids.pop(0)
                    if np.array_equal(threeLastCentroids[-1], threeLastCentroids[-2]) and np.array_equal(threeLastCentroids[-2], threeLastCentroids[-3]):
                        print('No changes in cluster centroids detected in last 3 iterations. Finished at iteration ' + str(i + 1) + '.')
                        break
            squareDistancesPerPoint = []
            for index, centroid in enumerate(closestCentroid):
                squareDistancesPerPoint.append(np.square(_centroids[centroid, :] - X[index, :]))
            distortion = 1 / len(X) * np.sum(np.array(squareDistancesPerPoint))
            if distortion < bestDistortion:
                bestDistortion = distortion
                resultToReturn = [_centroids, closestCentroid, initialCentroids, bestDistortion]
        return resultToReturn
    _clusterOutcome = makeKMeanClusters_1(X, k=3)
    _fig, _ax = plt.subplots()
    sns.scatterplot(x=X[:, 0], y=X[:, 1], hue=_clusterOutcome[1], palette='Set1', ax=_ax)
    sns.scatterplot(x=_clusterOutcome[0][:, 0], y=_clusterOutcome[0][:, 1], color='black', ax=_ax, label='Centroids')
    _ax.set_title('Distortion: ' + str(np.round(_clusterOutcome[-1], 4)))
    return makeKMeanClusters_1, _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Applying your algorithm to a larger dataset

    Now you're ready to rock. Let's get a more difficult dataset with 15 clusters that are a bit more spread out, and see what K-means makes of it. Up to you to cluster it with a k from 2 to 25 and see what the clusters look like and what happens to the distortion. Set `nClusteringsToPerform` to 10. Use the plotting code from above. If you'd use distortion as an optimality criterion, what would be the optimal number of clusters?
    """)
    return


@app.cell
def _(makeKMeanClusters_1, make_blobs, np, plt, sns):
    X_1, _y, centers = make_blobs(n_samples=500, n_features=2, centers=15, cluster_std=1.5, center_box=(-15.0, 15.0), shuffle=True, random_state=42, return_centers=True)
    _fig, _ax = plt.subplots(figsize=(9, 9))
    sns.scatterplot(x=X_1[:, 0], y=X_1[:, 1], hue=_y, palette='Set1', ax=_ax)
    sns.scatterplot(x=centers[:, 0], y=centers[:, 1], color='black', ax=_ax, label='Centroids')
    _ax.set_title('Actual clusters')
    for k in range(2, 26):
        _clusterOutcome = makeKMeanClusters_1(X_1, k=k, nClusteringsToPerform=10)
        _fig, _ax = plt.subplots(figsize=(9, 9))
        sns.scatterplot(x=X_1[:, 0], y=X_1[:, 1], hue=_clusterOutcome[1], palette='Set1', ax=_ax)
        sns.scatterplot(x=_clusterOutcome[0][:, 0], y=_clusterOutcome[0][:, 1], color='black', ax=_ax, label='Centroids')
        _ax.set_title('Distortion: ' + str(np.round(_clusterOutcome[-1], 4)) + '; k : ' + str(k))
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What I want you to remember here:
    * How to calculate the Euclidian and absolute distance
    * _Exactly_ how K-means works and how to implement it naively
    * The content of the closing points below

    ## The end

    Congratulations, you've succesfully implemented K-means clustering yourself. Not too shabby! Some important takeaways:
    * For a given K, the clustering is not unique: it depends on the initialisation. So you need to do multiple clusterings, and can take the best one according to the distortion. However, you might imagine that in a dataset with millions of points with 50 dimensions doing the clustering multiple times is computationally prohibitive. Therefore it is important to optimise the 'random' initial centroids or seed centroids. This is a whole subfield.
    * You cannot say what the best K to cluster a certain dataset is, except for a necessary downstream purpose. If you perform single cell sequencing and know that there are 5 experimental conditions in your sample, then it'd be natural to look for 5 clusters to work with in further analysis. However, it could be that if you choose 6 clusters you find some cluster of cells with aberrant responses in a certain condition. There is no correct clustering, it is always a dialogue with the data, a process. Not some step you just do and then move on (ideally).
    * According to distortion, the best clustering is one where K = len(data), i.e. where there is no clustering at all. Then it will be minimal, at 0, as the distance from each point to itself (its cluster centroid) is 0. Not useful!

    ## Survey
    [Live, Laugh, Let me know what you thought](https://docs.google.com/forms/d/e/1FAIpQLSf5awSIxrIkj2FBp0YDdvZkRd7dqZrAZ4n-X5kJVeeFkuf5Eg/viewform?usp=sf_link)
    """)
    return


if __name__ == "__main__":
    app.run()
