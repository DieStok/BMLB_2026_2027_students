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
    ## Morning practical 2 day 4

    You'll now make the switch to hierarchical clustering. I wanted to let you implement it yourself, but that would probably take somewhat too long for a short practical. Still, average linkage clustering is implemented for you, but you' ll have to edit it to also allow complete and single linkage clustering. Finally, you make a small comparison between K-means clustering and hierarchical clustering. To get started, run the two cells below.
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
    import itertools

    return display, itertools, make_blobs, np, pd, plt, sns


@app.cell
def _(np):
    def calcEucliDist(vectorOne, vectorTwo):
        return np.linalg.norm(vectorOne - vectorTwo, axis=1)

    def calcAbsDist(vectorOne, vectorTwo):
        return np.linalg.norm(vectorOne - vectorTwo, ord=1, axis=1)  #using linalg.norm:

    # explicit dispatch so marimo can track the dependency on the distance functions
    # (the string-API pedagogy is preserved: funName='calcEucliDist' still works)
    FUNS = {'calcEucliDist': calcEucliDist, 'calcAbsDist': calcAbsDist}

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
            initialCentroids = X[np.random.choice(X.shape[0], k, replace=False), :]
            if len(initialCentroids) != k:
                print('Centroids lost!')
            centroids = initialCentroids
            threeLastCentroids = []
            for i in range(0, maxIter):
                threeLastCentroids.append(np.round(centroids, 4))
                distancesToCentroids = np.vstack([FUNS[funName](centroids, datapoint) for datapoint in X])
                closestCentroid = np.argmin(distancesToCentroids, axis=1)  #print(centroids)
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
        return resultToReturn  # new code

    return calcAbsDist, calcEucliDist, makeKMeanClusters, FUNS


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Sample data

    The below again defines some clusters for you to work with. Run it, then  move on to the next cell.
    """)
    return


@app.cell
def _(make_blobs, np, pd, sns):
    X, y = make_blobs(n_samples=100, n_features=2, centers=5, cluster_std=1.0,
                      center_box=(- 10.0, 10.0), shuffle=True, random_state=42, return_centers=False)

    dataFrameForPlot = pd.DataFrame(np.c_[X, y])
    dataFrameForPlot.columns = ["Feature 1", "Feature 2", "Class"]
    sns.scatterplot(x = "Feature 1", y = "Feature 2", hue = "Class", palette = "tab10", data = dataFrameForPlot)
    return X, dataFrameForPlot


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Hierarchical clustering with average linking

    Let's start simple by doing hierarchical clustering using average linking. To do this, you need the following:
    1. Distances from all points to all other points
    2. A way to link the two closest clusters and save that as a new cluster.

    Below, I give you a basic function body that calculates the distance matrix for every point to every other point. Since this is a symmetric matrix (distance from point 1 to point 2 = distance from point 2 to point 1) and the distance from each point to itself is 0, I make sure not to calculate superfluous values. Then, it implements average linkage clustering. Read through the function body and see if you understand what it is doing. Note: realise that the distance between the averages of two clusters is the same as the average of the pairwise distances of points in the clusters. After that's done, go to the cell below it to test it out on our sample data!
    """)
    return


@app.cell
def _(display, itertools, np, pd, FUNS):
    def hierarCluster(X, distanceFunc='calcEucliDist', linkageMethod='average', displayDistMatrix=False, printit=False):
        if linkageMethod not in ['average', 'complete', 'single']:
            print('Error, please input a valid linkage method!')
            return None
        if distanceFunc not in FUNS:
            print('Error, please input a valid distance function name!')
        distanceMatrix = np.zeros(shape=(len(X), len(X)))
        distanceMatrix.fill(np.nan)
        initialList = [[_index] for _index, _ in enumerate(X)]
        clusterList = initialList.copy()
        clusteringOverIterations = []
        clusteringOverIterations.append(initialList)
        clusterIndicesMergedList = []
        for rowIndex, row in enumerate(distanceMatrix):
            for colIndex, cellValue in enumerate(row):
                if colIndex == rowIndex:
                    continue
                if colIndex < rowIndex:
                    continue
                distanceMatrix[rowIndex, colIndex] = float(np.ravel(FUNS[distanceFunc](X[rowIndex, :][np.newaxis, :], X[colIndex, :][np.newaxis, :]))[0])
        if displayDistMatrix:
            display(pd.DataFrame(distanceMatrix))
        for i in range(0, len(X) - 1):
            lowestDistDatapoints = None
            distToCluster = np.inf
            for combo in itertools.combinations(clusterList, 2):
                totalDistance = 0
                toIterate = [j for i in [list(zip([elem] * len(combo[1]), combo[1])) for elem in combo[0]] for j in i]
                if printit:
                    print(combo)
                    print(combo[0])
                    print(combo[1])
                    print(len(combo[1]))
                    print([list(zip([elem] * len(combo[1]), combo[1])) for elem in combo[0]])
                    print(toIterate)
                for indicesTwoDatapoints in toIterate:
                    indicesTwoDatapoints = sorted(indicesTwoDatapoints)
                    if linkageMethod == 'average':
                        totalDistance = totalDistance + distanceMatrix[indicesTwoDatapoints[0], indicesTwoDatapoints[1]]
                    if linkageMethod == 'complete':
                        furthestDistance = None
                    if linkageMethod == 'single':
                        closestDistance = None
                if linkageMethod == 'average':
                    totalAvgDistance = totalDistance / (len(combo[0]) * len(combo[1]))
                    if totalAvgDistance < distToCluster:
                        distToCluster = totalAvgDistance
                        dataPointsToCluster = combo
                if linkageMethod == 'complete':
                    distToCluster = None
                    dataPointsToCluster = None
                if linkageMethod == 'single':
                    distToCluster = None
                    dataPointsToCluster = None
            clusterIndicesMergedList.append(dataPointsToCluster)
            clusterList = clusterList.copy()
            for _index, elem in enumerate(clusterList):
                if elem == dataPointsToCluster[0]:
                    clusterList[_index] = clusterList[_index] + dataPointsToCluster[1]
                if elem == dataPointsToCluster[1]:
                    clusterList.pop(_index)
            clusteringOverIterations.append(clusterList)
        return [clusteringOverIterations, pd.DataFrame(distanceMatrix), clusterIndicesMergedList]

    return (hierarCluster,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Testing the hierarchical clustering function.

    As you've heard, hierarchical clustering doesn't result in a certain set of clusters like K-means does. Instead, it gives all intermediate amounts of clusters, starting with everything in a separate cluster and agglomerating until everything is in one cluster. The below sets up a variable with a list of all these clusterings. We know there are 5 clusters in our data, so it is interesting to see what things look like if we request 10 clusters. Do those resemble the 5 clusters in the data, with 5 outlier points not yet connected up? It is up to you to:

    * Select the element of that list that has 10 clusters in it
    * Make a list where you give each data point in X a number from 0 to 9, indicating to which of the 10 clusters it belongs
    * Plot the data with seaborn, using `hue = yourClusterMembershipVariableFrom0To9`.
    * Plot the plot with the original cluster colouring below it for comparison. You should see that only the one orange point that is right in the middle of the purple cluster in the original data is 'misclassified' (that is, there's of course ten clusters here, but it's obvious that they'll be merged into the 5 'correct' clusters, save for this one outlier datapoint that is orange officially but lies smack in the middle of the purple cluster).
    """)
    return


@app.cell
def _(X, dataFrameForPlot, hierarCluster, plt, sns):
    _clusteringOutcomeX = hierarCluster(X)
    clusterListX = _clusteringOutcomeX[0]
    print(clusterListX[0])
    #print the clusters where everything is separate and everything is combined
    print(len(clusterListX[0]))
    print(clusterListX[-1])
    print(len(clusterListX[1]))
    for _clustering in clusterListX:
        if len(_clustering) == 10:
    #answer
            _tenClusters = _clustering
    _clusterMembership = [0] * len(X)
    for _clusterNr, _cluster in enumerate(_tenClusters):
        for _dataIndex in _cluster:
            _clusterMembership[_dataIndex] = _clusterNr
    _b = sns.scatterplot(x='Feature 1', y='Feature 2', hue=_clusterMembership, palette='tab10', data=dataFrameForPlot).set(title='Hierarchical clustering with average linkage. Showing 10 clusters')
    _bUnderlying = sns.scatterplot(x='Feature 1', y='Feature 2', hue='Class', palette='tab10', data=dataFrameForPlot).set(title='Underlying clusters in generated data')
    return clusterListX, _b, _bUnderlying


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Plotting the clustering process

    Let's plot the process from start to finish, in steps of five clusters being added together. To avoid cluttering the legend with up to 100 different clusters, assign everything that has not been clustered with any other point the label 'not clustered'. Up to you to:

    *  Do what you did above, but do it for every entry in `toPlot`.

    Hints:
    * You can use `myPlot = sns.scatterplot()` to make it callable. Then, using `plt.legend(loc = 2, bbox_to_anchor = (1,1))` followed finally by `plt.show(myPlot)` you can put the legend outside of the plot and show it. Handy when you have loads of clusters.
    * To do this you just need another loop around your code above that goes over the indices you need to get out of the list of clusters.
    """)
    return


@app.cell
def _(X, clusterListX, dataFrameForPlot, np, plt, sns):
    toPlot = list(range(0, len(clusterListX), 5))
    for indexToPlot in toPlot:
    # answer
        _clusterMembership = [0] * len(X)
        for _clusterNr, _cluster in enumerate(clusterListX[indexToPlot]):
            if len(_cluster) == 1:
                _clusterMembership[_cluster[0]] = 'not clustered'
            else:
                for _dataIndex in _cluster:
                    _clusterMembership[_dataIndex] = str(_clusterNr)
        entries = list(np.unique(_clusterMembership))
        if 'not clustered' in entries:
            entries.remove('not clustered')  #print(dataIndex)
        hue_order = ['not clustered'] + entries  #print(X[dataIndex,:])
        _b = sns.scatterplot(x='Feature 1', y='Feature 2', hue=_clusterMembership, palette='tab10', data=dataFrameForPlot, hue_order=hue_order).set(title='Hierarchical clustering with average linkage. Showing ' + str(len(clusterListX[indexToPlot])) + ' clusters')
        plt.legend(loc=2, bbox_to_anchor=(1, 1))
    _b


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Making complete and single linkage clusters

    Before we get to drawing a tree-like diagram of the clusters, let's make the function completely functional. It's up to you to make sure that when the argument is `"single"`, the shortest distance between clusters is chosen as their distance to see whether these need to be clustered together in the next step (rather than the average distance). Then, do the same for `"complete"` linkage. I've copied the function below, up to you to change it!

    Hints:
    * If you get stuck, remember that you can just take everything out of the function body while building the function, and only as a last stap do the `def hierarCluster` etc. In that way, you can investigate the intermediate steps easily.
    * For single linkage, you might not want the initial distance to start at 0. After all, to get the closest two points in a cluster, you'll continuously be asking whether the distance between to points is less than the current lowest distance you have for that cluster.
    * For both single linkage and complete linkage, you eventually cluster the clusters that have the lowest distance between them. It only differs how you define the lowest distance between clusters (the smallest distance between all points in them, or the largest distance between all points in them)
    """)
    return


@app.cell
def _(display, itertools, np, pd, FUNS):
    def hierarCluster_1(X, distanceFunc='calcEucliDist', linkageMethod='average', displayDistMatrix=False):
        if linkageMethod not in ['average', 'complete', 'single']:
            print('Error, please input a valid linkage method!')
            return None
        if distanceFunc not in FUNS:
            print('Error, please input a valid distance function name!')
        distanceMatrix = np.zeros(shape=(len(X), len(X)))
        distanceMatrix.fill(np.nan)
        initialList = [[_index] for _index, _ in enumerate(X)]
        clusterList = initialList.copy()
        clusteringOverIterations = []
        clusteringOverIterations.append(initialList)
        clusterIndicesMergedList = []
        for rowIndex, row in enumerate(distanceMatrix):
            for colIndex, cellValue in enumerate(row):
                if colIndex == rowIndex:
                    continue
                if colIndex < rowIndex:
                    continue
                distanceMatrix[rowIndex, colIndex] = float(np.ravel(FUNS[distanceFunc](X[rowIndex, :][np.newaxis, :], X[colIndex, :][np.newaxis, :]))[0])
        if displayDistMatrix:
            display(pd.DataFrame(distanceMatrix))
        for i in range(0, len(X) - 1):
            lowestDistDatapoints = None
            distToCluster = np.inf
            for combo in itertools.combinations(clusterList, 2):
                totalDistance = 0
                toIterate = [j for i in [list(zip([elem] * len(combo[1]), combo[1])) for elem in combo[0]] for j in i]
                for indicesTwoDatapoints in toIterate:
                    indicesTwoDatapoints = sorted(indicesTwoDatapoints)
                    if linkageMethod == 'average':
                        totalDistance = totalDistance + distanceMatrix[indicesTwoDatapoints[0], indicesTwoDatapoints[1]]
                    if linkageMethod == 'complete':
                        furthestDistance = None
                    if linkageMethod == 'single':
                        closestDistance = None
                if linkageMethod == 'average':
                    totalAvgDistance = totalDistance / (len(combo[0]) * len(combo[1]))
                    if totalAvgDistance < distToCluster:
                        distToCluster = totalAvgDistance
                        dataPointsToCluster = combo
                if linkageMethod == 'complete':
                    distToCluster = None
                    dataPointsToCluster = None
                if linkageMethod == 'single':
                    distToCluster = None
                    dataPointsToCluster = None
            clusterIndicesMergedList.append(dataPointsToCluster)
            clusterList = clusterList.copy()
            for _index, elem in enumerate(clusterList):
                if elem == dataPointsToCluster[0]:
                    clusterList[_index] = clusterList[_index] + dataPointsToCluster[1]
                if elem == dataPointsToCluster[1]:
                    clusterList.pop(_index)
            clusteringOverIterations.append(clusterList)
        return [clusteringOverIterations, pd.DataFrame(distanceMatrix), clusterIndicesMergedList]

    def hierarCluster_1(X, distanceFunc='calcEucliDist', linkageMethod='average', displayDistMatrix=False):
        if linkageMethod not in ['average', 'complete', 'single']:
            print('Error, please input a valid linkage method!')
            return None
        if distanceFunc not in FUNS:
            print('Error, please input a valid distance function name!')
        distanceMatrix = np.zeros(shape=(len(X), len(X)))
        distanceMatrix.fill(np.nan)
        initialList = [[_index] for _index, _ in enumerate(X)]
        clusterList = initialList.copy()
        clusteringOverIterations = []
        clusteringOverIterations.append(initialList)
        clusterIndicesMergedList = []
        for rowIndex, row in enumerate(distanceMatrix):
            for colIndex, cellValue in enumerate(row):
                if colIndex == rowIndex:
                    continue
                if colIndex < rowIndex:
                    continue
                distanceMatrix[rowIndex, colIndex] = float(np.ravel(FUNS[distanceFunc](X[rowIndex, :][np.newaxis, :], X[colIndex, :][np.newaxis, :]))[0])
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

    return (hierarCluster_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Testing your new function

    It'll be interesting to see what single linkage and complete linkage result in, relative to average linkage. In the code cell below, I run hierarchical clustering on the sample data (X), and select the list entry that has 5 clusters. Up to you to plot the clusters. See whether they have the same result or are dissimilar at all.
    """)
    return


@app.cell
def _(X, dataFrameForPlot, hierarCluster_1, plt, sns):
    singleLinkCluster = hierarCluster_1(X, linkageMethod='single')[0]
    averageLinkCluster = hierarCluster_1(X, linkageMethod='average')[0]
    completeLinkCluster = hierarCluster_1(X, linkageMethod='complete')[0]
    fiveClusterData = [elem for elem in singleLinkCluster if len(elem) == 5] + [elem for elem in averageLinkCluster if len(elem) == 5] + [elem for elem in completeLinkCluster if len(elem) == 5]
    _clusterNameList = ['single linkage', 'average linkage', 'complete linkage']
    for _index, _clustering in enumerate(['single linkage', 'average linkage', 'complete linkage']):
        _clusterMembership = [0] * len(X)
        for _clusterIndex, _cluster in enumerate(fiveClusterData[_index]):
            for _dataIndex in _cluster:
                _clusterMembership[_dataIndex] = str(_clusterIndex)
        _b = sns.scatterplot(x='Feature 1', y='Feature 2', hue=_clusterMembership, palette='tab10', data=dataFrameForPlot).set(title='Hierarchical clustering with ' + _clustering)
        plt.legend(loc=2, bbox_to_anchor=(1, 1))
    return averageLinkCluster, completeLinkCluster, singleLinkCluster, _b


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Intermediate steps

    You probably found out that for these well-defined clusters nothing much is different for the final clustering into five clusters. Let's look at the case for when there's still 15 clusters. That will probably look drastically different. No use to let you program that, so just run the code cell below. Also it's again not very DRY (Don't Repeat Yourself) what I am doing here, but it's for demonstration purposes. Normally you would functionalise your plotting calls!

    We've so far been using Euclidean distance. It makes most sense intuitively here. What if we would use the Manhattan distance instead? You can see the results for that below as well!
    """)
    return


@app.cell
def _(
    X,
    averageLinkCluster,
    completeLinkCluster,
    dataFrameForPlot,
    hierarCluster_1,
    plt,
    singleLinkCluster,
    sns,
):
    singleLinkManhattanCluster = hierarCluster_1(X, distanceFunc='calcAbsDist', linkageMethod='single')[0]
    averageLinkManhattanCluster = hierarCluster_1(X, distanceFunc='calcAbsDist', linkageMethod='average')[0]
    completeLinkManhattanCluster = hierarCluster_1(X, distanceFunc='calcAbsDist', linkageMethod='complete')[0]
    clusterLen = 15
    fifteenClusterData = [elem for elem in singleLinkCluster if len(elem) == clusterLen] + [elem for elem in averageLinkCluster if len(elem) == clusterLen] + [elem for elem in completeLinkCluster if len(elem) == clusterLen]
    fifteenClusterDataManhattan = [elem for elem in singleLinkManhattanCluster if len(elem) == clusterLen] + [elem for elem in averageLinkManhattanCluster if len(elem) == clusterLen] + [elem for elem in completeLinkManhattanCluster if len(elem) == clusterLen]
    _clusterNameList = ['single linkage and Euclidean distance', 'average linkage and Euclidean distance', 'complete linkage and Euclidean distance']
    for _index, _clustering in enumerate(_clusterNameList):
        _clusterMembership = [0] * len(X)
        for _clusterIndex, _cluster in enumerate(fifteenClusterData[_index]):
            for _dataIndex in _cluster:
                _clusterMembership[_dataIndex] = str(_clusterIndex)
        _b = sns.scatterplot(x='Feature 1', y='Feature 2', hue=_clusterMembership, palette='tab10', data=dataFrameForPlot).set(title='Hierarchical clustering with ' + _clustering + ' for ' + str(_clusterIndex + 1) + ' clusters')
        plt.legend(loc=2, bbox_to_anchor=(1, 1))
    _clusterNameList = ['single linkage and Manhattan distance', 'average linkage and Manhattan distance', 'complete linkage and Manhattan distance']
    for _index, _clustering in enumerate(_clusterNameList):
        _clusterMembership = [0] * len(X)
        for _clusterIndex, _cluster in enumerate(fifteenClusterDataManhattan[_index]):
            for _dataIndex in _cluster:
                _clusterMembership[_dataIndex] = str(_clusterIndex)
        _b = sns.scatterplot(x='Feature 1', y='Feature 2', hue=_clusterMembership, palette='tab10', data=dataFrameForPlot).set(title='Hierarchical clustering with ' + _clustering + ' for ' + str(_clusterIndex + 1) + ' clusters')
        plt.legend(loc=2, bbox_to_anchor=(1, 1))
    _b


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What you see

    What you should see is that points that are close to others 'diagonally' are indeed close in the Euclidean distance case, but not in the Manhattan distance case.

    ## Drawing a dendogram

    You might want to plot a nice tree diagram of your clusters. How to do that? Well, you need to draw lines connecting all data points together. Let's try it. Run the code below to generate such a plot. Note that it is not _completely_ the same as a normal dendogram, because I didn't draw the connecting line in the middle of each horizontal line, but at the average position of all indices in a cluster. Still, close enough for homemade!

    My question to you: in the final clustering steps of this clustering procedure you see that there's two clusters of two subclusters each that get clustered together, which are then finally clustered together with the cluster on the left. Which of the 5 cluster signals we put into our data is each of these likely to be? What is the outlier?
    """)
    return


@app.cell
def _(X, dataFrameForPlot, hierarCluster_1, itertools, np, plt, sns):
    _clusteringOutcomeX = hierarCluster_1(X)
    clusterListX_1 = _clusteringOutcomeX[0]
    clusteredPerStepX = _clusteringOutcomeX[2]
    xLabels = np.array(list(itertools.chain(*clusterListX_1[-1])))
    fig, ax = plt.subplots(figsize=(25, 8))
    ax.set_xticks(range(0, len(X)))
    ax.set_xticklabels(xLabels)
    ax.margins(y=0)
    heightPerDataPointPreviousStep = np.array([0] * len(X))
    for i, clusterStep in enumerate(clusteredPerStepX):
        pos1Positions = np.array([np.where(xLabels == elem)[0] for elem in clusterStep[0]])
        pos1Avg = np.mean(pos1Positions)
        pos1ClustSize = len(pos1Positions)
        pos2Positions = np.array([np.where(xLabels == elem)[0] for elem in clusterStep[1]])
        pos2Avg = np.mean(pos2Positions)
        pos2ClustSize = len(pos2Positions)
        heightEnd = max(pos1ClustSize, pos2ClustSize)
        ax.plot([pos1Avg, pos1Avg], [heightPerDataPointPreviousStep[pos1Positions[0][0]], heightEnd], color='black')
        ax.plot([pos2Avg, pos2Avg], [heightPerDataPointPreviousStep[pos2Positions[0][0]], heightEnd], color='black')
        ax.plot([pos1Avg, pos2Avg], [heightEnd, heightEnd], color='black')
        heightPerDataPointPreviousStep[np.ravel(pos1Positions)] = heightPerDataPointPreviousStep[np.ravel(pos1Positions)] + (heightEnd - heightPerDataPointPreviousStep[pos1Positions[0][0]])
        heightPerDataPointPreviousStep[np.ravel(pos2Positions)] = heightPerDataPointPreviousStep[np.ravel(pos2Positions)] + (heightEnd - heightPerDataPointPreviousStep[pos2Positions[0][0]])
    ax.set_ylim(0, max(heightPerDataPointPreviousStep) + 1)
    _scatter = sns.scatterplot(x='Feature 1', y='Feature 2', hue='Class', palette='tab10', data=dataFrameForPlot)
    return clusterListX_1, fig, _scatter


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cluster method comparison

    Finally, let's see how average linkage hierarchical clustering and K-means clustering compare. Run k-means clustering with 10 centroids on this data and visualise the results. Also run hierarchical clustering and select the clustering step where there's 10 clusters remaining (you did this as the first exercise, so you can just replot the plot from there). Is there much difference?
    """)
    return


@app.cell
def _(X, clusterListX_1, dataFrameForPlot, makeKMeanClusters, plt, sns):
    tenKClusters = makeKMeanClusters(X, 10)
    kMeanPlot = sns.scatterplot(x='Feature 1', y='Feature 2', hue=tenKClusters[1], palette='tab10', data=dataFrameForPlot)
    kMeanPlot.set(title='K-means clustering for 10 clusters')
    for _clustering in clusterListX_1:
        if len(_clustering) == 10:
            _tenClusters = _clustering
    _clusterMembership = [0] * len(X)
    for _clusterNr, _cluster in enumerate(_tenClusters):
        for _dataIndex in _cluster:
            _clusterMembership[_dataIndex] = _clusterNr
    hierarchPlot = sns.scatterplot(x='Feature 1', y='Feature 2', hue=_clusterMembership, palette='tab10', data=dataFrameForPlot).set(title='Hierarchical clustering with average linkage. Showing 10 clusters')
    return kMeanPlot, hierarchPlot


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Differences

    If you look at the plots for a while, you see that there's some agreement, but they're clearly not the same. For this data, we _know_ that there's 5 underlying distributions of feature 1 and 2 that generated the data, i.e. the correct answer is that there are 5 clusters. In reality, you wouldn't know. So if we pretend there's 10, searching around as you would in a real situation, you see there's quite some differences in the clusters K-means would give you versus those made with hierarchical clustering.

    A clear example is the cluster in the top left: here, I would say hierarchical clustering has got a better handle on things in this case: K-means separates the clusters into top and bottom, which feels visually off. It's probably a result of its random initialisation never starting such that there's not one centroid more in the upper part of that cluster and another more to the bottom. Note also that K-means equally subdivides clusters that to us look like they should be whole, whereas hierarchical clustering has basically the 5 clusters we would expect, with 5 outlier points of those clusters not quite yet added to the main blob.

    In the end, there's no correct answer, it doesn't exist (especially in this case, given the signal we put in), but there's many different possibilities of clustering even these quite simple data clouds into 10 clusters. Remember that clustering is a dialogue with your data, guided by what you find important or useful, and/or what you need for downstream purposes, and can thus be an informed choice at most. There's no single objectively best clustering.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What I want you to remember here:
    * What hierarchical clustering is and how it works
    * How it differs from K-means clustering
    * How a dendrogram relates to a hierarchical clustering
    * The points below

    ## The end

    That's it for this practical. Some takeaways:
    * Hierarchical clustering starts with every data point in its own cluster, and agglomerates, merging clusters 1 by 1, until everything is in one cluster.
    * This means it's very easy to get any number of clusters, you just request a different intermediate step that's done anyway. For K-means, you'd have to rerun for different K.
    * Note also that hierarchical clustering (at least with these linkage and distance methods) is fully deterministic: there's just one result for hierarchical clustering using average linkage on the sample data used here. For K-means, depending on how you initialise you get different results.
    * I hope that seeing these algorithms defined in code makes sure that you appreciate that you can understand exactly what they're doing and why, and could do it yourself if need be and you had the time. Try to always understand what clustering algorithms are doing exactly before using them in the wild, and more generally: accept that clustering is not some quick step but is an iterative process.

    ## Survey
    [Hallelujah, praise the Forms!](https://docs.google.com/forms/d/e/1FAIpQLScx9hq233cl8wKw8ws6stN3dSzTKRtN8eP3gtHtuk8Ywg5fEQ/viewform?usp=sf_link)
    """)
    return


if __name__ == "__main__":
    app.run()
