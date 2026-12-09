# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["ipython==9.16.1", "marimo==0.23.16", "matplotlib==3.10.0", "numpy==2.3.5", "pandas==2.3.3", "plotly==6.9.0", "scikit-learn==1.9.0", "scipy==1.16.3"]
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
    ## Morning practical 2 day 2

    Welcome to the second practical of today. Here, you will work on implementing regularised logistic regression, as well as implementing cross-validation on some data and making an ROC curve. First run the two cells below to set things up.
    """)
    return


@app.cell
def _():
    # run this cell to set things up
    import numpy as np, pandas as pd

    # '%matplotlib inline' command supported automatically in marimo
    import matplotlib.pyplot as plt
    from pathlib import Path
    from IPython.display import display
    from scipy.special import expit

    return Path, display, expit, np, pd, plt


@app.cell
def _(expit, np):
    # important functions
    def mySigmoid(data):
        output = 1 / (1 + np.exp(-data))
        return output

    def mySigmoid(data):
    # I have redefined the mySigmoid for numerical stability here.
    # Why this? Well, with many parameters and large values, numerical precision for the power function becomes
    # an issue. This is a genuinely interesting bit of complexity (a teachable moment):
    # the naive 1/(1+exp(-x)) overflows for large |x|, while expit computes the same function stably.
    # - Watch: https://www.youtube.com/watch?v=MiypKH60rZ0  (numerically stable sigmoid, 6 min)
    # - scipy docs: https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.expit.html
    # - how scipy fixes it (source): https://github.com/scipy/scipy/blob/91a279ecb05e7814e2787bfa618d46ad3e0af2be/scipy/special/_logit.h
        data = np.array(data)
        return expit(data)

    def linAlgRegHypothesis(data, thetas):
        data = np.array(data)
        oneFeatToAdd = np.ones(len(data))
        newFeatArray = np.c_[oneFeatToAdd, data]
        if thetas.ndim < 2:
            thetas = thetas[:, np.newaxis]
        predictions = newFeatArray @ thetas  # make sure thetas are always of the form np.array([[theta1], [theta2]]), i.e. column vector
        return predictions

    def linAlgLogRegHypothesis(data, thetas):
        output = mySigmoid(linAlgRegHypothesis(data, thetas))
        return output

    def costFuncLogReg(x, y, thetas):
        predictions = linAlgLogRegHypothesis(x, thetas)
        costsPerSample = -y * np.log(predictions) - (1 - y) * np.log(1 - predictions)
        totalCosts = np.nansum(1 / len(x) * costsPerSample)
        return totalCosts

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
        for i in range(0, k):  # shuffle data
            dataPartitions.append(list(range(counter, counter + dataPerSplit)))
            counter = counter + dataPerSplit  # assumes 2D array
        samplesEquallySplit = k * dataPerSplit
        if not samplesEquallySplit == m:  # see how many equal-sized sets you can make
            toDivide = m - samplesEquallySplit
            for extraSampleIndex in range(counter, counter + toDivide):
                currentSubsetSizes = np.array([len(subset) for subset in dataPartitions])
                assignTo = np.random.choice(np.where(currentSubsetSizes == np.min(currentSubsetSizes))[0])
                dataPartitions[assignTo].append(extraSampleIndex)
        testSet = []  # make a list of all the samples for each fold
        trainSet = []
        for validationSetIndex in range(0, k):
            testSet.append(dataPartitions[validationSetIndex])
            trainSet.append(dataPartitions.copy())
            trainSet[validationSetIndex].pop(validationSetIndex)
            trainSet[validationSetIndex] = [item for sublist in trainSet[validationSetIndex] for item in sublist]  # after making equal splits there will be samples left, i.e. you cannot always make k exactly evenly sized subsets.
        return (shuffled_features, shuffled_labels, trainSet, testSet)  # randomly assign left over samples to folds after  # only assign to lists of samples that have the current minimum amount of samples  # Now make the final cross-validation set: make k sets, each set has (k-1)/k folds to train on, and 1 fold to test on.  # put 1 fold in the test set  # put all other folds in the train set  # this line makes sure all training set indices are in one big list, rather than k-1 small lists.

    return linAlgLogRegHypothesis, linAlgRegHypothesis


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Regularisation

    Regularisation is a method of automatically constraining how much your model can (over)fit on the training data. We add some factor (regularisation weight $\lambda$) times the sum of squares of the parameter (excluding the intercept ($\theta_0$) to the cost function. In this way, the model cannot pick extremely large values for the parameters, i.e. when you have 100 features, the model is forced to only have high $\theta$ parameters for those features that matter a lot for correct classification, while having extremely low or even 0 values for features that don't. Hence, regularisation also automatically selects features that are of importance to your problem: _feature selection_! (Strictly speaking, this holds only for when you penalise the absolute of the sum of the parameters, not when you penalise the square). Note that once you have trained the model and want to know the cost on the validation/test set, you should not use regularised cost: you care about your performance in the end (which you hope is better because you constrain the parameters during fitting).

    * To get started, change your costFuncLogReg to have an extra argument `lambda_ = 0` ( _ because lambda is a keword for anonymous functions), that, if set to a value higher than 0, causes regularisation to be performed.
    * Make sure to exclude the bias/intercept term ($\theta_0$) from this. By convention this is not regularised.
    * While you are at it, also reorder the arguments to `thetas, x, y, lambda_=0` so it is easier to use another optimizer if we want to!

    Hint:
    * Remember that the regularised logistic regression cost function is:
    ![APicture](RegLogRegEq.PNG) <div>
    You already had the first part implemented, you only need to add the second part!
    """)
    return


@app.cell
def _(Path, mo):
    mo.image(Path(__file__).parent / "RegLogRegEq.png", width=500)
    return


@app.cell
def _(linAlgLogRegHypothesis, np):
    def costFuncLogReg_1(thetas, x, y, lambda_=0):
        m = len(x)
        predictions = linAlgLogRegHypothesis(x, thetas)
        predictions = np.clip(predictions, 1e-12, 1 - 1e-12)
        costsPerSample = -y * np.log(predictions) - (1 - y) * np.log(1 - predictions)
        thetasWork = np.array(thetas, dtype=float).copy().reshape(-1, 1)
        thetasWork[0] = 0
        regCost = lambda_ / 2 * 1 / m * thetasWork.T @ thetasWork
        totalCosts = np.sum(1 / m * costsPerSample) + regCost
        return float(np.ravel(totalCosts)[0])

    return (costFuncLogReg_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Changing gradient descent

    The gradients should also change. Luckily, since all that's added is a plus term, the change is extremely minor:
    ![gradients_logreg](GradientsRegLogReg.PNG)

    * Up to you to implement the changes in the `linAlgGradientDescent` function. Add another `lambda_ = 0` argument and change the gradients as needed. So `linAlgGradientDescent(x, y, thetas, alpha, lambda_ = 0, method = "linear")`.
    """)
    return


@app.cell
def _(Path, mo):
    mo.image(Path(__file__).parent / "GradientsRegLogReg.png", width=500)
    return


@app.cell
def _(linAlgLogRegHypothesis, linAlgRegHypothesis, np):
    def linAlgGradientDescent(x, y, thetas, alpha, method='linear'):
        possible_methods = ['linear', 'logistic']
        if method not in possible_methods:
            print('Error! Wrong method given. Should be one of: ' + str(possible_methods) + '\n Returning None!')
            return
        m = len(x)
        if thetas.ndim < 2:
            thetas = thetas[:, np.newaxis]
        if method == 'linear':
            preds = linAlgRegHypothesis(x, thetas)
        else:
            preds = linAlgLogRegHypothesis(x, thetas)
        if preds.shape != (m, 1):
            preds = preds[:, np.newaxis]
        if y.shape != (m, 1):
            y = y[:, np.newaxis]
        errors = preds - y
        gradientSummation = errors.T @ np.c_[np.ones(len(errors)), x]
        finalGradientSteps = alpha / m * gradientSummation
        newThetas = thetas - finalGradientSteps.T
        return newThetas

    def linAlgGradientDescent(x, y, thetas, alpha, lambda_=0, method='linear'):
        possible_methods = ['linear', 'logistic']
        if method not in possible_methods:
            print('Error! Wrong method given. Should be one of: ' + str(possible_methods) + '\n Returning None!')
            return
        m = len(x)
        if thetas.ndim < 2:
            thetas = thetas[:, np.newaxis]
        if method == 'linear':
            preds = linAlgRegHypothesis(x, thetas)
        else:
            preds = linAlgLogRegHypothesis(x, thetas)
        if preds.shape != (m, 1):
            preds = preds[:, np.newaxis]
        if y.shape != (m, 1):
            y = y[:, np.newaxis]
        errors = preds - y
        gradientSummation = errors.T @ np.c_[np.ones(len(errors)), x]
        gradientSummation[:, 1:] = gradientSummation[:, 1:] + lambda_ * thetas[1:].T
        finalGradientSteps = alpha / m * gradientSummation
        newThetas = thetas - finalGradientSteps.T
        return newThetas

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Refactoring into two separate functions

    Below, I have made one function called `computeGradients()` that computes and returns the gradients, and another function called `gradientDescentStep()` that takes a step using current thetas, those gradients, and an alpha value. In this way, we can use the first one if we want to use some other optimizer (which wants just the gradients), and the second one if we want to use gradient descent proper.
    """)
    return


@app.cell
def _(linAlgLogRegHypothesis, linAlgRegHypothesis, np):
    # refactor into separate functions
    def computeGradients(thetas, x, y, lambda_=0, method='linear'):
        m = len(x)
        if thetas.ndim < 2:
            thetas = thetas[:, np.newaxis]
        if method == 'linear':
            preds = linAlgRegHypothesis(x, thetas)
        else:
            preds = linAlgLogRegHypothesis(x, thetas)
        if preds.shape != (m, 1):
            preds = preds[:, np.newaxis]
        if y.ndim < 2:
            y = y[:, np.newaxis]
        errors = preds - y
        gradientSummation = errors.T @ np.c_[np.ones(len(errors)), x]
        unregularisedGradients = 1 / m * gradientSummation
        regularisedGradients = np.ravel(unregularisedGradients)
        regularisedGradients[1:] = regularisedGradients[1:] + lambda_ / m * np.ravel(thetas)[1:]
        return regularisedGradients

    def gradientDescentStep(thetas, gradients, alpha):
        if thetas.ndim < 2:  # print("final regularised gradients:")
            thetas = thetas[:, np.newaxis]  # print(regularisedGradients)
        if gradients.ndim < 2:
            gradients = gradients[:, np.newaxis]
        newThetas = thetas - alpha * gradients
        return newThetas

    return computeGradients, gradientDescentStep


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Testing your regularised logistic regression on real omics data: TCGA

    To test the mettle of regularised logistic regression, we will be looking at our first omics-data based classifier. In particular, let us look at the TCGA data, a big atlas of cancer data painstakingly catalogued and rich in both clinical and omics data. It includes histopathological slices, mutation calling/SNPs, epigenetic modifications, and gene expression data of many primary and metastatic tumors. (cite: Tomczak, K., Czerwińska, P., & Wiznerowicz, M. (2015). Review The Cancer Genome Atlas (TCGA): an immeasurable source of knowledge. Contemporary Oncology/Współczesna Onkologia, 2015(1), 68-77.)

    We will be looking at two tumor types: **LUAD** and **LUSC**.

    **Lung adenocarcinoma (LUAD)** is the most common lung cancer subtype (~40% of non-small-cell lung cancers). It arises from glandular cells in the small airways, is the subtype most often seen in never-smokers, and is driven by often druggable mutations such as EGFR, KRAS and ALK fusions.

    **Lung squamous cell carcinoma (LUSC)** is the second most common subtype (~25–30%). It arises from the bronchial lining, is strongly linked to smoking, and has far fewer treatable mutations (TP53 is almost always mutated).

    However, before we do that, a word: the secret in ML is that once you have your dataset and your labels, applying most (classical) ML algorithms is very easy. It hasn't been easy for you so far because you are doing everything yourself, but as we will see later, modern libraries take care of a LOT of heavy lifting for you. The devil is in getting the dataset in a proper format. So let's see what the annotations for these samples are like. That is: their clinical metadata.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Let's use some exploratory data analysis

    Before you train any model, look at your data. Run the cell below to load the clinical metadata of these samples, then answer the two questions below (one or two lines of code each):

    1. **Missing data.** Which columns have missing values, and how many? Is any column completely empty? What would you do with such columns before training a model, and why can't you simply feed them in? (Tip: `tcgaClinical.isna().mean()`.)
    2. **Are the labels right?** The `histology` column holds the pathologist's tumour code (codes starting with 80.. are squamous cell carcinomas, codes 81.. and higher are adenocarcinomas). Make a `pd.crosstab` of `cancer_type` against `histology`. Is there a sample whose histology does not match its label? What would you do with it before training a classifier?

    (Curious? A full interactive profile of the clinical metadata, made with ydata-profiling, is in [`TCGA_data/TCGA_LUAD_LUSC_ydata_report.html`](TCGA_data/TCGA_LUAD_LUSC_ydata_report.html). This is optional.)
    """)
    return


@app.cell
def _(Path, display, pd):
    # If you see a FileNotFoundError below, your kernel is running from the wrong folder.
    # JupyterLab launches kernels from the notebook's folder (fine); VS Code and
    # command-line papermill use the shell/workspace folder. Fix: cd into the
    # practical folder (Day2/Practical_2) or set notebookFileRoot accordingly.
    import os
    if not os.path.exists(Path(__file__).parent / "TCGA_data" / "TCGA_LUAD_LUSC_clinical.tsv"):
        raise FileNotFoundError(
            "Data files not found - run this notebook from Day2/Practical_2/ "
            "(or open it via JupyterLab's file browser). Expected: TCGA_data/TCGA_LUAD_LUSC_clinical.tsv"
        )

    tcgaClinical = pd.read_csv(Path(__file__).parent / "TCGA_data" / "TCGA_LUAD_LUSC_clinical.tsv", sep="\t")
    display(tcgaClinical.head())
    print("n samples:", len(tcgaClinical))
    print(tcgaClinical["cancer_type"].value_counts())
    return (tcgaClinical,)


@app.cell
def _(tcgaClinical):
    # answer
    # Q1: fraction of missing values per column (top 10)
    print(tcgaClinical.isna().mean().sort_values(ascending=False).head(10).round(2))
    # -> 'grade' is 100% empty: it carries no information, so drop it. The treatment/drug columns are
    # ~67% empty and disease-free survival ~43%. Most ML algorithms cannot handle missing values at all:
    # you have to drop such columns (or samples), or fill in (impute) values - and both choices can bias
    # your results, especially when values are missing for a reason (e.g. no treatment recorded).
    # end answer
    return


@app.cell
def _(display, pd, tcgaClinical):
    # answer
    # Q2: does the pathologist's histology code agree with the cancer-type label?
    display(pd.crosstab(tcgaClinical["cancer_type"], tcgaClinical["histology"]))
    mismatch = tcgaClinical.loc[(tcgaClinical["cancer_type"] == "LUSC") & (tcgaClinical["histology"] == "8140/3")]
    display(mismatch[["sample_barcode", "cancer_type", "histology"]])
    # -> TCGA-43-8118-01 is labelled LUSC, but its histology code (8140/3) says adenocarcinoma.
    # Annotation error, or a tumour with mixed histology? Options: drop it before training, or keep it and
    # check where it lands in the UMAP below. (Spoiler: its gene expression looks like LUSC, so here the
    # histology code is the more likely error.)
    # end answer
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The samples we are going to classify

    The interactive plots below show all 994 LUAD + LUSC samples with expression data. UMAP and PCA were computed with fixed random seeds (the code that generated them is in `generate_UMAP_PCA_and_EDA_data.ipynb` in this folder, if you are curious). **Use the dropdown to colour by different clinical variables; hover the dots.**

    3. Colour the UMAP by cancer type. Do LUAD and LUSC separate? A few samples sit in the "wrong" group: hover over some of them. What could explain them, and what does this tell you about how hard this classification task will be? (Optional: why are the two types less clearly separated in the PCA plot?)

    **--> Yes: in the UMAP, LUAD and LUSC form two clearly separate groups; only about 30 of the 994 samples (~3%) sit in the other group. These could be mislabelled samples, tumours with mixed histology, or samples that contain a lot of normal tissue. So the task is easy for most samples: a good classifier should reach a high, but not perfect, accuracy. In the PCA plot the first two components explain only ~17% of the variance, so the two types overlap more there; UMAP is built to keep similar samples close together.**
    """)
    return


@app.cell
def _(Path, display, np, pd):
    import plotly.graph_objects as go
    import plotly.express as px
    import plotly.io as _pio
    _pio.renderers.default = 'plotly_mimetype'
    tcgaEmb = np.load(Path(__file__).parent / "TCGA_data" / "TCGA_LUAD_LUSC_umap_pca.npz", allow_pickle=True)
    embDf = pd.DataFrame({'sample_barcode': [str(s) for s in tcgaEmb['sample_ids']], 'umap1': tcgaEmb['umap_coords'][:, 0], 'umap2': tcgaEmb['umap_coords'][:, 1], 'pca1': tcgaEmb['pca_scores'][:, 0], 'pca2': tcgaEmb['pca_scores'][:, 1], 'cancer_type': [str(x) for x in tcgaEmb['cancer_type']], 'sex': [str(x) for x in tcgaEmb['sex']], 'age': [str(x) for x in tcgaEmb['age_at_diagnosis']], 'stage': [str(x) for x in tcgaEmb['ajcc_stage']], 'os_status': [str(x) for x in tcgaEmb['os_status']], 'race': [str(x) for x in tcgaEmb['race']], 'n_treatments': tcgaEmb['n_treatments'].astype(int), 'treatment_types': [str(x) for x in tcgaEmb['treatment_types']]})
    embDf['has_treatment'] = np.where(embDf['n_treatments'] > 0, 'yes', 'no')
    embDf[['age', 'os_status']] = embDf[['age', 'os_status']].replace({'nan': 'NA'})
    print('embeddings loaded:', len(embDf), 'samples')
    COLOUR_COLS = ['cancer_type', 'sex', 'stage', 'has_treatment', 'os_status', 'race']
    _PALETTE = px.colors.qualitative.Set1 + px.colors.qualitative.Set2 + px.colors.qualitative.Dark2
    _COL_OFFSET = {col: 3 * i for i, col in enumerate(COLOUR_COLS)}

    def make_scatter(xcol, ycol, xlab, ylab, title):
        hover = ['sample_barcode', 'cancer_type', 'sex', 'age', 'stage', 'has_treatment', 'treatment_types']
        hovertemplate = '<b>%{customdata[0]}</b><br>type: %{customdata[1]}<br>sex: %{customdata[2]}<br>age: %{customdata[3]}<br>stage: %{customdata[4]}<br>treated: %{customdata[5]}<br>treatments: %{customdata[6]}<br><extra></extra>'
        default_col = 'cancer_type'
        _fig = go.Figure()
        trace_visibility = {}
        for col in COLOUR_COLS:
            cats = sorted(embDf[col].dropna().unique())
            off = _COL_OFFSET[col]
            cmap = {c: _PALETTE[(off + i) % len(_PALETTE)] for i, c in enumerate(cats)}
            vis = []
            for cat in cats:
                mask = (embDf[col] == cat).values
                _fig.add_trace(go.Scattergl(x=embDf.loc[mask, xcol], y=embDf.loc[mask, ycol], mode='markers', marker=dict(size=7, color=cmap[cat], opacity=0.85, line=dict(width=0.4, color='white')), customdata=embDf.loc[mask, hover].values, hovertemplate=hovertemplate, name=str(cat), legendgroup=col, visible=col == default_col))
                vis.append(col == default_col)
            trace_visibility[col] = vis
        buttons = []
        for col in COLOUR_COLS:
            vis_all = []
            for c2 in COLOUR_COLS:
                vis_all = vis_all + [True if c2 == col else False] * len(trace_visibility[c2])
            buttons.append(dict(label=col, method='update', args=[{'visible': vis_all}, {'title': f'{title} - coloured by {col}'}]))
        _fig.update_layout(updatemenus=[dict(type='dropdown', direction='down', showactive=True, x=1.02, y=1.08, buttons=buttons, bgcolor='white')], title=dict(text=title, x=0.5, font=dict(size=16)), xaxis=dict(title=xlab, zeroline=False, gridcolor='#eee'), yaxis=dict(title=ylab, zeroline=False, gridcolor='#eee'), paper_bgcolor='white', plot_bgcolor='white', font=dict(family='Helvetica Neue, Arial, sans-serif', size=13), legend=dict(x=1.02, y=1.0, bgcolor='white', title=dict(text='colour by')), width=950, height=620, margin=dict(l=60, r=200, t=60, b=50))
        return _fig
    figUmap = make_scatter('umap1', 'umap2', 'UMAP dim 1', 'UMAP dim 2', 'TCGA LUAD/LUSC samples - UMAP (all samples)')
    figPca = make_scatter('pca1', 'pca2', 'PC 1', 'PC 2', 'TCGA LUAD/LUSC samples - PCA (all samples)')
    _LUAD_C, _LUSC_C = ('#4C72B0', '#DD8452')

    def make_bar(df, col):
        sub = pd.DataFrame({'v': df[col].astype(str).replace('nan', 'NA'), 't': df['cancer_type']})
        ct = pd.crosstab(sub['v'], sub['t'])
        cats = list(ct.index)
        luad = [int(ct.loc[c, 'LUAD']) if 'LUAD' in ct.columns else 0 for c in cats]
        lusc = [int(ct.loc[c, 'LUSC']) if 'LUSC' in ct.columns else 0 for c in cats]
        return (cats, luad, lusc)
    _bar_cols = ['cancer_type', 'sex', 'stage', 'os_status', 'race', 'has_treatment']
    _cats, _luad, _lusc = make_bar(embDf, 'cancer_type')
    figBar = go.Figure()
    figBar.add_trace(go.Bar(x=_cats, y=_luad, name='LUAD', marker_color=_LUAD_C))
    figBar.add_trace(go.Bar(x=_cats, y=_lusc, name='LUSC', marker_color=_LUSC_C))
    _buttons = []
    for col in _bar_cols:
        c2, l2, s2 = make_bar(embDf, col)
        _buttons.append(dict(label=col, method='update', args=[{'x': [c2, c2], 'y': [l2, s2]}, {'title': f'Counts per {col} value (stacked)'}]))
    figBar.update_layout(barmode='stack', updatemenus=[dict(type='dropdown', direction='down', showactive=True, x=1.02, y=1.08, buttons=_buttons, bgcolor='white')], title=dict(text='Counts per cancer_type value (stacked)', x=0.5, font=dict(size=16)), xaxis=dict(title='value', gridcolor='#eee'), yaxis=dict(title='number of samples', gridcolor='#eee'), paper_bgcolor='white', plot_bgcolor='white', font=dict(family='Helvetica Neue, Arial, sans-serif', size=13), legend=dict(x=1.02, y=1.0, bgcolor='white'), width=950, height=620, margin=dict(l=60, r=170, t=60, b=80))
    display(figUmap)
    display(figPca)
    display(figBar)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Now let's test your new function's mettle

    Alright, now let's test your new function's mettle using different values for the hyperparameter governing regularisation. Below, you will find code to make a table of results on train and test value, and to plot the performance of the classifier on train and test sets across regularisation values.

    Your job to write the code to train the classifier and see which value performs best.

    Your job, in detail:

    * Load the expression data (`TCGA_data/TCGA_LUAD_LUSC_expression_log2rsem.npz`): a matrix of **20,512 genes x 994 samples** (all LUAD + LUSC samples, log2(RSEM+1) -- no genes filtered out!). Labels: LUSC = 1, LUAD = 0.
    * **Subset the samples** (seeded, so everyone gets the same result): take 150 LUAD + 150 LUSC samples using `np.random.default_rng(42)`.
    * **Standardise** the features (z-score per gene) -- but compute the mean/SD **on the training part only** and apply them to both parts (this is proper ML hygiene: the test set should stay "unseen").
    * Split into 80% train / 20% test (stratified by class).
    * Make a list of the lambda values to train on (`lambdaValues`; **use lambda values of 0, 0.1, 1, 10, 100, 1000 and 10000**), an empty list to store the test cost in (`testCostList`), and a list for the final thetas after gradient descent (`finalThetaList`).
    * Now make a `for`-loop that loops over the different `lambdaValues`.
    * In that loop, make another loop that performs 300 gradient descent steps with an alpha of **0.01** on `trainTCGA`.
    * After that's done, calculate the cost on `testTCGA` **without regularisation (lambda of 0)**. Remember: you don't use the regularisation parameter in the final predictions, because you use it _during training_ to prevent overfitting, and then want to know how well you really do on the test data.
    * Append the result to the `testCostList`.
    * Finally, look at the DataFrame containing the theta parameters found for the different values of lambdas, and the cost calculated on the test set (code to make it is given below). What do you see?

    Hints:
    * Why alpha = 0.01 and not 0.2 like before? The gradient is now a vector of 20,512 numbers, and each step moves *all* of them. A step size that felt fine in 8 dimensions is reckless in 20,512: a small alpha keeps the walk under control (you can try 0.2 and see that on this data GD still converges -- the interesting failure mode here is not divergence but **memorisation**, see below).
    * Watch the training cost at lambda = 0: with 20,512 genes and only 240 training samples, an unregularised model reaches (near-)zero training cost -- it has enough parameters to simply *remember* the training set. The question is what that does to the test cost.
    * The first time you run this it will take a minute or two. That is normal: you are now doing real (well, small) machine learning.
    * If you get stuck on a step, ask a question or look at the answers to see how to do that step.
    """)
    return


@app.cell
def _(Path, np, tcgaClinical):
    # everyone gets the same subset and split
    rng = np.random.default_rng(42)

    tcgaExpr = np.load(Path(__file__).parent / "TCGA_data" / "TCGA_LUAD_LUSC_expression_log2rsem.npz", allow_pickle=True)
    exprData = tcgaExpr["expression"]            # samples x genes
    exprSampleIds = tcgaExpr["sample_ids"]
    print("expression matrix:", exprData.shape)

    # labels: LUSC = 1, LUAD = 0 (join on the clinical table)
    exprClin = tcgaClinical.set_index("sample_barcode").reindex([str(s) for s in exprSampleIds])
    assert exprClin["cancer_type"].notna().all(), "some expression samples have no clinical label"
    yAll = np.array([1 if t == "LUSC" else 0 for t in exprClin["cancer_type"]], dtype=float)[:, np.newaxis]
    print("class balance:", np.bincount(np.ravel(yAll).astype(int)))

    # answer
    # seeded stratified subset: 150 LUAD + 150 LUSC (blocks kept separate for the 80/20 split)
    idxLuad = np.where(np.ravel(yAll == 0))[0]
    idxLusc = np.where(np.ravel(yAll == 1))[0]
    sel = np.r_[rng.choice(idxLuad, 150, replace=False), rng.choice(idxLusc, 150, replace=False)]
    Xsub, ysub = exprData[sel], yAll[sel]

    # 80/20 split (stratified: first 120 of each class for training, last 30 for testing)
    nPerTrain = 120
    trainIdx = np.r_[np.arange(0, nPerTrain), np.arange(150, 150 + nPerTrain)]
    testIdx = np.r_[np.arange(nPerTrain, 150), np.arange(150 + nPerTrain, 300)]
    trainTCGA, yTrainTCGA = Xsub[trainIdx], ysub[trainIdx]
    testTCGA, yTestTCGA = Xsub[testIdx], ysub[testIdx]

    # z-score using TRAIN-only statistics
    # ---------------------------------------------------------------------------
    # Gene filter (transparency note): we drop genes that have ZERO variance in
    # the 240 training samples - they are completely uninformative for this
    # classification problem (a gene that never changes expression cannot help
    # separate LUAD from LUSC). We also drop them because dividing by their
    # (zero) standard deviation would blow up the z-scores of the test set.
    # The same mask is applied to the test set, and the filter is computed on
    # the TRAINING part only (no test-set information leaks into the choice).
    sdRaw = trainTCGA.std(axis=0, keepdims=True)
    keep = np.ravel(sdRaw > 0)
    nDropped = trainTCGA.shape[1] - int(keep.sum())
    print(f"zero-variance gene filter: dropped {nDropped} of {trainTCGA.shape[1]} genes "
          f"(kept {int(keep.sum())})")
    trainTCGA = trainTCGA[:, keep]
    testTCGA = testTCGA[:, keep]
    mu = trainTCGA.mean(axis=0, keepdims=True)
    sd = trainTCGA.std(axis=0, keepdims=True) + 1e-9
    trainTCGA = (trainTCGA - mu) / sd
    testTCGA = (testTCGA - mu) / sd
    print("train:", trainTCGA.shape, "test:", testTCGA.shape)
    # end answer
    return testTCGA, trainTCGA, yTestTCGA, yTrainTCGA


@app.cell
def _(
    computeGradients,
    costFuncLogReg_1,
    gradientDescentStep,
    np,
    testTCGA,
    trainTCGA,
    yTestTCGA,
    yTrainTCGA,
):
    lambdaValues = np.array([0.0, 0.1, 1, 10, 100, 1000, 10000])
    testCostList = []
    finalThetaList = []
    nSteps = 300
    alpha = 0.01
    startThetas = np.zeros((trainTCGA.shape[1] + 1, 1))
    for _lambda_ in lambdaValues:
        thetas = startThetas
        for step in range(nSteps):
            gradients = computeGradients(thetas, trainTCGA, yTrainTCGA, lambda_=_lambda_, method='logistic')
            thetas = gradientDescentStep(thetas, gradients, alpha)
        finalThetaList.append(thetas)
        testCostList.append(costFuncLogReg_1(thetas.copy(), testTCGA, yTestTCGA, lambda_=0))
    assert np.isfinite(np.array(testCostList)).all(), 'non-finite test cost detected - try a smaller alpha'
    return finalThetaList, lambdaValues, startThetas, testCostList


@app.cell
def _(
    costFuncLogReg_1,
    display,
    finalThetaList,
    lambdaValues,
    np,
    pd,
    plt,
    startThetas,
    testCostList,
    trainTCGA,
    yTrainTCGA,
):
    assert np.isfinite(np.ravel(np.array(testCostList))).all(), 'non-finite test cost detected - if your table/plot looks broken, try a smaller alpha (e.g. 0.001)'
    finalThetas = [np.ravel(elem) for elem in finalThetaList]
    dataFrame = pd.DataFrame(np.c_[np.vstack(finalThetas), np.array(testCostList)])
    columnNames = ['theta_' + str(elem) for elem in list(range(len(startThetas)))]
    columnNames.append('testSetCost')
    dataFrame.columns = columnNames
    dataFrame.set_index(lambdaValues, inplace=True)
    display(dataFrame)
    trainCostList = []
    for _lambda_ in lambdaValues:
        idx = np.where(lambdaValues == _lambda_)[0][0]
        trainCostList.append(costFuncLogReg_1(finalThetaList[idx].copy(), trainTCGA, yTrainTCGA, lambda_=0))
    _fig, _ax = plt.subplots(figsize=(8, 5))
    _ax.plot(lambdaValues, trainCostList, 'o-', label='train cost')
    _ax.plot(lambdaValues, testCostList, 's-', label='test cost')
    _ax.set_xscale('log')
    _ax.set_xlabel('lambda')
    _ax.set_ylabel('cost (unregularised)')
    _ax.set_title('Regularised logistic regression on TCGA LUAD vs LUSC')
    _ax.legend()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Regularised logistic regression results

    If all goes well, you will see that the cost on the test set first goes **down** as $\lambda$ increases, and then goes back **up** for very large $\lambda$. Without regularisation the model reaches a (near-)zero training cost -- with 20,512 genes and only 240 training samples it can simply memorise the training set -- and that memory does not fully transfer to the test set. Moderate regularisation keeps the parameters small, which gives better-calibrated predictions on the test set (a lower test cost). Too much regularisation squeezes all parameters towards zero and the model starts to underfit: train and test cost both go up.

    Note that the test *accuracy* hardly changes: LUAD vs LUSC is an easy problem (remember the UMAP!), so even the unregularised model gets almost every test sample right. Regularisation matters most when you have many features and a harder problem; here you mainly see its effect in the cost.

    For comparison, here is what a proper optimiser (L-BFGS, the same `fmin_bfgs` you saw earlier) achieves when we let it converge on this problem -- **we ran this for you, because it takes a while** (this is also what you would use in practice rather than 300 fixed gradient steps):
    """)
    return


@app.cell
def _(Path, display, pd, plt):
    # results of the slower L-BFGS fit across the same lambda grid (precomputed by the course team)
    precomputed = pd.read_csv(Path(__file__).parent / "TCGA_data" / "TCGA_LUAD_LUSC_student_path_precomputed.csv")
    display(precomputed[['lambda', 'bfgs_train_cost', 'bfgs_test_cost', 'bfgs_test_acc']].round(4))
    _fig, _ax = plt.subplots(figsize=(8, 5))
    _ax.plot(precomputed['lambda'], precomputed['bfgs_train_cost'], 'o-', label='train cost (L-BFGS)')
    _ax.plot(precomputed['lambda'], precomputed['bfgs_test_cost'], 's-', label='test cost (L-BFGS)')
    _ax.set_xscale('log')
    _ax.set_xlabel('lambda')
    _ax.set_ylabel('cost (unregularised)')
    _ax.set_title('TCGA LUAD vs LUSC - L-BFGS fits across lambda')
    _ax.legend()
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## ...and now the modern way: scikit-learn

    Remember the opening line of this practical? *"Modern libraries take care of a LOT of heavy lifting for you."* Let's prove it. Use `sklearn.linear_model.LogisticRegression` with `solver="liblinear"` and `l1_ratio=1` (the modern spelling of L1 regularisation -- the old `penalty="l1"` argument is deprecated in sklearn >= 1.8 and removed in 1.10), `random_state=42`, and loop over a grid of inverse-regularisation values $C \in [10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 100]$ (note: sklearn's $C$ is the *inverse* of $\lambda$ -- large $C$ = little regularisation). Record the train and test accuracy (and the test cost via `sklearn.metrics.log_loss`) for each $C$.

    Your job:

    * Make the list `CValues`, and lists `trainAccList`, `testAccList`, `testLogLossList`.
    * Loop over the `CValues`; for each, fit a `LogisticRegression` on `trainTCGA` and evaluate on both parts.
    * Use `display()` on a small DataFrame (code given below) and make a plot of train/test accuracy vs $C$ (code given below). Which $C$ performs best on the test set?
    """)
    return


@app.cell
def _(np, testTCGA, trainTCGA, yTestTCGA, yTrainTCGA):
    # answer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    CValues = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]
    trainAccList, testAccList, testLogLossList = [], [], []
    for C in CValues:
        clf = LogisticRegression(solver="liblinear", l1_ratio=1, C=C, random_state=42, max_iter=500)
        clf.fit(trainTCGA, np.ravel(yTrainTCGA))
        trainAccList.append(clf.score(trainTCGA, np.ravel(yTrainTCGA)))
        testAccList.append(clf.score(testTCGA, np.ravel(yTestTCGA)))
        testLogLossList.append(log_loss(np.ravel(yTestTCGA), clf.predict_proba(testTCGA)[:, 1]))
    bestC = CValues[int(np.argmax(testAccList))]
    bestClf = LogisticRegression(solver="liblinear", l1_ratio=1, C=bestC, random_state=42, max_iter=500).fit(trainTCGA, np.ravel(yTrainTCGA))
    # end answer
    return CValues, bestC, bestClf, testAccList, testLogLossList, trainAccList


@app.cell
def _(
    CValues,
    bestC,
    display,
    pd,
    plt,
    testAccList,
    testLogLossList,
    trainAccList,
):
    # given code: table + plot of the sklearn results
    sklResults = pd.DataFrame({'C': CValues, 'trainAcc': trainAccList, 'testAcc': testAccList, 'testLogLoss': testLogLossList})
    display(sklResults.round(4))
    _fig, _ax = plt.subplots(figsize=(8, 5))
    _ax.plot(sklResults['C'], sklResults['trainAcc'], 'o-', label='train accuracy')
    _ax.plot(sklResults['C'], sklResults['testAcc'], 's-', label='test accuracy')
    _ax.set_xscale('log')
    _ax.set_xlabel('C (inverse regularisation)')
    _ax.set_ylabel('accuracy')
    _ax.set_title('scikit-learn L1-regularised logistic regression on TCGA LUAD vs LUSC')
    _ax.legend()
    print('best C:', bestC, 'test accuracy: %.3f' % max(testAccList))
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Classifier performance

    We've talked in the lectures about the performance of a classification algorithm. We want to know the true positive rate and false positive rates for a given threshold, but also the classifier's performance over a range of thresholds. It is not too difficult to make a ROC curve yourself. Let's do that now for the best classifier (the sklearn model with the best $C$ you found above).

    Up to you to:

    * Make predictions on the test set (`testTCGA`) with `bestClf` (use `predict_proba` -- the probability of the positive class, LUSC).
    * Make a range of 200 thresholds (from 1 to 0) for saying something is the positive set (use `np.linspace` for this).
    * Make two empty lists: `truePositiveRates` and `trueNegativeRates`.
    * Make a for loop over the different thresholds you defined. Within that loop:
        * Turn the probabilities into class labels using `np.where` and the current threshold value.
        * Calculate the true positive rate (sensitivity/recall) and append it to the list.
        * Calculate the true negative rate and append it to the `trueNegativeRates` list.
    * Finally make a plot of the sensitivity (true positive rate) on the y-axis and 1-specificity (1-TNR) on the x-axis. (use `fig, ax = plt.subplots()` and `ax.plot()`). Don't forget to set the axis labels and a title! Compute the area under the curve (AUC) too, and interpret it.
    * **Bonus:** do the same for the *unregularised* model ($C = 10^4$) and overlay the two ROC curves. What changes?

    See the relevant excerpt from the slide below, and look [here](https://glassboxmedicine.com/2019/02/23/measuring-performance-auc-auroc/) for more explanation if you want it! <br> ![SensitivityAndSpecificity](SensitivityAndSpecificity.PNG)
    """)
    return


@app.cell
def _(Path, mo):
    mo.image(Path(__file__).parent / "SensitivityAndSpecificity.png", width=500)
    return


@app.cell
def _(bestClf, np, plt, testTCGA, yTestTCGA):
    # answer
    predsBest = bestClf.predict_proba(testTCGA)[:, 1]
    thresholdRange = np.linspace(1, 0, 200)
    truePositiveRate, trueNegativeRate = ([], [])
    for threshold in thresholdRange:
        classLabelsThisThreshold = np.where(predsBest >= threshold, 1, 0)
        tp = np.sum(classLabelsThisThreshold[np.ravel(yTestTCGA == 1)] == 1)
        fn = np.sum(classLabelsThisThreshold[np.ravel(yTestTCGA == 1)] == 0)
        tn = np.sum(classLabelsThisThreshold[np.ravel(yTestTCGA == 0)] == 0)
        fp = np.sum(classLabelsThisThreshold[np.ravel(yTestTCGA == 0)] == 1)
        truePositiveRate.append(tp / (tp + fn))
        trueNegativeRate.append(tn / (tn + fp))
    oneMinusSpecificity = [1 - elem for elem in trueNegativeRate]
    _fig, _ax = plt.subplots(figsize=(9, 9))
    _ax.plot(oneMinusSpecificity, truePositiveRate)
    _ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='random classifier')
    _ax.set_title('ROC curve for best classifier (TCGA LUAD vs LUSC)')
    _ax.set_xlabel('1-Specificity')
    _ax.set_ylabel('Sensitivity')
    from sklearn.metrics import roc_auc_score
    aucValue = roc_auc_score(np.ravel(yTestTCGA), predsBest)
    _ax.text(0.6, 0.15, f'AUC = {aucValue:.3f}', fontsize=13)
    _ax.legend()
    # end answer
    print('AUC:', aucValue)
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What I'd like you to remember here:
    * What regularisation is, and how it works (penalising large weights for parameters, thereby forcing the algorithm to focus on those that really give it a lot of _bang for its buck_ and decreasing overfitting)
    * How to implement regularisation, and how the parameter $\lambda$ affects it
    * That with many features (here: 20,512 genes!) an unregularised model will happily memorise the training set -- and why that hurts generalisation
    * That the first 80% of any real ML project is getting the data right: exploring it, finding missing values and labels that do not match
    * How to make a ROC plot, and what exactly is depicted on it, as well as why we might want to compare something like ROC AUC between classifiers, rather than accuracy. Note also that ROC AUC also compares wholly unrealistic thresholds (we would never use a threshold where we just say that everyone is positive or negative, say), so more clever comparison metrics exist. Note also that the ROC AUC does not, in and of itself, say much about out-of-domain generalisation, which might be most important in the real world!

    ## Final words

    Congratulations. You've implemented regularised logistic regression on a real omics dataset (that you explored yourself) and made your own ROC curve. We'll now move on to multiclass logistic regression and then to neural networks!

    ## Survey

    "I want a Survey, hey! Giving feedback for the very first time. I want a su-u-u-u-rvey, got some feedback, on my mi-i-i-i-n-d". Thanks Weird Al, [very cool](https://www.youtube.com/watch?v=notKtAgfwDA). Here you go: [clickety-click](https://docs.google.com/forms/d/e/1FAIpQLSfaeqtRTz5KMqcmxQuOI5GYWHMejjh5_yuiCNSnNblpdKb0hQ/viewform?usp=sf_link).
    """)
    return


if __name__ == "__main__":
    app.run()
