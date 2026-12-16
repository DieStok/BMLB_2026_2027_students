# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["ipython==9.16.1", "ipywidgets==8.1.8", "marimo==0.23.16", "matplotlib==3.10.0", "numpy==2.3.5", "pandas==2.3.3", "scikit-learn==1.9.0", "scipy==1.16.3", "seaborn==0.13.2"]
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
    ## Afternoon practical day 3

    You've just learned about convolutional neural networks. There will be a sneak peek into them at the end. For now, however, we finally implement backpropagation.

    **Notes**:

    1. there's a lot of math in this notebook. This is to help you, not to make your life hell. So know this: the goal here is to implement backpropagation with linear algebra. As long as you understand what backpropagation aims to do and how that is embedded in the formulae, that's mission accomplished. Try to implement it, but if you don't manage there is always the answers. Skip whatever math you don't want to read, especially the recaps!
    2. There is time to finish this tomorrow: the more involved practical on multiple sequence alignment and clustering has been removed from the course, so tomorrow has only 2 short practicals planned, both on clustering methods that are easily understood and well-known. (K-means and basic hierarchical clustering). Hence: go at your own pace, get as far as you can.
    """)
    return


@app.cell
def _():
    # run this cell to set things up
    import ipywidgets as widgets, numpy as np, pandas as pd
    from numpy.random import default_rng
    from pathlib import Path

    # '%matplotlib inline' command supported automatically in marimo
    import matplotlib.pyplot as plt
    import math
    import seaborn as sns
    from IPython.display import display, Markdown, Math
    import scipy
    from scipy.optimize import fmin_bfgs, fmin_cg, fmin, fmin_l_bfgs_b, fmin_tnc
    import sklearn

    return Path, default_rng, fmin_cg, np, plt, scipy


@app.cell
def _(np):
    # important functions
    def mySigmoid(data):
        data = np.array(data)
        output = 1 / (1 + np.exp(-data))
        return output

    def mySigmoidGradient(x):
        outcome = mySigmoid(x) * (1 - mySigmoid(x))
        return outcome

    def nnCostFunction(nnThetas, X, y, lambda_=0, inputLayerSize=784, hiddenLayerSize=25, classLabels=10, smallValueToRemoveInfinity=1e-12):
        m = len(X)
        hiddenLayerParamNr = hiddenLayerSize * (inputLayerSize + 1)
        thetaOneMatrix = np.reshape(nnThetas[0:hiddenLayerParamNr], (hiddenLayerSize, inputLayerSize + 1))
        outputLayerParamStart = hiddenLayerParamNr
        thetaTwoMatrix = np.reshape(nnThetas[outputLayerParamStart:], (classLabels, hiddenLayerSize + 1))
        inputs = np.c_[np.ones(shape=(len(X), 1)), X]
        weightedSumHL = inputs @ thetaOneMatrix.T
        activationsHL = mySigmoid(weightedSumHL)
        inputsOL = np.c_[np.ones(shape=(len(activationsHL), 1)), activationsHL]
        weightedSumOL = inputsOL @ thetaTwoMatrix.T
        activationsOL = mySigmoid(weightedSumOL)
        J = 1 / m * np.sum(-(y * np.log(activationsOL + smallValueToRemoveInfinity)) - (1 - y) * np.log(1 - activationsOL + smallValueToRemoveInfinity))
        regThetaOne = np.sum(np.square(thetaOneMatrix[:, 1:]))  # reshaping the list of parameters to matrices
        regThetaTwo = np.sum(np.square(thetaTwoMatrix[:, 1:]))
        regCost = J + lambda_ / (2 * m) * (regThetaOne + regThetaTwo)
        return regCost

    def numericalGradientApproximation(nnThetas, X, y, lambda_=0, e=0.0001, indexToStop=200):
        nnThetasMinusE = nnThetas - e
        nnThetasPlusE = nnThetas + e
        listGradients = []  # calculating the forward pass
        for index, value in enumerate(nnThetas):
            if index % 50 == 0:
                print('Parameter ' + str(index) + ' out of ' + str(len(nnThetas)))
            minusEThetas = nnThetas.copy()
            minusEThetas[index] = nnThetasMinusE[index]
            minusECost = nnCostFunction(minusEThetas, X, y, lambda_)
            plusEThetas = nnThetas.copy()
            plusEThetas[index] = nnThetasPlusE[index]
            plusECost = nnCostFunction(plusEThetas, X, y, lambda_)  # cost
            numericalGradApproxThisTheta = (plusECost - minusECost) / (2 * e)
            listGradients.append(numericalGradApproxThisTheta)
            if index == indexToStop:
                break
        return np.array(listGradients)  # regularised cost  # remember: units in the rows, their parameters in the columns  # Hence, [:,1:] removes the columns with the bias term.  # Only do this for the first ~150 thetas. Otherwise it takes entirely too long!

    return (
        mySigmoid,
        mySigmoidGradient,
        nnCostFunction,
        numericalGradientApproximation,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Backpropagation recap
    ### Feel free to skip if you've heard enough about it already (specifically, skip to "Backpropagation-linear-algebra")

    Let's take a moment to step back and understand what you want to do here. We want to change the parameters of the network such that we can decrease the cost on our training examples. This involves calculating partial derivatives of the cost with respect to all the parameters in the network. The _way_ we do that is by chaining many partial derivatives together: the chain rule of derivation will be getting some heavy use. To recap what you've learned so far: the fundamental equations of backpropagation are:
    1. **The error of a neuron**:
    $$\delta^{(l)}_j = \frac{\partial C}{\partial z^{(l)}_j} = \frac{\partial C}{\partial a^{(l)}_j} \cdot \frac{\partial a^{(l)}_j}{\partial z^{(l)}_j}$$
    This says: the error of a certain neuron _j_ in layer _l_ is equal to the partial derivative of the cost with respect to the weighted sum it produces (remember, $z^{(l)}_j$ is just $\sum \limits _{i=1} ^{n_{weights}} w_i \cdot a^{(l-1)}_i  + b$. In other words: in our case a neuron in the output network takes in 25 inputs ($a^{(l-1)}_1$ until $a^{(l-1)}_{25}$) and multiplies them with a separate weight for each, takes the sum, and adds the bias). And that $\frac{\partial C}{\partial z^{(l)}_j}$ in turn is equal to the partial derivative of the cost with respect to the activation, times the partial derivative of the activation with respect to this weighted sum. This is because of the chain rule: <br>![ChainRule](ChainRule.PNG) <br> We want the derivative of the cost relative to the weighted sum (because we can change those weights and the bias), but those are passed through the nonlinear sigmoid activation function. So in our case, $ f = \sigma(g)$ and $g(inputs, weights, biases) = \sum \limits _{i=1} ^{n_{weights}} w_{i,j} \cdot a^{(l-1)}_i  + b^{(l)}_j = z^{(l)}_j$. Luckily the derivative of the sigmoid function is easy: $\sigma(x) \cdot (1-\sigma(x))$. Note also that our function g depends on the inputs of the previous layer, the weights, and the bias, so we need partial derivatives with respect to each of these! <br> <br> If we fill that all in we get:
    $$
     \delta^{(l)}_j = \frac{\partial C}{\partial a^{(l)}_j} \cdot \frac{\partial a^{(l)}_j}{\partial z^{(l)}_j} = \frac{\partial C}{\partial {sigmoid(\sum \limits _{i=1} ^{n_{weights}} w_{i,j} \cdot a^{(l-1)}_i  + b^{(l)}_j})} \cdot \frac{{\partial {sigmoid(\sum \limits _{i=1} ^{n_{weights}} w_{i,j} \cdot a^{(l-1)}_i  + b^{(l)}_j})}}{{\partial \sum \limits _{i=1} ^{n_{weights}} w_{i,j} \cdot a^{(l-1)}_i  + b^{(l)}_j}}
    $$
    Which equals:
    $$ \delta^{(l)}_j = \frac{\partial C}{\partial a^{(l)}_j} \cdot \frac{\partial a^{(l)}_j}{\partial z^{(l)}_j} = \frac{\partial C}{\partial {sigmoid(\sum \limits _{i=1} ^{n_{weights}} w_{i,j} \cdot a^{(l-1)}_i  + b^{(l)}_j})} \cdot {sigmoid(z^{(l)}_j) \cdot (1 - sigmoid(z^{(l)}_j))}$$
    You can just think of delta as the partial derivative of the cost w.r.t. the weighted sum that a certain neuron produces. To be entirely sure that this is understood, look at the image below: ![image](ExampleNeuralNetwork5.PNG) The cost function in this case hinges on $$\begin{bmatrix}a^{(l)}_1 = 0.33 \\ a^{(l)}_2 = 0.8 \\ a^{(l)}_3 = 0.189\end{bmatrix}$$ If we use MSE as the cost function, $C = \frac{1}{2} \sum \limits _{j} (a^{(l)}_j - y_j)^2$, then $\frac{\partial C}{\partial a^{(l)}_j} = a^{(l)}_j - y_j$. The sigmoid derivative is $\sigma'(z^{(l)}_j) = a^{(l)}_j \cdot (1 - a^{(l)}_j)$, because $a^{(l)}_j = \sigma(z^{(l)}_j)$. So we have here $$\begin{bmatrix}\delta^{(l)}_1 = (0.33 - 0) \cdot 0.33 \cdot (1 - 0.33) \\ \delta^{(l)}_2 = (0.8 - 1) \cdot 0.8 \cdot (1 - 0.8) \\ \delta^{(l)}_3 = (0.189 - 0) \cdot 0.189 \cdot (1 - 0.189)\end{bmatrix}$$ We can calculate those values, and they turn out to be  $$\begin{bmatrix}\delta^{(l)}_1 \approx 0.073 \\ \delta^{(l)}_2 \approx -0.032 \\ \delta^{(l)}_3 \approx 0.029\end{bmatrix}$$ Note the signs: the delta of neuron 2 is negative because its activation should go up (towards 1), while the other two are positive because their activations should go down (towards 0). <br> **Now it turns out that for the derivative of cross entropy (the cost function we're using instead of MSE), $\frac{\partial C}{\partial z^{(l)}_j} = \delta^{(l)}_j$ in the output layer just simplifies to $a^{(l)}_j - y_j$ because it cancels out the sigmoid derivative. In the example above, the deltas would then be $0.33$, $-0.2$ and $0.189$. See the derivative of cross entropy [here](https://stats.stackexchange.com/a/371282) and look at the Deep Learning Crash Course slides in the extra material if you want to learn more!**
    Okay, so we now have a partial derivative for the cost w.r.t. the neurons in the output layer. With that we can move on to part 2 and 3. <br> <br>

    2. **The partial derivative of the cost w.r.t. a bias**. This is just:  $$\frac{\partial C}{\partial b^{(l)}_j} = \frac{\partial C}{\partial a^{(l)}_j} \cdot \frac{\partial a^{(l)}_j}{\partial z^{(l)}_j} \cdot \frac{\partial z^{(l)}_j}{\partial b^{(l)}_j} = \delta^{(l)}_j \cdot \frac{\partial z^{(l)}_j}{\partial b^{(l)}_j}$$ Or in words: how the cost is affected by a certain bias is how the cost is changed by a certain activation times how that activation is changed by a weighted sum times how that weighted sum is changed by a change in its bias. It is easy to see that $$\frac{\partial z^{(l)}_j}{\partial b^{(l)}_j} = \frac{\partial \sum \limits _{i=1} ^{n_{weights}} w_i \cdot a^{(l-1)}_i  + b^{(l)}_j}{\partial {b^{(l)}_j}} = 1 $$This is just like $$\frac{\partial (ax + b)}{\partial {b}} = 1 $$ while $$\frac{\partial (ax + b)}{\partial {a}} = x $$Taken together, the partial derivative of the cost relative to a certain bias is just $$\delta^{(l)}_j$$

    3. **The partial derivative of the cost w.r.t. a weight**. This is just: $$\frac{\partial C}{\partial w^{(l)}_{i,j}} = \frac{\partial C}{\partial a^{(l)}_j} \cdot \frac{\partial a^{(l)}_j}{\partial z^{(l)}_j} \cdot \frac{\partial z^{(l)}_j}{\partial w^{(l)}_{i,j}} = \delta^{(l)}_j \cdot \frac{\partial z^{(l)}_j}{\partial w^{(l)}_{i,j}}$$ For our toy network above, i runs from 1 to 2: there are 2 inputs for each neuron in the output layer, 1 for each hidden unit, and they both have a weight. j runs from 1 to 3 for the 3 neurons in the output layer. If we expand the term on the right and calculate it, we get: $$\frac{\partial z^{(l)}_j}{\partial w^{(l)}_{i,j}} = \frac{\partial \sum \limits _{i=1} ^{n_{weights}} w_{i,j} \cdot a^{(l-1)}_i  + b^{(l)}_j}{\partial {w^{(l)}_{i,j}}} =  a^{(l-1)}_i$$ Putting it together, we get: $$\delta^{(l)}_j \cdot a^{(l-1)}_i$$ <br> <br>

    4. **Computing the partial derivative of the cost w.r.t. the activations from the previous layer --> propagating the errors back one layer**. We've done the partial derivatives of the weights and the biases, but we also want to calculate the partial derivative of the cost function relative to the input activations the output layer got. Each neuron _j_ in layer _l-1_ feeds into every neuron _k_ in layer _l_, so it affects the cost through all of them, and we need to sum over k. Here goes:
    $$\frac{\partial C}{\partial z^{(l-1)}_{j}} = \sum \limits _{k=1} ^{n_{neurons}} \frac{\partial C}{\partial a^{(l)}_k} \cdot \frac{\partial a^{(l)}_k}{\partial z^{(l)}_k} \cdot \frac{\partial z^{(l)}_k}{\partial a^{(l-1)}_{j}} \cdot \frac{\partial a^{(l-1)}_j}{\partial z^{(l-1)}_{j}} = \sum \limits _{k=1} ^{n_{neurons}} \delta^{(l)}_k \cdot \frac{\partial z^{(l)}_k}{\partial a^{(l-1)}_{j}} \cdot \sigma'(z^{(l-1)}_j)$$
    In words: How the cost hinges on the weighted sum $z^{(l-1)}_{j}$ in the previous layer is how the cost hinges on an activation in the output layer, times how that activation hinges on the weighted sum that the output neuron calculates, times how that weighted sum hinges on the activation it takes in from layer l-1, times how that activation hinges on its own weighted sum, all summed over the $n_{neurons}$ neurons in layer l. We already know $$\frac{\partial C}{\partial a^{(l)}_k} \cdot \frac{\partial a^{(l)}_k}{\partial z^{(l)}_k} = \delta^{(l)}_k \\ \text{and } \frac{\partial a^{(l-1)}_j}{\partial z^{(l-1)}_{j}} \text{ is just the sigmoid derivative: } \sigma(z^{(l-1)}_j) \cdot (1-\sigma(z^{(l-1)}_j))$$ So all we need to do is calculate: $$\frac{\partial z^{(l)}_k}{\partial a^{(l-1)}_{j}}$$ which is just:
    $$\frac{\partial z^{(l)}_k}{\partial a^{(l-1)}_{j}} = \frac{\partial \sum \limits _{i=1} ^{n_{weights}} w^{(l)}_{i,k} \cdot a^{(l-1)}_i  + b^{(l)}_k}{\partial {a^{(l-1)}_{j}}} =  w^{(l)}_{j,k}$$ because only the term with $i = j$ contains $a^{(l-1)}_j$. Finally this results in: $$\delta^{(l-1)}_j = \left( \sum \limits _{k=1} ^{n_{neurons}} w^{(l)}_{j,k} \cdot \delta^{(l)}_k \right) \cdot \sigma'(z^{(l-1)}_j)$$

    ## Phew, that's a lot. The executive summary:
    1. Calculate error in the final layer with $\delta_j^{(L)} = \frac{\partial C}{\partial a^{(L)}_j} \cdot \frac{\partial a^{(L)}_j}{\partial z^{(L)}_j} = \frac{\partial C}{\partial a^{(L)}_j} \cdot \sigma'(z^{(L)}_j)$. **For the cross entropy cost function that we use, this is just $a^{(L)}_j - y_j$**
    2. The partial derivative w.r.t. to each bias is just $\delta_j^{(l)}$.
    3. The partial derivative of the cost w.r.t. each weight $w^{(l)}_{i,j}$ is just $\delta_j^{(l)} \cdot a^{(l-1)}_i$
    4. You can propagate the initial error back by multiplying it with the weights, summing over the neurons in layer l, and multiplying with the derivative of the sigmoid function to get $\delta^{(l-1)}_j = \left( \sum \limits _{k=1} ^{n_{neurons}} w^{(l)}_{j,k} \cdot \delta^{(l)}_k \right) \cdot \sigma'(z^{(l-1)}_j)$
    """)
    return


@app.cell
def _(Path, mo):
    mo.hstack(
        [
            mo.image(Path(__file__).parent / "ChainRule.PNG", width=400),
            mo.image(Path(__file__).parent / "ExampleNeuralNetwork5.png", width=400),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Implementing this with linear algebra

    Now the above has myriad indices (i,j,l) to show what weight of what neuron in what layer we are talking about, because we need to do these things for every weight in every neuron in every layer, and that for every training example as well. You can do this using loops for a single training example, but that is not the [~~wae~~](https://knowyourmeme.com/memes/ugandan-knuckles) way.

    Instead, we'll do this using linear algebra. Here's a toy network again: ![image](ToyNetworkLinAlg2.PNG)
    What's changed is that I have already calculated an (average) $\delta^{(L)}_j$ based on two training examples. These training examples have 2 features each. First a recap of the forward pass

    ## Forward pass linear algebra recap (feel free to skip)

    To make matters simple, here is a small example network where everything is annotated. Let's walk through what the linear algebra implementation of forward propagation would look like. <br>

    ![image](../../Day3/Practical_3/ExampleNeuralNetwork5.PNG) <br>

    The data looks like:

    $$\begin{bmatrix} 1 & feat_1val_1 & feat_2val_1 \\ 1 & feat_1val_2 & feat_2val_2 \end{bmatrix}$$

    The first matrix with the weights and biases is $\Theta^{(1)}$ and looks like this:

    $$
    \begin{bmatrix}
    \text{bias}_{\text{neuron}_1} & \text{weight}_{\text{input}_1,\text{neuron}_1} & \text{weight}_{\text{input}_2,\text{neuron}_1} \\
    \text{bias}_{\text{neuron}_2} & \text{weight}_{\text{input}_1,\text{neuron}_2} & \text{weight}_{\text{input}_2,\text{neuron}_2}
    \end{bmatrix}
    $$

    And its transpose looks like:

    $$
    \begin{bmatrix}
    b_{\text{n1}} & b_{\text{n2}} \\
    w_{1\text{n}_1} & w_{1\text{n}_2} \\
    w_{2\text{n}_1} & w_{2\text{n}_2}
    \end{bmatrix}
    $$

    Multiplied together you get: $ F \cdot {\Theta^{(1)}}^T$. 2 by 3 times 3 by 2 will make a 2 by 2 matrix of the weighted sums like so, $Z^{(l)} =$

    $$
    \begin{bmatrix}
    1 \cdot \text{bias}_{\text{neuron}_1} + \text{feat}_{1,\text{val}_1} \cdot \text{weight}_{\text{input}_1,\text{neuron}_1} + \text{feat}_{2,\text{val}_1} \cdot \text{weight}_{\text{input}_2,\text{neuron}_1} &
    1 \cdot \text{bias}_{\text{neuron}_2} + \text{feat}_{1,\text{val}_2} \cdot \text{weight}_{\text{input}_1,\text{neuron}_2} + \text{feat}_{2,\text{val}_2} \cdot \text{weight}_{\text{input}_2,\text{neuron}_2} \\
    1 \cdot \text{bias}_{\text{neuron}_1} + \text{feat}_{1,\text{val}_1} \cdot \text{weight}_{\text{input}_1,\text{neuron}_1} + \text{feat}_{2,\text{val}_1} \cdot \text{weight}_{\text{input}_2,\text{neuron}_1} &
    1 \cdot \text{bias}_{\text{neuron}_2} + \text{feat}_{1,\text{val}_2} \cdot \text{weight}_{\text{input}_1,\text{neuron}_2} + \text{feat}_{2,\text{val}_2} \cdot \text{weight}_{\text{input}_2,\text{neuron}_2}
    \end{bmatrix}
    $$

    Or, in a WAY more legible way:

    $$
    Z^{(l)} =
    \begin{bmatrix}
    z^{(l)}_{1,1} & z^{(l)}_{1,2} \\
    z^{(l)}_{2,1} & z^{(l)}_{2,2}
    \end{bmatrix}
    $$

    In this matrix, each row contains the weighted sums, $z^{(l)}$ for this layer for a certain training example, with column 1 corresponding to neuron 1, and column 2 corresponding to neuron 2. We can now perform the sigmoid on this layer to get the activations. I'm shortening the terms to make things more legible.

    $$
    A^{(l)} =
    \begin{bmatrix}
    \sigma( b_1 + f_{1} v_{1} \cdot w_1 n_1 + f_2 v_1 \cdot w_2 n_1 ) &
    \sigma( b_2 + f_1 v_2 \cdot w_1 n_2 + f_2 v_2 \cdot w_2 n_2 ) \\
    \sigma( b_1 + f_1 v_1 \cdot w_1 n_1 + f_2 v_1 \cdot w_2 n_1 ) &
    \sigma( b_2 + f_1 v_2 \cdot w_1 n_2 + f_2 v_2 \cdot w_2 n_2 )
    \end{bmatrix} =
    \begin{bmatrix}
    a^{(l)}_1 & a^{(l)}_2 \\
    a^{(l)}_1 & a^{(l)}_2
    \end{bmatrix}
    $$

    ------------------
    Where you are now:
    * you take input features
    * you prepend a column of ones
    * you multiply this with a matrix that contains biases (to be multiplied with 1) and weights (to be multiplied with each feature value).
    * This gives you a first matrix of weighted sums for the first layer, in this case 2 by 2, for 2 samples and 2 neurons.
    * You put this through the sigmoid activation function so you can fit nonlinear processes.

    So far so good, this is the meaning of the matrix $A^{(l)}$. We now do basically the same trick once more, until we get to the output layer:

    * These so-called activations $A^{(l)}$ are now the **features** for the next layer, so below you will start the process again: i) prepend ones; ii) multiply with matrix; iii) obtain weighted sums; iv) get activations.
    * There it ends, since we have just two layers here. The final activations are the probabilities for the class.

    Ready? Here goes:
    __________________

    Now we take this $A^{(l)}$, add a column of 1 to be multiplied with the biases in ${\Theta^{(2)}}^T$ and do that multiplication. Note that I've added the layer indices as superscript ${}^{\mathbf{L}}$
     to distinguish them from the previous layer's biases and weights:

    $$
    Z^{(L)} = \begin{bmatrix} 1 & a^{(l)}_1 & a^{(l)}_2 \\ 1 & a^{(l)}_1 & a^{(l)}_2 \end{bmatrix} \cdot \begin{bmatrix} b^{L}_1 & b^{(L)}_2 & b^{(L)}_3 \\ w_1n_1^{(L)} & w_1n_2^{(L)} & w_1n_3^{(L)} \\ w_2n_1^{(L)} & w_2n_2^{(L)} & w_2n_3^{(L)}\end{bmatrix} = \begin{bmatrix} z^{(L)}_1 & z^{(L)}_2 & z^{(L)}_3 \\ z^{(L)}_1 & z^{(L)}_2 & z^{(L)}_3 \end{bmatrix}
    $$

    Where again the first row are the weighted sums. Using the sigmoid activation function we get:
    $$
    \sigma(Z^{(L)}) = A^{(L)} = \begin{bmatrix} a^{(L)}_1 & a^{(L)}_2 & a^{(L)}_3 \\ a^{(L)}_1 & a^{(L)}_2 & a^{(L)}_3 \end{bmatrix}
    $$

    It's these final activations that you can compare with labels, which look like this:
    $$
    Y = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}
    $$

    ## Backpropagation linear algebra

    So finally, because of the cross entropy cost function (which allows us to skip multiplying with $\sigma'()$), we get:
    $$
    \delta^{(L)} = A^{(L)} - Y
    $$ This brings us back to this image, where you'd begin backpropagation with the _average error_ of the neurons over each training example if you weren't using linear algebra. With linear algebra, it's easier to do the averaging later, so we'll work with the 2 by 3 matrix of $\delta$ values for the 2 training samples:
    ![image](ToyNetworkLinAlg3.PNG)

    Now let's get us some partial derivatives!
    1. **Partial derivatives w.r.t. weights and biases output layer**: for the biases, this is just $\delta^{(L)}$. Thinking in linear algebra, we thus need to multiply them with a column or row of ones in some matrix. For the weights, it's each element of $\delta^{(L)}$ multiplied with the activations of the previous layer that led to it $A^{(l)}$. Note that I've added indices like $s_1$ to indicate sample 1 or sample 2. So we get: $$ {\delta^{(L)}}^T \cdot \begin{bmatrix} 1 & a^{(l)}_1s_1 & a^{(l)}_2s_1 \\ 1 & a^{(l)}_1s_2 & a^{(l)}_2s_2 \end{bmatrix} = \begin{bmatrix} 0.6 & 0.8 \\ 0.4 & -0.3 \\ 0.03 & 0.54 \end{bmatrix} \cdot \begin{bmatrix} 1 & a^{(l)}_1s_1 & a^{(l)}_2s_1 \\ 1 & a^{(l)}_1s_2 & a^{(l)}_2s_2 \end{bmatrix} = \begin{bmatrix} 0.6 \cdot 1 + 0.8 \cdot 1 & 0.6 \cdot a^{(l)}_1s_1  + 0.8 \cdot a^{(l)}_1s_2  & 0.6 \cdot a^{(l)}_2s_1 + 0.8 \cdot a^{(l)}_2s_2  \\ 0.4 \cdot 1 + -0.3 \cdot 1 & 0.4 \cdot a^{(l)}_1s_1 + -0.3 \cdot a^{(l)}_1s_2 & 0.4 \cdot a^{(l)}_2s_1 + -0.3 \cdot a^{(l)}_2s_2 \\ 0.03 \cdot 1 + 0.54 \cdot 1 & 0.03 \cdot a^{(l)}_1s_1 + 0.54 \cdot a^{(l)}_1s_2 & 0.03 \cdot a^{(l)}_2s_1 + 0.54 \cdot a^{(l)}_2s_2 \end{bmatrix}$$ What you see is that this is a matrix which has in its rows the sums of the gradient for each neuron. Thus, in the first row, the first column just has the summed $\delta^{(L)}$-values for that neuron: exactly the partial derivative of the cost w.r.t. the bias of neuron 1 in the output layer, summed over the training examples! The second column has the partial derivative of the cost w.r.t. the first weight of neuron 1 in the output layer, summed over the training examples. Finally, the third column has the partial derivative of the cost w.r.t. the second weight of neuron 1 in the output layer, summed over the training examples. The second and third row have this for the other two neurons in the output layer. To go from this sum to the gradient, all we have to do is multiply with $\frac{1}{m}$, which in this case is $\frac{1}{2}$: $$\Delta^{(L)} = \frac{1}{m}\begin{bmatrix} 0.6 \cdot 1 + 0.8 \cdot 1 & 0.6 \cdot a^{(l)}_1s_1  + 0.8 \cdot a^{(l)}_1s_2  & 0.6 \cdot a^{(l)}_2s_1 + 0.8 \cdot a^{(l)}_2s_2  \\ 0.4 \cdot 1 + -0.3 \cdot 1 & 0.4 \cdot a^{(l)}_1s_1 + -0.3 \cdot a^{(l)}_1s_2 & 0.4 \cdot a^{(l)}_2s_1 + -0.3 \cdot a^{(l)}_2s_2 \\ 0.03 \cdot 1 + 0.54 \cdot 1 & 0.03 \cdot a^{(l)}_1s_1 + 0.54 \cdot a^{(l)}_1s_2 & 0.03 \cdot a^{(l)}_2s_1 + 0.54 \cdot a^{(l)}_2s_2 \end{bmatrix}$$ This'll average the gradients over all training examples, giving you the gradient w.r.t. the bias and cost for each neuron in the output layer! <br> . Note that this matrix is exactly in the shape of $\Theta^{(2)}$, which looks like: $$\begin{bmatrix} b^{(L)}_1 & w_1n_1^{(L)} & w_2n_1^{(L)} \\ b^{(L)}_2  & w_1n_2^{(L)} & w_2n_2^{(L)}  \\ b^{(L)}_3  & w_1n_3^{(L)} & w_2n_3^{(L)}\end{bmatrix}$$ So if you'd want to take a gradient step, you could just do $$\Theta^{(2)}_{new} = \Theta^{(2)} - \frac{\alpha}{m} \cdot \begin{bmatrix} 0.6 \cdot 1 + 0.8 \cdot 1 & 0.6 \cdot a^{(l)}_1s_1  + 0.8 \cdot a^{(l)}_1s_2  & 0.6 \cdot a^{(l)}_2s_1 + 0.8 \cdot a^{(l)}_2s_2  \\ 0.4 \cdot 1 + -0.3 \cdot 1 & 0.4 \cdot a^{(l)}_1s_1 + -0.3 \cdot a^{(l)}_1s_2 & 0.4 \cdot a^{(l)}_2s_1 + -0.3 \cdot a^{(l)}_2s_2 \\ 0.03 \cdot 1 + 0.54 \cdot 1 & 0.03 \cdot a^{(l)}_1s_1 + 0.54 \cdot a^{(l)}_1s_2 & 0.03 \cdot a^{(l)}_2s_1 + 0.54 \cdot a^{(l)}_2s_2 \end{bmatrix} $$ <br> <br>

    2. **Partial derivatives w.r.t. weighted sums in the previous layer ($Z^{(l)}$), i.e. propagating back the error**: Remember, the steps we need to take are: multiplying $\delta^{(L)}$ with the weights (which are in $\Theta^{(2)}$) and then multiplying with the derivative of the sigmoid on the weighted sums that the Hidden Layer produces ($\sigma(Z^{(l)})$. To do that first multiply the two together: $$\begin{bmatrix} 0.6 & 0.4 & 0.03 \\ 0.8  & -0.3 & 0.54 \end{bmatrix} \cdot \begin{bmatrix} b^{(L)}_1 & w_1n_1^{(L)} & w_2n_1^{(L)} \\ b^{(L)}_2  & w_1n_2^{(L)} & w_2n_2^{(L)}  \\ b^{(L)}_3  & w_1n_3^{(L)} & w_2n_3^{(L)}\end{bmatrix}$$ You'll see that there's something wrong here: there's biases, but the partial derivative only includes the weight, not them. So only include the 2nd to last column of $\Theta^{(2)}$ instead: $$\begin{bmatrix} 0.6 & 0.4 & 0.03 \\ 0.8  & -0.3 & 0.54 \end{bmatrix} \cdot \begin{bmatrix}  w_1n_1^{(L)} & w_2n_1^{(L)} \\ w_1n_2^{(L)} & w_2n_2^{(L)}  \\ w_1n_3^{(L)} & w_2n_3^{(L)}\end{bmatrix} = \begin{bmatrix} 0.6 \cdot w_1n_1^{(L)} + 0.4 \cdot w_1n_2^{(L)} + 0.03 \cdot w_1n_3^{(L)} & 0.6 \cdot w_2n_1^{(L)} + 0.4 \cdot w_2n_2^{(L)} + 0.03 \cdot w_2n_3^{(L)} \\ 0.8 \cdot w_1n_1^{(L)} + -0.3 \cdot w_1n_2^{(L)} + 0.54 \cdot w_1n_3^{(L)} & 0.8 \cdot w_2n_1^{(L)} + -0.3 \cdot w_2n_2^{(L)} + 0.54 \cdot w_2n_3^{(L)} \end{bmatrix}$$ This gives us a matrix very similar to $\delta^{(L)}$. Only now there's just 2 columns for the 2 neurons in the HL! The final thing that's left to do is to multiply each of these values with the corresponding sigmoid derivative: $$\sigma'(Z^{(l)}) = \sigma'(\begin{bmatrix}  1 \cdot b_1 + f_{1}v_{1} \cdot w_1n_1 + f_2v_1 \cdot w_2n_1 & 1 \cdot b_1 + f_1v_2 \cdot w_1n_1 + f_2v_2 \cdot w_2n_1 \\  1 \cdot b_2 + f_1v_1 \cdot w_1n_2 + f_2v_1 \cdot w_2n_2 &  1 \cdot b_2 + f_1v_2 \cdot w_1n_2 + f_2v_2 \cdot w_2n_2 \end{bmatrix})$$ Note that you already calculate $Z^{(l)}$ in the forward pass. In total, it looks like: $$\begin{bmatrix} 0.6 & 0.4 & 0.03 \\ 0.8  & -0.3 & 0.54 \end{bmatrix} \cdot \begin{bmatrix}  w_1n_1^{(L)} & w_2n_1^{(L)} \\ w_1n_2^{(L)} & w_2n_2^{(L)}  \\ w_1n_3^{(L)} & w_2n_3^{(L)}\end{bmatrix} \odot \begin{bmatrix}  \sigma'(1 \cdot b_1 + f_{1}v_{1} \cdot w_1n_1 + f_2v_1 \cdot w_2n_1) & \sigma'(1 \cdot b_1 + f_1v_2 \cdot w_1n_1 + f_2v_2 \cdot w_2n_1) \\  \sigma'(1 \cdot b_2 + f_1v_1 \cdot w_1n_2 + f_2v_1 \cdot w_2n_2) &  \sigma'(1 \cdot b_2 + f_1v_2 \cdot w_1n_2 + f_2v_2 \cdot w_2n_2) \end{bmatrix}$$ This'll give you $\delta^{(l)}$, which looks like: <br> $$\begin{bmatrix} \delta_1^{(l)} & \delta_2^{(l)} \\ \delta_1^{(l)} & \delta_2^{(l)} \end{bmatrix}$$

    3. **Partial derivatives w.r.t. weights and biases Hidden Layer**: now you can do the exact same thing as under point 1. above. The only difference is that the 'activations' of the previous layer are now just the input values. Once this step is done, you have all the gradients!
    """)
    return


@app.cell
def _(Path, mo):
    mo.hstack(
        [
            mo.image(Path(__file__).parent / "ToyNetworkLinAlg2.png", width=400),
            mo.image(Path(__file__).parent / "ToyNetworkLinAlg3.png", width=400),
            mo.image(Path(__file__).parent / "ExampleNeuralNetwork5.png", width=400),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Finally: the actual implementation, the real deal, the pièce de resistance:

    It's now up to you to implement backpropagation as described. This is slightly daunting. Take the following steps:
    * Make a copy of `nnCostFunction`. Call it `nnGradientFunction`. It keeps the same arguments and does exactly the same to begin with, but it will return the gradients calculated by backpropagation rather than stop at calculating the cost function. First set it to return `None`.
    * Calculate $\delta^{(L)}$ using the real labels. Remember, this is just $A^{(L)} - y$.
    * Calculate the gradient matrix $\Delta^{(L)}$ by following step 1. above. Don't forget to multiply with 1 over m!
    * Propagate the error back to calculate $\delta^{(l)}$. Follow step 2. above. Use `mySigmoidGradient()` and know that $\odot$ simply corresponds to * in numpy.
    * Calculate $\Delta^{(l)}$ by doing the same thing as for $\Delta^{(L)}$, but using the input values `np.c_[np.ones(shape = (len(X), 1)), X]` as the 'activations' of the previous layer.
    * Make the function return a flat array of the gradients so we can use it with advanced optimisers like `fmin_bfg()`. To do that, use `np.ravel()` on both matrices of gradients, and then append them to each other using `np.append(ravelledThetaOneGradientMatrix, ravelledThetaTwoGradientMatrix)`. This array should have an equal amount of entries as the nnThetas that the function takes in!

    Hints:
    * If you get stuck, be sure to print the .shape attribute of the matrices you are working with.
    * Don't forget to add a column of ones to the activations of the previous layer to be multiplied with the $\delta^{(L)}$ or $\delta^{(l)}$ matrix: this results in the gradient of the bias term, which is just $\delta^{(L)}_j$
    * If things seem hopeless, ask a fellow sufferer (student) for help, clamour for attention from one of the teachers (bonus points if you just yell 'ATTENTION!'), or, if all else fails and the nuclear option is required, ~~Give Putin a call~~ look at the answers. If you've been trying for 20 minutes and are just stuck, that's exactly the type of situation the answers are there for!
    """)
    return


@app.cell
def _(Path, default_rng, mySigmoid, mySigmoidGradient, np):
    _rng = default_rng(42)
    _thetaOneMatrix = _rng.uniform(-0.12, 0.12, size=(25, 785))
    _thetaTwoMatrix = _rng.uniform(-0.12, 0.12, size=(10, 26))
    savedData = np.load(Path(__file__).parent / 'dataMNISTNeuralNetwork.npz')
    X_train, X_test, y_train, y_test = (savedData['XTrain'], savedData['XTest'], savedData['yTrain'], savedData['yTest'])
    nnThetas = np.append(np.ravel(_thetaOneMatrix), np.ravel(_thetaTwoMatrix))
    _inputLayerSize = 784
    _hiddenLayerSize = 25
    _classLabels = 10
    X = X_train
    y = y_train

    def nnGradientFunction(nnThetas, X, y, lambda_=0, inputLayerSize=784, hiddenLayerSize=25, classLabels=10):
        m = len(X)
        nnThetas = np.array(nnThetas)
        hiddenLayerParamNr = hiddenLayerSize * (inputLayerSize + 1)
        thetaOneMatrix = np.reshape(nnThetas[0:hiddenLayerParamNr], (hiddenLayerSize, inputLayerSize + 1))
        outputLayerParamStart = hiddenLayerParamNr
        thetaTwoMatrix = np.reshape(nnThetas[outputLayerParamStart:], (classLabels, hiddenLayerSize + 1))
        inputs = np.c_[np.ones(shape=(len(X), 1)), X]
        weightedSumHL = inputs @ thetaOneMatrix.T
        activationsHL = mySigmoid(weightedSumHL)
        inputsOL = np.c_[np.ones(shape=(len(activationsHL), 1)), activationsHL]
        weightedSumOL = inputsOL @ thetaTwoMatrix.T
        activationsOL = mySigmoid(weightedSumOL)
        print('Activations output layer shape: ' + str(activationsOL.shape))
        print('Activations for one training example: ' + str(activationsOL[0, :]))
        J = 1 / m * np.sum(-(y * np.log(activationsOL)) - (1 - y) * np.log(1 - activationsOL))
        regThetaOne = np.sum(np.square(thetaOneMatrix[:, 1:]))
        regThetaTwo = np.sum(np.square(thetaTwoMatrix[:, 1:]))
        regCost = J + lambda_ / (2 * m) * (regThetaOne + regThetaTwo)
        smallDeltaThree = activationsOL - y
        print('delta^(3): ' + str(smallDeltaThree))
        print('delta^(3) shape: ' + str(smallDeltaThree.shape) + '\n')
        weightedSumsLayerTwo = zTwo = weightedSumHL
        print('z^(2): ' + str(zTwo))
        print('z^(2) shape: ' + str(zTwo.shape) + '\n')
        sigmoidGradientOfZTwo = mySigmoidGradient(zTwo)
        print('Sigmoid gradient: ' + str(sigmoidGradientOfZTwo))
        print('Sigmoid gradient shape: ' + str(sigmoidGradientOfZTwo.shape))
        smallDeltaTwo = smallDeltaThree @ thetaTwoMatrix[:, 1:] * sigmoidGradientOfZTwo
        print('delta^(2): ' + str(smallDeltaTwo))
        print('size of delta^(2): ' + str(smallDeltaTwo.shape))
        bigDeltaThree = smallDeltaThree.T @ np.c_[np.ones(shape=len(activationsHL)), activationsHL]
        print('Summed gradients output layer: ' + str(bigDeltaThree))
        print('Summed gradients output layer shape: ' + str(bigDeltaThree.shape))
        bigDeltaTwo = smallDeltaTwo.T @ np.c_[np.ones(shape=len(X)), X]
        print('Summed gradients hidden layer: ' + str(bigDeltaTwo))
        print('Summed gradients hidden layer shape: ' + str(bigDeltaTwo.shape))
        bigDeltaTwo = bigDeltaTwo * 1 / m
        bigDeltaThree = bigDeltaThree * 1 / m
        print('Final gradients output layer: ' + str(bigDeltaThree))
        print('Summed gradients output layer shape: ' + str(bigDeltaThree.shape))
        print('Final gradients hidden layer: ' + str(bigDeltaTwo))
        print('Final gradients hidden layer shape: ' + str(bigDeltaTwo.shape))
        finalGradients = np.append(np.ravel(bigDeltaTwo), np.ravel(bigDeltaThree))
        return finalGradients
    test = nnGradientFunction(nnThetas, X, y)
    print(np.array(test).shape)
    print(nnThetas.shape)
    return X, X_test, X_train, nnThetas, test, y, y_test, y_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Testing your calculations with numerical gradient computations

    Implementing backpropagation probably took entirely too long. That's not strange: pouring this idea correctly into the linear algebra mould when you've only just learned about it is gratuitously difficult. Hopefully you managed to make it through, with or without the answers. Now we're going to check that the gradients we've calculated are correct. For that, let's use the numerical gradient computation function defined earlier. The implementation we use below stops after the first _indexToStop_ (here 200) theta parameters (out of a whopping 19,885) because otherwise it would take _hours_.

    This is of course just an approximation, so the gradients will only be correct up to the first ~3 digits after the comma. Let's check that the rounded entries of the numerical approximation agree with those of the actual gradient computation via backpropagation. You can just run the cell below.
    """)
    return


@app.cell
def _(X, mo, nnThetas, np, numericalGradientApproximation, test, y):
    # Don't run this cell multiple times!
    run_gradcheck = mo.ui.run_button(label="Run numerical gradient check (takes a few minutes)")
    run_gradcheck
    if mo.app_meta().mode != "script":
        mo.stop(not run_gradcheck.value)
    numericApproxGrad = numericalGradientApproximation(nnThetas, X, y, indexToStop=200)
    roundedNumApproxGrad = np.round(numericApproxGrad, 3)

    # are these rounded entries all the same?
    print(
        np.all(np.isclose(test[0 : len(numericApproxGrad)], numericApproxGrad, atol=0.01))
    )
    # they should be!

    # print the matched entries (gradient descent value ; numerical value)
    k = zip(test, numericApproxGrad)
    for analytical, numerical in k:
        print(str(analytical) + " ; " + str(numerical))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Moving on: adding regularisation and training the network

    If the above did not return the same values for you and you've been repeatedly smashing your face into your desk, laptop, or other assorted objects in the vicinity out of frustration, feel free to copy the correct implementation of `nnGradientFunction` from the answers. It's now time to add one last change: we need to add regularisation to the gradients (partial derivatives) of our theta's.

    Luckily, it turns out that, like before, you can do this after you've already computed the gradients: <br>
    ![RegularisationCostAddedToGradients](RegularisationCostAddedToGradients.PNG) <br> <br>

    This shows it in a loop. But we have the gradients of our two theta matrices. And so, you can simply add $$\frac{\lambda}{m} \cdot \Theta^{(1)}$$ to $\Theta^{(1)}$ (excluding the biases in the first column!), and likewise, $$\frac{\lambda}{m} \cdot \Theta^{(2)}$$ to $\Theta^{(2)}$ (again, do nothing to the bias terms!). <br> <br>

    Up to you to:
    * Copy the nnGradientFunction from above and add the regularisation terms to the gradient!

    Hint:
    * The easiest implementation is to just set the first column of `thetaOneMatrix` and `thetaTwoMatrix` to 0, and to then add them $\cdot \frac{\lambda}{m}$ to the matrices of gradients you calculated before.
    """)
    return


@app.cell
def _(Path, mo):
    mo.image(Path(__file__).parent / "RegularisationCostAddedToGradients.PNG", width=500)
    return


@app.cell
def _(X, mySigmoid, mySigmoidGradient, nnThetas, np, test, y):
    def nnGradientFunction_1(nnThetas, X, y, lambda_=0, inputLayerSize=784, hiddenLayerSize=25, classLabels=10, printInternalProgress=False, smallValueToPreventLogErrors=1e-12):
        m = len(X)
        nnThetas = np.array(nnThetas)
        hiddenLayerParamNr = hiddenLayerSize * (inputLayerSize + 1)
        thetaOneMatrix = np.reshape(nnThetas[0:hiddenLayerParamNr], (hiddenLayerSize, inputLayerSize + 1))
        outputLayerParamStart = hiddenLayerParamNr
        thetaTwoMatrix = np.reshape(nnThetas[outputLayerParamStart:], (classLabels, hiddenLayerSize + 1))
        inputs = np.c_[np.ones(shape=(len(X), 1)), X]
        weightedSumHL = inputs @ thetaOneMatrix.T
        activationsHL = mySigmoid(weightedSumHL)
        inputsOL = np.c_[np.ones(shape=(len(activationsHL), 1)), activationsHL]
        weightedSumOL = inputsOL @ thetaTwoMatrix.T
        activationsOL = mySigmoid(weightedSumOL)
        if printInternalProgress:
            print('Activations output layer shape: ' + str(activationsOL.shape))
            print('Activations for one training example: ' + str(activationsOL[0, :]))
        J = 1 / m * np.sum(-(y * np.log(activationsOL + smallValueToPreventLogErrors)) - (1 - y) * np.log(1 - activationsOL + smallValueToPreventLogErrors))
        regThetaOne = np.sum(np.square(thetaOneMatrix[:, 1:]))
        regThetaTwo = np.sum(np.square(thetaTwoMatrix[:, 1:]))
        regCost = J + lambda_ / (2 * m) * (regThetaOne + regThetaTwo)
        if printInternalProgress:
            print('Regularised cost: ' + str(regCost))
            print('Regularised cost shape: ' + str(regCost.shape))
        smallDeltaThree = activationsOL - y
        if printInternalProgress:
            print('delta^(3): ' + str(smallDeltaThree))
            print('delta^(3) shape: ' + str(smallDeltaThree.shape) + '\n')
        weightedSumsLayerTwo = zTwo = weightedSumHL
        if printInternalProgress:
            print('z^(2): ' + str(zTwo))
            print('z^(2) shape: ' + str(zTwo.shape) + '\n')
        sigmoidGradientOfZTwo = mySigmoidGradient(zTwo)
        if printInternalProgress:
            print('Sigmoid gradient: ' + str(sigmoidGradientOfZTwo))
            print('Sigmoid gradient shape: ' + str(sigmoidGradientOfZTwo.shape))
        smallDeltaTwo = smallDeltaThree @ thetaTwoMatrix * np.c_[np.ones(shape=(len(X), 1)), mySigmoidGradient(zTwo)]
        smallDeltaTwo = smallDeltaTwo[:, 1:]
        if printInternalProgress:
            print('delta^(2): ' + str(smallDeltaTwo))
            print('size of delta^(2): ' + str(smallDeltaTwo.shape))
        bigDeltaThree = smallDeltaThree.T @ np.c_[np.ones(shape=len(activationsHL)), activationsHL]
        if printInternalProgress:
            print('Gradients output layer: ' + str(bigDeltaThree))
            print('Gradients output layer shape: ' + str(bigDeltaThree.shape))
        bigDeltaTwo = smallDeltaTwo.T @ np.c_[np.ones(shape=len(X)), X]
        if printInternalProgress:
            print('Gradients hidden layer: ' + str(bigDeltaTwo))
            print('Gradients hidden layer shape: ' + str(bigDeltaTwo.shape))
        bigDeltaTwo = bigDeltaTwo * 1 / m
        bigDeltaThree = bigDeltaThree * 1 / m
        if printInternalProgress:
            print('Unregularised final gradients:')
            print(np.append(np.ravel(bigDeltaTwo), np.ravel(bigDeltaThree)))
            print('Unregularised final gradients shape: ' + str(np.append(np.ravel(bigDeltaTwo), np.ravel(bigDeltaThree)).shape))
        thetaOneMatrix[:, 0] = 0
        bigDeltaTwo = bigDeltaTwo + lambda_ / m * thetaOneMatrix
        thetaTwoMatrix[:, 0] = 0
        bigDeltaThree = bigDeltaThree + lambda_ / m * thetaTwoMatrix
        finalGradients = np.append(np.ravel(bigDeltaTwo), np.ravel(bigDeltaThree))
        if printInternalProgress:
            print('Regularised final gradients:')
            print(finalGradients)
            print('Regularised final gradients shape: ' + str(finalGradients.shape))
            print('---\n')
        return finalGradients
    testRegularised = nnGradientFunction_1(nnThetas, X, y, lambda_=50)
    print(testRegularised.shape)
    print(nnThetas.shape)
    print(test[0:30])
    print(testRegularised[0:30])
    return (nnGradientFunction_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Training the neural network with your brand-spankin' new function

    Finally, the time has come to face your destiny: training a neural network to classify some digits in an afternoon practical. It's a simple destiny, as destinies go, but a worthwhile one nonetheless. Besides, the other choice is facing the fact that destinies don't exist and existence is meaningless, so have at it!

    * Use your favourite pal `fmin_cg` to minimise this function. See the documentation [here](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.fmin_cg.html). Assign the result to `trainedNeuralNetwork`. Use a $\lambda$ of 1, and be sure to set `maxiter = 60`.

    Hint:
    * This will take ~10 minutes to run. Feel free to grab something to drink (I recommend the blood of your enemies) or take a short walk.

    **Note**:
    * See how I start the two theta matrices with random uniform numbers? There's actually a very good reason for that. Remember, with logistic and linear regression, I regularly just set the start parameters to an array of zeros. That wouldn't work here. Why? Because then the partial derivative w.r.t. every weight and bias would be exactly the same, and nothing could be learned! Hence, it is necessary to break this symmetry by randomly initialising. See [part 1 here](https://www.deeplearning.ai/ai-notes/initialization/) to test it out!
    """)
    return


@app.cell
def _(
    X_train,
    default_rng,
    fmin_cg,
    mo,
    nnCostFunction,
    nnGradientFunction_1,
    np,
    scipy,
    y_train,
):
    _rng = default_rng(42)
    _thetaOneMatrix = _rng.uniform(-0.12, 0.12, size=(25, 785))
    _thetaTwoMatrix = _rng.uniform(-0.12, 0.12, size=(10, 26))
    initialThetas = np.append(np.ravel(_thetaOneMatrix), np.ravel(_thetaTwoMatrix))

    def mySigmoid_1(data):
        data = np.array(data)
        return scipy.special.expit(data)

    def printProgress(xk):
        print('Current theta values: ' + str(xk))
    run_training = mo.ui.run_button(label="Train the neural network (~10 minutes)")
    run_training
    if mo.app_meta().mode != "script":
        mo.stop(not run_training.value)
    trainedNeuralNetwork = fmin_cg(f=nnCostFunction, x0=initialThetas, fprime=nnGradientFunction_1, args=(X_train, y_train, 1), full_output=1, retall=1, maxiter=60, callback=printProgress)
    return mySigmoid_1, trainedNeuralNetwork


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Seeing your performance on the train and test set.

    Wow, you've made it. Let's see how well you do on the train and test sets.

    To do that:

    * Use the reconstituted $\Theta^{(1)}$ and $\Theta^{(2)}$ matrices, along with the `forwardPass()` function below to perform forward passes for the train and test set.
    * Use `np.where` and `np.amax` (with `axis = 1`) to turn the raw numbers into class label vectors with 0 and 1. Or use `np.argmax` to do it in one step.
    * Use `np.all` to check whether the labels are the same as the true labels or not, and calculate a % of correctly classified images.
    * Print these percentages.
    * **Optional** If you like, this same neural network trained for 500 iterations with a $\lambda$ of 0, 1, 10, or 100 is available as the file "500IterationsTrainedThetasLambdas0_1_10_100.npz", which you can load in with `np.load()`. This yields a dictionary with as keys the names of the array. You can see how things differ if we train for longer and try multiple values for $\lambda$. Access it by using `loadedData["thetaListLambdaZero"|"thetaListLambdaOne"|"thetaListLambdaTen"|"thetaListLambdaHundred"]`.

    Hint:
    * If you don't quite know how to do this: I did it for you in the afternoon practical yesterday when drawing the misclassified digits. Look there.
    * DuckDuckGo (or Google) is your friend: look at the documentation of these Numpy functions.
    * First experiment with one row to see how to use each function to do what you want.
    """)
    return


@app.cell
def _(X_test, X_train, mySigmoid_1, np, trainedNeuralNetwork, y_test, y_train):
    _hiddenLayerSize = 25
    _inputLayerSize = 784
    _classLabels = 10
    hiddenLayerParamNr = _hiddenLayerSize * (_inputLayerSize + 1)
    thetaOneMatrixTrained = np.reshape(trainedNeuralNetwork[0][0:hiddenLayerParamNr], (_hiddenLayerSize, _inputLayerSize + 1))
    outputLayerParamStart = hiddenLayerParamNr
    thetaTwoMatrixTrained = np.reshape(trainedNeuralNetwork[0][outputLayerParamStart:], (_classLabels, _hiddenLayerSize + 1))

    def forwardPass(X, y, thetaOne=thetaOneMatrixTrained, thetaTwo=thetaTwoMatrixTrained):
        xInputs = np.c_[np.ones(shape=(len(X), 1)), X]
        firstLayerWeightedSum = xInputs @ thetaOne.T
        firstLayerActivations = mySigmoid_1(firstLayerWeightedSum)
        secondLayerInputs = np.c_[np.ones(shape=(len(firstLayerActivations), 1)), firstLayerActivations]
        secondLayerWeightedSum = secondLayerInputs @ thetaTwo.T
        secondLayerActivations = mySigmoid_1(secondLayerWeightedSum)
        return secondLayerActivations
    trainPredictions = forwardPass(X_train, y_train)
    maxEntryEachLabelTrain = np.amax(trainPredictions[:, :], axis=1)
    outcomeClassVectorsTrain = np.where(maxEntryEachLabelTrain[:, np.newaxis] == trainPredictions[:, :], 1, 0)
    classificationCorrectTrain = np.all(outcomeClassVectorsTrain == y_train, axis=1)
    percentageCorrectTrain = np.sum(classificationCorrectTrain) / len(y_train) * 100
    testPredictions = forwardPass(X_test, y_test)
    outcomeClassVectorsTest = np.where(np.amax(testPredictions[:, :], axis=1)[:, np.newaxis] == testPredictions[:, :], 1, 0)
    percentageCorrectTest = np.sum(np.all(outcomeClassVectorsTest == y_test, axis=1)) / len(y_test) * 100
    print('Percentage correct train set: ' + str(percentageCorrectTrain) + '%')
    print('Percentage correct test set: ' + str(percentageCorrectTest) + '%')
    return (thetaOneMatrixTrained,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The cool thing about working with images: visualising what your NN has learned!

    As I've told you in the lectures, each hidden unit learns some feature representation that allows the next layer of logistic regressors to better differentiate the (here 10) different classes. So neural networks will learn their own transformations of input features to get best classification performance: no manual feature encodings by humans needed.

    Now, these Hidden Layer units have 784 weights, 1 for each pixel. So, what if we create a 28\*28 image of those weights? This will show us how strongly each weight reacts to each pixel input. In other words: it will show us what the HL units have learned to recognise/what strongly triggers their activation. The below shows you how that looks!
    """)
    return


@app.cell
def _(X_train, mo, np, plt, thetaOneMatrixTrained):
    weightsOnly = thetaOneMatrixTrained[:, 1:]
    figWeights, axWeights = plt.subplots(5, 5, figsize=(8, 8))
    counter = 0
    for _row in range(0, len(axWeights)):
        for _col in range(0, len(axWeights)):
            axWeights[_row, _col].imshow(weightsOnly[counter, :].reshape(28, 28), cmap='gray', interpolation='none')
            axWeights[_row, _col].set_title('Weight ' + str(counter + 1))
            axWeights[_row, _col].set_axis_off()
            counter = counter + 1
    figWeights.suptitle('Plot of weights')
    figWeights.tight_layout()
    figDigits, axDigits = plt.subplots(3, 3, figsize=(5, 5))
    counter = 0
    for _row in range(0, len(axDigits)):
        for _col in range(0, len(axDigits)):
            digit = np.reshape(X_train[counter + np.ceil(np.random.rand() * 10000).astype(int), :], shape=(28, 28))
            axDigits[_row, _col].imshow(digit, cmap='gray', interpolation='none')
            axDigits[_row, _col].set_axis_off()
            counter = counter + 1
    figDigits.tight_layout()
    mo.hstack([figWeights, figDigits])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Understanding the weights

    It's not too clear what _exactly_ the weights are capturing, but some weights really seem to be capturing specific strokes, just like in the 3Blue1Brown video. For example, weight 5 seems to capture the upward stroke of a 1 or 7, and weight 20 seems to be capturing something vaguely 8-like.

    However, it should be noted that this network uses nothing of the spatial information that we use: every neuron in the HL is connected to every input pixel. So, if you were to scramble each image in the same way, it would classify exactly as well even though for us the digit identity is completely lost. The idea that image elements might occur in more than one location and that local features (pixels) are highly correlated is an _inductive bias_ that is used in convolutional neural networks. Backpropagation was more than enough hassle so looking at convolutions is optional, as long as you know what the idea is you're good.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What I want you to remember here:
    * How backpropagation works
    * A bit of detail of how the maths works: if I ask you to write down the series of partial derivatives you need to get the partial derivative w.r.t. the weights and biases of a certain neuron in a diagram, I expect you to be able to give it. Perhaps not with perfect math notation, but very close.
    * How convolutions work and can help make powerful deep learning classifiers (specifically on images)

    ## The end

    Wow, backpropagation is a real baguette in the donkey. Still, you're here. Well done!

    ## Survey
    This wouldn't be a true Jupyter notebook for this course without a link. [Go ahead and fill this bad boy out!](https://docs.google.com/forms/d/e/1FAIpQLSeCfdD2N_6RswisczSV3y8kuun9dBCZGaR26JpYjZibGU-HrA/viewform?usp=sf_link)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # OPTIONAL

    ## Convolving filters yourself

    The image below is the most exciting image ever to be classified in the history of neural networks. Gaze upon it and weep: <br>
    ![Square](Square.PNG) <br>
    To aid in the monumental task of seeing where the square's edges are, you're going to use convolution. You'll use these two 3\*3 filters for that: <br>
    ![Filter1](EdgeFilter1.PNG) ![Filter2](EdgeFilter2.PNG)

    Here, the values in the cells are the weights for that cell. Remember, to perform a convolution you position the filter over a certain focal pixel, multiply the weights in the filter with the correct underlying pixel values, sum it, add a bias (if using), put that into the activation function (if using) and that's the first entry of your output. Then you slide the filter 1 (or more pixels, if you want) to the right and do it again. If you reach the edge, you move one pixel down and go all the way back to the left, sliding it to the right once more: ![convolution](keras_conv2d_padding.GIF).

    You'll run into trouble at the edges of the image: there the kernel will overlap with non-existent pixels. For this, you use padding, which you already saw in the image above.

    Up to you to:
    * Add zero-padding to the square image. You just need 1 row of zeros along the bottom and top, and one column of zeros at the beginning and end of the array. You can do this easily with [np.pad()](https://numpy.org/doc/stable/reference/generated/numpy.pad.html)
    * Loop over the columns and rows (in that order) of the image, excepting the first and last column and row. Multiply the values in the first filter with the corresponding pixel intensities in the image, then sum them. Save these values in a new array.
    * Do the same for the second filter
    * Use `plt.imshow()` with `plt.show()` to visualise your edge detector outputs!
    * See if there's any edge detected that you wouldn't want to take into account, and also try to understand why it looks the way it looks!

    Hints:
    * Remember that Python's from-to function `range` excludes the final value: if you want to go from currentPixel-1 to currentPixel+1 (so 3 pixels), you need (currentPixel-1):(currentPixel+2)
    * You should not start at index 0 in your padded image (after all, then the padding has no use!)
    """)
    return


@app.cell
def _(Path, mo):
    mo.hstack(
        [
            mo.image(Path(__file__).parent / "Square.png", width=250),
            mo.image(Path(__file__).parent / "EdgeFilter1.png", width=250),
            mo.image(Path(__file__).parent / "EdgeFilter2.png", width=250),
            mo.image(Path(__file__).parent / "keras_conv2d_padding.gif", width=250),
        ]
    )
    return


@app.cell
def _(Path, mo, np, plt):
    from PIL import Image, ImageOps
    squareImage = np.array(ImageOps.grayscale(Image.open(Path(__file__).parent / 'Square.png'))) * 1 / 255
    filterOne = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
    filterTwo = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]])
    print(squareImage.shape)
    figSquare, axSquare = plt.subplots()
    axSquare.imshow(squareImage, cmap='gray', vmin=0, vmax=1)
    squareImageZeroPadded = np.pad(squareImage, 1, 'constant', constant_values=0)
    print(squareImageZeroPadded.shape)
    filterOneOutput = np.zeros_like(squareImage)
    # answer
    filterTwoOutput = np.zeros_like(squareImage)
    for _row in range(1, squareImageZeroPadded.shape[0] - 1):
        for _col in range(1, squareImageZeroPadded.shape[1] - 1):
            filterOneOutput[_row - 1, _col - 1] = np.sum(squareImageZeroPadded[_row - 1:_row + 2, _col - 1:_col + 2] * filterOne)
            filterTwoOutput[_row - 1, _col - 1] = np.sum(squareImageZeroPadded[_row - 1:_row + 2, _col - 1:_col + 2] * filterTwo)
    figFilt, axFilt = plt.subplots(1, 2)
    axFilt[0].imshow(filterOneOutput, cmap='gray', vmin=0, vmax=1)
    axFilt[1].imshow(filterTwoOutput, cmap='gray', vmin=0, vmax=1)
    filterThree = np.flip(filterOne, axis=1)
    filterFour = np.flip(filterTwo, axis=0)
    filterThreeOutput = np.zeros_like(squareImage)
    filterFourOutput = np.zeros_like(squareImage)
    for _row in range(1, squareImageZeroPadded.shape[0] - 1):
        for _col in range(1, squareImageZeroPadded.shape[1] - 1):
            filterThreeOutput[_row - 1, _col - 1] = np.sum(squareImageZeroPadded[_row - 1:_row + 2, _col - 1:_col + 2] * filterThree)
            filterFourOutput[_row - 1, _col - 1] = np.sum(squareImageZeroPadded[_row - 1:_row + 2, _col - 1:_col + 2] * filterFour)
    figFiltFlip, axFiltFlip = plt.subplots(1, 2)
    axFiltFlip[0].imshow(filterThreeOutput, cmap='gray', vmin=0, vmax=1)
    # Strange that one is shorter than the other. Let's invert the filters and see what happens then:
    # (Note: this code is not very DRY, but that's because it's extra)
    # It's really a function of the corner parts, which, depending on the orientation of the filter, either count or do not.
    axFiltFlip[1].imshow(filterFourOutput, cmap='gray', vmin=0, vmax=1)
    mo.hstack([figSquare, figFilt, figFiltFlip])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Keras convolutional neural network on MNIST data

    An accuracy of 93% on the test set using a dense neural network is nothing to scoff at, but you know that convolutional neural networks (along with other innovations like Dropout and other activation functions) are what made the real leaps in performance possible. Using the Keras library, you can easily train your own convolutional neural network.

    I will discuss Keras in a bit more detail next Monday. For now, you can do the following:

    * Go [here](https://keras.io/examples/vision/mnist_convnet/) and input the commands there into the code cell(s) below. You could copy all the code, but typing some of it yourself might give you more of an idea of what you're doing so it's probably preferable.
    * As you step through it be sure to search for things you don't know about and think about the dimensionality. What is the total dimensionality of the data after you've run 32 convolutional filters over it? `model.summary()` shows this, but see if you get it.
    * As an **optional** question: you could try to get the untrained and trained filter weights and visualise them to see what sort of features in the image each filter has become attuned to. See [this question on Stackoverflow](https://stackoverflow.com/questions/43305891/how-to-correctly-get-layer-weights-from-conv2d-in-keras?noredirect=1&lq=1) and [this link about getting weights from a Keras model](https://www.codespeedy.com/get_weights-and-set_weights-functions-in-keras-layers/).
    """)
    return


@app.cell
def _():
    # answer
    return


if __name__ == "__main__":
    app.run()
