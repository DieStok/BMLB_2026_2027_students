# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["marimo==0.23.16", "numpy==2.3.5"]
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
    ## Morning practical 1 day 3

    Hi there. It could well be that your head is still reeling from the explanation of backpropagation. While it's a simple idea at its core, it can not seem that way at first. It helps to learn about it from different angles. For that reason, this practical will be devoid of any programming. Rather, you'll be watching 2 videos and reading about backpropagation.

    The reading part can contain some parts that don't make much sense currently. You can skip what you don't understand.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Material to watch and read

    The videos are the next two videos in the 3Blue1Brown series. They detail very nicely how backpropagation works:

    * [Video 1](https://www.youtube.com/watch?v=Ilg3gGewQ5U)
    * [Video 2](https://www.youtube.com/watch?v=tIeHLnjs5U8)

    The reading material is chapter 2 from the free neural networks and deep learning e-book, which I highly recommend for an understandable foray into the particulars of neural networks:

    * http://neuralnetworksanddeeplearning.com/chap2.html

    **Note: you don't need to do the exercises that are mentioned in the text, i.e. I am not expecting you to give proofs of the fundamental equations of backpropagation! This is just to better [grok](https://en.wikipedia.org/wiki/Grok) the concept of backpropagation. I want you to know what is going on and why.**
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Optional extra materials

    You can always read more chapters from the neural networks and deep learning e-book. Additionally, you can look at the StatQuest neural network videos:
    https://www.youtube.com/watch?v=IN2XmBhILt4&list=PLblh5JKOoLUIxGDQs4LFFD--41Vzf-ME1&index=4. More materials are in the reader.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What I want you to remember here:
    * That we need backpropagation because there is no so-called closed-form solution to optimising a neural net: because of its sequential nature, we have to transport the error we can measure with the cost function at the output back to earlier layers to adjust their weights and biases
    * An understanding of what backpropagation wants to do: it's all just taking steps along partial derivatives, but to do that we need to transport the error back through layers. We (ab)use the chain rule of differentiation for this.

    ## The end

    Congratulations, you've watched some videos and read a text. Master level education right there! You can move on immediately to the next practical to start implementing backpropagation. But not before you've done the

    ## Survey
    That's right, here goes: [click](https://docs.google.com/forms/d/e/1FAIpQLSc7EaTfnz2UNyN5-2sAmwsdN6bfzzLweedsXhyabbDUye_Z5g/viewform?usp=sf_link)
    """)
    return


if __name__ == "__main__":
    app.run()
