
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_distributions(df, cols, label_col, outpath):
    fig, axes = plt.subplots(1, len(cols), figsize=(5*len(cols), 4))
    if len(cols)==1:
        axes = [axes]
    for ax, c in zip(axes, cols):
        sns.boxplot(data=df, x=label_col, y=c, ax=ax)
        ax.set_title(c)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
