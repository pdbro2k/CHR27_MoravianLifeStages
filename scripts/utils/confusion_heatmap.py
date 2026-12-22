import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.metrics import confusion_matrix

TICK_SIZE = 28
LABEL_SIZE = 36

def build_confusion_df(y_true, y_predicted, model_name, sorted_labels=[], zeroes=False):
    if len(sorted_labels) == 0:
        sorted_labels = sorted(set(y_true))
    matrix = confusion_matrix(y_true, y_predicted, labels=sorted_labels, normalize="true")
    df = pd.DataFrame(matrix, index=sorted_labels, columns=sorted_labels)
    if zeroes:
        return df
    return df.replace(0., np.NaN)

def plot(y_true, data_dict, ncols, sorted_labels, cmap="Blues", zeroes=True):
    nrows = math.ceil(len(data_dict) / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols*16,nrows*12), sharex=True, sharey=True)
    cbar_ax = fig.add_axes([1 - .02*ncols, .3, .03, .4])

    for i, ax in enumerate(axes.flat):
        key = list(data_dict)[i]
        confusion_df = build_confusion_df(y_true, data_dict[key], key, sorted_labels, zeroes=zeroes)
        if "OTHER" in sorted_labels:
            confusion_df.drop("OTHER", inplace=True)
        ax = sns.heatmap(
            confusion_df, vmin=0, vmax=1, ax=ax, 
            cmap=cmap, annot=True, annot_kws={"fontsize": TICK_SIZE}, fmt=".2f", 
            cbar_ax=cbar_ax#is_last_in_row
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # adjust font sizes
        for tick in ax.xaxis.get_major_ticks():
            tick.label1.set_fontsize(TICK_SIZE)
        ax.tick_params(axis='x', labelrotation=45)
        ax.set_xlabel(key + "\n", fontsize=LABEL_SIZE)
        ax.xaxis.set_label_position("top") 
        
        for tick in ax.yaxis.get_major_ticks():
            tick.label1.set_fontsize(TICK_SIZE)
        ax.tick_params(axis='y', labelrotation=0)
        if i % ncols == 0:
            ax.set_ylabel("manual\n", fontsize=LABEL_SIZE)
        
    cbar_ax.tick_params(labelsize=TICK_SIZE)
    return fig, axes