
import pandas as pd
import numpy as np
from scipy import stats
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import matplotlib.pyplot as plt

def welch_t_test(x, y):
    t, p = stats.ttest_ind(x, y, equal_var=False, nan_policy='omit')
    return t, p

def cohens_d(x, y):
    nx, ny = len(x), len(y)
    vx, vy = np.nanvar(x, ddof=1), np.nanvar(y, ddof=1)
    s = np.sqrt(((nx-1)*vx + (ny-1)*vy)/(nx+ny-2))
    return (np.nanmean(x) - np.nanmean(y))/s if s>0 else np.nan

def cliffs_delta(x, y):
    x = np.array(x); y = np.array(y)
    n1, n2 = len(x), len(y)
    gt = sum((xi > yi) for xi in x for yi in y)
    lt = sum((xi < yi) for xi in x for yi in y)
    return (gt - lt) / (n1 * n2)

def bootstrap_mean_diff_ci(x, y, B=1000, alpha=0.05):
    diffs = []
    x = np.array(x); y = np.array(y)
    for _ in range(B):
        xb = np.random.choice(x, size=len(x), replace=True)
        yb = np.random.choice(y, size=len(y), replace=True)
        diffs.append(np.nanmean(xb) - np.nanmean(yb))
    diffs = np.sort(diffs)
    lo = np.percentile(diffs, 100*(alpha/2))
    hi = np.percentile(diffs, 100*(1-alpha/2))
    return float(np.nanmean(x)-np.nanmean(y)), float(lo), float(hi)

def km_survival(time_high, event_high, time_low, event_low, figpath):
    kmh = KaplanMeierFitter()
    kml = KaplanMeierFitter()
    fig, ax = plt.subplots()
    kmh.fit(time_high, event_observed=event_high, label='High bridging')
    kml.fit(time_low, event_observed=event_low, label='Low bridging')
    kmh.plot_survival_function(ax=ax)
    kml.plot_survival_function(ax=ax)
    ax.set_xlabel('Years'); ax.set_ylabel('Survival probability')
    ax.set_title('Kaplan–Meier survival by bridging group')
    fig.tight_layout()
    fig.savefig(figpath, dpi=200)
    plt.close(fig)

    # log-rank
    res = logrank_test(time_high, time_low, event_observed_A=event_high, event_observed_B=event_low)
    return res.test_statistic, res.p_value
