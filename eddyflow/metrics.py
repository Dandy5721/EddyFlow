"""Evaluation of a predicted tau map against the observed follow-up scan."""
import numpy as np


def relative_error(pred, obs, area, mask):
    """E = ||pred - obs||^2 / ||obs||^2, area weighted over the cortex mask."""
    return float(np.sum(area[mask] * (pred[mask] - obs[mask]) ** 2) / np.sum(area[mask] * obs[mask] ** 2))


def error_reduction(pred, last, obs, area, mask):
    """100 (1 - E / E0), where E0 is the error of carrying the last scan forward."""
    return 100.0 * (1.0 - relative_error(pred, obs, area, mask) / relative_error(last, obs, area, mask))


def parcel_change_correlation(pred, last, obs, parcels):
    """Pearson r between predicted and observed change over parcels (list of boolean vertex masks)."""
    dp = np.array([(pred - last)[q].mean() for q in parcels])
    do = np.array([(obs - last)[q].mean() for q in parcels])
    return float(np.corrcoef(dp, do)[0, 1]) if np.std(dp) > 0 else float('nan')
