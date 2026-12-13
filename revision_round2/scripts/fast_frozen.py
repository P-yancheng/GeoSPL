"""Exact median reducer for a temporary in-memory frozen GeoSPL call.

The original file and parameters are never edited. Equivalence is checked
against all existing frozen P0 selected predictions before use.
"""
from __future__ import annotations
from contextlib import contextmanager
import numpy as np
import utils.pseudo_label_v2 as geo

def fast_segment_median(values,inverse,segment_count):
    order=np.argsort(inverse,kind='stable');group=inverse[order];v=values[order]
    bounds=np.r_[0,np.flatnonzero(np.diff(group))+1,len(group)]
    out=np.empty(segment_count,dtype=np.float64)
    for lo,hi in zip(bounds[:-1],bounds[1:]):out[group[lo]]=float(np.median(v[lo:hi]))
    return out

@contextmanager
def exact_median_acceleration():
    old=geo._segment_median;geo._segment_median=fast_segment_median
    try:yield
    finally:geo._segment_median=old
