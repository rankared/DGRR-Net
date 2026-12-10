"""Null surfaces: a flat patch-mean surface and mask-normalized Gaussian smoothing of calibrated SRTM.

null_dem() is copied unchanged from the executed null-surface evaluation
(provenance/executed/null_surfaces_evaluation.py, SHA-256 05d8b4b5...).
"""
import numpy as np
from scipy.ndimage import gaussian_filter

SURFACES = {"flat_surface": None, **{f"gaussian_srtm_sigma_{s}m": s for s in (2, 4, 8, 16, 32)}}


def check(b,m):
    if not b: raise RuntimeError(m)

def null_dem(srtm,mask,sigma):
    """One 256x256 patch; mask-normalized Gaussian, reflect, truncate=4.
    Float64 arithmetic and float32 output. Invalid input values never contribute.
    No reference elevations enter this transformation; mask is historical.
    """
    a=np.asarray(srtm,dtype=np.float64);m=np.asarray(mask,dtype=bool)
    check(a.shape==m.shape and a.ndim==2 and m.any() and np.isfinite(a[m]).all(),'Invalid null input')
    out=np.full(a.shape,np.nan,dtype=np.float32)
    if sigma is None:
        out[m]=np.float32(a[m].mean(dtype=np.float64))
    else:
        check(sigma in (2,4,8,16,32),'Unregistered sigma')
        n=gaussian_filter(np.where(m,a,0.0),sigma=float(sigma),mode='reflect',truncate=4.0,output=np.float64)
        d=gaussian_filter(m.astype(np.float64),sigma=float(sigma),mode='reflect',truncate=4.0,output=np.float64)
        check(np.isfinite(d[m]).all() and (d[m]>0).all(),'Gaussian denominator')
        out[m]=(n[m]/d[m]).astype(np.float32)
    check(np.isfinite(out[m]).all() and np.isnan(out[~m]).all(),'Null output support')
    return out
