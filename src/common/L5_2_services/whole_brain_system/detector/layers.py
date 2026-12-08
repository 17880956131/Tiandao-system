# -*- coding: utf-8 -*-
"""TiandaoDetector Layers — 基础NumPy层实现"""

from __future__ import annotations

import math
import numpy as np


def _im2col(x, kh, kw, stride, pad):
    if pad:
        x = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)))
    n, c, h, w = x.shape
    oh = (h-kh)//stride+1; ow = (w-kw)//stride+1
    cols = np.zeros((n, c, kh*kw, oh*ow), dtype=x.dtype)
    for j in range(kh*kw):
        jj, ji = j//kw, j%kw
        cols[:,:,j,:] = x[:,:,jj:jj+oh*stride:stride,ji:ji+ow*stride:stride].reshape(n,c,oh*ow)
    return cols.reshape(n, c*kh*kw, oh*ow)


def _conv2d(x, w, b=None, stride=1, pad=0):
    n, ci, h, w_i = x.shape
    co, _, kh, kw = w.shape
    cols = _im2col(x, kh, kw, stride, pad)
    w_rows = w.reshape(co, -1)
    oh = (h+2*pad-kh)//stride+1; ow = (w_i+2*pad-kw)//stride+1
    out = np.dot(w_rows, cols[0]).reshape(1, co, oh, ow)
    if b is not None:
        out += b.reshape(1, co, 1, 1)
    return out


def _bn(x, g, b, m, v, eps=1e-5):
    c = x.shape[1]
    return g.reshape(1,c,1,1)*(x-m.reshape(1,c,1,1))/np.sqrt(v.reshape(1,c,1,1)+eps)+b.reshape(1,c,1,1)


def _silu(x):
    return x/(1.0+np.exp(-np.clip(x,-20,20)))


def _upsample(x, s=2):
    return np.repeat(np.repeat(x,s,axis=2),s,axis=3)


def _downsample(x, s=2):
    return x[:,:,::s,::s]


class _ConvBNSiLU:
    def __init__(self, ic, oc, k=3, s=1, p=1):
        sc = math.sqrt(2.0/(ic*k*k)) if ic>0 else 0.05
        self.w = np.random.randn(oc,ic,k,k).astype(np.float32)*sc
        self.bb = np.zeros(oc,dtype=np.float32)
        self.bg = np.ones(oc,dtype=np.float32)
        self.beta = np.zeros(oc,dtype=np.float32)
        self.bm = np.zeros(oc,dtype=np.float32)
        self.bv = np.ones(oc,dtype=np.float32)
        self.s = s; self.p = p
    def forward(self, x):
        x = _conv2d(x,self.w,self.bb,self.s,self.p)
        return _silu(_bn(x,self.bg,self.beta,self.bm,self.bv))


__all__ = [
    "_im2col",
    "_conv2d",
    "_bn",
    "_silu",
    "_upsample",
    "_downsample",
    "_ConvBNSiLU",
]
