# -*- coding: utf-8 -*-
"""
CognitiveDetector — YOLO架构精髓的干净室实现

架构: CSPDarknetBackbone → AdaptiveFPNNeck → DecoupledYOLOHead

三变体: d2nano(128d/<2MB) d2small(256d/<8MB) d2medium(512d/<32MB)

设计: 移植思想,不移植代码; 纯NumPy; CSP跨阶段连接; SPP金字塔池化;
      BIFPN加权融合; 解耦检测头; anchor-free

输出兼容 VisualCognitivePipeline: [{'label','confidence','bbox'}]

用法:
  from systems.tiandun.detector import CognitiveDetector, create_d2nano
  det = create_d2nano(80)
  detections = det.detect(image)
"""
from __future__ import annotations
from common.L3_0_base import BaseModule

import time
import math
import logging
from collections import OrderedDict
from typing import Dict, Any, List

import numpy as np

from ._types import DetectorConfig, DetectorOutput

HAS_CV2 = False
try:
    import cv2
    HAS_CV2 = True
except ImportError as e:
    logger.debug("模块操作失败: %s", e)

HAS_TORCH = False
try:
    __import__('torch')
    HAS_TORCH = True
except ImportError as e:
    logger.debug("模块操作失败: %s", e)

logger = logging.getLogger('CognitiveDetector')
_DETECTOR_INSTANCES: Dict[str, 'CognitiveDetector'] = {}

# ═══ 配置 ═══

DETECTOR_VARIANTS = OrderedDict({
    "d2nano": DetectorConfig("d2nano", 16, (0.25,0.50,0.75), (1,1,1), 32, 80),
    "d2small": DetectorConfig("d2small", 32, (0.50,0.75,1.00), (2,2,2), 64, 80),
    "d2medium": DetectorConfig("d2medium", 64, (0.75,1.00,1.25), (3,4,3), 128, 80),
})

COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush",
]

# ═══ 基础构建块 (NumPy) ═══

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

from common.L5_2_services.whole_brain_system.detector.layers import _ConvBNSiLU  # [P1-cleanup] 去重: 从 canonical 位置导入

# ═══ CSPDarknetBackbone ═══

class CSPDarknetBackbone(BaseModule):
    """CSPDarknet: Focus→Conv→CSPBottleneck×4阶→SPP→[P3,P4,P5]"""

    def __init__(self, cfg: DetectorConfig):
        w = cfg.widths; d = cfg.depths; c0 = cfg.stem_width
        c1 = int(c0*w[0]); c2 = int(c0*w[1]); c3 = int(c0*w[2]); c4 = c3*2
        self.s0 = _ConvBNSiLU(12, c0, k=6, s=2, p=2)
        self.s1_conv = _ConvBNSiLU(c0, c1, k=3, s=2)
        self.s1_csp = self._csp(c1, c2, d[0], 1.0)
        self.s1_out = _ConvBNSiLU(c2, c3, k=1, s=1, p=0)
        self.s2_conv = _ConvBNSiLU(c3, c3, k=3, s=2)
        self.s2_csp = self._csp(c3, c3, d[1], 0.5)
        self.s2_out = _ConvBNSiLU(c3, c4, k=1, s=1, p=0)
        self.s3_conv = _ConvBNSiLU(c4, c4, k=3, s=2)
        self.s3_csp = self._csp(c4, c4, d[2], 0.5)
        self.s4_conv = _ConvBNSiLU(c4, c4)
        self.s4_spp = self._spp(c4, c4)
        self.s4_csp = self._csp(c4, c4, 1, 0.5)

    def _csp(self, ic, oc, n, e):
        hidden = int(oc//2*e)
        return {"cv1":_ConvBNSiLU(ic,oc//2,k=1,s=1,p=0),
                "cv2":_ConvBNSiLU(ic,oc//2,k=1,s=1,p=0),
                "bns": [{"a":_ConvBNSiLU(oc//2,hidden,k=1,s=1,p=0),
                         "b":_ConvBNSiLU(hidden,oc//2,k=3,s=1,p=1)} for _ in range(n)],
                "cv3":_ConvBNSiLU(oc,oc,k=1,s=1,p=0)}

    def _spp(self, ic, oc):
        h = max(ic//2,32)
        return {"cv1":_ConvBNSiLU(ic,h,k=1,s=1,p=0),
                "cv2":_ConvBNSiLU(h*4,oc,k=1,s=1,p=0),
                "ks": [5,9,13]}

    def _forward_csp(self, x, csp):
        x1 = csp["cv1"].forward(x); x2 = csp["cv2"].forward(x)
        for bn in csp["bns"]:
            s = x2; x2 = bn["a"].forward(x2); x2 = bn["b"].forward(x2); x2 = x2+s
        return csp["cv3"].forward(np.concatenate([x1,x2], axis=1))

    def _forward_spp(self, x, spp):
        x = spp["cv1"].forward(x); h=x.shape[2]; w_i=x.shape[3]; pools=[x]
        for k in spp["ks"]:
            p=k//2; pd=np.pad(x,((0,0),(0,0),(p,p),(p,p)))
            pools.append(pd[:,:,p:p+h,p:p+w_i])
        return spp["cv2"].forward(np.concatenate(pools, axis=1))

    def _focus(self, x):
        return np.concatenate([x[:,:,0::2,0::2], x[:,:,0::2,1::2],
                               x[:,:,1::2,0::2], x[:,:,1::2,1::2]], axis=1)

    def forward(self, x):
        _, c, h, w_i = x.shape
        if h != 640 or w_i != 640:
            x2 = np.zeros((1,c,640,640), dtype=np.float32)
            x2[0,:,:min(h,640),:min(w_i,640)] = x[0,:,:min(h,640),:min(w_i,640)]
            x = x2
        x = self._focus(x)
        x = self.s0.forward(x)
        x = self.s1_conv.forward(x)
        x = self._forward_csp(x, self.s1_csp)
        p3 = self.s1_out.forward(x)
        x = self.s2_conv.forward(p3)
        x = self._forward_csp(x, self.s2_csp)
        p4 = self.s2_out.forward(x)
        x = self.s3_conv.forward(p4)
        x = self._forward_csp(x, self.s3_csp)
        x = self.s4_conv.forward(x)
        x = self._forward_spp(x, self.s4_spp)
        p5 = self._forward_csp(x, self.s4_csp)
        return p3, p4, p5

# ═══ AdaptiveFPNNeck ═══

class AdaptiveFPNNeck(BaseModule):
    """BIFPN风格: Top-down→P5→P4→P3, Bottom-up→P3→P4→P5"""

    def __init__(self, cfg: DetectorConfig):
        nc = cfg.neck_width; c3 = int(cfg.stem_width*cfg.widths[2]); c4 = c3*2
        self.td_p5 = _ConvBNSiLU(c4, nc, k=1, s=1, p=0)
        self.td_p4 = _ConvBNSiLU(c4+nc, nc, k=1, s=1, p=0)
        self.td_p3 = _ConvBNSiLU(c3+nc, nc, k=1, s=1, p=0)
        self.bu_p4 = _ConvBNSiLU(nc*2, nc, k=1, s=1, p=0)
        self.bu_p5 = _ConvBNSiLU(nc*2, nc, k=1, s=1, p=0)

    def forward(self, p3, p4, p5):
        p5_td = self.td_p5.forward(p5)
        p4_td = self.td_p4.forward(np.concatenate([_upsample(p5_td), p4], axis=1))
        p3_o = self.td_p3.forward(np.concatenate([_upsample(p4_td), p3], axis=1))
        p4_o = self.bu_p4.forward(np.concatenate([_downsample(p3_o), p4_td], axis=1))
        p5_o = self.bu_p5.forward(np.concatenate([_downsample(p4_o), p5_td], axis=1))
        return p3_o, p4_o, p5_o

# ═══ DecoupledYOLOHead ═══

class DecoupledYOLOHead(BaseModule):
    """解耦检测头: cls分支+reg分支+obj分支, anchor-free"""

    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg; nc = cfg.neck_width
        self.heads = {}
        for sn, st in [("p3",8),("p4",16),("p5",32)]:
            self.heads[sn] = {
                "stride":st,
                "c1":_ConvBNSiLU(nc,nc,k=3,s=1,p=1), "c2":_ConvBNSiLU(nc,nc,k=3,s=1,p=1),
                "c3":_ConvBNSiLU(nc,cfg.num_classes,k=1,s=1,p=0),
                "r1":_ConvBNSiLU(nc,nc,k=3,s=1,p=1), "r2":_ConvBNSiLU(nc,nc,k=3,s=1,p=1),
                "r3":_ConvBNSiLU(nc,4,k=1,s=1,p=0),
                "o1":_ConvBNSiLU(nc,nc,k=3,s=1,p=1), "o2":_ConvBNSiLU(nc,nc,k=3,s=1,p=1),
                "o3":_ConvBNSiLU(nc,1,k=1,s=1,p=0),
            }
        self._names = COCO_CLASSES[:cfg.num_classes]

    def _fwd_scale(self, x, h):
        cp = h["c3"].forward(h["c2"].forward(h["c1"].forward(x)))
        rp = h["r3"].forward(h["r2"].forward(h["r1"].forward(x)))
        op = h["o3"].forward(h["o2"].forward(h["o1"].forward(x)))
        return cp, rp, op

    def _decode(self, rp, s):
        _, _, h, w_i = rp.shape
        gy, gx = np.meshgrid(np.arange(h), np.arange(w_i), indexing='ij')
        r = rp[0]; cx = (r[0]*2.0-0.5+gx)*s; cy = (r[1]*2.0-0.5+gy)*s
        bw = (r[2]*2.0)**2*s/2; bh = (r[3]*2.0)**2*s/2
        return np.stack([cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2], axis=0)

    def _nms(self, boxes, scores, thresh):
        if len(boxes)==0: return []
        x1=boxes[:,0];y1=boxes[:,1];x2=boxes[:,2];y2=boxes[:,3]
        areas=(x2-x1)*(y2-y1); order=scores.argsort()[::-1].tolist(); keep=[]
        while order:
            i=order.pop(0); keep.append(i); rm=[]
            for j in order:
                xx1=max(x1[i],x1[j]);yy1=max(y1[i],y1[j])
                xx2=min(x2[i],x2[j]);yy2=min(y2[i],y2[j])
                w=max(0,xx2-xx1);h=max(0,yy2-yy1)
                if w*h/(areas[i]+areas[j]-w*h+1e-6)>thresh: rm.append(j)
            for j in rm: order.remove(j)
        return keep

    def forward(self, p3, p4, p5):
        t0 = time.perf_counter()
        all_b=[];all_s=[];all_l=[];fms={}
        for sn, feat in [("p3",p3),("p4",p4),("p5",p5)]:
            h=self.heads[sn]; s=h["stride"]
            cp, rp, op = self._fwd_scale(feat, h); fms[sn]=feat
            csig=1.0/(1.0+np.exp(-cp[0])); osig=1.0/(1.0+np.exp(-op[0,0]))
            combined=csig*osig[np.newaxis]; mcomb=combined.max(axis=0)
            mask=mcomb>self.cfg.conf_thresh
            if mask.sum()==0: continue
            boxes=self._decode(rp, s)
            ys,xs=np.where(mask)
            for y,x in zip(ys,xs):
                cid=int(combined[:,y,x].argmax())
                conf=float(combined[cid,y,x])
                if conf<self.cfg.conf_thresh: continue
                bx1,by1,bx2,by2=boxes[:,y,x]
                all_b.append([bx1,by1,bx2,by2]);all_s.append(conf);all_l.append(cid)
        ni=[]
        if all_b:
            for cid in set(all_l):
                ci=[j for j,l in enumerate(all_l) if l==cid]
                bi=np.array([all_b[j] for j in ci]);si=np.array([all_s[j] for j in ci])
                for k in self._nms(bi,si,self.cfg.nms_thresh): ni.append(ci[k])
        dets=[]
        for idx in ni[:self.cfg.max_det]:
            cid=all_l[idx];lb=self._names[cid] if cid<len(self._names) else f"cls_{cid}"
            dets.append({"label":lb,"class_id":cid,"confidence":float(np.clip(all_s[idx],0,1)),
                         "bbox":tuple(float(v) for v in all_b[idx])})
        return DetectorOutput(dets,fms,round((time.perf_counter()-t0)*1000,2),
                            {"grids":{k:v.shape[2:] for k,v in fms.items()}})

# ═══ CognitiveDetector ═══

class CognitiveDetector(BaseModule):
    """天道检测器 — Backbone→Neck→Head 串联"""

    def __init__(self, cfg: DetectorConfig):
        self.cfg=cfg
        self.backbone=CSPDarknetBackbone(cfg)
        self.neck=AdaptiveFPNNeck(cfg)
        self.head=DecoupledYOLOHead(cfg)
        self._stats={"inferences":0,"total_ms":0.0}

    def preprocess(self, image):
        if image.ndim==2:
            x=image[np.newaxis,np.newaxis].astype(np.float32)/255.0
            x=np.repeat(x,3,axis=1)
        elif image.ndim==3:
            if image.shape[2]==3:
                x=image.transpose(2,0,1)[np.newaxis].astype(np.float32)/255.0
            else:
                x=image[np.newaxis,np.newaxis].astype(np.float32)/255.0
                x=np.repeat(x,3,axis=1)
        else: raise ValueError(f"shape: {image.shape}")
        return x

    def detect(self, image):
        t0=time.perf_counter()
        x=self.preprocess(image)
        p3,p4,p5=self.backbone.forward(x)
        p3f,p4f,p5f=self.neck.forward(p3,p4,p5)
        out=self.head.forward(p3f,p4f,p5f)
        e=(time.perf_counter()-t0)*1000
        self._stats["inferences"]+=1;self._stats["total_ms"]+=e
        return out.detections

    def detect_with_cv_hints(self, image, edge_map=None, hint_vector=None):
        x=self.preprocess(image)
        if edge_map is not None and HAS_CV2:
            edges=cv2.resize(edge_map.astype(np.float32)/255.0,(640,640))
            x_extra=np.concatenate([x,edges[np.newaxis,np.newaxis]],axis=1)
            x_ch = x_extra.shape[1]
            adapter=_ConvBNSiLU(x_ch, 3, k=1, s=1, p=0)
            x=adapter.forward(x_extra)
        p3,p4,p5=self.backbone.forward(x)
        p3f,p4f,p5f=self.neck.forward(p3,p4,p5)
        out=self.head.forward(p3f,p4f,p5f)
        self._stats["inferences"]+=1
        return out.detections

    def get_statistics(self):
        return {"variant":self.cfg.name,"input_size":self.cfg.input_size,
                "num_classes":self.cfg.num_classes,"stem":self.cfg.stem_width,
                "neck":self.cfg.neck_width,"inf":self._stats["inferences"],
                "avg_ms":round(self._stats["total_ms"]/max(self._stats["inferences"],1),2)}

    def param_count(self) -> int:
        total = 0
        for obj in [self.backbone, self.neck, self.head]:
            for v in obj.__dict__.values():
                if isinstance(v, np.ndarray):
                    total += v.size
                elif isinstance(v, dict):
                    for dk, dv in v.items():
                        if isinstance(dv, np.ndarray):
                            total += dv.size
                        elif isinstance(dv, dict):
                            for dk2, dv2 in dv.items():
                                if isinstance(dv2, np.ndarray):
                                    total += dv2.size
                                elif hasattr(dv2, '__dict__'):
                                    for v3 in dv2.__dict__.values():
                                        if isinstance(v3, np.ndarray):
                                            total += v3.size
                        elif hasattr(dv, '__dict__'):
                            for v3 in dv.__dict__.values():
                                if isinstance(v3, np.ndarray):
                                    total += v3.size
                elif hasattr(v, '__dict__'):
                    for v2 in v.__dict__.values():
                        if isinstance(v2, np.ndarray):
                            total += v2.size
        return total

    @property
    def param_count_mb(self) -> float:
        return self.param_count() * 4 / (1024 * 1024)

# ═══ 一键构建 ═══

def create_d2nano(nc=80):
    return CognitiveDetector(DetectorConfig("d2nano",16,(0.25,0.50,0.75),(1,1,1),32,nc))
def create_d2small(nc=80):
    return CognitiveDetector(DetectorConfig("d2small",32,(0.50,0.75,1.00),(2,2,2),64,nc))
def create_d2medium(nc=80):
    return CognitiveDetector(DetectorConfig("d2medium",64,(0.75,1.00,1.25),(3,4,3),128,nc))

def get_cognitive_detector(variant="d2nano"):
    f={"d2nano":create_d2nano,"d2small":create_d2small,"d2medium":create_d2medium}
    if variant not in f: raise ValueError(f"未知: {variant}")
    if variant not in _DETECTOR_INSTANCES: _DETECTOR_INSTANCES[variant]=f[variant]()
    return _DETECTOR_INSTANCES[variant]

__all__=["DetectorConfig","DetectorOutput","CSPDarknetBackbone","AdaptiveFPNNeck",
         "DecoupledYOLOHead","CognitiveDetector","create_d2nano","create_d2small",
         "create_d2medium","get_cognitive_detector","DETECTOR_VARIANTS","COCO_CLASSES"]

TiandaoDetector = CognitiveDetector  # [品牌兼容] 旧名别名，指向同一类（新代码请用 CognitiveDetector）

get_tiandao_detector = get_cognitive_detector  # [品牌兼容] 旧名别名指向同一函数（新代码请用 get_cognitive_detector）
