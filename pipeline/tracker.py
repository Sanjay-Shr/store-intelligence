"""Tracking utilities: production raw detections plus legacy MultiObjectTracker."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import sqrt
from typing import Any, Iterable, Sequence
from uuid import uuid4
from pipeline.identity.geometry import BoundingBox
from pipeline.identity.types import DetectionCandidate, DetectionSource
@dataclass(frozen=True,slots=True)
class RawDetection:
    bbox: BoundingBox; confidence: float; class_label: str='person'; metadata: dict[str,Any]=field(default_factory=dict)
class DetectionCandidateFactory:
    def __init__(self,min_confidence:float=0.05): self.min_confidence=min_confidence
    def from_raw(self,*,store_id,camera_id,frame_index,timestamp,detections,source=DetectionSource.PERSON_DETECTOR,source_file=None):
        out=[]
        for i,d in enumerate(detections or []):
            if d.confidence < self.min_confidence: continue
            md=dict(d.metadata); source_file and md.setdefault('source_file',source_file)
            out.append(DetectionCandidate(detection_id=f'{camera_id}:{frame_index}:{i}',store_id=store_id,camera_id=camera_id,frame_index=frame_index,timestamp=timestamp,bbox=d.bbox,confidence=float(d.confidence),source=source,metadata=md))
        return tuple(out)
def detections_from_motion_contours(*,contours,min_area=450.0,confidence=0.40):
    import cv2
    out=[]
    for c in contours:
        x,y,w,h=cv2.boundingRect(c); area=w*h
        if area>=min_area: out.append(RawDetection(BoundingBox(float(x),float(y),float(x+w),float(y+h)),confidence,'person',{'motion_area':area}))
    return tuple(out)
@dataclass(slots=True)
class LegacyDetection:
    bbox:list[float]; confidence:float; frame_index:int; timestamp:datetime; camera_id:str; store_id:str; metadata:dict[str,Any]=field(default_factory=dict)
def detection_from_bbox(*,bbox,confidence,frame_index,timestamp,camera_id,store_id,metadata=None): return LegacyDetection(list(map(float,bbox)),float(confidence),int(frame_index),timestamp,camera_id,store_id,dict(metadata or {}))
@dataclass(slots=True)
class LegacyTrack:
    track_id:str; visitor_id:str; bbox:list[float]; confidence:float; frame_index:int; timestamp:datetime; camera_id:str; store_id:str; confirmed:bool=True; metadata:dict[str,Any]=field(default_factory=dict)
@dataclass(slots=True)
class TrackerUpdateResult:
    created_tracks:list[LegacyTrack]=field(default_factory=list); updated_tracks:list[LegacyTrack]=field(default_factory=list); lost_tracks:list[LegacyTrack]=field(default_factory=list)
class MultiObjectTracker:
    def __init__(self,store_id:str,max_distance:float=80.0): self.store_id=store_id; self.max_distance=max_distance; self.active_tracks={}; self.exited_tracks={}
    def update(self,detections:Iterable[LegacyDetection]):
        res=TrackerUpdateResult()
        for det in detections:
            tid=self._match(det)
            if tid:
                tr=self.active_tracks[tid]; tr.bbox=det.bbox; tr.confidence=det.confidence; tr.frame_index=det.frame_index; tr.timestamp=det.timestamp; res.updated_tracks.append(tr)
            else:
                visitor=None; md={}
                for old in self.exited_tracks.values():
                    if _dist(old.bbox,det.bbox)<=self.max_distance*1.5: visitor=old.visitor_id; md['reentry_linked']=True; break
                visitor=visitor or f'VIS_{self.store_id}_{uuid4().hex[:12].upper()}'
                tr=LegacyTrack(f'TRK_{uuid4().hex}',visitor,det.bbox,det.confidence,det.frame_index,det.timestamp,det.camera_id,det.store_id,True,md|dict(det.metadata)); self.active_tracks[tr.track_id]=tr; res.created_tracks.append(tr)
        return res
    def _match(self,det):
        best=None; bestd=1e9
        for tid,tr in self.active_tracks.items():
            d=_dist(tr.bbox,det.bbox)
            if d<bestd and d<=self.max_distance: best,bestd=tid,d
        return best
    def active_confirmed_tracks(self): return [t for t in self.active_tracks.values() if t.confirmed]
    def mark_track_exited(self,track_id):
        if track_id in self.active_tracks: self.exited_tracks[track_id]=self.active_tracks[track_id]
def _dist(a,b): return sqrt((((a[0]+a[2])/2)-((b[0]+b[2])/2))**2+(((a[1]+a[3])/2)-((b[1]+b[3])/2))**2)
