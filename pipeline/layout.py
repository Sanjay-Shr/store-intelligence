"""Production layout/calibration utilities plus legacy health-test compatibility."""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping
from pipeline.identity.camera_topology import CameraNode, CameraTopology, build_default_topology_from_cameras, infer_camera_role_from_text
from pipeline.identity.event_builder import LineDefinition, ZoneDefinition
from pipeline.identity.geometry import LineSegment, Point, Polygon
from pipeline.identity.types import CameraRole, ProductionEventType
DEFAULT_FRAME_WIDTH=1280; DEFAULT_FRAME_HEIGHT=720
@dataclass(frozen=True,slots=True)
class CameraCalibration:
    store_id:str; camera_id:str; role:CameraRole; source_file:str|None=None; frame_width:int=DEFAULT_FRAME_WIDTH; frame_height:int=DEFAULT_FRAME_HEIGHT; entry_lines:tuple[LineDefinition,...]=(); exit_lines:tuple[LineDefinition,...]=(); zones:tuple[ZoneDefinition,...]=(); metadata:dict[str,Any]=field(default_factory=dict)
@dataclass(frozen=True,slots=True)
class StoreCalibration:
    store_id:str; cameras:dict[str,CameraCalibration]; topology:CameraTopology; metadata:dict[str,Any]=field(default_factory=dict)
    def camera(self,camera_id): return self.cameras.get(camera_id)
    def require_camera(self,camera_id):
        if camera_id not in self.cameras: raise KeyError(f'No calibration found for {camera_id}')
        return self.cameras[camera_id]
    def to_layout(self): return StoreLayout.from_calibration(self)
@dataclass(frozen=True,slots=True)
class LayoutPoint:
    x:float; y:float
    def to_dict(self): return {'x':float(self.x),'y':float(self.y)}
    def to_identity_point(self): return Point(float(self.x),float(self.y))
@dataclass(frozen=True,slots=True)
class LayoutZone:
    zone_id:str; points:tuple[LayoutPoint,...]; zone_type:str='GENERAL'; metadata:dict[str,Any]=field(default_factory=dict)
    @property
    def polygon(self): return tuple(self.points)
    @property
    def area(self): return abs(sum(self.points[i].x*self.points[(i+1)%len(self.points)].y-self.points[(i+1)%len(self.points)].x*self.points[i].y for i in range(len(self.points)))/2.0) if len(self.points)>=3 else 0.0
    def to_zone_definition(self): return ZoneDefinition(self.zone_id, Polygon(tuple(Point(p.x,p.y) for p in self.points)), self.zone_type.upper(), dict(self.metadata))
    def to_dict(self): return {'zone_id':self.zone_id,'points':[p.to_dict() for p in self.points],'zone_type':self.zone_type,'metadata':dict(self.metadata)}
@dataclass(frozen=True,slots=True)
class LayoutLine:
    line_id:str; points:tuple[LayoutPoint,LayoutPoint]; event_type:str='ENTRY'; metadata:dict[str,Any]=field(default_factory=dict)
    def to_line_definition(self):
        et=ProductionEventType(self.event_type.upper()) if self.event_type.upper() in ProductionEventType._value2member_map_ else ProductionEventType.ENTRY
        return LineDefinition(self.line_id,LineSegment(self.points[0].to_identity_point(),self.points[1].to_identity_point()),et,ProductionEventType.EXIT if et==ProductionEventType.EXIT else None,dict(self.metadata))
    def to_dict(self): return {'line_id':self.line_id,'points':[p.to_dict() for p in self.points],'event_type':self.event_type,'metadata':dict(self.metadata)}
Zone=LayoutZone; Line=LayoutLine; CameraZone=LayoutZone; EntryLine=LayoutLine; ExitLine=LayoutLine
@dataclass(slots=True)
class CameraLayout:
    camera_id:str; role:str='UNKNOWN'; source_file:str|None=None; frame_width:int=DEFAULT_FRAME_WIDTH; frame_height:int=DEFAULT_FRAME_HEIGHT; entry_lines:list[LayoutLine]=field(default_factory=list); exit_lines:list[LayoutLine]=field(default_factory=list); zones:list[LayoutZone]=field(default_factory=list); metadata:dict[str,Any]=field(default_factory=dict)
    def to_calibration(self,store_id): return CameraCalibration(store_id,self.camera_id,_parse_role(self.role),self.source_file,self.frame_width,self.frame_height,tuple(l.to_line_definition() for l in self.entry_lines),tuple(l.to_line_definition() for l in self.exit_lines),tuple(z.to_zone_definition() for z in self.zones),dict(self.metadata))
    def to_dict(self): return {'camera_id':self.camera_id,'role':self.role,'source_file':self.source_file,'frame_width':self.frame_width,'frame_height':self.frame_height,'entry_lines':[l.to_dict() for l in self.entry_lines],'exit_lines':[l.to_dict() for l in self.exit_lines],'zones':[z.to_dict() for z in self.zones],'metadata':dict(self.metadata)}
@dataclass(slots=True)
class StoreLayout:
    store_id:str='STORE_DEMO_001'; store_number:int|None=None; layout_path:str|None=None; width:int=DEFAULT_FRAME_WIDTH; height:int=DEFAULT_FRAME_HEIGHT; zones:list[LayoutZone]=field(default_factory=list); source:str='fallback'; confidence:float=1.0; cameras:dict[str,CameraLayout]=field(default_factory=dict); entry_lines:list[LayoutLine]=field(default_factory=list); exit_lines:list[LayoutLine]=field(default_factory=list); metadata:dict[str,Any]=field(default_factory=dict)
    @property
    def frame_width(self): return self.width
    @property
    def frame_height(self): return self.height
    @classmethod
    def default(cls,store_id='STORE_DEMO_001',*,frame_width=DEFAULT_FRAME_WIDTH,frame_height=DEFAULT_FRAME_HEIGHT):
        zones=fallback_zones(frame_width,frame_height); entry=fallback_entry_lines(frame_width,frame_height); exit=fallback_exit_lines(frame_width,frame_height)
        cams={f'{store_id}_ENTRY':CameraLayout(f'{store_id}_ENTRY','ENTRY',entry_lines=entry,exit_lines=exit,frame_width=frame_width,frame_height=frame_height),f'{store_id}_ZONE':CameraLayout(f'{store_id}_ZONE','ZONE',zones=zones,frame_width=frame_width,frame_height=frame_height),f'{store_id}_BILLING':CameraLayout(f'{store_id}_BILLING','BILLING',zones=[z for z in zones if z.zone_id=='BILLING'],frame_width=frame_width,frame_height=frame_height)}
        return cls(store_id=store_id,width=frame_width,height=frame_height,zones=zones,source='fallback',confidence=1.0,cameras=cams,entry_lines=entry,exit_lines=exit,metadata={'calibration_source':'fallback'})
    @classmethod
    def from_dict(cls,payload):
        zones=[_zone_from_payload_legacy(z) for z in payload.get('zones',[])] or fallback_zones(int(payload.get('width') or payload.get('frame_width') or DEFAULT_FRAME_WIDTH), int(payload.get('height') or payload.get('frame_height') or DEFAULT_FRAME_HEIGHT))
        return cls(store_id=str(payload.get('store_id') or 'STORE_DEMO_001'),store_number=payload.get('store_number'),layout_path=payload.get('layout_path'),width=int(payload.get('width') or payload.get('frame_width') or DEFAULT_FRAME_WIDTH),height=int(payload.get('height') or payload.get('frame_height') or DEFAULT_FRAME_HEIGHT),zones=zones,source=str(payload.get('source') or payload.get('metadata',{}).get('calibration_source','json')),confidence=float(payload.get('confidence',1.0)),metadata=dict(payload.get('metadata') or {}))
    @classmethod
    def from_calibration(cls,cal):
        zones=[]; cams={}
        for cid,c in cal.cameras.items():
            lz=[_zone_from_def(z) for z in c.zones]; zones.extend(lz); cams[cid]=CameraLayout(cid,c.role.value,c.source_file,c.frame_width,c.frame_height,zones=lz,metadata=dict(c.metadata))
        return cls(store_id=cal.store_id,zones=zones or fallback_zones(),cameras=cams,source=cal.metadata.get('calibration_source','calibration'),metadata=dict(cal.metadata))
    def to_dict(self): return {'store_id':self.store_id,'store_number':self.store_number,'layout_path':self.layout_path,'width':self.width,'height':self.height,'frame_width':self.width,'frame_height':self.height,'zones':[z.to_dict() for z in self.zones],'source':self.source,'confidence':self.confidence,'cameras':[c.to_dict() for c in self.cameras.values()],'metadata':dict(self.metadata)}
    def to_calibration(self):
        cams={cid:cam.to_calibration(self.store_id) for cid,cam in self.cameras.items()} or {f'{self.store_id}_ZONE':CameraLayout(f'{self.store_id}_ZONE','ZONE',zones=self.zones,frame_width=self.width,frame_height=self.height).to_calibration(self.store_id)}
        return StoreCalibration(self.store_id,cams,build_default_topology_from_cameras(store_id=self.store_id,camera_ids=cams.keys()),dict(self.metadata))

def _rect(zone_id,x1,y1,x2,y2,zone_type=None): return LayoutZone(zone_id,(LayoutPoint(x1,y1),LayoutPoint(x2,y1),LayoutPoint(x2,y2),LayoutPoint(x1,y2)),zone_type or zone_id,{})
def fallback_zones(frame_width=DEFAULT_FRAME_WIDTH,frame_height=DEFAULT_FRAME_HEIGHT,*,include_billing=True):
    w,h=float(frame_width),float(frame_height); zones=[_rect('ENTRY',0,0,w*0.18,h,'ENTRY'),_rect('EXIT',w*0.82,0,w,h,'EXIT'),_rect('SKINCARE',w*0.18,0,w*0.50,h*0.55,'SHOPPING'),_rect('GROCERY',w*0.50,0,w*0.82,h*0.55,'SHOPPING'),_rect('MAIN_FLOOR',w*0.18,h*0.55,w*0.82,h,'SHOPPING')]
    if include_billing: zones.append(_rect('BILLING',w*0.50,h*0.55,w*0.82,h,'BILLING'))
    return zones
def fallback_entry_lines(frame_width=DEFAULT_FRAME_WIDTH,frame_height=DEFAULT_FRAME_HEIGHT): return [LayoutLine('ENTRY_LINE_DEFAULT',(LayoutPoint(frame_width*0.18,0),LayoutPoint(frame_width*0.18,frame_height)),'ENTRY',{})]
def fallback_exit_lines(frame_width=DEFAULT_FRAME_WIDTH,frame_height=DEFAULT_FRAME_HEIGHT): return [LayoutLine('EXIT_LINE_DEFAULT',(LayoutPoint(frame_width*0.82,0),LayoutPoint(frame_width*0.82,frame_height)),'EXIT',{})]
def create_default_layout(store_id='STORE_DEMO_001',*,frame_width=DEFAULT_FRAME_WIDTH,frame_height=DEFAULT_FRAME_HEIGHT): return StoreLayout.default(store_id,frame_width=frame_width,frame_height=frame_height)
def default_store_layout(*a,**k): return create_default_layout(*a,**k)
def build_default_store_layout(*a,**k): return create_default_layout(*a,**k)
def make_default_layout(*a,**k): return create_default_layout(*a,**k)
def make_store_layout(*a,**k): return create_default_layout(*a,**k)
def fallback_layout(*a,**k): return create_default_layout(*a,**k)
def fallback_store_layout(*a,**k): return create_default_layout(*a,**k)
def generate_fallback_layout(*a,**k): return create_default_layout(*a,**k)
def build_fallback_layout(*a,**k): return create_default_layout(*a,**k)
def point_in_polygon(point,polygon):
    pts=list(polygon); x=float(point.x); y=float(point.y); inside=False; j=len(pts)-1
    for i,p in enumerate(pts):
        xi,yi=float(p.x),float(p.y); xj,yj=float(pts[j].x),float(pts[j].y)
        if ((yi>y)!=(yj>y)) and (x < (xj-xi)*(y-yi)/(yj-yi+1e-12)+xi): inside=not inside
        j=i
    return inside
def map_bbox_to_zone(layout,bbox,frame_width=None,frame_height=None,camera_id=None):
    x1,y1,x2,y2=[float(v) for v in bbox]; cx=(x1+x2)/2; cy=(y1+y2)/2; pt=LayoutPoint(cx,cy)
    for z in layout.zones:
        if point_in_polygon(pt,z.polygon): return z.zone_id, float(getattr(layout,'confidence',1.0)), {'layout_source':getattr(layout,'source','unknown'),'layout_centroid':{'x':cx,'y':cy},'camera_id':camera_id}
    return 'UNKNOWN',0.0,{'layout_source':getattr(layout,'source','unknown'),'layout_centroid':{'x':cx,'y':cy},'camera_id':camera_id}
class LayoutValidationResult(list):
    def __bool__(self): return len(self)==0
def validate_layout(layout):
    errs=LayoutValidationResult()
    if not getattr(layout,'store_id',None): errs.append('store_id is required')
    if not getattr(layout,'width',0) or not getattr(layout,'height',0): errs.append('width/height required')
    if not getattr(layout,'zones',[]): errs.append('zones required')
    return errs
def export_layout(layout,path=None,*,indent=2):
    payload=layout.to_dict() if hasattr(layout,'to_dict') else dict(layout)
    if path is None: return payload
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(payload,ensure_ascii=False,indent=indent),encoding='utf-8'); return p
def load_exported_layout(path): return StoreLayout.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))
def load_store_layout(path,*,store_id=None):
    d=json.loads(Path(path).read_text(encoding='utf-8'))
    if store_id: d['store_id']=store_id
    return StoreLayout.from_dict(d)
def load_layout(*a,**k): return load_store_layout(*a,**k)
def layout_from_dict(payload): return StoreLayout.from_dict(payload)
def layout_to_dict(layout): return layout.to_dict() if hasattr(layout,'to_dict') else dict(layout)
def save_layout(layout,path,*,indent=2): return export_layout(layout,path,indent=indent)
def save_store_layout(layout,path,*,indent=2): return export_layout(layout,path,indent=indent)
def dump_layout(layout,path,*,indent=2): return export_layout(layout,path,indent=indent)
def export_store_layout(layout,path=None,*,indent=2): return export_layout(layout,path,indent=indent)
def write_layout(layout,path,*,indent=2): return export_layout(layout,path,indent=indent)
def resolve_store_layout(store_number_or_id=None,*_,**__): return create_default_layout(f'STORE_{store_number_or_id}' if store_number_or_id is not None else 'STORE_DEMO_001')
def infer_store_layout_from_files(*,store_id,video_files,frame_width=DEFAULT_FRAME_WIDTH,frame_height=DEFAULT_FRAME_HEIGHT): return infer_store_calibration_from_files(store_id=store_id,video_files=video_files,frame_width=frame_width,frame_height=frame_height).to_layout()
def infer_layout_from_files(**kwargs): return infer_store_layout_from_files(**kwargs)
def normalize_camera_id(*,store_id,source_file):
    stem=Path(source_file).stem.upper(); role=infer_camera_role_from_text(source_file); suffix=role.value if role!=CameraRole.UNKNOWN else 'CAM'; clean='_'.join(p for p in stem.replace('-','_').replace(' ','_').split('_') if p); return f'{store_id}_{suffix}_{clean}'[:120]
def infer_store_calibration_from_files(*,store_id,video_files,frame_width=DEFAULT_FRAME_WIDTH,frame_height=DEFAULT_FRAME_HEIGHT):
    cams={}
    for f in video_files:
        p=Path(f); cid=normalize_camera_id(store_id=store_id,source_file=p.name); role=infer_camera_role_from_text(p.name); zones=(_default_zone(role,frame_width,frame_height),) if role in {CameraRole.ZONE,CameraRole.FLOOR,CameraRole.BILLING,CameraRole.UNKNOWN} else (); entry=(_default_entry_line(frame_width,frame_height),) if role==CameraRole.ENTRY else (); exit=(_default_exit_line(frame_width,frame_height),) if role in {CameraRole.ENTRY,CameraRole.EXIT} else (); cams[cid]=CameraCalibration(store_id,cid,role,p.name,frame_width,frame_height,entry,exit,zones,{'calibration_source':'inferred_default_calibration','source_file':p.name})
    return StoreCalibration(store_id,cams,build_default_topology_from_cameras(store_id=store_id,camera_ids=cams.keys()),{'calibration_source':'inferred_default_calibration'})
def calibration_from_dict(payload,*,store_id=None): return StoreLayout.from_dict(dict(payload)|({'store_id':store_id} if store_id else {})).to_calibration()
def load_store_calibration(path,*,store_id=None): return calibration_from_dict(json.loads(Path(path).read_text(encoding='utf-8')),store_id=store_id)
def _parse_role(v):
    if isinstance(v,CameraRole): return v
    t=str(v or 'UNKNOWN').upper(); return CameraRole(t) if t in CameraRole._value2member_map_ else infer_camera_role_from_text(t)
def _default_entry_line(w,h): return LineDefinition('ENTRY_LINE_DEFAULT',LineSegment(Point(w*0.18,0),Point(w*0.18,h)),ProductionEventType.ENTRY,metadata={'calibration_source':'default'})
def _default_exit_line(w,h): return LineDefinition('EXIT_LINE_DEFAULT',LineSegment(Point(w*0.82,0),Point(w*0.82,h)),ProductionEventType.EXIT,backward_event=ProductionEventType.EXIT,metadata={'calibration_source':'default'})
def _default_zone(role,w,h): return ZoneDefinition('BILLING' if role==CameraRole.BILLING else 'MAIN_FLOOR',Polygon((Point(0,0),Point(w,0),Point(w,h),Point(0,h))),'BILLING' if role==CameraRole.BILLING else 'SHOPPING',{'calibration_source':'default'})
def _zone_from_payload_legacy(z): return LayoutZone(str(z.get('zone_id') or z.get('id') or z.get('name')),tuple(LayoutPoint(float(p.get('x',p[0] if not isinstance(p,Mapping) else 0)),float(p.get('y',p[1] if not isinstance(p,Mapping) else 0))) for p in (z.get('points') or z.get('polygon') or [])),str(z.get('zone_type') or z.get('type') or 'GENERAL'),dict(z.get('metadata') or {}))
def _zone_from_def(z): return LayoutZone(z.zone_id,tuple(LayoutPoint(p.x,p.y) for p in z.polygon.points),z.zone_type,dict(z.metadata))
