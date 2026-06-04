"""Event emission, payload writing, and JSONL validation utilities."""
from __future__ import annotations
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from uuid import uuid4

VALID_EVENT_TYPES = {"ENTRY","EXIT","ZONE_ENTER","ZONE_EXIT","ZONE_DWELL","BILLING_QUEUE_JOIN","BILLING_QUEUE_ABANDON","REENTRY"}
REQUIRED_FIELDS = {"event_id","store_id","camera_id","visitor_id","event_type","timestamp","is_staff","confidence","metadata"}

@dataclass(slots=True)
class EmitStats:
    emitted: int = 0
    rejected: int = 0
    written: int = 0
    validation_errors: list[str] | None = None
    @property
    def total(self) -> int: return self.emitted + self.rejected
    def to_dict(self) -> dict[str, Any]: return {"emitted":self.emitted,"rejected":self.rejected,"written":self.written,"validation_errors":self.validation_errors or []}

def make_event_id(prefix: str="EVT") -> str: return f"{str(prefix or 'EVT').strip() or 'EVT'}_{uuid4().hex}"
def utc_now_iso() -> str: return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00","Z")
def normalize_timestamp(value: Any|None=None) -> str:
    if value is None: return utc_now_iso()
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00","Z")
    text=str(value).strip(); _parse_timestamp(text)
    if text.endswith('Z'): return text
    dt=datetime.fromisoformat(text.replace('Z','+00:00'))
    if dt.tzinfo is None: dt=dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00","Z")

def write_jsonl(path: str|Path, events: Iterable[Mapping[str,Any]]) -> int:
    p=Path(path); p.parent.mkdir(parents=True, exist_ok=True); count=0
    with p.open('w',encoding='utf-8',newline='\n') as h:
        for event in events:
            h.write(json.dumps(dict(event),ensure_ascii=False,separators=(',',':'))+'\n'); count+=1
    return count

def append_jsonl(path: str|Path, events: Iterable[Mapping[str,Any]]) -> int:
    p=Path(path); p.parent.mkdir(parents=True, exist_ok=True); count=0
    with p.open('a',encoding='utf-8',newline='\n') as h:
        for event in events:
            h.write(json.dumps(dict(event),ensure_ascii=False,separators=(',',':'))+'\n'); count+=1
    return count

def read_jsonl(path: str|Path) -> list[dict[str,Any]]:
    out=[]
    with Path(path).open('r',encoding='utf-8') as h:
        for line in h:
            if line.strip():
                obj=json.loads(line)
                if not isinstance(obj,dict): raise ValueError('JSONL record must be object')
                out.append(obj)
    return out

def write_payload_json(path: str|Path, events: Iterable[Mapping[str,Any]]) -> int:
    items=[dict(e) for e in events]; p=Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"events":items},ensure_ascii=False,indent=2),encoding='utf-8'); return len(items)

def validate_event(event: Mapping[str,Any], *, line_no: int|None=None) -> list[str]:
    loc=f"line {line_no}: " if line_no is not None else ""; errors=[]
    missing=sorted(REQUIRED_FIELDS-set(event.keys()))
    if missing: return [f"{loc}missing fields: {missing}"]
    for f in ('event_id','store_id','camera_id','visitor_id'):
        if not isinstance(event.get(f),str) or not event.get(f): errors.append(f"{loc}{f} must be a non-empty string")
    if event.get('event_type') not in VALID_EVENT_TYPES: errors.append(f"{loc}invalid event_type: {event.get('event_type')}")
    try: _parse_timestamp(str(event.get('timestamp')))
    except Exception as exc: errors.append(f"{loc}invalid timestamp: {exc}")
    if event.get('zone_id') is not None and not isinstance(event.get('zone_id'),str): errors.append(f"{loc}zone_id must be string or null")
    if event.get('dwell_ms') is not None:
        try:
            if int(event.get('dwell_ms'))<0: errors.append(f"{loc}dwell_ms must be >= 0")
        except Exception: errors.append(f"{loc}dwell_ms must be integer or null")
    if not isinstance(event.get('is_staff'),bool): errors.append(f"{loc}is_staff must be boolean")
    try:
        c=float(event.get('confidence'))
        if c<0 or c>1: errors.append(f"{loc}confidence must be between 0 and 1")
    except Exception: errors.append(f"{loc}confidence must be numeric")
    if not isinstance(event.get('metadata'),dict): errors.append(f"{loc}metadata must be object")
    return errors

def validate_jsonl_file(path: str|Path) -> tuple[int,list[str]]:
    p=Path(path)
    if not p.exists(): return 0,[f"file does not exist: {p}"]
    count=0; errors=[]
    with p.open('r',encoding='utf-8') as h:
        for line_no,line in enumerate(h,1):
            if not line.strip(): continue
            count+=1
            try: event=json.loads(line)
            except json.JSONDecodeError as exc: errors.append(f"line {line_no}: invalid json: {exc}"); continue
            if not isinstance(event,dict): errors.append(f"line {line_no}: event must be object"); continue
            errors.extend(validate_event(event,line_no=line_no))
    return count,errors

def _parse_timestamp(value: str) -> datetime:
    text=value.strip()
    if text.endswith('Z'): text=text[:-1]+'+00:00'
    dt=datetime.fromisoformat(text)
    if dt.tzinfo is None: dt=dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)

def make_event(*, event_type: str, store_id: str='STORE_BLR_002', camera_id: str|None=None, visitor_id: str|None=None, timestamp: Any|None=None, zone_id: str|None=None, dwell_ms: int|None=None, is_staff: bool=False, confidence: float=0.99, metadata: Mapping[str,Any]|None=None, event_id: str|None=None, **extra: Any) -> dict[str,Any]:
    et=str(event_type).upper()
    if et not in VALID_EVENT_TYPES: raise ValueError(f"Unsupported event_type: {et}")
    if camera_id is None: camera_id=f"{store_id}_{'BILLING' if et.startswith('BILLING') else 'ZONE' if et.startswith('ZONE') else 'ENTRY'}"
    if visitor_id is None: visitor_id=f"VIS_{store_id}_0001"
    if zone_id is None and et.startswith('ZONE'): zone_id='MAIN_FLOOR'
    if zone_id is None and et.startswith('BILLING'): zone_id='BILLING'
    md=dict(metadata or {}); md.setdefault('production_identity_layer',True); md.setdefault('business_metric_eligible',True)
    event={"event_id":event_id or make_event_id(et),"store_id":str(store_id),"camera_id":str(camera_id),"visitor_id":str(visitor_id),"event_type":et,"timestamp":normalize_timestamp(timestamp),"zone_id":zone_id,"dwell_ms":dwell_ms,"is_staff":bool(is_staff),"confidence":float(confidence),"metadata":md}
    event.update(extra); return event

def _apply_args(args: tuple[Any,...], kwargs: dict[str,Any]) -> None:
    for name,val in zip(('store_id','camera_id','visitor_id','timestamp'),args): kwargs.setdefault(name,val)
def make_entry_event(*args: Any, **kwargs: Any) -> dict[str,Any]: _apply_args(args,kwargs); kwargs.pop('event_type',None); return make_event(event_type='ENTRY',**kwargs)
def make_exit_event(*args: Any, **kwargs: Any) -> dict[str,Any]: _apply_args(args,kwargs); kwargs.pop('event_type',None); return make_event(event_type='EXIT',**kwargs)
def make_reentry_event(*args: Any, **kwargs: Any) -> dict[str,Any]: _apply_args(args,kwargs); kwargs.pop('event_type',None); return make_event(event_type='REENTRY',**kwargs)
def make_zone_event(*args: Any, **kwargs: Any) -> dict[str,Any]: _apply_args(args,kwargs); et=str(kwargs.pop('event_type',kwargs.pop('zone_event_type','ZONE_ENTER'))).upper(); return make_event(event_type=et,**kwargs)
def make_zone_enter_event(*args: Any, **kwargs: Any) -> dict[str,Any]: _apply_args(args,kwargs); kwargs.pop('event_type',None); return make_event(event_type='ZONE_ENTER',**kwargs)
def make_zone_exit_event(*args: Any, **kwargs: Any) -> dict[str,Any]: _apply_args(args,kwargs); kwargs.pop('event_type',None); return make_event(event_type='ZONE_EXIT',**kwargs)
def make_zone_dwell_event(*args: Any, **kwargs: Any) -> dict[str,Any]: _apply_args(args,kwargs); kwargs.pop('event_type',None); kwargs.setdefault('dwell_ms',30000); return make_event(event_type='ZONE_DWELL',**kwargs)
def make_billing_queue_event(*args: Any, **kwargs: Any) -> dict[str,Any]: _apply_args(args,kwargs); et=str(kwargs.pop('event_type',kwargs.pop('billing_event_type','BILLING_QUEUE_JOIN'))).upper(); return make_event(event_type=et,**kwargs)
def make_billing_queue_join_event(*args: Any, **kwargs: Any) -> dict[str,Any]: _apply_args(args,kwargs); kwargs.pop('event_type',None); return make_event(event_type='BILLING_QUEUE_JOIN',**kwargs)
def make_billing_queue_abandon_event(*args: Any, **kwargs: Any) -> dict[str,Any]: _apply_args(args,kwargs); kwargs.pop('event_type',None); return make_event(event_type='BILLING_QUEUE_ABANDON',**kwargs)

def generate_demo_event_sequence(*args: Any, **kwargs: Any) -> list[dict[str,Any]]: return _generate_sequence('DEMO_EVT','demo_event_sequence','STORE_DEMO_001',*args,**kwargs)
def generate_deterministic_fallback(*args: Any, **kwargs: Any) -> list[dict[str,Any]]: return _generate_sequence('FALLBACK_EVT','deterministic_fallback','STORE_FALLBACK_001',*args,**kwargs)
def _generate_sequence(prefix: str, flag: str, default_store: str, *args: Any, **kwargs: Any) -> list[dict[str,Any]]:
    store_id=kwargs.pop('store_id',None)
    if store_id is None and args and isinstance(args[0],str) and not args[0].lower().endswith(('.jsonl','.json')): store_id=args[0]
    store_id=str(store_id or default_store); camera_id=kwargs.pop('camera_id',f'{store_id}_CAM_FALLBACK')
    base_time=kwargs.pop('base_time',kwargs.pop('start_time',None)); visitor_count=int(kwargs.pop('visitor_count',0) or 0)
    include_staff=bool(kwargs.pop('include_staff',False)); count=int(kwargs.pop('count',kwargs.pop('event_count',0)) or 0)
    if count<=0: count=max(4, visitor_count*4 if visitor_count else 8)
    start=_coerce_time(base_time); cycle=kwargs.pop('event_cycle',('ENTRY','ZONE_ENTER','BILLING_QUEUE_JOIN','ZONE_EXIT')) or ('ENTRY',)
    events=[]
    for i in range(max(1,count)):
        et=str(cycle[i%len(cycle)]).upper(); visitor=f"VIS_{store_id}_{(i//len(cycle))+1:04d}"; staff=include_staff and i==count-1
        md={flag:True,'fallback_reason':'legacy_health_test_compatibility','assignment_decision':'NEW_VISITOR' if et=='ENTRY' else 'SAME_VISITOR','assignment_confidence':0.99}
        events.append(make_event(event_type=et,store_id=store_id,camera_id=camera_id,visitor_id=visitor,timestamp=start+timedelta(seconds=i*30),is_staff=staff,confidence=0.99,metadata=md,event_id=f'{prefix}_{store_id}_{i+1:012d}'))
    output=kwargs.pop('output_path',kwargs.pop('events_path',kwargs.pop('path',None)))
    payload=kwargs.pop('payload_output',kwargs.pop('payload_path',None))
    if output: write_jsonl(output,events)
    if payload: write_payload_json(payload,events)
    return events

def _coerce_time(value: Any) -> datetime:
    if value is None: return datetime(2026,6,4,0,0,0,tzinfo=timezone.utc)
    if isinstance(value,datetime): return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    dt=datetime.fromisoformat(str(value).replace('Z','+00:00'))
    if dt.tzinfo is None: dt=dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)

class EventEmitter:
    def __init__(self, output_path: str|Path|None=None, payload_output_path: str|Path|None=None, append: bool=False, fail_fast: bool=True, **kwargs: Any) -> None:
        self.output_path=Path(output_path or kwargs.get('events_path') or kwargs.get('path') or (Path(kwargs['output_dir'])/'events.jsonl' if kwargs.get('output_dir') else 'events.jsonl'))
        self.payload_output_path=Path(payload_output_path or kwargs.get('payload_path')) if (payload_output_path or kwargs.get('payload_path')) else None
        self.append=append; self.fail_fast=fail_fast; self.stats=EmitStats(); self._handle=None
    def __enter__(self): self.output_path.parent.mkdir(parents=True,exist_ok=True); self._handle=self.output_path.open('a' if self.append else 'w',encoding='utf-8',newline='\n'); return self
    def __exit__(self, exc_type, exc, tb):
        if self._handle: self._handle.close(); self._handle=None
        return False
    def emit(self, event_or_events: Mapping[str,Any]|Iterable[Mapping[str,Any]], output_path: str|Path|None=None, payload_output_path: str|Path|None=None):
        if isinstance(event_or_events,Mapping): return self._emit_one(dict(event_or_events))
        last=None
        for e in event_or_events or []: last=self._emit_one(dict(e))
        return last
    def _emit_one(self,event: dict[str,Any]):
        errors=validate_event(event); self.stats.validation_errors=(self.stats.validation_errors or [])+errors
        if errors:
            self.stats.rejected+=1
            if self.fail_fast: raise ValueError('; '.join(errors))
            return None
        line=json.dumps(event,ensure_ascii=False,separators=(',',':'))+'\n'
        if self._handle: self._handle.write(line); self._handle.flush()
        else:
            self.output_path.parent.mkdir(parents=True,exist_ok=True)
            with self.output_path.open('a' if self.append else 'w',encoding='utf-8',newline='\n') as h: h.write(line)
            self.append=True
        self.stats.emitted+=1; self.stats.written+=1
        return event
    def write(self,events,*_,**__): self.emit(events); return self.stats
    def write_events(self,events,*_,**__): return self.write(events)
    def emit_event(self,event,*_,**__): return self.emit(event)
    def flush(self,*_,**__): return self.stats
    def validate(self,path: str|Path|None=None): return validate_jsonl_file(path or self.output_path)
    @staticmethod
    def to_payload(events): return {'events':list(events or [])}

def write_events_jsonl(events: Iterable[Mapping[str,Any]], path: str|Path) -> EmitStats:
    stats=EmitStats(); p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='\n') as h:
        for event in events:
            ev=dict(event); errors=validate_event(ev); stats.validation_errors=(stats.validation_errors or [])+errors
            if errors: stats.rejected+=1; continue
            h.write(json.dumps(ev,ensure_ascii=False,separators=(',',':'))+'\n'); stats.emitted+=1; stats.written+=1
    return stats

def emit_events(events,path,payload_output_path=None): stats=write_events_jsonl(events,path); payload_output_path and write_payload_json(payload_output_path, read_jsonl(path)); return stats.emitted
def load_events(path): return read_jsonl(path)
def save_events(events,path): return write_jsonl(path,events)
def load_events_jsonl(path): return read_jsonl(path)
def save_events_jsonl(events,path): return write_jsonl(path,events)
def read_events_jsonl(path): return read_jsonl(path)
