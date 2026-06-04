from __future__ import annotations
import argparse,json
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from typing import Any
from pipeline.emit import read_jsonl,validate_jsonl_file,write_jsonl,write_payload_json
def parse_ts(v:str)->datetime:
    dt=datetime.fromisoformat(v.replace('Z','+00:00')); return (dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt).astimezone(timezone.utc)
def enrich(events:list[dict[str,Any]],*,group_window_seconds:float=3.0):
    enriched=[dict(e) for e in events]; clusters=_clusters(enriched,group_window_seconds); by_event={eid:c for c in clusters for eid in c['event_ids']}
    for e in enriched:
        m=dict(e.get('metadata') or {}); 
        if e.get('event_id') in by_event: m['group_entry']={k:v for k,v in by_event[e['event_id']].items() if k!='event_ids'}
        m.setdefault('enrichment_version','production_safe_v1'); e['metadata']=m
    report={'total_events':len(enriched),'event_type_counts':dict(Counter(e.get('event_type') for e in enriched)),'staff_events':sum(1 for e in enriched if e.get('is_staff') is True),'group_entry_cluster_count':len(clusters),'group_entry_event_count':sum(len(c['event_ids']) for c in clusters),'note':'Evidence-based only; no labels fabricated.'}
    return enriched,report
def _clusters(events,window):
    entries=sorted([e for e in events if e.get('event_type')=='ENTRY'],key=lambda e:(e.get('store_id'),parse_ts(e['timestamp']),e.get('visitor_id'))); out=[]; i=0
    while i<len(entries):
        first=entries[i]; start=parse_ts(first['timestamp']); store=first.get('store_id'); cluster=[first]; j=i+1
        while j<len(entries) and entries[j].get('store_id')==store and (parse_ts(entries[j]['timestamp'])-start).total_seconds()<=window: cluster.append(entries[j]); j+=1
        visitors=sorted({str(e.get('visitor_id')) for e in cluster})
        if len(visitors)>=2:
            conf='HIGH' if len(visitors)<=6 else 'MEDIUM' if len(visitors)<=10 else 'LOW_LARGE_BURST_REVIEW'; out.append({'cluster_id':f'GROUP_{store}_{len(out)+1:04d}','store_id':store,'start_timestamp':first['timestamp'],'window_seconds':window,'group_size_estimate':len(visitors),'confidence':conf,'visitor_ids':visitors,'event_ids':[e.get('event_id') for e in cluster]})
        i=max(j,i+1)
    return out
def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); p.add_argument('--output',required=True); p.add_argument('--payload-output',required=True); p.add_argument('--report-output',default='data/output/enrichment_report.json'); p.add_argument('--group-window-seconds',type=float,default=3.0); a=p.parse_args()
    enriched,report=enrich(read_jsonl(a.input),group_window_seconds=a.group_window_seconds); write_jsonl(a.output,enriched); write_payload_json(a.payload_output,enriched); Path(a.report_output).parent.mkdir(parents=True,exist_ok=True); Path(a.report_output).write_text(json.dumps(report,indent=2),encoding='utf-8'); c,e=validate_jsonl_file(a.output); print(json.dumps({'count':c,'errors':e[:20],**report},indent=2));
    if e: raise SystemExit(2)
if __name__=='__main__': main()
