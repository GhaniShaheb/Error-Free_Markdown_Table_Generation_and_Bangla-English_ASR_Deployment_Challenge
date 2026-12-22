"""Reproduce development-only comparisons from the frozen split."""
import argparse, csv, hashlib, json
from pathlib import Path
from table_repair import repair_with_audit, RepairConfig, correct_table
from evaluation.evaluate_tables import evaluate_pair

def run(path):
    out = Path("outputs/tierB_dev")
    out.mkdir(parents=True,exist_ok=True)
    with open("outputs/split_assignments.csv") as f:
        ids = {int(x["row_id"]):x["raw_sha256"] for x in csv.DictReader(f) if x["split"]=="dev"}
    assert len(ids)==81
    with open(path,encoding="utf-8-sig",newline="") as f:
        dev = {i:x for i,x in enumerate(csv.DictReader(f)) if i in ids}
    assert dev.keys()==ids.keys()
    for i,x in dev.items():
        if hashlib.sha256(x["raw_response"].encode()).hexdigest()[:12]!=ids[i]:
            raise ValueError(f"Split mismatch at {i}")
    configs = dict(TierA=RepairConfig(promote_header=False,consolidate_header=False,merge_columns=False),
                   B1=RepairConfig(consolidate_header=False,merge_columns=False),
                   B2=RepairConfig(merge_columns=False), B3=RepairConfig(),
                   B4=RepairConfig(collapse_rows=True))
    report=[]
    with (out/'predictions.csv').open('w',newline='',encoding='utf8') as f, (out/'audit.jsonl').open('w',encoding='utf8') as log:
        writer=csv.writer(f)
        writer.writerow(['row_id','predicted_response'])
        for i,x in dev.items():
            raw=x['raw_response']
            results={name:repair_with_audit(raw,cfg) for name,cfg in configs.items()}
            assert all(r.status=='ok' for r in results.values())
            final=results['B3']
            assert correct_table(raw)==final.markdown
            writer.writerow([i,final.markdown])
            print(json.dumps(dict(row_id=i,events=final.audit),ensure_ascii=False),file=log)
            for name,pred in [('raw',raw)]+[(k,v.markdown) for k,v in results.items()]:
                z=evaluate_pair(pred,x['response'])
                report.append(dict(row_id=i,stage=name,score=z['score'],total=z['score_sum'],cells=z['cells_compared']))
    with (out/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(report[0]))
        w.writeheader()
        w.writerows(report)
    print("Stage  Cell-weighted  Record-mean  Improved  Worse (vs raw)")
    for name in ['raw',*configs]:
        data=[r for r in report if r['stage']==name]
        scores=[r['score'] for r in data]
        if name=='raw': base=scores
        print(name,round(sum(r['total'] for r in data)/sum(r['cells'] for r in data),6),round(sum(scores)/len(scores),6),sum(a>b for a,b in zip(scores,base)),sum(a<b for a,b in zip(scores,base)))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--csv',required=True)
    run(parser.parse_args().csv)
