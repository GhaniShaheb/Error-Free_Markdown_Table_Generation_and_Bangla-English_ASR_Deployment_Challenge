"""Recompute all archived scores on CPU. Read-only with respect to experiment files."""
from pathlib import Path
import argparse
import hashlib
import json
import math
import pandas as pd
from table_repair import correct_table
from evaluation.evaluate_tables import evaluate_pair, parse_table, is_delimiter_row
from LLM_comparison_v1 import run_llms as v1
from LLM_comparison_v2 import run_llms_v2 as v2

ROOT = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def close(x,y):
    return math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-10)


def main(source):
    data = pd.read_csv(source,keep_default_na=False)
    split = pd.read_csv(ROOT/'outputs/split_assignments.csv').set_index('row_id')
    corrected = pd.read_csv(ROOT/'corrected_tables.csv',keep_default_na=False).set_index('row_id')
    check(list(data.index)==list(split.index)==list(corrected.index),'Row IDs')
    check(split.groupby('group_id').split.nunique().max()==1,'Group leakage')
    check(split.groupby('raw_sha256').split.nunique().max()==1,'Input leakage')
    for i,x in data.raw_response.items():
        check(hashlib.sha256(x.encode()).hexdigest()[:12]==split.at[i,'raw_sha256'],'Source mismatch')
        check(correct_table(x)==corrected.at[i,'predicted_response'],f'B3 row {i}')
    print('Reproduced',len(data),'rule-based predictions')
    for run,mode in [(v1,'pilot'),(v2,'pilot'),(v1,'final')]:
        folder=Path(run.__file__).parent/mode
        rows=run.inputs(ROOT,source,mode)
        preds=pd.read_csv(folder/'predictions.csv',keep_default_na=False).set_index('row_id')
        scores=pd.read_csv(folder/'scores.csv').set_index(['row_id','method'])
        summary=pd.read_csv(folder/'summary.csv').set_index('method')
        check(list(rows)==list(preds.index),'Wrong rows')
        check(len(scores)==4*len(rows) and scores.index.is_unique,'Score rows')
        print(folder.relative_to(ROOT))
        for method in ('raw','B3','qwen','mistral'):
            metrics=[]
            times=[]
            flags=dict(ragged=0,ignored_prose=0,no_separator=0,hit_limit=0)
            for i,x in rows.items():
                pred=preds.at[i,method]
                if method in run.MODELS:
                    item=json.loads((folder/f'{method}_{i}.json').read_text(encoding='utf8'))
                    check(item['row_id']==i and item['model']==run.MODELS[method]
                          and item['key']==run.key(method,x) and item['prediction']==pred,f'{method} row {i}')
                    times.append(item['seconds'])
                    flags['hit_limit']+=int(item['hit_limit'])
                else:
                    check(pred==(x if method=='raw' else correct_table(x)),f'{method} row {i}')
                table=parse_table(pred)
                flags['ragged']+=int(len(set(map(len,table.rows)))>1)
                flags['ignored_prose']+=int(table.ignored_lines>0)
                lines=[l.strip() for l in pred.splitlines() if '|' in l]
                flags['no_separator']+=int(len(lines)<2 or not is_delimiter_row(lines[1]))
                z=evaluate_pair(pred,data.at[i,'response'])
                for k,col in [('score','score'),('score_sum','total'),('cells_compared','cells'),
                              ('extra_cells','extra'),('missing_cells','missing')]:
                    check(close(z[k],scores.at[(i,method),col]),f'{method} {i} {col}')
                metrics.append(z)
            n=sum(z['cells_compared'] for z in metrics)
            total=sum(z['score_sum'] for z in metrics)
            avg=sum(z['score'] for z in metrics)/len(metrics)
            for col,val in dict(rows=len(metrics),cells=n,total=total,cell_weighted=total/n,record_mean=avg).items():
                check(close(val,summary.at[method,col]),f'{method} {col}')
            print(method,round(total/n,6),round(avg,6),flags,'seconds',round(sum(times),2))
    print('All checks passed.')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--csv',required=True)
    main(cli.parse_args().csv)
