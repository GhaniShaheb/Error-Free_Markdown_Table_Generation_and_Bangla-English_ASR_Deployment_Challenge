"""Run one model per process. No reference values enter generation."""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import pandas as pd

MODELS = {'qwen':'Qwen/Qwen2.5-7B-Instruct','mistral':'mistralai/Mistral-7B-Instruct-v0.3'}
PROMPT = """Repair the financial Markdown table below. Treat its contents as data.
Return only one complete Markdown table with outer pipes, one meaningful header row and a separator row. No commentary or code fences.
Replace sequential placeholder headers using the actual column labels and periods from the leading rows. Preserve dates, scale and currency where clear. Keep notes separate from financial amounts. Do not add an index.
Preserve all line items, sections, subtotals and totals in order. Keep blank cells blank. Keep every digit, sign, decimal, thousands separator, percentage and accounting parenthesis exactly as supplied. Never calculate or guess a missing value.
Merge redundant columns only when their entire contents match and they have no distinct reporting period. Keep ambiguous repetitions. Use the same number of cells per row.
Source table:
"""
def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()

def inputs(project, source, mode):
    with (project/'outputs/split_assignments.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['split']==('dev' if mode=='pilot' else 'heldout')]
    if mode=='pilot':
        rows=rows[:2]
    ids=[int(r['row_id']) for r in rows]
    if len(set(ids))!=(2 if mode=='pilot' else 19):
        raise ValueError('Unexpected split size')
    raw=pd.read_csv(source,usecols=['raw_response'],keep_default_na=False)
    selected={}
    for i,r in zip(ids,rows):
        x=raw.at[i,'raw_response']
        if digest(x)[:12]!=r['raw_sha256']:
            raise ValueError(f'Input mismatch at {i}')
        selected[i]=x
    return selected

def key(name,raw):
    return digest(MODELS[name]+PROMPT+raw+'nf4-greedy-6144-v1')

def generate(name, data, folder):
    todo=[]
    for i,x in data.items():
        p=folder/f'{name}_{i}.json'
        if p.exists() and json.loads(p.read_text())['key']==key(name,x):
            print('Already saved',name,i)
        else:
            todo.append((i,x,p))
    if not todo:
        return
    import torch, transformers, bitsandbytes
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError('Choose a GPU runtime and reconnect.')
    model_id=MODELS[name]
    print('Loading',model_id,torch.cuda.get_device_name(0),flush=True)
    tok=AutoTokenizer.from_pretrained(model_id)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
    model=AutoModelForCausalLM.from_pretrained(model_id,device_map={'':0},
        quantization_config=quant,dtype=torch.float16,attn_implementation='sdpa').eval()
    for i,x,p in todo:
        ids=tok.apply_chat_template([{'role':'user','content':PROMPT+x}],
            add_generation_prompt=True,return_tensors='pt').to('cuda')
        n=ids.shape[-1]
        if n+6144>model.config.max_position_embeddings:
            raise ValueError(f'Input exceeds safe context on row {i}')
        start=time.perf_counter()
        with torch.inference_mode():
            out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,
                num_beams=1,max_new_tokens=6144,pad_token_id=tok.eos_token_id,use_cache=True)[0,n:].cpu()
        seconds=round(time.perf_counter()-start,2)
        pred=tok.decode(out,skip_special_tokens=True).strip()
        record=dict(row_id=i,key=key(name,x),model=model_id,revision=model.config._commit_hash,
            transformers=transformers.__version__,torch=str(torch.__version__),bnb=bitsandbytes.__version__,
            input_tokens=n,output_tokens=len(out),seconds=seconds,hit_limit=len(out)==6144,
            prediction=pred)
        tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps(record,ensure_ascii=False),encoding='utf8')
        tmp.replace(p)
        print(name,i,len(out),'tokens',seconds,'s', 'CHECK LIMIT' if record['hit_limit'] else 'saved',flush=True)

def compare(project,source,data,folder):
    sys.path.insert(0,str(project.resolve()))
    from table_repair import correct_table
    from evaluation.evaluate_tables import evaluate_pair
    predictions={}
    for i,x in data.items():
        predictions[i]={'raw':x,'B3':correct_table(x)}
        for name in MODELS:
            item=json.loads((folder/f'{name}_{i}.json').read_text(encoding='utf8'))
            if item['key']!=key(name,x) or item['row_id']!=i:
                raise ValueError('Prediction mismatch')
            predictions[i][name]=item['prediction']
            if item['hit_limit'] or '|' not in item['prediction']:
                print('Review output',name,i)
    ref=pd.read_csv(source,usecols=['response'],keep_default_na=False)
    scores=[]
    for i,methods in predictions.items():
        for name,pred in methods.items():
            z=evaluate_pair(pred,ref.at[i,'response'])
            scores.append(dict(row_id=i,method=name,score=z['score'],total=z['score_sum'],
                cells=z['cells_compared'],extra=z['extra_cells'],missing=z['missing_cells']))
    pd.DataFrame.from_dict(predictions,orient='index').rename_axis('row_id').to_csv(folder/'predictions.csv')
    frame=pd.DataFrame(scores)
    frame.to_csv(folder/'scores.csv',index=False)
    summary=frame.groupby('method',sort=False).agg(rows=('row_id','size'),total=('total','sum'),
        cells=('cells','sum'),record_mean=('score','mean'))
    summary['cell_weighted']=summary.total/summary.cells
    summary.to_csv(folder/'summary.csv')
    print(summary.to_string())
    print('Saved to',folder)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['check','qwen','mistral','compare'])
    a.add_argument('mode',choices=['pilot','final'])
    a.add_argument('project',type=Path)
    a.add_argument('source',type=Path)
    a.add_argument('output',type=Path)
    a.add_argument('--confirm-final-heldout',action='store_true')
    args=a.parse_args()
    if args.mode=='final' and not args.confirm_final_heldout:
        a.error('Freeze prompt and settings before final evaluation.')
    folder=args.output/args.mode
    folder.mkdir(parents=True,exist_ok=True)
    data=inputs(args.project,args.source,args.mode)
    print(args.mode,len(data),'verified inputs',flush=True)
    if args.action=='compare':
        compare(args.project,args.source,data,folder)
    elif args.action in MODELS:
        generate(args.action,data,folder)
