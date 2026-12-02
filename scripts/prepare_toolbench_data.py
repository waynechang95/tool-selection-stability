#!/usr/bin/env python3
"""Conservative, non-destructive ToolBench retrieval normalization and overlap audit."""
from __future__ import annotations
import argparse,csv,hashlib,json,re,shutil,subprocess,sys,unicodedata,zipfile
from collections import Counter,defaultdict
from datetime import datetime
from pathlib import Path
csv.field_size_limit(sys.maxsize)

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def norm(text):return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())
def template(text):return re.sub(r'\b\d+(?:\.\d+)?\b','<number>',norm(text))
def rows(path,columns,header=False):
    with path.open(encoding='utf-8',newline='') as f:
        reader=csv.reader(f,delimiter='\t')
        if header:
            first=next(reader)
            if first[0]!='docid':raise ValueError(f'Unexpected header: {path}')
        for line,row in enumerate(reader,2 if header else 1):
            if len(row)!=columns:raise ValueError(f'{path}:{line}: expected {columns} fields')
            yield row

def unique_pairs(path):
    data={};counts=Counter()
    for key,value in rows(path,2):
        if key in data and data[key]!=value:raise ValueError(f'Conflicting query {key} in {path}')
        data[key]=value;counts[key]+=1
    return data,counts

def write(path,data):
    with path.open('w',encoding='utf-8') as f:
        for row in data:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')

def prepare(source,out):
    out.mkdir(parents=True,exist_ok=False)
    paths=[source/'data/retrieval/G1'/name for name in ('corpus.tsv','train.query.txt','test.query.txt','qrels.train.tsv','qrels.test.tsv')]
    paths+=[source/'data/retrieval_reconstructed/corpus.tsv']
    paths += [source/f'data/retrieval_reconstructed/{g}/{name}' for g in ('G2','G3') for name in ('test.query.txt','qrels.test.tsv')]
    paths += [source/f'data/test_instruction/{g}_instruction.json' for g in ('G1','G2','G3')]
    paths += [source/'toolbench/retrieval/build_g2g3_retrieval.py',source/'toolbench/retrieval/BM25_BASELINE.md']
    hashes={str(p.resolve()):digest(p) for p in paths}
    # Historical 500 questions are development, including any text-equivalent query.
    historical={norm(r['query']) for g in ('G1','G2','G3') for r in json.loads((source/f'data/test_instruction/{g}_instruction.json').read_text())}
    specs=[('g1_local_archive',source/'data/retrieval/G1/corpus.tsv',[('train',source/'data/retrieval/G1'),('test',source/'data/retrieval/G1')]),
           ('g23_reconstructed',source/'data/retrieval_reconstructed/corpus.tsv',[(g,source/f'data/retrieval_reconstructed/{g}') for g in ('G2','G3')])]
    all_queries={};query_counts={}
    for cid,_,splits in specs:
        for split,folder in splits:
            qpath=folder/('train.query.txt' if split=='train' else 'test.query.txt')
            all_queries[cid,split],query_counts[cid,split]=unique_pairs(qpath)
    protected_texts=set(historical)
    protected_ids=set()
    for (cid,split),qs in all_queries.items():
        if split!='train':protected_texts.update(norm(q) for q in qs.values())
        if cid=='g1_local_archive' and split=='test':protected_ids.update(qs)
    protected_templates={template(q) for q in protected_texts}
    tools=[];queries=[];qrels=[];mapping=[];excluded=[];stats={};ambiguous=[]
    for cid,cpath,splits in specs:
        corpus={};occ=Counter();names=defaultdict(list)
        for docid,raw in rows(cpath,2,True):
            if docid in corpus and corpus[docid]!=raw:raise ValueError(f'Conflicting docid {cid}:{docid}')
            corpus[docid]=raw;occ[docid]+=1
        for docid,raw in sorted(corpus.items()):
            d=json.loads(raw);tid=cid+':'+docid
            identity=tuple(d.get(k,'') for k in ('category_name','tool_name','api_name'))
            names[identity].append(docid)
            # Preserve separate docids and full structured specifications; no name-based merge.
            document='\n'.join([str(d.get('tool_name',''))+'::'+str(d.get('api_name','')),str(d.get('api_description','')),
                  'required_parameters: '+json.dumps(d.get('required_parameters',[]),ensure_ascii=False,sort_keys=True),
                  'optional_parameters: '+json.dumps(d.get('optional_parameters',[]),ensure_ascii=False,sort_keys=True)])
            document=unicodedata.normalize('NFKC',' '.join(document.split()))
            tools.append(dict(corpus_id=cid,tool_id=tid,original_docid=docid,name=identity[1]+'::'+identity[2],document=document,raw_schema=d,schema_version='local-source-preserved-v1'))
            mapping.append(dict(corpus_id=cid,original_docid=docid,tool_id=tid,source_occurrences=occ[docid]))
        ambiguous.extend(dict(corpus_id=cid,identity=list(k),docids=v) for k,v in names.items() if len(v)>1)
        stats[cid]={'source_rows':sum(occ.values()),'unique_documents':len(corpus),'duplicate_rows_removed':sum(occ.values())-len(corpus),'splits':{}}
        for split,folder in splits:
            qs=all_queries[cid,split];counts=query_counts[cid,split];kept=set();reasons=Counter()
            for qid,text in sorted(qs.items()):
                why=[]
                if split=='train':
                    if qid in protected_ids:why.append('qid_overlap_g1_test')
                    if norm(text) in protected_texts:why.append('normalized_text_overlap_evaluation_or_historical')
                    if template(text) in protected_templates:why.append('numeric_template_overlap_requires_review')
                row=dict(corpus_id=cid,query_id=qid,source_split=split,query_text=text,
                         task_family=None,family_status='not_yet_adjudicated',
                         split='train_candidate' if split=='train' else 'development_evaluation',
                         previously_explored=norm(text) in historical)
                if why:
                    excluded.append(dict(row,reasons=why));reasons.update(why)
                else:queries.append(row);kept.add(qid)
            rels={};n=0
            for qid,placeholder,docid,value in rows(folder/('qrels.train.tsv' if split=='train' else 'qrels.test.tsv'),4):
                n+=1;rel=int(value)
                if qid not in qs or docid not in corpus or rel<0:raise ValueError(f'Invalid qrel {cid}/{split}/{qid}/{docid}')
                key=(qid,docid)
                if key in rels and rels[key]!=rel:raise ValueError(f'Conflicting relevance {key}')
                rels[key]=rel
            positive={qid for (qid,_),v in rels.items() if v>0}
            for (qid,docid),rel in sorted(rels.items()):
                if qid in kept:qrels.append(dict(corpus_id=cid,query_id=qid,tool_id=cid+':'+docid,relevance=rel,source_split=split))
            stats[cid]['splits'][split]={'query_rows':sum(counts.values()),'unique_queries':len(qs),'duplicate_query_rows_removed':sum(counts.values())-len(qs),'retained_queries':len(kept),'quarantined_queries':len(qs)-len(kept),'quarantine_reason_counts':dict(reasons),'qrel_rows':n,'unique_qrels':len(rels),'duplicate_qrels_removed':n-len(rels),'retained_qrels':sum(k[0] in kept for k in rels),'queries_without_positive_labels':sorted(kept-positive),'historically_explored_retained':sum(norm(qs[k]) in historical for k in kept)}
            if kept-positive:raise ValueError('Unlabeled retained queries require explicit exclusion review')
    artifacts={'tools.jsonl':tools,'queries.jsonl':queries,'qrels.jsonl':qrels,'id_mapping.jsonl':mapping,'quarantined_queries.jsonl':excluded,'ambiguous_tool_names.jsonl':ambiguous}
    for name,data in artifacts.items():write(out/name,data)
    archive=source/'data.zip';archive_check={}
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            for p in paths[:5]:
                member=str(p.relative_to(source));h=hashlib.sha256()
                with z.open(member) as f:
                    for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
                archive_check[member]={'sha256':h.hexdigest(),'matches_local':h.hexdigest()==hashes[str(p.resolve())]}
        archive_check['archive_sha256']=digest(archive)
    # Verify raw inputs were not modified during normalization.
    assert all(digest(Path(p))==v for p,v in hashes.items())
    train={norm(r['query_text']) for r in queries if r['source_split']=='train'}
    assert not train & protected_texts
    commit=subprocess.run(['git','-C',str(source),'rev-parse','HEAD'],capture_output=True,text=True)
    manifest={'created_at':datetime.now().astimezone().isoformat(),'status':'cleaned_pending_source_and_family_review','stats':stats,'source_sha256':hashes,'script_sha256':digest(Path(__file__)),'toolbench_checkout_commit':commit.stdout.strip() if commit.returncode==0 else None,'archive_verification':archive_check,'source_url':None,'release':None,'provenance_note':'G1 archive bytes checked locally; original download URL/release unknown. G2/G3 custom reconstruction, not official release splits. Checkout commit does not prove dataset version.','split_note':'No fresh holdout or dev split claimed. Numeric-template matching is a conservative quarantine heuristic, not complete near-duplicate/family detection.','outputs_sha256':{k:digest(out/k) for k in artifacts},'checks':{'raw_sources_unchanged':True,'retained_train_has_no_normalized_text_overlap':True,'qrels_resolve':True}}
    (out/'dataset_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    shutil.copyfile(__file__,out/'prepare_toolbench_data.snapshot.py')
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,default=Path('../ToolBench'));p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    result=prepare(args.source.resolve(),args.output)
    print(json.dumps(result['stats'],indent=2))
