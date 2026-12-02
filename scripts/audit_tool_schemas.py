#!/usr/bin/env python3
"""Read only public tool specifications; never mine task answer labels."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

OUTPUT_FIELDS=('returns','return','output','outputs','response','responses','return_type','response_schema','output_schema')


def documents(path: Path):
    text=path.read_text(encoding='utf-8')
    try:
        value=json.loads(text)
        return value if isinstance(value,list) else [value]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def summarize(pool: dict) -> dict:
    fields=Counter();with_output=0;with_input=0;input_fields=0;templates=0;typed_output=0
    for tool in pool.values():
        fields.update(tool.keys())
        with_output += any(tool.get(k) for k in OUTPUT_FIELDS)
        input_fields += any(k in tool for k in ('parameters','required_parameters','optional_parameters'))
        templates += bool(tool.get('template_response'))
        typed_output += any(isinstance(tool.get(k),dict) and ('type' in tool[k] or 'properties' in tool[k]) for k in OUTPUT_FIELDS)
        with_input += bool(tool.get('parameters') or tool.get('required_parameters') or tool.get('optional_parameters'))
    return {'unique_tools':len(pool),'tools_with_input_fields':input_fields,'tools_with_nonempty_input_declaration':with_input,
            'tools_with_template_response':templates,'tools_with_output_schema_type_or_properties':typed_output,
            'tools_with_recognized_output_field':with_output,'top_level_field_counts':dict(fields),
            'limitation':'Recognized output fields indicate documentation presence only, not validated output type or executable dataflow.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parents[1]
    parser.add_argument('--bfcl-docs',type=Path,default=root.parent/'Agent/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data/multi_turn_func_doc')
    parser.add_argument('--toolbench',type=Path,default=root.parent/'ToolBench/data/test_instruction')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();pool={};files={}
    for path in sorted(args.bfcl_docs.glob('*.json')):
        if path.name=='tool.json':continue
        files[str(path.resolve())]=hashlib.sha256(path.read_bytes()).hexdigest()
        for tool in documents(path):
            if isinstance(tool,dict) and tool.get('name'):
                pool[f'{path.stem}::{tool["name"]}']=tool
    if not pool:raise ValueError('No BFCL public function docs found')
    result={'at':datetime.now().astimezone().isoformat(),'bfcl_public_function_docs':summarize(pool)}
    pools={}
    for split in ('G1','G2','G3'):
        path=args.toolbench/f'{split}_instruction.json'
        if not path.is_file():continue
        files[str(path.resolve())]=hashlib.sha256(path.read_bytes()).hexdigest()
        for entry in documents(path):
            for tool in entry.get('api_list',[]):
                key=f'{tool.get("tool_name")}::{tool.get("api_name")}'
                pools[key]=tool
    result['toolbench_public_api_list']=summarize(pools)
    result['input_sha256']=files
    result['scope']='Schema coverage audit only: api_list/function-doc fields; no relevant APIs, ground_truth or possible_answer used for graph construction.'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise ValueError('Refusing to overwrite audit')
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='input_sha256'},indent=2))


if __name__=='__main__':main()
