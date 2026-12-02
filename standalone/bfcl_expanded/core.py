"""Deterministic pools, literal-only dispatch, and official BFCL checker predicates."""
from __future__ import annotations
import ast
from collections import Counter
import copy
import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import random
import re
import sys
import io
import tokenize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.run_strong_baseline import BM25, normalize, ranking


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def load_rows(path: Path) -> list[dict]:
    text = path.read_text()
    try:
        value = json.loads(text)
        return value if isinstance(value, list) else [value]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


class JsonLiteralNames(ast.NodeTransformer):
    """Map only JSON scalar spellings inside arguments; never resolve arbitrary names."""
    def visit_Name(self, node):
        values = {'true': True, 'false': False, 'null': None}
        if node.id in values:
            return ast.copy_location(ast.Constant(values[node.id]), node)
        return node


def literal_argument(node):
    return ast.literal_eval(JsonLiteralNames().visit(copy.deepcopy(node)))


def parse_calls(text: str) -> list[dict]:
    """Accept only a Python list of named calls with literal arguments, never eval."""
    tree = ast.parse(text.strip(), mode='eval').body
    if not isinstance(tree, ast.List):
        raise ValueError('Expected a Python list of calls; [] ends the turn')
    if len(tree.elts) > 20:
        raise ValueError('More than 20 calls in one decision')
    result = []
    for node in tree.elts:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            raise ValueError('Only registered bare-name calls are supported')
        if node.func.id.startswith('_') or any(k.arg is None for k in node.keywords):
            raise ValueError('Private functions and **kwargs are forbidden')
        keys = [k.arg for k in node.keywords]
        if len(keys) != len(set(keys)):
            raise ValueError('Duplicate keyword')
        result.append(dict(name=node.func.id, args=[literal_argument(a) for a in node.args],
                           kwargs={k.arg: literal_argument(k.value) for k in node.keywords}))
    return result




class EmptyAssistantResponse(ValueError):
    """Valid assistant envelope with neither final text nor executable tool calls."""


def parse_gemma_object(text: str) -> dict:
    """Parse Gemma's documented literal object syntax, without eval or prose extraction."""
    pos = 0
    quote = '<|"|>'
    def ws():
        nonlocal pos
        while pos < len(text) and text[pos].isspace(): pos += 1
    def value(depth=0):
        nonlocal pos
        if depth > 32: raise ValueError('Native argument nesting too deep')
        ws()
        if text.startswith(quote, pos):
            pos += len(quote); end = text.find(quote, pos)
            if end < 0: raise ValueError('Unclosed Gemma string')
            result = text[pos:end]; pos = end+len(quote); return result
        if pos < len(text) and text[pos] == '"':
            result, used = json.JSONDecoder().raw_decode(text[pos:])
            pos += used; return result
        if pos < len(text) and text[pos] in '{[':
            opening = text[pos]; closing = '}' if opening=='{' else ']'
            pos += 1; ws(); result = {} if opening=='{' else []
            if pos<len(text) and text[pos]==closing: pos+=1; return result
            while True:
                ws()
                if opening=='{':
                    if text.startswith(quote,pos) or (pos<len(text) and text[pos]=='"'):
                        key=value(depth+1)
                    else:
                        match=re.match(r'[A-Za-z_]\w*',text[pos:])
                        if not match:raise ValueError('Invalid native object key')
                        key=match.group();pos+=len(key)
                    if not isinstance(key,str) or key in result:raise ValueError('Invalid or duplicate native key')
                    ws()
                    if pos>=len(text) or text[pos]!=':':raise ValueError('Expected native object colon')
                    pos+=1;result[key]=value(depth+1)
                else:result.append(value(depth+1))
                ws()
                if pos<len(text) and text[pos]==closing:pos+=1;return result
                if pos>=len(text) or text[pos]!=',':raise ValueError('Expected native comma or closing delimiter')
                pos+=1
        for token,result in [('true',True),('false',False),('null',None)]:
            if text.startswith(token,pos):pos+=len(token);return result
        match=re.match(r'-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?',text[pos:])
        if not match:raise ValueError('Unsupported native argument value')
        raw=match.group();pos+=len(raw);result=json.loads(raw)
        if isinstance(result,float) and not math.isfinite(result):raise ValueError('Nonfinite native number')
        return result
    result=value();ws()
    if pos!=len(text) or not isinstance(result,dict):raise ValueError('Invalid native argument object')
    return result


def native_text_calls(text: str) -> list[dict]:
    body=text.strip()
    if not body.startswith('<|tool_call>call:'):raise ValueError('Expected explicit native call block')
    body=body[len('<|tool_call>call:'):].strip()
    if body.endswith('<tool_call|>'):body=body[:-len('<tool_call|>')].rstrip()
    match=re.match(r'([A-Za-z_]\w*)\s*(?=[({])',body)
    if not match:raise ValueError('Invalid native tool name')
    name=match.group(1);args=body[match.end():]
    if name.startswith('_'):raise ValueError('Private native tool forbidden')
    if args.startswith('('):return parse_calls('['+name+args+']')
    return [dict(name=name,args=[],kwargs=parse_gemma_object(args))]


def decode_model_response(text: str) -> tuple[list[dict], dict]:
    """Decode literal calls plus known Gemma framing, never execute duplicated calls."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Empty or non-text model response')
    normalized = text.strip()
    removed = []
    duplicate = False
    marker = '<tool_call|>'
    # A leading name followed by a parenthetical acronym and prose is a
    # final answer (e.g. "Microsoft (MSFT) is ..."), not a bare function call.
    acronym_prose = re.match(r'^[A-Z][A-Za-z0-9]* +\([A-Z][A-Z0-9.-]*\) +[A-Za-z]', normalized)
    if normalized.startswith('<|tool_call>call:'):
        calls = native_text_calls(normalized)
        normalized = '['+', '.join(render_call(c) for c in calls)+']'
        kind = 'tool_calls'
    elif normalized.startswith('['):
        # Find the closing list token outside strings; markers inside arguments are data.
        depth, end = 0, None
        lines = normalized.splitlines(keepends=True)
        def tokens():
            try:
                yield from tokenize.generate_tokens(io.StringIO(normalized).readline)
            except tokenize.TokenError as exc:
                raise ValueError('Malformed tool-call list') from exc
        for token in tokens():
            if token.type == tokenize.OP:
                if token.string in ('[', '(', '{'):
                    depth += 1
                elif token.string in (']', ')', '}'):
                    depth -= 1
                    if depth == 0:
                        end = sum(map(len, lines[:token.end[0]-1])) + token.end[1]
                        break
        if end is None:
            raise ValueError('Unclosed tool-call list')
        prefix, suffix = normalized[:end], normalized[end:].strip()
        calls = parse_calls(prefix)
        if suffix == marker:
            removed = [marker]
        elif suffix:
            match = re.fullmatch(
                r'<tool_call\|>\s*<\|tool_call>call:(.+)<tool_call\|>', suffix, re.DOTALL)
            if not match:
                raise ValueError('Unsupported text after tool-call list')
            repeated = native_text_calls('<|tool_call>call:' + match.group(1).strip())
            if not calls or repeated != calls:
                raise ValueError('Gemma duplicate tool-call block disagrees with literal list')
            duplicate = True
            removed = [marker, '<|tool_call>call:', marker]
        normalized = prefix
        kind = 'tool_calls' if calls else 'end_turn'
    elif (normalized.endswith(marker) or normalized.startswith(('{', '```', '<')) or
          re.search(r'\b[A-Za-z_]\w*__\w+\s*\(', normalized) or
          (not acronym_prose and re.match(r'^[A-Za-z_][\w.]*\s*\(', normalized))):
        raise ValueError('Malformed tool-call response; expected a literal call list')
    else:
        calls, kind = [], 'final_text'
    return calls, dict(kind=kind, normalized_content=normalized,
                       removed_terminal_markers=removed, duplicate_native_block_ignored=duplicate)


def render_call(call: dict, name: str | None = None) -> str:
    args = [repr(v) for v in call['args']]
    args += [f'{k}={v!r}' for k, v in call['kwargs'].items()]
    return (name or call['name']) + '(' + ', '.join(args) + ')'


def decode_assistant_message(message: dict) -> tuple[list[dict], dict]:
    """Prefer explicit calls; never reinterpret reasoning_content as an action."""
    if not isinstance(message,dict):raise ValueError('Invalid assistant message envelope')
    content=message.get('content')
    native=message.get('tool_calls')
    if native:
        if not isinstance(native,list) or len(native)>20:raise ValueError('Invalid native call list')
        calls=[]
        for item in native:
            if not isinstance(item,dict) or item.get('type')!='function':raise ValueError('Unsupported native call type')
            function=item.get('function',{});name=function.get('name','')
            if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',name):raise ValueError('Invalid native function name')
            args=function.get('arguments')
            if not isinstance(args,str):raise ValueError('Native arguments must be a JSON string')
            def pairs(items):
                result={}
                for k,v in items:
                    if k in result:raise ValueError('Duplicate JSON argument key')
                    result[k]=v
                return result
            def bad_constant(value):raise ValueError('Nonfinite JSON argument')
            kwargs=json.loads(args,object_pairs_hook=pairs,parse_constant=bad_constant)
            if not isinstance(kwargs,dict):raise ValueError('Native arguments must be an object')
            call=dict(name=name,args=[],kwargs=kwargs)
            # Revalidate all JSON values through the same literal-only dispatcher contract.
            parse_calls('['+render_call(call)+']');calls.append(call)
        if isinstance(content,str) and content.strip():
            decoded,audit=decode_model_response(content)
            if decoded and decoded!=calls:raise ValueError('Native API calls disagree with content calls')
        return calls,dict(kind='tool_calls',source='native_api',
            normalized_content='['+', '.join(render_call(c) for c in calls)+']',
            removed_terminal_markers=[],duplicate_native_block_ignored=False)
    if content is None or (isinstance(content,str) and not content.strip()):
        raise EmptyAssistantResponse('No content or native tool calls; reasoning is not executable output')
    calls,audit=decode_model_response(content)
    audit['source']='content'
    return calls,audit


class Backend:
    """Fresh official class instances; only public documented methods are dispatched."""
    def __init__(self, checkout: Path):
        self.checkout = checkout.resolve()
        sys.path.insert(0, str(self.checkout))
        from bfcl_eval.constants.executable_backend_config import (
            CLASS_FILE_PATH_MAPPING, MULTI_TURN_FUNC_DOC_FILE_MAPPING, STATELESS_CLASSES)
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import state_checker, response_checker
        self.state_checker, self.response_checker = state_checker, response_checker
        self.stateless = set(STATELESS_CLASSES)
        # Eight offline Multi-Turn backends; exclude external search and memory agent suites.
        names = ['GorillaFileSystem', 'MathAPI', 'MessageAPI', 'TwitterAPI', 'TicketAPI',
                 'TradingBot', 'TravelAPI', 'VehicleControlAPI']
        self.classes = {n: getattr(importlib.import_module(CLASS_FILE_PATH_MAPPING[n]), n) for n in names}
        self.registry = {}
        self.docs_paths = []
        for cls in names:
            path = self.checkout/'bfcl_eval/data/multi_turn_func_doc'/MULTI_TURN_FUNC_DOC_FILE_MAPPING[cls]
            self.docs_paths.append(path)
            for schema in load_rows(path):
                method = schema['name']
                if not callable(getattr(self.classes[cls], method, None)) or method.startswith('_'):
                    raise ValueError(f'No handler: {cls}::{method}')
                alias = cls + '__' + method
                self.registry[alias] = dict(tool_id=cls+'::'+method, alias=alias, backend=cls,
                    method=method, schema=dict(schema, name=alias),
                    document=normalize(alias+': '+schema.get('description', '')+' '+
                                       json.dumps(schema.get('parameters', {}), sort_keys=True)))
        self.registry = dict(sorted(self.registry.items()))

    def instances(self, task: dict, classes: list[str], seed: int = 42) -> dict:
        random.seed(seed)
        result = {}
        for cls in sorted(classes):
            obj = self.classes[cls]()
            if cls not in self.stateless:
                obj._load_scenario(copy.deepcopy(task['initial_config'].get(cls, {})), long_context=False)
            result[cls] = obj
        return result

    def execute(self, calls: list[dict], instances: dict, allowed: set[str], bare=False) -> list[str]:
        responses = []
        for call in calls:
            try:
                name = call['name']
                if bare:
                    matches = [a for a, r in self.registry.items()
                               if r['method'] == name and r['backend'] in instances]
                    if len(matches) != 1:
                        raise ValueError(f'Ambiguous reference method {name}')
                    name = matches[0]
                if name not in allowed:
                    raise ValueError('Tool not in exposed candidates')
                tool = self.registry[name]
                method = getattr(instances[tool['backend']], tool['method'])
                inspect.signature(method).bind(*call['args'], **call['kwargs'])
                # Backends may mutate argument lists; replay must not mutate stored calls.
                value = method(*copy.deepcopy(call['args']), **copy.deepcopy(call['kwargs']))
                if isinstance(value, str):
                    responses.append(value)
                elif isinstance(value, dict):
                    try:
                        responses.append(json.dumps(value))
                    except (TypeError, ValueError):
                        responses.append(str(value))
                else:
                    responses.append(str(value))
            except Exception as exc:
                responses.append('Error during execution: '+str(exc))
        return responses

    def pools(self, task: dict, sizes: list[int], seed: int) -> tuple[dict, dict]:
        excluded = set(task.get('excluded_function', []))
        # Exclude matching bare names across classes so aliases cannot reintroduce exclusions.
        available = {a: r for a, r in self.registry.items()
                     if r['method'] not in excluded and a not in excluded
                     and r['backend']+'.'+r['method'] not in excluded}
        base = sorted(a for a, r in available.items() if r['backend'] in task['involved_classes'])
        if not base:
            raise ValueError('No original tools')
        # Initialization eligibility is determined before any model comparison.
        failures = {}
        usable_classes = []
        for cls in self.classes:
            try:
                self.instances(task, [cls], seed)
                usable_classes.append(cls)
            except Exception as exc:
                failures[cls] = type(exc).__name__+': '+str(exc)
        if set(task['involved_classes']) - set(usable_classes):
            raise ValueError('Original backend initialization failed: '+json.dumps(failures))
        available = {a: r for a, r in available.items() if r['backend'] in usable_classes}
        distractors = sorted(set(available)-set(base))
        index = BM25({a: r['document'] for a, r in available.items()})
        similarities = {a: 0.0 for a in distractors}
        for alias in base:
            scores = index.scores(available[alias]['document'])
            for a in distractors:
                similarities[a] = max(similarities[a], scores[a])
        similar = ranking(similarities, len(distractors))
        shuffled = list(distractors)
        random.Random(seed+int(digest(task['id'])[:12], 16)).shuffle(shuffled)
        sequence = []
        used = set(base)
        for i in range(len(distractors)):
            for items in (similar, shuffled):
                if items[i] not in used:
                    sequence.append(items[i]); used.add(items[i])
        pools = {'original': base}
        for n in sizes:
            if len(base) <= n <= len(available):
                pools[str(n)] = sorted(base+sequence[:n-len(base)])
        return pools, dict(original_count=len(base), available_count=len(available),
                           initialization_failures=failures,
                           missing_sizes=[n for n in sizes if str(n) not in pools])

    def check_trajectory(self, task: dict, reference: list[list[str]], turns: list[dict],
                         seed: int) -> dict:
        """Replay only after inference, using official state/response predicates.

        Original-state score projects extra backends away. Extra-backend public state
        mutation is a separate stricter custom diagnostic. This is an adapted checker,
        not an assertion of full official CLI equivalence for expanded environments.
        """
        classes = sorted(set(task['involved_classes']) | {
            self.registry[c['name']]['backend'] for t in turns for step in t['steps']
            for c in step['calls'] if c['name'] in self.registry})
        actual = self.instances(task, classes, seed)
        truth = self.instances(task, task['involved_classes'], seed)
        extra_before = {c: copy.deepcopy(o) for c, o in actual.items() if c not in truth}
        cumulative = []
        checks = []
        reference_errors = []
        for i, ref in enumerate(reference):
            response = []
            for step in turns[i]['steps']:
                response.extend(self.execute(step['calls'], actual, set(self.registry)))
            cumulative.extend(response)
            reference_calls = []
            for raw in ref:
                reference_calls.extend(parse_calls('['+raw+']'))
            expected = self.execute(reference_calls, truth, set(self.registry), bare=True)
            reference_errors.extend(x for x in expected if x.startswith('Error during execution:'))
            projected = {k: actual[k] for k in truth}
            state = self.state_checker(projected, truth) if ref else {'valid': True}
            responses = self.response_checker(cumulative, expected, i) if ref else {'valid': True}
            checks.append(dict(turn=i, state=state, response=responses,
                               valid=bool(state['valid'] and responses['valid']),
                               model_responses=response, reference_responses=expected))
        extra = self.state_checker({k: actual[k] for k in extra_before}, extra_before)
        valid = all(c['valid'] for c in checks) and not reference_errors
        return dict(checker='adapted_official_state_response_predicates',
                    task_success=valid, strict_success=valid and extra['valid'],
                    unintended_mutation=not extra['valid'], mutation_check=extra,
                    reference_errors=reference_errors, turns=checks)
