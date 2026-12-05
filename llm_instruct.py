#!/usr/bin/env python3
"""
llm_instruct -- free-form instruction -> the same structure instruct.parse() gives,
using an LLM (DeepSeek or Qwen, OpenAI-compatible chat API).

The LLM only turns a sentence into a small structure:
    {objects: [...], predicate: collide|near|follow|null, motion: any|moving|static,
     anchor: str|null}
Everything downstream is unchanged: AutoBG grounds objects[0] in whatever scene
the drone sees, the static / dynamic layers answer.  This is why AutoBG came
first: the LLM never has to guess a scene's background words.

If the API is not configured, times out, or returns something invalid, it falls
back to the rule parser (instruct.parse) and says so in `note`.

Setup (pick one; the key never goes into the code):
    export DEEPSEEK_API_KEY=sk-...                       # provider deepseek (default)
    export DASHSCOPE_API_KEY=sk-... HALO_LLM=qwen        # Qwen, international endpoint
    export DASHSCOPE_API_KEY=sk-... HALO_LLM=qwen-cn     # Qwen, mainland endpoint
    (or LLM_API_KEY / LLM_BASE_URL / LLM_MODEL to point anywhere OpenAI-compatible)

Usage:
    python3 llm_instruct.py "are any two vehicles about to hit each other?"
    python3 llm_instruct.py --compare          # rules vs LLM on a fixed sentence set
    python3 llm_instruct.py --compare --csv out.csv
"""
import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instruct   # noqa: E402

PROVIDERS = {
    'deepseek': ('https://api.deepseek.com/chat/completions', 'deepseek-chat',
                 'DEEPSEEK_API_KEY'),
    'qwen': ('https://dashscope-intl.aliyuncs.com/compatible-mode/v1/chat/completions',
             'qwen-plus', 'DASHSCOPE_API_KEY'),
    'qwen-cn': ('https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',
                'qwen-plus', 'DASHSCOPE_API_KEY'),
}
PREDICATES = ('collide', 'near', 'follow')
MOTIONS = ('any', 'moving', 'static')

SYSTEM = """You convert one instruction for a drone that watches a street scene from above into JSON.
Return ONLY a JSON object with exactly these keys:
  "objects":   list of the object categories the user asks about, each a bare singular
               English noun as a person would name it (car, truck, bus, pedestrian, bicycle, ...).
               Translate non-English words. Use "car" for generic "vehicle"-like words only if
               the user gives no more specific category. Never put places, colors or verbs here.
  "predicate": "collide" if the user asks about objects that may crash / hit / bump into each
               other (including paraphrases and other languages); "near" if they ask about objects
               getting close to EACH OTHER; "follow" for following / tailgating / chasing;
               null if they just want to find or locate objects.
  "motion":    for find requests (predicate null): "moving" if they want only objects in motion,
               "static" if only parked / stopped / not moving ones, else "any".
               Read negations correctly: "not moving" = "static", "not parked" = "moving".
               If predicate is not null, use "moving".
  "anchor":    a landmark the objects should be near or at (e.g. "stadium", "intersection"),
               or null. Being near a landmark is NOT the "near" predicate.
No explanation, no markdown, only the JSON object."""


def provider_config():
    """-> (url, model, key, name) or None when no key is set."""
    name = os.environ.get('HALO_LLM', 'deepseek')
    if name not in PROVIDERS:
        raise SystemExit(f'HALO_LLM={name}? 可选 {list(PROVIDERS)}')
    url, model, key_env = PROVIDERS[name]
    url = os.environ.get('LLM_BASE_URL', url)
    model = os.environ.get('LLM_MODEL', model)
    key = os.environ.get('LLM_API_KEY') or os.environ.get(key_env)
    if not key:
        return None
    if not url.endswith('/chat/completions'):
        url = url.rstrip('/') + '/chat/completions'
    return url, model, key, name


def _post(url, headers, body, timeout):
    """One HTTPS POST -> parsed JSON.  Tests replace this function."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers,
                                 method='POST')
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _extract_json(s):
    s = s.strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r'\{.*\}', s, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def _singular(w):
    w = w.strip().lower()
    w = re.sub(r'[^a-z \-]', '', w).strip()
    if w in instruct.OBJECTS:
        return instruct.OBJECTS[w]
    if w.endswith('ies') and len(w) > 4:
        return w[:-3] + 'y'
    if w.endswith('es') and w[:-2] in instruct.OBJECTS:
        return instruct.OBJECTS[w[:-2]]
    if w.endswith('s') and not w.endswith('ss') and len(w) > 3:
        return w[:-1]
    return w


def validate(text, d):
    """LLM JSON -> the instruct.parse() dict (plus anchor/source).  Raises ValueError."""
    if not isinstance(d, dict):
        raise ValueError('not a JSON object')
    objs = d.get('objects') or []
    if isinstance(objs, str):
        objs = [objs]
    objects = []
    for o in objs:
        if isinstance(o, str) and _singular(o) and _singular(o) not in objects:
            objects.append(_singular(o))
    pred = d.get('predicate')
    pred = None if pred in (None, '', 'null', 'none') else str(pred).lower()
    if pred is not None and pred not in PREDICATES:
        raise ValueError(f'unknown predicate {pred!r}')
    motion = str(d.get('motion') or 'any').lower()
    if motion not in MOTIONS:
        raise ValueError(f'unknown motion {motion!r}')
    anchor = d.get('anchor')
    anchor = anchor.strip() if isinstance(anchor, str) and anchor.strip() else None
    tail = f'; 地点 "{anchor}" 已解析, 空间关系还没接到系统里' if anchor else ''
    if pred is None:
        if not objects:
            raise ValueError('find request without an object')
        return dict(text=text, mode='find', objects=objects, predicate=None, motion=motion,
                    anchor=anchor, source='llm',
                    note=f'[LLM] 查找 {objects[0]}: {instruct.MOTION_ZH[motion]}{tail}')
    if not objects:
        objects = ['car']
    return dict(text=text, mode='dynamic', objects=objects, predicate=pred, motion='moving',
                anchor=anchor, source='llm',
                note=f'[LLM] 对象 {objects} + 谓词 {pred} '
                     f'({instruct.PRED_ZH_NAMES[pred]}){tail}')


def parse_llm(text, timeout=20.0, retries=1):
    """Same contract as instruct.parse(); falls back to it on any failure."""
    cfg = provider_config()
    if cfg is None:
        p = dict(instruct.parse(text), anchor=None, source='rules')
        p['note'] = '[规则, 没设 API key] ' + p['note']
        return p
    url, model, key, _ = cfg
    body = dict(model=model, temperature=0, max_tokens=200,
                response_format={'type': 'json_object'},
                messages=[{'role': 'system', 'content': SYSTEM},
                          {'role': 'user', 'content': text}])
    headers = {'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'}
    err = None
    for _ in range(retries + 1):
        try:
            r = _post(url, headers, body, timeout)
            content = r['choices'][0]['message']['content']
            return validate(text, _extract_json(content))
        except Exception as e:          # network, HTTP, bad JSON, bad schema
            err = f'{type(e).__name__}: {e}'
            time.sleep(0.5)
    p = dict(instruct.parse(text), anchor=None, source='rules')
    p['note'] = f'[规则, LLM 失败: {err[:120]}] ' + p['note']
    return p


# sentence, expected (objects[0], predicate, motion) -- what a person means
DEMO = [
    ('find where 2 cars may collide', ('car', 'collide', 'moving')),
    ('are any two vehicles about to hit each other?', ('car', 'collide', 'moving')),
    ('两辆车会不会擦碰', ('car', 'collide', 'moving')),
    ('find a car', ('car', None, 'any')),
    ('show me every car that is not moving', ('car', None, 'static')),
    ('find cars that are not parked', ('car', None, 'moving')),
    ('any trucks parked near the stadium?', ('truck', None, 'static')),
    ('where are the parked trucks?', ('truck', None, 'static')),
    ('is anyone tailgating?', ('car', 'follow', 'moving')),
    ('are pedestrians getting too close to cars?', ('pedestrian', 'near', 'moving')),
    ('看看路上开着的公交车', ('bus', None, 'moving')),
    ('keep an eye on cars that might crash into each other', ('car', 'collide', 'moving')),
]


def _key(p):
    o = p['objects'][0] if p['objects'] else None
    if o == 'vehicle':
        o = 'car'
    return (o, p['predicate'], p['motion'])


def _ok(p, exp):
    o, pr, mo = _key(p)
    if exp[1] is not None:              # relation: object + predicate decide it
        return o == exp[0] and pr == exp[1]
    return o == exp[0] and pr is None and mo == exp[2]


def _fmt(p):
    o, pr, mo = _key(p)
    s = f'{o or "-"} / {pr or "find"} / {mo}'
    if p.get('anchor'):
        s += f' @ {p["anchor"]}'
    return s


def compare(csv_path=None):
    cfg = provider_config()
    print(f'LLM: {cfg[3] + " / " + cfg[1] if cfg else "未配置 (只有规则结果)"}\n')
    rows, nr, nl = [], 0, 0
    w = 52
    print(f'{"instruction":{w}s} {"expected":26s} {"rules":28s} {"LLM":28s}')
    for text, exp in DEMO:
        r = instruct.parse(text)
        r = dict(r, anchor=None)
        t0 = time.time()
        l = parse_llm(text) if cfg else None
        dt = time.time() - t0
        okr = _ok(r, exp)
        okl = _ok(l, exp) if (l and l['source'] == 'llm') else None
        nr += okr
        nl += bool(okl)
        es = f'{exp[0]} / {exp[1] or "find"} / {exp[2]}'
        ls = '-' if l is None else (_fmt(l) if l['source'] == 'llm' else 'fallback')
        print(f'{text[:w]:{w}s} {es:26s} {("✓ " if okr else "✗ ") + _fmt(r):28s} '
              f'{"" if okl is None else ("✓ " if okl else "✗ ")}{ls:26s}'
              f'{"" if l is None else f"  {dt:.1f}s"}')
        rows.append(dict(instruction=text, expected=es, rules=_fmt(r), rules_ok=okr,
                         llm=ls, llm_ok=okl, llm_s=round(dt, 2) if l else ''))
    n = len(DEMO)
    print(f'\n规则解析正确 {nr}/{n}' + (f'    LLM 解析正确 {nl}/{n}' if cfg else ''))
    if csv_path:
        with open(csv_path, 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f'表格: {csv_path}')
    return nr, nl


def main(argv=None):
    ap = argparse.ArgumentParser(description='free-form instruction -> structure (LLM)')
    ap.add_argument('text', nargs='*')
    ap.add_argument('--compare', action='store_true')
    ap.add_argument('--csv', default=None)
    a = ap.parse_args(argv)
    if a.compare:
        compare(a.csv)
        return 0
    if not a.text:
        print(__doc__)
        return 1
    p = parse_llm(' '.join(a.text))
    for k, v in p.items():
        print(f'  {k:10s} {v}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
