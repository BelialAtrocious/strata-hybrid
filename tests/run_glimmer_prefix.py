"""Reproduce the synthetic Glimmer prefill and A/B/A tests on a fresh local server.

Use a 131072-token context, both Q8 KV, and low effort. The --switch test
requires the 0009 native add-on and sufficient slot cache. Run only one GPU
workload at a time and monitor temperatures separately.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pelican import stream


def fixture(count):
    names = ('lookup_station list_trails get_weather map_route read_notes find_species '
             'check_ticket compare_prices search_guides list_rentals show_altitude').split()
    tools = [dict(type='function', function=dict(name=name,
        description='Read-only test catalogue entry: '+name.replace('_',' ')+'. Unavailable offline.',
        parameters=dict(type='object', properties=dict(query=dict(type='string', description='Catalogue keyword'),
                        limit=dict(type='integer', minimum=1, maximum=10)), required=['query']))) for name in names]
    records = '\n'.join(f'Catalog {i}: Lake district trail {i%17}. Visitors can walk, ride a bicycle or watch '
                        'birds from the boardwalk. Please stay on the path and carry water.' for i in range(140))
    system = ('请按用户的要求作答。工具离线，禁止调用。以下为模拟旅游手册索引，和任务无关的内容请忽略。\n'
              +records+'\nEnd of catalog.'+' .'*919)
    filler = '\n'.join(f'Record {i}: '+'The lake is calm and blue. '*100 for i in range(count))
    user = ('资料开头：鹈鹕叫星舟，车架是红色。\n'+filler+
            '\n请只用一句中文回答：资料开头的鹈鹕叫什么名字，车架是什么颜色？')
    return dict(model='muse-glimmer', messages=[dict(role='system', content=system), dict(role='user', content=user)],
                tools=tools, reasoning_effort='low', stream=True, stream_options={'include_usage':True},
                seed=42, temperature=.25, top_k=20, top_p=.95, max_tokens=640)


def digest(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def probe(post, count, switch):
    body = fixture(count)
    cases = [('cold', body)]
    if switch:
        other = dict(model='muse-glimmer', messages=[dict(role='user', content='请回答二加二是多少，只给出数字。')],
                     stream=True, stream_options={'include_usage':True}, max_tokens=200, seed=42, reasoning_effort='low')
        cases.extend([('repeat', body), ('switch', other), ('resume', body)])
    results = []
    for name, request in cases:
        text, stats = stream(post, request)
        usage = stats['usage']
        n = usage['prompt_tokens']
        hit = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
        if type(hit) is not int or not 0 <= hit < n:
            raise ValueError(f'{name}: missing or invalid cached_tokens')
        if stats['finish'] != 'stop':
            raise ValueError(f'{name}: incomplete answer')
        if name == 'switch':
            if text.strip() != '4' or n >= 512:
                raise ValueError('Expected a different short conversation with answer 4')
        elif '星舟' not in text or '红' not in text:
            raise ValueError(f'{name}: incorrect long recall')
        elif name == 'cold':
            if hit or not 7200+count*700 <= n <= 7500+count*706:
                raise ValueError('Expected a fresh server and the full prompt without truncation')
        elif n != results[0]['input'] or hit != n-1:
            raise ValueError(f'{name}: expected {results[0]["input"]-1} cached tokens, got {hit} of {n}')
        row = dict(name=name, request_sha256=digest(request), input=n, cached=hit, new=n-hit,
                   first_s=stats['first_s'], answer_s=stats['answer_s'], total_s=stats['total_s'],
                   output=usage['completion_tokens'], answer_sha256=hashlib.sha256(text.encode()).hexdigest())
        print(json.dumps(row), flush=True)
        results.append(row)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=8179)
    p.add_argument('--long', action='store_true', help='126,403 native tokens; otherwise about 16K')
    p.add_argument('--switch', action='store_true', help='also require native N-1 hits after repeat and switch')
    args = p.parse_args()
    url = f'http://127.0.0.1:{args.port}'
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with client.open(url+'/v1/models', timeout=10) as response:
        if 'muse-glimmer' not in {m['id'] for m in json.load(response)['data']}:
            raise ValueError('Expected muse-glimmer on the selected port')

    def post(path, body):
        request = urllib.request.Request(url+path, json.dumps(body, ensure_ascii=False).encode(),
                                         {'Content-Type':'application/json'})
        return client.open(request, timeout=2200)

    probe(post, 169 if args.long else 13, args.switch)


if __name__ == '__main__':
    main()
