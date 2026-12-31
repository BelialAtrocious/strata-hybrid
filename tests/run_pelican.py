"""Opt-in streaming Muse-Glimmer smoke test against a running local server.

Never executes generated tools. Records timing, counts, content hashes and the
returned SVG (untrusted; inspect before opening). Pass a local OpenAI request fixture
to include a realistic system prompt and tool definitions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request
import xml.etree.ElementTree as ET

TASK = ('请直接输出一张完整独立的 SVG 插画：一只白色鹈鹕正骑着红色自行车。大橙嘴、翅膀扶把、'
        '脚蹬踏板、两只辐条轮，湖边背景。不要解释，不要写文件，不要调用工具，控制在1500 token以内。')
LEVELS = dict(low=8, medium=32, high=256, xhigh=512)
VARIED = (
    ('story', 1024, '请写一篇约2500字的原创中文纪实风格小说，主人公是岛上最后一位修船师傅，因一次误认从陌生人处收到了一辆红色自行车。'
                    '故事发生在同一天，按自然的时间顺序展开，有对话，有具体的修理细节，人物面对的难题和结尾要合乎生活。不分章节，不用标题，直接写正文，不调用工具。'),
    ('code', 1024, '请直接编写一个完整的 Python 3.11 单文件命令行程序，输入 CSV 是自行车租借和归还明细，包含流水号、站名、借出时间、归还时间、费用，处理空字段、跨日和重复流水号。'
                   '使用 argparse，按月和站名输出借用次数、总时长、中位时长、总收入的 UTF-8 CSV。仅用标准库。在文件末尾包含至少8个有意义的 unittest 测试，覆盖边界条件。不要调用工具，不写解释，直接给出源码。'),
    ('plan', 768, '写一份具体、严谨的城市自行车道改造可行性分析，涉及自行车道宽度、交叉口几何、通勤和送货高峰冲突、排水、造价、评估方法、残障人士通行和冬季维护。'
                  '请以一条车流量较大的双向四车道、长2.6公里并有三所学校和两处医院的道路为例，给出假设、分项预算与实施顺序，讨论从不同观察者角度看可能发生的意外后果。写足3000个汉字，不要大段重复，避免表格，直接作答，不调用工具。'),
    ('checkjson', 512, '只输出一个 JSON 对象，不要解释或代码围栏。三条车辆记录：站点南桥编号9骑行3公里，站点东港编号7骑行8公里，站点南桥编号1骑行5公里。'
                       '只要两个字段：ids 是按骑行距离降序排列的数字编号数组，sum 是总公里数。不要调用工具。'),
)


def stream(post, body):
    start = time.perf_counter()
    first = answer = finish = None
    usage = {}
    text = []
    with post('/v1/chat/completions', body) as response:
        for line in response:
            if not line.startswith(b'data:'):continue
            if line[5:].strip()==b'[DONE]':break
            item=json.loads(line[5:])
            if item.get('error'):raise ValueError('Server reported a streaming error')
            if item.get('usage'):usage=item['usage']
            for choice in item.get('choices') or []:
                delta=choice.get('delta') or {}
                content=delta.get('content') or ''
                if first is None and (content or delta.get('reasoning_content')):first=time.perf_counter()-start
                if content and answer is None:answer=time.perf_counter()-start
                if delta.get('tool_calls') or delta.get('function_call'):raise ValueError('Unexpected tool call')
                text.append(content)
                finish=choice.get('finish_reason') or finish
    total = time.perf_counter()-start
    tokens = usage.get('completion_tokens', 0)
    if not finish or first is None or answer is None or tokens < 1 or usage.get('prompt_tokens',0) < 1:
        raise ValueError('Missing text, finish reason or token counters')
    rate = (tokens-1)/(total-first) if tokens>1 and total>first else None
    return ''.join(text), dict(first_s=first, answer_s=answer, total_s=total, finish=finish,
                               usage=usage, decode_tokens_s=rate)


def check_short_task(name, limit, text, stats):
    if name in ('story', 'code', 'plan'):
        if stats['usage']['completion_tokens'] != limit or stats['finish'] != 'length' or len(text) <= 100:
            raise ValueError(f'{name}: expected a fixed-length sample')
        if name == 'code':
            if 'import ' not in text or not ('argparse' in text or 'csv' in text):
                raise ValueError('No recognizable Python sample')
        elif sum('\u4e00' <= c <= '\u9fff' for c in text) <= 120:
            raise ValueError(f'{name}: expected Chinese prose')
        return
    if stats['finish'] != 'stop':raise ValueError(f'{name}: incomplete response')
    if name == 'checkjson':
        result = json.loads(text)
        if result != {'ids':[7,1,9], 'sum':16} or any(type(n) is not int for n in result['ids']):
            raise ValueError('Incorrect JSON sort or sum')
    if name.startswith('follow'):
        answer = str(int(name[6:])+4)
        if not re.fullmatch(r'\s*'+answer+r'\s*米?\s*[。.]?\s*', text):
            raise ValueError(f'{name}: incorrect distance')


def check_cache(name, usage, prefix_required=False):
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    if name in ('metrics', 'story'):
        if type(cached) is not int or cached != 0:
            raise ValueError(f'{name}: start with a fresh server, expected zero cached tokens')
    elif prefix_required and (type(cached) is not int or not 0 < cached <= usage['prompt_tokens']):
        raise ValueError(f'{name}: expected shared-prefix reuse')


def save_svg(raw, stats, output):
    if stats['finish']!='stop' or '<svg' not in raw or '</svg>' not in raw:raise ValueError('Incomplete SVG')
    svg=raw[raw.index('<svg'):raw.index('</svg>')+6]
    tree=ET.fromstring(svg)
    if tree.tag!='{http://www.w3.org/2000/svg}svg' or len(list(tree.iter()))<10:
        raise ValueError('Missing SVG namespace or insufficient elements')
    (output/'pelican.svg.txt').write_bytes(svg.encode('utf8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8179)
    parser.add_argument('--backend', choices=['llama.cpp', 'strata-glimmer'], required=True)
    parser.add_argument('--effort', choices=LEVELS, default='low')
    parser.add_argument('--fixture', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--long', action='store_true', help='Test recall at ~120K tokens instead of drawing; requires 128K context')
    mode.add_argument('--fixed', type=int, choices=(384,2048), help='Compare equal-length generation; stops before SVG validation')
    mode.add_argument('--varied', action='store_true', help='Time three short samples and validate JSON; never run generated code')
    parser.add_argument('--follow-ups', action='store_true', help='After the SVG, time a shared prefix and check six arithmetic replies')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.follow_ups and (args.long or args.varied):parser.error('--follow-ups requires an SVG task')
    if args.output.exists():parser.error('Select a new output directory')
    url = f'http://127.0.0.1:{args.port}'
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(path, body):
        req = urllib.request.Request(url+path, json.dumps(body).encode(), {'Content-Type':'application/json'})
        return opener.open(req, timeout=3600 if args.long else 360)

    def query(path, body):
        with post(path, body) as response:return json.load(response)

    with opener.open(url+'/v1/models', timeout=10) as response:
        if 'muse-glimmer' not in {m['id'] for m in json.load(response)['data']}:
            raise ValueError('Expected muse-glimmer in /v1/models')
    fixture = json.loads(args.fixture.read_text('utf-8-sig')) if args.fixture else {}
    messages = [m for m in fixture.get('messages',[]) if m.get('role')=='system']
    if 'qwen4' in str(messages).lower():raise ValueError('Wrong model identity in system message')
    messages.append(dict(role='user',content=TASK))
    body = dict(model='muse-glimmer',messages=messages)
    if fixture.get('tools'):body['tools']=fixture['tools']
    for level,strength in LEVELS.items():
        chat = dict(body,reasoning_effort=level)
        marker = f'Reasoning strength: {strength}.'
        if args.backend=='llama.cpp':
            found = marker in query('/apply-template',chat)['prompt']
        else:
            tokens = query('/v1/tokenize',chat)['tokens']
            # The final period can be merged with the following newline.
            ref = query('/v1/tokenize',dict(prompt=marker))['tokens'][:-1]
            found = bool(ref) and any(tokens[i:i+len(ref)]==ref for i in range(len(tokens)))
        if not found:raise ValueError(f'Template mismatch: {level} -> {strength}')
        print(level,strength,'OK',flush=True)
    body.update(stream=True,stream_options={'include_usage':True},max_tokens=args.fixed or 4500,seed=42,
                reasoning_effort=args.effort,temperature=.25,top_k=20,top_p=.95)
    if args.long:
        # Keep the target outside the SWA window and leave room for the reply.
        filler='\n'.join(f'Record {i}: '+'The lake is calm and blue. '*100 for i in range(169))
        messages[-1]['content']=('资料开头：鹈鹕叫星舟，车架是红色。\n'+filler+
                                 '\n请只用一句中文回答：资料开头的鹈鹕叫什么名字，车架是什么颜色？')
        body['max_tokens']=640
        if args.backend=='llama.cpp':
            rendered=query('/apply-template',body)['prompt']
            expected=len(query('/tokenize',{'content':rendered})['tokens'])
        else:
            expected=len(query('/v1/tokenize',body)['tokens'])
        if not 118000<=expected<=130400:raise ValueError(f'Unexpected input length: {expected}')
        print('Estimated input tokens:', expected,flush=True)
    args.output.mkdir(parents=True)
    def run(name, limit, prompt):
        request = dict(body, max_tokens=limit, messages=[*messages[:-1],dict(role='user',content=prompt)])
        raw, stats = stream(post, request)
        stats.update(backend=args.backend, effort=args.effort, task=name,
                     content_sha256=hashlib.sha256(raw.encode('utf8')).hexdigest())
        print(json.dumps(stats),flush=True)
        (args.output/(name+'.json')).write_text(json.dumps(stats,indent=2),'utf8')
        check_cache(name, stats['usage'], bool(fixture.get('tools')))
        return raw, stats

    if args.varied:
        for name, limit, prompt in VARIED:
            raw, stats = run(name, limit, prompt)
            check_short_task(name, limit, raw, stats)
        print('Checked output lengths, basic content and JSON. Generated code was not executed.')
        return
    raw, stats = run('metrics', body['max_tokens'], messages[-1]['content'])
    finish, usage = stats['finish'], stats['usage']
    # Keep the completed first response even if a later cache-reuse request stalls.
    if not args.fixed and not args.long:
        save_svg(raw, stats, args.output)
        print('XML parsed. Review the image visually for the pelican, bicycle and rider pose.',flush=True)
    if args.follow_ups:
        description, warm = run('warm', 240, '用一句中文描述鹈鹕骑自行车的姿势。')
        check_short_task('warm', 240, description, warm)
        print('Reused tokens:', (warm['usage'].get('prompt_tokens_details') or {}).get('cached_tokens','unknown'))
        for n in (19,42,27,45,13,21):
            name = f'follow{n}'
            text, step = run(name, 300, f'一只鹈鹕骑自行车走了 {n} 米，又走了 4 米。请只回答总共走了多少米，用阿拉伯数字。')
            check_short_task(name, 300, text, step)
    if args.fixed:
        if '<svg' not in raw or finish!='length' or usage.get('completion_tokens')!=args.fixed:
            raise ValueError('Expected uncached, equal-length SVG generation')
        print('Fixed-length sample only; XML may be incomplete. Tokens/s after first token:',
              round(stats['decode_tokens_s'],2))
        return
    if args.long:
        if finish!='stop' or abs(usage.get('prompt_tokens',0)-expected)>4:
            raise ValueError('Incomplete or truncated long-context request')
        if '星舟' not in raw or '红' not in raw:raise ValueError('Failed to recall name and colour')
        print('Found both expected terms. Review the answer:',ascii(raw[:200]))
        return


if __name__=='__main__':main()
