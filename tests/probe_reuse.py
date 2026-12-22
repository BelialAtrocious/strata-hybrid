"""Opt-in integration check against a running local server. Sends synthetic prompts only.

Usage: backend/runtime/python.exe tests/probe_reuse.py --url http://127.0.0.1:8179
"""
import argparse
import json
import time
import urllib.request


def request(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data, {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.load(response)


def probe(url):
    model = request(url + '/v1/models')['data'][0]['id']
    messages = [{'role': 'system', 'content': 'Answer briefly. This is a synthetic cache test.'},
                {'role': 'user', 'content': 'Cache probe %s. ' % time.time_ns() +
                 'The test marker is blue. ' * 120 + 'What color is the marker?'}]
    rows = []
    repeated_answer = None
    for label in ('cold', 'repeat', 'appended-turn', 'edited-tail'):
        current = messages
        if label == 'appended-turn':
            current = messages + [repeated_answer,
                {'role': 'user', 'content': 'Repeat the marker color in one word.'}]
        if label == 'edited-tail':
            messages[-1] = {**messages[-1], 'content': messages[-1]['content'] + ' Answer in one word.'}
        started = time.monotonic()
        result = request(url + '/v1/chat/completions', {
            'model': model, 'messages': current, 'max_tokens': 16,
            'temperature': 0, 'reasoning_effort': 'none', 'stream': False})
        usage = result['usage']
        if label == 'repeat':
            repeated_answer = result['choices'][0]['message']
        row = {'case': label, 'prompt': usage['prompt_tokens'],
               'cached': usage.get('prompt_tokens_details', {}).get('cached_tokens', 0),
               'elapsed_s': round(time.monotonic() - started, 3)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if rows[1]['cached'] <= 0:
        raise AssertionError('Repeated prompt was not reused; check PromptCache and native engine logs')
    if rows[2]['cached'] <= 0:
        raise AssertionError('Appended conversation turn was not reused')
    if not all(0 <= row['cached'] <= row['prompt'] for row in rows):
        raise AssertionError('Invalid native cached-token accounting')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    args = parser.parse_args()
    probe(args.url.rstrip('/'))
