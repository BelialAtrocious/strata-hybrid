"""Isolated, opt-in GPU validation; never changes manager.json or model files.

Usage: backend/runtime/python.exe tests/run_lora_integration.py --output PATH
       --adapter adapters/Qwen4-35B-A3B-pi-adapted
Starts only its own loopback servers and always stops their process trees.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

PROJECT = Path(__file__).resolve().parents[1]
BACKEND = PROJECT / 'backend'
PYTHON = BACKEND / 'runtime/python.exe'
sys.path.insert(0, str(PROJECT / 'src'))
from lora_support import prepare_adapter


def request(url, data=None, timeout=120):
    raw = json.dumps(data).encode('utf-8') if data is not None else None
    req = urllib.request.Request(url, data=raw, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def run_case(name, config, output, port, env):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(('127.0.0.1', port))
    config = {**config, 'port': port, 'host': '127.0.0.1', 'log': str(output / (name + '-engine.log'))}
    file = output / (name + '-run.json')
    file.write_text(json.dumps(config, indent=2), encoding='utf-8')
    url = 'http://127.0.0.1:%d' % port
    rows = []
    with (output / (name + '-server.log')).open('w', encoding='utf-8') as log:
        process = subprocess.Popen([str(PYTHON), '-I', '-X', 'utf8', '-u',
            str(BACKEND / 'terminal/serve/server.py'), '--engine', 'strata', '--config', str(file),
            '--host', '127.0.0.1', '--port', str(port), '--offline', '--no-api-key'],
            cwd=BACKEND, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 300
            while True:
                if process.poll() is not None:
                    raise RuntimeError(name + ': test server exited; see ' + str(output))
                try:
                    request(url + '/v1/models', timeout=5)
                    break
                except (urllib.error.URLError, TimeoutError, OSError):
                    if time.monotonic() > deadline:
                        raise TimeoutError(name + ': startup timed out')
                    time.sleep(1)
            prompts = [
                'Answer in one sentence: what is the main purpose of a hash table?',
                'Write a Python function that returns the squares of even numbers in a list.',
                'Make a tiny HTML button with a pleasant blue design. Return only HTML.',
            ]
            for prompt in prompts:
                data = {'model': 'Qwen4-35B-A3B', 'messages': [{'role': 'user', 'content': prompt}],
                        'temperature': 0, 'seed': 1234, 'max_tokens': 96, 'stream': False,
                        'reasoning_effort': 'none'}
                started = time.monotonic()
                result = request(url + '/v1/chat/completions', data)
                rows.append({'prompt': prompt, 'seconds': time.monotonic()-started, 'response': result})
                print(name, json.dumps(rows[-1], ensure_ascii=True), flush=True)
            (output / (name + '-metrics.json')).write_text(json.dumps(request(url + '/metrics'), indent=2), encoding='utf-8')
        finally:
            if process.poll() is None:
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True)
            process.wait(timeout=30)
    (output / (name + '-results.json')).write_text(json.dumps(rows, indent=2), encoding='utf-8')
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--adapter', required=True, type=Path)
    ap.add_argument('--port', type=int, default=18187)
    ap.add_argument('--skip-base', action='store_true')
    ap.add_argument('--scale', default='1')
    args = ap.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings_bytes = (BACKEND / 'manager.json').read_bytes()
    settings = json.loads(settings_bytes.decode('utf-8-sig'))
    settings.update(Port=str(args.port), Host='127.0.0.1', Context='8192', Resident='4096',
                    Spec='2', MtpOn='\u5f00\u542f', Vision='\u5173\u95ed', Deterministic='\u5f00\u542f')
    settings_file = output / 'settings.json'
    settings_file.write_text(json.dumps(settings), encoding='utf-8')
    run_file = output / 'base-export.json'
    env = {**os.environ, 'STRATA_HYBRID_LANGUAGE': 'en'}
    subprocess.run([str(PYTHON), '-I', '-X', 'utf8', 'launch.py', '--export', str(settings_file), str(run_file)],
                   cwd=BACKEND, env=env, check=True)
    config = json.loads(run_file.read_text('utf-8'))
    base_rows = None if args.skip_base else run_case('base', config, output, args.port, env)
    settings.update(LoraOn='\u5f00\u542f',LoraPath=str(args.adapter.resolve()),LoraScale=args.scale)
    settings_file.write_text(json.dumps(settings), encoding='utf-8')
    adapted_file=output/'adapted-export.json'
    with (output/'adapted-export.log').open('w',encoding='utf-8') as export_log:
        subprocess.run([str(PYTHON), '-I', '-X', 'utf8', 'launch.py', '--export', str(settings_file), str(adapted_file)],
                       cwd=BACKEND, env=env, stdout=export_log, stderr=subprocess.STDOUT, check=True)
    adapted=json.loads(adapted_file.read_text('utf-8'))
    rows = run_case('adapted', adapted, output, args.port, env)
    if base_rows:
        changes = [a['response']['choices'][0]['message'] != b['response']['choices'][0]['message'] for a,b in zip(base_rows, rows)]
        print('Greedy output changed:', changes, flush=True)
        (output / 'comparison.json').write_text(json.dumps({'greedy_output_changed': changes}, indent=2), encoding='utf-8')
        if float(args.scale)==0:assert not any(changes),'Scale 0 must be identical to base'
    assert (BACKEND / 'manager.json').read_bytes() == settings_bytes, 'User settings changed'


if __name__ == '__main__':
    main()
