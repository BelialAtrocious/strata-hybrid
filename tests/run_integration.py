"""Start an isolated test service, probe real native reuse, then stop its process tree.

Uses existing model paths without writing manager.json or run.json. Test configs,
logs and results are written to --output. Requires the local model and a free GPU.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.error

from probe_reuse import probe, request

PROJECT = Path(__file__).resolve().parents[1]
BACKEND = PROJECT / 'backend'
PYTHON = BACKEND / 'runtime/python.exe'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18179)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind(('127.0.0.1', args.port))
    settings = json.loads((BACKEND / 'manager.json').read_text('utf-8-sig'))
    settings.update(Port=str(args.port), Host='127.0.0.1')
    settings_file = output / 'test-settings.json'
    run_file = output / 'test-run.json'
    settings_file.write_text(json.dumps(settings, ensure_ascii=False), encoding='utf8')
    env = {**os.environ, 'STRATA_HYBRID_LANGUAGE': 'en'}
    subprocess.run([str(PYTHON), '-I', '-X', 'utf8', 'launch.py', '--export',
                    str(settings_file), str(run_file)], cwd=BACKEND, env=env, check=True)
    config = json.loads(run_file.read_text('utf8'))
    config['log'] = str(output / 'engine.log')
    run_file.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf8')
    url = 'http://127.0.0.1:%d' % args.port
    with (output / 'server.log').open('w', encoding='utf8') as log:
        process = subprocess.Popen([
            str(PYTHON), '-I', '-X', 'utf8', '-u', str(BACKEND / 'terminal/serve/server.py'),
            '--engine', 'strata', '--config', str(run_file), '--host', '127.0.0.1',
            '--port', str(args.port), '--offline', '--no-api-key'],
            cwd=BACKEND, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 240
            while True:
                if process.poll() is not None:
                    raise RuntimeError('Test server exited: see ' + str(output / 'server.log'))
                try:
                    request(url + '/v1/models')
                    break
                except (urllib.error.URLError, TimeoutError, OSError):
                    if time.monotonic() > deadline:
                        raise TimeoutError('Service startup timed out')
                    time.sleep(1)
            rows = probe(url)
            metrics = request(url + '/metrics')
            (output / 'results.json').write_text(json.dumps(rows, indent=2), encoding='utf8')
            (output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf8')
        finally:
            if process.poll() is None:
                subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                               capture_output=True, check=False)
            process.wait(timeout=20)


if __name__ == '__main__':
    main()
