import argparse
import base64
import json
import struct
import zlib
import os
from pathlib import Path
import socket
import statistics
import subprocess
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser(description='Compare streaming TTFT on two CUDA builds.')
parser.add_argument('baseline_bin', type=Path)
parser.add_argument('optimized_bin', type=Path)
parser.add_argument('model', type=Path)
parser.add_argument('projector', type=Path)
parser.add_argument('output_dir', type=Path)
args = parser.parse_args()
root = args.output_dir.resolve()
root.mkdir(parents=True, exist_ok=True)
model = args.model.resolve(strict=True)
projector = args.projector.resolve(strict=True)
builds = {'baseline': args.baseline_bin.resolve(strict=True), 'optimized': args.optimized_bin.resolve(strict=True)}
image_size = 768
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
order = ['baseline', 'optimized', 'optimized', 'baseline']
prompt = None
results = {mode: {name: [] for name in order} for mode in ('text', 'image')}


def png_chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))


def make_image_prompt():
    rows = []
    for y in range(image_size):
        row = bytearray((0,))
        for x in range(image_size):
            if ((x - 510) ** 2 + (y - 255) ** 2) < 115 ** 2:
                row.extend((220, 70, 65))
            elif x < 370 and y > 420:
                row.extend((40, 115, 85))
            else:
                row.extend((110 + x // 8, 110 + y // 8, 210))
        rows.append(row)
    image = b"\x89PNG\r\n\x1a\n" + png_chunk(b'IHDR', struct.pack('>IIBBBBB', image_size, image_size, 8, 2, 0, 0, 0))
    image += png_chunk(b'IDAT', zlib.compress(b''.join(rows))) + png_chunk(b'IEND', b'')
    (root / 'ttft-fixture-768.png').write_bytes(image)
    return {
        'model': model.name,
        'messages': [{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(image).decode('ascii')}},
            {'type': 'text', 'text': 'Describe the image in one sentence.'},
        ]}],
    }


image_prompt = make_image_prompt()


def available_port():
    with socket.socket() as address:
        address.bind(('127.0.0.1', 0))
        return address.getsockname()[1]


def request(port, route, body=None, timeout=30):
    post_data = None if body is None else json.dumps(body).encode()
    message = urllib.request.Request(
        f'http://127.0.0.1:{port}{route}', data=post_data,
        headers={'Content-Type': 'application/json'},
    )
    return opener.open(message, timeout=timeout)


def wait_until_ready(proc, port):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'llama-server exited before health check: {proc.returncode}')
        try:
            with request(port, '/health', timeout=1) as response:
                if json.load(response).get('status') == 'ok':
                    return
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(0.25)
    raise TimeoutError('llama-server startup timed out')


def measure(port, prompt_input, expected_tokens=None):
    image = expected_tokens is None
    route = '/v1/chat/completions' if image else '/completion'
    payload = prompt_input if image else {'prompt': prompt_input}
    body = {
        **payload, 'temperature': 0, 'seed': 42, 'cache_prompt': False,
        'stream': True, 'ignore_eos': True, 'return_tokens': True,
    }
    if image:
        body.update(max_tokens=1, stream_options={'include_usage': True}, timings_per_token=True)
    else:
        body['n_predict'] = 1
    start = time.perf_counter_ns()
    first, timings, generated = None, None, None
    try:
        response = request(port, route, body)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f'{route}: HTTP {error.code} {error.read(1024).decode(errors="replace")}') from error
    with response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            received = time.perf_counter_ns()
            data = line.removeprefix(b'data:').strip()
            if data == b'[DONE]':
                break
            record = json.loads(data)
            choices = record.get('choices') or []
            content = choices[0].get('delta', {}).get('content') if image and choices else record.get('content')
            if first is None and (content or record.get('tokens')):
                first = received
                generated = record.get('tokens') or content
            if record.get('timings'):
                timings = record['timings']
    if first is None or timings is None:
        raise RuntimeError('The response did not return a token and timings')
    if timings.get('cache_n', 0) != 0 or (expected_tokens is not None and timings['prompt_n'] != expected_tokens):
        raise RuntimeError(f'Unexpected prompt cache or token count: {timings}')
    return {'ttft_ms': (first - start) / 1e6, 'prompt_ms': timings['prompt_ms'],
            'prompt_n': timings['prompt_n'], 'token': generated}


for block, variant in enumerate(order, start=1):
    port = available_port()
    bin_dir = builds[variant]
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = ':'.join(filter(None, (str(bin_dir), env.get('LD_LIBRARY_PATH'))))
    expected_cuda = bin_dir / 'libggml-cuda.so.0'
    command = [
        str(bin_dir / 'llama-server'), '-m', str(model), '--mmproj', str(projector),
        '-ngl', '99', '-c', '2048', '-b', '512', '-ub', '512',
        '-t', '4', '-np', '1', '--host', '127.0.0.1',
        '--port', str(port), '--no-webui',
    ]

    with (root / f'ttft-combined-server-{block}-{variant}.log').open('wb') as log:
        server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_until_ready(server, port)
            cuda_libraries = {line.split()[-1] for line in Path(f'/proc/{server.pid}/maps').read_text().splitlines()
                              if 'libggml-cuda.so.' in line}
            if cuda_libraries != {str(expected_cuda.resolve())}:
                raise RuntimeError(f'Unexpected CUDA library: {cuda_libraries}')
            if prompt is None:
                with request(port, '/tokenize', {
                    'content': 'Explain how a computer processes data and stores the results. ' * 300,
                    'add_special': True,
                }) as response:
                    prompt = json.load(response)['tokens'][:1024]
                if len(prompt) != 1024:
                    raise RuntimeError('Failed to construct the 1024-token prompt')
            print(f'block={block} {variant}: model ready, library verified, prompt={len(prompt)}', flush=True)
            cases = [('text', prompt, len(prompt)), ('image', image_prompt, None)]
            if block % 2 == 1:
                cases.reverse()
            for modality, prompt_input, expected in cases:
                for _ in range(2):
                    measure(port, prompt_input, expected)
                for index in range(1, 9):
                    sample = measure(port, prompt_input, expected)
                    results[modality][variant].append(sample)
                    print(json.dumps({'block': block, 'variant': variant, 'modality': modality,
                                      'sample': index, **sample}), flush=True)
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)

summary = {}
for mode, by_variant in results.items():
    report = {}
    modes = {item['prompt_n'] for samples in by_variant.values() for item in samples}
    if len(modes) != 1:
        raise RuntimeError(f'Inconsistent token counts for {mode}: {modes}')
    for variant, measurements in by_variant.items():
        first = [item['ttft_ms'] for item in measurements]
        prompt_eval = [item['prompt_ms'] for item in measurements]
        assert len(first) == 16
        report[variant] = {
            'n': len(first), 'median_ms': statistics.median(first),
            'min_ms': min(first), 'max_ms': max(first), 'prompt_median_ms': statistics.median(prompt_eval),
        }
    report['delta_percent'] = 100 * (report['optimized']['median_ms'] / report['baseline']['median_ms'] - 1)
    report['prompt_n'] = next(iter(modes))
    report['first_tokens_match'] = len({json.dumps(item['token']) for samples in by_variant.values() for item in samples}) == 1
    summary[mode] = report
(root / 'ttft-combined-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary), flush=True)
