"""Wait for the live evaluation supervisor, then audit and render local artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .campaign import write
from .eval_campaign import alive


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest',type=Path)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    source=Path(__file__).resolve().parents[2]
    manifest_path=args.manifest or root/'report-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest['files'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected, name
    status = dict(pid=os.getpid(), complete=False, phase='waiting for evaluation',source=str(source),manifest=str(manifest_path))
    write(root/'finalization-status.json', status)
    try:
        while True:
            evaluation = json.loads((root/'evaluation-status.json').read_text())
            if evaluation.get('complete'):
                if evaluation.get('scheduler')=='shared-gpu-queue-v3':
                    assert evaluation['verified_jobs']==evaluation['expected_unique_jobs']
                    assert all(j['complete'] and j['verified'] for j in evaluation['jobs'])
                else:
                    assert all(code == 0 for code in evaluation['exit_codes'])
                break
            if evaluation.get('error'):
                raise RuntimeError(evaluation['error'])
            if 'exit_codes' in evaluation:
                raise RuntimeError(f'Evaluation failed: {evaluation["exit_codes"]}')
            if not alive(evaluation['supervisor_pid']):
                # Re-read after observing process exit to close the atomic-write race.
                if json.loads((root/'evaluation-status.json').read_text()).get('complete'):
                    break
                raise RuntimeError('Evaluation supervisor exited without completion')
            time.sleep(10)
        output.mkdir(parents=True, exist_ok=True)
        for phase, command in [
            ('independent final audit', [sys.executable, '-m', 'exp.streaming.summarize', '--root', str(root), '--output', str(output/'results.json')]),
            ('rendering curves', [sys.executable, '-m', 'exp.streaming.plot_results', '--input', str(output/'results.json'), '--output', str(output)]),
        ]:
            status['phase'] = phase
            write(root/'finalization-status.json', status)
            subprocess.run(command, cwd=source, check=True)
        status.update(complete=True, phase='artifacts ready for review', output=str(output))
        write(root/'finalization-status.json', status)
    except Exception as exc:
        status['error'] = repr(exc)
        write(root/'finalization-status.json', status)
        raise


if __name__ == '__main__':
    main()
