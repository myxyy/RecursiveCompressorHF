"""Check whether a PCFG intervention started from a valid control prefix."""
import argparse
import json
import statistics
from pathlib import Path

import torch

from .audit import Parser
from .recovery import pcfg_events
from .train import save_json


def analyze(report):
    assert report['complete']
    rows = []
    for checkpoint in ('best', 'final'):
        for arch in ('transformer', 'logkv'):
            events = []
            for seed in range(3):
                def cell(mode):
                    return next(c for c in report['cells'] if
                        (c['task'], c['arch'], c['seed'], c['checkpoint'], c['mode']) ==
                        ('pcfg', arch, seed, checkpoint, mode))
                free, corrupt = cell('free'), cell('corrupt')
                history = torch.load(Path(free['source']).with_suffix('.pt'),
                                     map_location='cpu', weights_only=True)['history']
                for event, tokens in zip(pcfg_events(free, corrupt), history):
                    parser = Parser()
                    for token in tokens[1:4096].tolist():
                        parser.feed(token)
                    event.update(seed=seed, prefix_parseable=bool(parser.allowed()),
                                 control_injection_token_legal=int(tokens[4096]) in parser.allowed())
                    events.append(event)
            eligible = [e for e in events if e['paired_prefix_equal'] and e['prefix_parseable']
                        and e['control_injection_token_legal']]
            observed = [e['tokens_until_valid_end'] for e in eligible if not e['censored']]
            control = [e['control_first_valid_end']-4096 for e in eligible if e['control_first_valid_end']]
            rows.append(dict(checkpoint=checkpoint, arch=arch, events=events, eligible=len(eligible),
                             reached=len(observed), median=statistics.median(observed) if observed else None,
                             control_median=statistics.median(control) if control else None))
    return dict(complete=True,
                definition='Paired equal prefixes, parseable before position 4096, and legal next token in the free control. First complete valid sentence after injection is not a claim of sustained recovery.',
                rows=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(json.loads(args.results.read_text()))
    if args.output.exists():
        assert json.loads(args.output.read_text()) == result, 'Previously recorded cohort changed'
    save_json(args.output, result)


if __name__ == '__main__':
    main()
