import hashlib
import json
import sys

import pytest
import torch

from . import eval_queue
from .evaluate import pcfg
from .test_evaluation import Cycle


def fixture(root,with_result=True,adopt=False):
    run=root/'runs/pcfg-logkv-seed0';run.mkdir(parents=True)
    state=dict(step=1,model={'weight':torch.ones(1)})
    for name in ('best','final'):torch.save(state,run/f'{name}.pt')
    output=run/'evaluation-best-free.json'
    plan=dict(tasks=['pcfg'],architectures=['logkv'],seeds=[0],checkpoints=['best','final'],
              evaluation_modes=['free'],evaluation_length=32,evaluation_replicas=1)
    (root/'plan.json').write_text(json.dumps(plan))
    for name in ('evaluation-manifest','queue-manifest'):(root/f'{name}.json').write_text('{"files":{}}')
    previous=[dict(output=str(output),pid=999999,gpu=2)] if adopt else []
    (root/'queue-handover.json').write_text(json.dumps(dict(evaluators=previous)))
    if with_result:
        result=pcfg(Cycle(),32,1,50000,'free',output,'cpu')
        result.update(complete=True,mode='free',requested_length=32,seed=50000,
                      checkpoint=str(run/'best.pt'),checkpoint_sha256=hashlib.sha256((run/'best.pt').read_bytes()).hexdigest(),
                      checkpoint_step=1,config=dict(task='pcfg',arch='logkv',seed=0))
        output.write_text(json.dumps(result))
    return output


@pytest.mark.parametrize('adopt',[False,True])
def test_queue_preserves_finished_outputs_and_live_processes(tmp_path,monkeypatch,adopt):
    fixture(tmp_path,adopt=adopt)
    states=iter([True,False])
    monkeypatch.setattr(eval_queue,'alive',lambda pid:next(states))
    monkeypatch.setattr(eval_queue.time,'sleep',lambda seconds:None)
    monkeypatch.setattr(sys,'argv',['queue','--root',str(tmp_path)])
    eval_queue.main()
    state=json.loads((tmp_path/'evaluation-status.json').read_text())
    assert state['complete'] and state['verified_jobs']==state['expected_unique_jobs']==1
    index=json.loads((tmp_path/'runs/pcfg-logkv-seed0/evaluation-index.json').read_text())
    assert index['results']['final']['free']['reused_from']=='best'
    if adopt:
        assert state['jobs'][0]['adopted'] and state['jobs'][0]['process_exit_code'] is None


def test_queue_refuses_to_restart_an_unowned_partial_trace(tmp_path,monkeypatch):
    output=fixture(tmp_path,with_result=False)
    output.with_suffix('.jsonl').write_text('partial trace\n')
    monkeypatch.setattr(sys,'argv',['queue','--root',str(tmp_path)])
    with pytest.raises(RuntimeError,match='Unowned partial trace'):
        eval_queue.main()
    assert output.with_suffix('.jsonl').read_text()=='partial trace\n'
    assert 'error' in json.loads((tmp_path/'evaluation-status.json').read_text())
