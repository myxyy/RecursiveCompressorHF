import json

from .recovery import dialogue_events, first_valid_end


def test_recovery_requires_a_complete_valid_sentence_after_damage():
    clean=[0,1,9,5,41,2,10,6,41]
    corrupt=[0,1,9,63,41,2,10,6,41]
    assert first_valid_end(clean,3)==4
    assert first_valid_end(corrupt,3)==8
    assert first_valid_end(corrupt[:5],3) is None


def test_dialogue_overwrite_does_not_count_as_recovery(tmp_path):
    free,corrupt=[],[]
    for r in range(4):
        def row(turn,op='get',correct=True,inject=False):
            target=[24,5] if op=='get' else [6,5]
            prompt=[1,4,8,5,2] if op=='get' else [1,3,8,24,5,2]
            return dict(replica=r,turn=turn,prompt=prompt,target=target,
                        fed=[25,5] if inject else target,prediction=target if correct else [26,5],
                        key=8,correct=correct,operation=op,injected_error=inject,start=4096+turn*8)
        free.append(row(0));corrupt.append(row(0,inject=True))
        if r==3:
            # An injected wrong first value changes the later token predictions;
            # these later tokens are not the pre-intervention answer.
            corrupt[-1].update(prediction=[24,63,5],fed=[25,63,5],correct=False)
        if r<2:
            free.append(row(1,correct=r==0));corrupt.append(row(1))
        elif r==2:
            for turn,op in [(1,'set'),(2,'get')]:
                free.append(row(turn,op));corrupt.append(row(turn,op))
    a,b=tmp_path/'free.json',tmp_path/'corrupt.json'
    a.with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in free))
    b.with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in corrupt))
    events=dialogue_events(dict(source=str(a)),dict(source=str(b)))
    assert events[0]['outcome']=='requeried_before_overwrite' and events[0]['answer_correct']
    assert events[1]['answer_correct'] and not events[1]['control_answer_correct']
    assert events[2]['outcome']=='overwritten_before_requery'
    assert events[3]['outcome']=='no_same_key_event_before_end'
    assert events[3]['pre_injection_value_correct'] and events[3]['control_full_answer_correct']
