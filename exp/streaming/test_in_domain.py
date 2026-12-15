from types import SimpleNamespace

import torch

from .in_domain import data, measure


def test_get_failures_are_not_hidden_by_correct_ack_and_end_tokens():
    batches=data('dialogue',256)
    answers=[]
    expected_gets=0
    for x,y,_ in batches:
        predictions=y.clamp(min=0).clone()
        for row,tokens in enumerate(x.tolist()):
            for pos in range(4,len(tokens)):
                if tokens[pos]==2 and tokens[pos-3]==4:  # USER GET key EOT ASSISTANT
                    predictions[row,pos]=24+(int(y[row,pos])-24+1)%16
                    expected_gets+=1
        answers.append(torch.nn.functional.one_hot(predictions,64).float()*20.)
    class Model:
        def __call__(self, ids):
            return SimpleNamespace(logits=answers.pop(0))
    result=measure(Model(),batches,'cpu')
    assert result['get_count']==expected_gets>100
    assert result['get_accuracy']==result['complete_get_accuracy']==0.
    assert result['token_correct']/result['tokens']>.7


def test_grammar_invalid_mass_is_measured_without_output_masking():
    batches=data('pcfg',256)
    class Model:
        def __call__(self,ids):
            logits=torch.zeros(*ids.shape,64)
            logits[...,63]=20.
            return SimpleNamespace(logits=logits)
    result=measure(Model(),batches,'cpu')
    assert result['illegal_probability']>.99999
    assert result['get_accuracy'] is None
