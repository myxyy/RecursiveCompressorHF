import random

from .diversity import local_stats, periodic_span


def test_periodic_loop_and_broken_loop():
    tokens=[1,2,3]*100
    assert periodic_span(tokens)==dict(span=300,period=3,start=0)
    tokens[150]=9
    assert periodic_span(tokens)['span']<300
    assert periodic_span([1,2,3,4])['span']==0


def test_diversity_is_per_stream_and_detects_repetition():
    constant=local_stats([9]*4096)
    rng=random.Random(0)
    varied=local_stats([rng.randrange(9,41) for _ in range(4096)])
    assert constant['entropy_bits']==0 and constant['periodic_span']==4096
    assert constant['distinct_4']<.001 and constant['most_common_4_fraction']==1
    assert varied['distinct_4']>.98 and varied['periodic_span']==0
