"""Ablations must remove exactly one component and retain fixed decay semantics."""
import pytest

from exp.copying.compression_ablation import JOBS, VARIANTS, SUITES, check_config
from models.logkv.configuration import LogKVConfig


@pytest.mark.parametrize('variant', VARIANTS)
def test_one_component_removed_and_checkpoint_config_validated(variant):
    reference = dict(compression_query='next', compression_key='mean', level_amplify=True)
    settings = VARIANTS[variant]
    assert sum(value != reference[key] for key, value in settings.items()) == 1
    config = LogKVConfig(d_model=512, d_ff=1024, num_heads=8, num_layers=2,
                         chunk_size=4, conv_kernel_size=4, gated_attention=True,
                         self_slot=True, **settings).to_dict()
    check_config(config, variant)
    config['no_level_bias'] = True
    with pytest.raises(AssertionError):
        check_config(config, variant)


def test_six_distinct_jobs_and_fixed_decay_variant():
    assert len(JOBS) == len(set(JOBS)) == 6
    assert VARIANTS['next-mean-decay']['level_amplify'] is False


@pytest.mark.parametrize('variant,settings', SUITES['single-only'].items())
def test_single_only_changes_exactly_one_standard_setting(variant, settings, monkeypatch):
    from exp.copying import compression_ablation as campaign
    standard = dict(compression_query='last', compression_key='attention', level_amplify=False)
    assert sum(value != standard[key] for key, value in settings.items()) == 1
    monkeypatch.setattr(campaign, 'VARIANTS', SUITES['single-only'])
    cfg = LogKVConfig(d_model=512, d_ff=1024, num_heads=8, num_layers=2,
                      chunk_size=4, conv_kernel_size=4, gated_attention=True,
                      self_slot=True, **settings).to_dict()
    check_config(cfg, variant)
    assert not cfg['no_level_bias']
