from pathlib import Path
import subprocess,sys,json
repo=Path('/home/myxy/RecursiveCompressor')
old=Path('/mnt/raid0/RecursiveCompressor/experiments/mamba2-logkv-interleaved-20261202/copying/source')
config=old.parent/'exp/copying/hybrid/model/config.json'
code='''import sys,json,hashlib,torch
sys.path.insert(0,sys.argv[1])
from models.mamba2_logkv.configuration import Mamba2LogKVConfig
from models.mamba2_logkv.modeling import Mamba2LogKVLM
cfg=json.load(open(sys.argv[2]));cfg['conv_kernel_size']=int(sys.argv[3])
torch.manual_seed(0)
m=Mamba2LogKVLM(Mamba2LogKVConfig(**cfg))
h=hashlib.sha256()
for n,p in sorted(m.state_dict().items()):
 if '.causal_conv.' in n:continue
 h.update(n.encode());h.update(p.detach().cpu().numpy().tobytes())
print(json.dumps(dict(shared_initial_sha256=h.hexdigest(),parameters=sum(p.numel() for p in m.parameters()),rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest())))
'''
results={}
for name,src,k in [('previous_frozen_source',old,0),('current_no_conv',repo,0),('current_with_conv',repo,4)]:
 out=subprocess.check_output([sys.executable,'-c',code,str(src),str(config),str(k)],text=True,cwd=src)
 results[name]=json.loads(out.strip().splitlines()[-1])
assert len({v['shared_initial_sha256'] for v in results.values()})==1
assert len({v['rng_sha256'] for v in results.values()})==1
assert results['current_with_conv']['parameters']-results['current_no_conv']['parameters']==6144
results['passed']=True
results['method']='Reconstruct seed0 initialization using previous frozen source and current source; exclude added causal_conv parameters from shared hash.'
dest=repo/'doc/experiments/mamba2-logkv-interleaved-conv-20261202';dest.mkdir(parents=True,exist_ok=True)
(dest/'initialization-review.json').write_text(json.dumps(results,indent=2)+'\n')
(dest/'check_initialization.py').write_text(Path(__file__).read_text())
print(json.dumps(results,indent=2))
