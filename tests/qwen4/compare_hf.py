import sys; sys.path.insert(0,'/tmp/gt')
import os; os.environ["JAX_PLATFORMS"]="cpu"
import numpy as np, torch
from gguf_tpu import GGUFModel
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
hf=Qwen4MoeForCausalLM.from_pretrained("tiny",dtype=torch.float32).eval()
ids=[5,17,200,31,31,44,9,301,77,12,1,8,8,90,255,3,60,61]
with torch.no_grad(): o=hf(torch.tensor([ids]),output_hidden_states=True)
ref=o.hidden_states[-1][0].numpy(); rl=o.logits[0].numpy()
m=GGUFModel.from_file("tiny.gguf",max_seq_len=64)
h=np.asarray(m.embeddings(ids)) if hasattr(m,'embeddings') else None
lg=np.asarray(m.logits(ids))
def cos(a,b): a=a.reshape(len(ids),-1);b=b.reshape(len(ids),-1); return (a*b).sum(-1)/np.linalg.norm(a,axis=-1)/np.linalg.norm(b,axis=-1)
print("hs shape",h.shape,ref.shape,"logits",lg.shape,rl.shape)
print("cos hidden",np.round(cos(h,ref),4))
print("cos logits",np.round(cos(lg,rl),4)); print("argmax match",(lg.argmax(-1)==rl.argmax(-1)).mean())
# decode path (KV / GDN / PLE caches) vs HF greedy
with torch.no_grad(): g=hf.generate(torch.tensor([ids]),max_new_tokens=12,do_sample=False,min_new_tokens=12)[0].tolist()[len(ids):]
import inspect; print(inspect.signature(m.generate))
out=m.generate(ids,max_new_tokens=12,temperature=0.0,stop_ids=[])
print("hf ",g); print("tpu",out)
# PLE sensitivity: shuffle an early token, later hidden must differ by PLE history
