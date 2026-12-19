import sys, runpy
sys.path.insert(0,'/tmp/llcpp'); sys.path.insert(0,'/tmp/llcpp/gguf-py')
sys.argv=['convert_hf_to_gguf.py','tiny','--outfile','tiny.gguf','--outtype','f32','--no-mtp']
import conversion
from conversion.qwen4exp import Qwen4ExpTextModel
def sv(self):
    toks=[f"t{i}" for i in range(512)]
    self.gguf_writer.add_tokenizer_model("gpt2"); self.gguf_writer.add_tokenizer_pre("qwen35")
    self.gguf_writer.add_token_list(toks); self.gguf_writer.add_token_types([1]*512)
    self.gguf_writer.add_token_merges([])
    self.gguf_writer.add_eos_token_id(1)
Qwen4ExpTextModel.set_vocab=sv
runpy.run_path('/tmp/llcpp/convert_hf_to_gguf.py',run_name='__main__')
