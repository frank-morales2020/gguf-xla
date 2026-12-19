import torch, json
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
torch.manual_seed(0)
cfg=Qwen4MoeTextConfig(vocab_size=512,hidden_size=64,num_hidden_layers=4,num_attention_heads=4,num_key_value_heads=2,head_dim=16,
 linear_conv_kernel_dim=4,linear_key_head_dim=16,linear_value_head_dim=16,linear_num_key_heads=2,linear_num_value_heads=4,
 moe_intermediate_size=32,shared_expert_intermediate_size=32,num_experts_per_tok=2,num_experts=8,
 layer_types=["linear_attention","linear_attention","linear_attention","full_attention"],
 hc_count=2,hc_lowrank=16,ple_layer_ids=[2],ple_embed_dim=32,ple_conv_kernel_size=4,ngram_size=3,heads_per_ngram=2,
 ngram_vocab_size_base=1000,make_ngram_vocab_size_divisible_by=8,split_ngram_parts=2,indexer_n_heads=2,indexer_head_dim=16,
 indexer_budget=64,indexer_compress_ratio=4,eos_token_id=1,tie_word_embeddings=False,max_position_embeddings=256,
 rope_parameters={"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5,"mrope_section":[2,1,1],"mrope_interleaved":True})
m=Qwen4MoeForCausalLM(cfg).eval()
for n,p in m.named_parameters():
    if p.dim()==1 and 'norm' in n: torch.nn.init.normal_(p,0,0.1)
print(sum(p.numel() for p in m.parameters()))
m.save_pretrained("tiny")
print([n for n,_ in m.named_parameters()][:40]); print([n for n,_ in m.named_buffers()])
