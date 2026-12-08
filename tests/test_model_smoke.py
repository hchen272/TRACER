"""Exercise real Qwen2.5-VL/PEFT APIs with a tiny randomly initialized model.

No public or project weights are downloaded. This validates execution and
causal token indexing, not recognition quality or published GPU throughput.
"""
import pytest


def test_tiny_qwen_multimodal_lora_update_and_reload(tmp_path):
    torch = pytest.importorskip('torch')
    pytest.importorskip('transformers')
    pytest.importorskip('peft')
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model, PeftModel
    from tracer.model import logprobs, selected_logprobs, trainable_parameters

    torch.manual_seed(42)
    torch.set_num_threads(2)
    config = Qwen2_5_VLConfig(
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=128,
                         rope_scaling={'rope_type': 'default', 'mrope_section': [1, 1, 2]}),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
                           out_hidden_size=32, fullatt_block_indexes=[0]),
        image_token_id=60, video_token_id=61, vision_start_token_id=58,
        vision_end_token_id=59, eos_token_id=2, pad_token_id=0,
    )
    config._attn_implementation = 'sdpa'
    base = Qwen2_5_VLForConditionalGeneration(config)
    base_state = {n:v.detach().clone() for n,v in base.state_dict().items()}
    targets = [n for n,_ in base.named_modules() if 'language_model' in n
               and n.rsplit('.', 1)[-1] in {'q_proj', 'k_proj', 'v_proj', 'o_proj'}]
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.,
                                         target_modules=targets, task_type='CAUSAL_LM'))
    model.eval()
    params = trainable_parameters(model)
    visual = {n:p.detach().clone() for n,p in model.named_parameters() if 'visual' in n}
    inputs = dict(input_ids=torch.tensor([[1, 58, 60, 59, 7]]),
                  attention_mask=torch.ones(1, 5, dtype=torch.long),
                  pixel_values=torch.randn(4, 3 * 2 * 14 * 14),
                  image_grid_thw=torch.tensor([[1, 2, 2]]))
    tail = torch.tensor([8, 9, 2])
    all_logp = logprobs(model, inputs, tail)
    selected = selected_logprobs(model, inputs, tail, [0, 2])
    torch.testing.assert_close(selected, all_logp[[0, 2]])
    optimizer = torch.optim.AdamW([p for _,p in params], lr=.01)
    (-all_logp.mean()).backward()
    assert all(p.grad is None for n,p in model.named_parameters() if 'visual' in n)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for _,p in params)
    optimizer.step()
    for name, value in model.named_parameters():
        if name in visual:
            torch.testing.assert_close(value, visual[name], rtol=0, atol=0)
    model.save_pretrained(tmp_path / 'adapter')
    fresh = Qwen2_5_VLForConditionalGeneration(config)
    fresh.load_state_dict(base_state)
    reloaded = PeftModel.from_pretrained(fresh, tmp_path / 'adapter').eval()
    with torch.no_grad():
        torch.testing.assert_close(logprobs(model, inputs, tail), logprobs(reloaded, inputs, tail))
        generated = reloaded.generate(**inputs, max_new_tokens=2, do_sample=False)
    assert generated.shape[1] > inputs['input_ids'].shape[1]
