"""An offline tiny real Qwen2.5-VL forward verifies the pinned Transformers/PEFT API."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from tracer.model import new_lora_model, logprobs, selected_logprobs, trainable_parameters, load_model


def test_real_qwen_logits_selection_lora_and_adapter_roundtrip(tmp_path):
    torch.set_num_threads(2)
    configuration = Qwen2_5_VLConfig(
        text_config={"vocab_size":512, "hidden_size":32, "intermediate_size":64,
                     "num_hidden_layers":2, "num_attention_heads":4, "num_key_value_heads":2,
                     "max_position_embeddings":128,
                     "rope_scaling":{"rope_type":"default", "mrope_section":[1,1,2]}},
        vision_config={"depth":1,"hidden_size":32,"intermediate_size":64,
                       "num_heads":4,"in_channels":3,"patch_size":2,
                       "spatial_merge_size":2,"temporal_patch_size":1,
                       "out_hidden_size":32,"window_size":4,"fullatt_block_indexes":[0]},
        image_token_id=509, video_token_id=510, vision_start_token_id=511,
    )
    path = tmp_path / "model"
    Qwen2_5_VLForConditionalGeneration(configuration).save_pretrained(path)
    config = {"_root":tmp_path, "model_path":"model", "device":"cpu", "dtype":"float32",
              "sft":{"lora_rank":2,"lora_alpha":4,"lora_dropout":0.0}}
    model = new_lora_model(config)
    params = trainable_parameters(model)
    assert all("visual" not in name and ".lora_" in name for name,_ in params)
    model.eval()
    inputs = {"input_ids":torch.tensor([[1,2,3]]), "attention_mask":torch.ones(1,3,dtype=torch.long)}
    tail = torch.tensor([4,5,6])
    full = logprobs(model, inputs, tail)
    selected = selected_logprobs(model, inputs, tail, [0,2])
    assert torch.allclose(full[[0,2]], selected, atol=1e-5)
    model.train()
    (-logprobs(model, inputs, tail).mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for _,p in params)
    model.eval()
    expected = logprobs(model, inputs, tail).detach()
    adapter = tmp_path / "adapter"; model.save_pretrained(adapter)
    reloaded = load_model(config, adapter=adapter)
    assert not any(p.requires_grad for p in reloaded.parameters())
    assert torch.allclose(logprobs(reloaded, inputs, tail), expected, atol=1e-5)
