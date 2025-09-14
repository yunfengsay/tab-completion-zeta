from typing import Tuple
from unsloth import FastLanguageModel
import torch


def load_base_model(
    base_model_name: str,
    hf_token: str,
    max_seq_length: int = 4096,
    dtype=None,
    load_in_4bit: bool = False,
    cache_dir: str | None = None,
):
    """加载基础模型与 tokenizer（基于 Unsloth 封装）。

    - dtype: None 表示由 Unsloth 自动选择；也可手动指定 float16/bfloat16。
    - load_in_4bit: 显存紧张时设置为 True 以减少显存占用。
    """
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model_name,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
        token=hf_token,
        cache_dir=cache_dir,
    )
    return model, tokenizer


def apply_lora(
    model,
    r: int = 32,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
):
    """在目标层注入 LoRA 适配器（与原笔记一致的模块集合）。"""
    model = FastLanguageModel.get_peft_model(
        model,
        r=r,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
        loftq_config=None,
    )
    return model


def enable_inference_mode(model):
    """切换为推理模式以便更快地生成。"""
    FastLanguageModel.for_inference(model)
    return model

