from dataclasses import asdict
from typing import Optional
from transformers import TrainingArguments
from trl import DPOTrainer, DPOConfig
from unsloth import PatchDPOTrainer, is_bfloat16_supported


def build_dpo_trainer(
    model,
    tokenizer,
    train_dataset,
    output_dir: str,
    learning_rate: float,
    num_train_epochs: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    warmup_ratio: float,
    weight_decay: float,
    lr_scheduler_type: str,
    seed: int,
    max_length: int,
    max_prompt_length: int,
    use_8bit_adam: bool = True,
):
    """构建 DPOTrainer。需先 Patch DPO 以匹配 Unsloth 的优化。"""
    PatchDPOTrainer()

    optim = "adamw_8bit" if use_8bit_adam else "adamw_torch"

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=DPOConfig(
            per_device_train_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_ratio=warmup_ratio,
            num_train_epochs=num_train_epochs,
            learning_rate=learning_rate,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            logging_steps=1,
            optim=optim,
            weight_decay=weight_decay,
            lr_scheduler_type=lr_scheduler_type,
            seed=seed,
            output_dir=output_dir,
            report_to="none",
        ),
        beta=0.1,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        max_length=max_length,
        max_prompt_length=max_prompt_length,
    )

    return trainer


def train_dpo(trainer) -> dict:
    """启动训练并返回训练统计结果。"""
    stats = trainer.train()
    return stats.metrics if hasattr(stats, "metrics") else {}

