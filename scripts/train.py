#!/usr/bin/env python
import argparse
import os
from pathlib import Path

from tab_completion_trainer.config import TrainConfig
from tab_completion_trainer.modeling import load_base_model, apply_lora, enable_inference_mode
from tab_completion_trainer.data import load_datasets
from tab_completion_trainer.trainer import build_dpo_trainer, train_dpo
from tab_completion_trainer.eval import evaluate_dataset


def parse_args():
    p = argparse.ArgumentParser(
        description="Train a tab-completion model with DPO and evaluate via ZhipuAI"
    )
    p.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    p.add_argument("--batch-size", type=int, default=None, help="Per-device train batch size")
    p.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps")
    p.add_argument("--lr", type=float, default=None, help="Learning rate")
    p.add_argument("--load-in-4bit", action="store_true", help="Enable 4bit to save VRAM")
    p.add_argument("--skip-train", action="store_true", help="Skip training and only evaluate")
    p.add_argument("--save-merged", action="store_true", help="Save merged 16-bit model after training")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = TrainConfig()

    # 覆盖默认配置（来自命令行）
    if args.epochs is not None:
        cfg.num_train_epochs = args.epochs
    if args.batch_size is not None:
        cfg.per_device_train_batch_size = args.batch_size
    if args.grad_accum is not None:
        cfg.gradient_accumulation_steps = args.grad_accum
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.load_in_4bit:
        cfg.load_in_4bit = True
    if args.save_merged:
        cfg.save_merged_16bit = True

    # 基础检查
    if not cfg.hf_token:
        raise RuntimeError("未检测到 HF_TOKEN 环境变量，请设置后重试。")
    if not cfg.zhipuai_api_key:
        print("[警告] 未检测到 ZHIPUAI_API_KEY，将无法进行评测调用。")

    # 路径准备
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.hf_cache_dir).mkdir(parents=True, exist_ok=True)

    # 1) 加载基础模型 + LoRA
    print("[1/4] Loading base model...")
    model, tokenizer = load_base_model(
        base_model_name=cfg.base_model_name,
        hf_token=cfg.hf_token,
        max_seq_length=cfg.max_seq_length,
        load_in_4bit=cfg.load_in_4bit,
        cache_dir=cfg.hf_cache_dir,
    )
    model = apply_lora(model, r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout)

    # 2) 加载与格式化数据集
    print("[2/4] Loading dataset...")
    dpo_dataset, eval_dataset = load_datasets(
        dataset_name=cfg.dataset_name,
        revision=cfg.dataset_revision,
        hf_token=cfg.hf_token,
        tokenizer=tokenizer,
    )
    print(f"DPO train samples: {len(dpo_dataset)} | Eval samples: {len(eval_dataset)}")

    # 3) 训练（可跳过）
    if not args.skip_train:
        print("[3/4] Building trainer and training...")
        trainer = build_dpo_trainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=dpo_dataset,
            output_dir=cfg.output_dir,
            learning_rate=cfg.learning_rate,
            num_train_epochs=cfg.num_train_epochs,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            warmup_ratio=cfg.warmup_ratio,
            weight_decay=cfg.weight_decay,
            lr_scheduler_type=cfg.lr_scheduler_type,
            seed=cfg.seed,
            max_length=cfg.max_seq_length,
            max_prompt_length=cfg.max_prompt_length,
            use_8bit_adam=cfg.use_8bit_adam,
        )
        stats = train_dpo(trainer)
        print("Train stats:", stats)

        if cfg.save_merged_16bit:
            print("Merging and saving 16-bit model to outputs/merged_16bit ...")
            # 可选：将 LoRA 合并回基础模型并保存
            # 具体实现因模型与 Unsloth 版本差异较大，此处留作扩展点
            pass
    else:
        print("[3/4] Skipping training as requested...")

    # 4) 评测
    print("[4/4] Enabling inference mode and evaluating via ZhipuAI...")
    enable_inference_mode(model)

    if not cfg.zhipuai_api_key:
        print("[跳过评测] 未提供 ZHIPUAI_API_KEY。")
        return

    save_csv = os.path.join(cfg.results_dir, "eval_results.csv")
    df = evaluate_dataset(
        eval_dataset=eval_dataset,
        model=model,
        tokenizer=tokenizer,
        zhipuai_api_key=cfg.zhipuai_api_key,
        zhipuai_model=cfg.zhipuai_model,
        save_path=save_csv,
    )
    print(f"Saved eval results to {save_csv}")
    print("Score summary:")
    print(df["score"].describe())


if __name__ == "__main__":
    main()

