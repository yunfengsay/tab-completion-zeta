from dataclasses import dataclass
import os


@dataclass
class TrainConfig:
    """训练与评测的核心配置（新手友好注释）。

    - 你可以在命令行里覆盖大部分参数（见 scripts/train.py）。
    - API/Token 建议走环境变量，避免泄露到代码仓库。
    """

    # 环境变量（请提前导出）：
    hf_token: str = os.environ.get("HF_TOKEN", "")
    zhipuai_api_key: str = os.environ.get("ZHIPUAI_API_KEY", "")

    # 模型与数据：
    base_model_name: str = "zed-industries/zeta-sft"  # 参考原笔记
    dataset_name: str = "zed-industries/zeta"
    dataset_revision: str = "bebbb4d"  # 与原笔记一致，便于复现

    # 路径设置：
    hf_cache_dir: str = os.environ.get("HF_CACHE_DIR", "hf_cache")
    output_dir: str = os.environ.get("OUTPUT_DIR", "outputs")
    results_dir: str = os.environ.get("RESULTS_DIR", "results")

    # 训练超参数（可根据显存调整）：
    max_seq_length: int = 4096
    max_prompt_length: int = 2048
    learning_rate: float = 6e-5
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    warmup_ratio: float = 0.1
    weight_decay: float = 0.0
    lr_scheduler_type: str = "linear"
    seed: int = 42
    use_8bit_adam: bool = True  # 与原文一致，节省显存

    # LoRA/Unsloth 相关：
    lora_r: int = 32
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    load_in_4bit: bool = False  # 显存紧张可以改为 True

    # ZhipuAI 评测：
    zhipuai_model: str = os.environ.get("ZHIPUAI_MODEL", "glm-4.5")
    eval_temperature: float = 0.0
    eval_max_tokens: int = 1000

    # 保存：
    save_merged_16bit: bool = False  # 如需合并保存可设 True

