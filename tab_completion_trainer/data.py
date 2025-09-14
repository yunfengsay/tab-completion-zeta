from typing import Dict, Any
from datasets import load_dataset, Dataset
from transformers import PreTrainedTokenizerBase


# 与笔记对齐的 Prompt 模板（新手友好注释）：
# - 任务：根据“用户的编辑事件（events）与用户给出的片段（input）”，在光标范围内生成合理的补全/重写。
ALPACA_PROMPT = """### Instruction:
You are a code completion assistant and your task is to analyze user edits and then rewrite an excerpt that the user provides, suggesting the appropriate edits within the excerpt, taking into account the cursor location.

### User Edits:

{}

### User Excerpt:

{}

### Response:

{}
"""

ORIGINAL_START_MARKER = "<|editable_region_start|>"
ORIGINAL_END_MARKER = "<|editable_region_end|>"


def format_example(events: str, input_text: str, output: str) -> str:
    """将样本三元组组织为大模型输入的 prompt 文本。"""
    return ALPACA_PROMPT.format(events, input_text, output)


def _formatting_prompts_func(examples: Dict[str, Any], eos_token: str) -> Dict[str, Any]:
    """将原数据集字段映射为 DPO 所需的 prompt/chosen/rejected。

    - chosen 与 rejected 都需要附加 EOS，否则生成可能不会正确终止。
    - 只截取从 editable_region_start 起始的“聚焦区域”，贴近原笔记处理。
    """
    events_list = examples["events"]
    inputs_list = examples["input"]
    outputs_list = examples["output"]
    rejecteds_list = examples["rejected"]

    chosen_texts, rejected_texts, prompt_texts = [], [], []

    for events, input_text, output, rejected in zip(
        events_list, inputs_list, outputs_list, rejecteds_list
    ):
        out_start = output.find(ORIGINAL_START_MARKER)
        output_focused = output[out_start:]

        rej_start = rejected.find(ORIGINAL_START_MARKER)
        rejected_focused = rejected[rej_start:]

        prompt_texts.append(format_example(events, input_text, ""))
        chosen_texts.append(output_focused + eos_token)
        rejected_texts.append(rejected_focused + eos_token)

    return {"prompt": prompt_texts, "chosen": chosen_texts, "rejected": rejected_texts}


def _filter_long_sequences(examples: Dict[str, Any], tokenizer: PreTrainedTokenizerBase) -> bool:
    full_chosen = tokenizer(examples["prompt"] + examples["chosen"])
    full_rej = tokenizer(examples["prompt"] + examples["rejected"])
    prompt = tokenizer(examples["prompt"])
    return (
        len(full_chosen["input_ids"]) <= 4096
        and len(full_rej["input_ids"]) <= 4096
        and len(prompt["input_ids"]) <= 2048
    )


def load_datasets(dataset_name: str, revision: str, hf_token: str, tokenizer: PreTrainedTokenizerBase):
    """加载 zed-industries/zeta 数据集，并做 DPO 所需的字段映射与长度过滤。

    返回：(dpo_dataset, eval_dataset)
    """
    dataset = load_dataset(dataset_name, token=hf_token, revision=revision)

    # 批量映射，构造 prompt/chosen/rejected
    eos = tokenizer.eos_token
    dataset = dataset.map(lambda ex: _formatting_prompts_func(ex, eos), batched=True)

    # DPO 训练子集 + 评测子集
    dpo_dataset = dataset["dpo"].filter(lambda ex: _filter_long_sequences(ex, tokenizer))
    eval_dataset: Dataset = dataset["eval"]

    return dpo_dataset, eval_dataset

