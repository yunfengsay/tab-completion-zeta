from __future__ import annotations

from typing import Tuple
import pandas as pd
from tqdm import tqdm
from transformers import PreTrainedTokenizerBase
import torch
from zhipuai import ZhipuAI

from .data import format_example


def generate_model_output(
    events: str,
    input_text: str,
    model,
    tokenizer: PreTrainedTokenizerBase,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
):
    """使用当前微调模型生成答案（与原笔记的推理流程一致）。"""
    prompt = format_example(events, input_text, "")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs = tokenizer([prompt], return_tensors="pt").to(device)
    prompt_len = inputs.input_ids.shape[1]
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        use_cache=True,
        do_sample=False,
    )
    text = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)
    return text


def _extract_text_from_zhipu(choice_message_content) -> str:
    """兼容不同 SDK 版本的返回结构，将 message.content 解析成纯文本。"""
    content = choice_message_content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # 新版 SDK 可能返回 [{"type":"text","text":"..."}, ...]
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(item.get("text", ""))
            else:
                parts.append(str(item))
        return "".join(parts)
    # 兜底
    return str(content)


def get_score_zhipu(
    model_output: str,
    assertions: str,
    client: ZhipuAI,
    model_name: str = "glm-4.5",
    temperature: float = 0.0,
    max_tokens: int = 1000,
) -> tuple[float, str]:
    """用 ZhipuAI 的 glm-4.5 对模型输出进行打分（0~5）。

    评分提示词逻辑对齐原笔记里的 Anthropic 版本，保证可比性。
    """
    prompt = f"""Your task is to help me grade code test output.

Here is the test output:

```
{model_output}
```

Now, help me score the test output using the following criteria:

{assertions}

Based on these criteria, give the test output a score between 0 and 5.

- 0 means: test output doesn't meet any criteria
- 5 means: test output meets all criteria
- If the test output does not contain any of the text I said it "must" include, grade it 0.
- First, perform a short, succinct analysis of how the test output meets the criteria.
- On the last line of your response, write the grade as a single number. Nothing else.
- Always end with a grade. The last line must be a number between 0 and 5.
"""

    resp = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    try:
        choice = resp.choices[0]
        full_text = _extract_text_from_zhipu(choice.message.content)
        last_line = full_text.strip().split("\n")[-1]
        score = float(last_line)
    except Exception:
        full_text = str(getattr(resp, "choices", resp))
        score = 0.0
    return score, full_text


def evaluate_dataset(
    eval_dataset,
    model,
    tokenizer: PreTrainedTokenizerBase,
    zhipuai_api_key: str,
    zhipuai_model: str = "glm-4.5",
    save_path: str | None = None,
):
    """对 eval 数据集逐条生成，再调用 ZhipuAI 打分。返回 DataFrame。

    - 如果 save_path 不为空，会保存为 CSV。
    """
    client = ZhipuAI(api_key=zhipuai_api_key)

    rows = []
    for item in tqdm(eval_dataset, desc="Evaluating"):
        model_out = generate_model_output(item["events"], item["input"], model, tokenizer)
        score, resp_text = get_score_zhipu(
            model_output=model_out,
            assertions=item["assertions"],
            client=client,
            model_name=zhipuai_model,
        )
        rows.append(
            {
                "events": item["events"],
                "input": item["input"],
                "model_output": model_out,
                "assertions": item["assertions"],
                "score": score,
                "full_response": resp_text,
            }
        )

    df = pd.DataFrame(rows)
    if save_path:
        df.to_csv(save_path, index=False)
    return df
