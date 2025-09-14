**Tab Completion DPO Training (with ZhipuAI eval)**

-目标-
- 用 DPO 方法训练一个“代码 Tab 补全/编辑”模型（基于 Unsloth + TRL）。
- 使用 Hugging Face 数据集 `zed-industries/zeta`，并按论文/脚本格式生成 Prompt。
- 评测阶段将原脚本中的 Anthropic/Claude 调用改为 ZhipuAI 的 Python SDK（模型 `glm-4.5`）。

请注意：本仓库示例重点在于训练流程与评测对接，实际训练需要一台具备 CUDA 的 GPU 机器以及合适的显存。

**快速开始**

- 环境准备
  - Python 3.10+
  - NVIDIA GPU + CUDA（推荐，CPU 基本不可行）
  - 安装依赖：`pip install -r requirements.txt`
  - 设置环境变量：
    - `HF_TOKEN`：有权限访问/推送模型与数据集的 Hugging Face Token。
    - `ZHIPUAI_API_KEY`：智谱 AI 平台 API Key（https://open.bigmodel.cn/ 申请）。

- 运行训练与评测
  - 训练+评测：
    - `python scripts/train.py --epochs 1 --batch-size 4`
  - 仅评测（跳过训练，使用加载的权重）：
    - `python scripts/train.py --skip-train`

输出默认位于 `outputs/` 与 `results/` 目录。

**项目结构**

- `notebooks/dpo.ipynb`：来源脚本，供参考与对齐。
- `tab_completion_trainer/`
  - `config.py`：超参数与路径等配置。
  - `data.py`：加载并格式化 `zed-industries/zeta` 数据集，构造 DPO 所需字段。
  - `modeling.py`：使用 Unsloth 加载基础模型并注入 LoRA。
  - `trainer.py`：封装 DPOTrainer 的创建与训练过程。
  - `eval.py`：评测逻辑；使用 ZhipuAI SDK(`glm-4.5`) 对生成结果打分。
- `scripts/train.py`：命令行入口，串起训练与评测。

**重要说明（新手友好注释）**

- DPO（Direct Preference Optimization）：一种基于偏好数据的对齐训练方法，需要数据集中提供“chosen vs rejected”的成对偏好。
- Unsloth：社区提供的高效微调工具，封装了很多针对长上下文/LoRA 的优化。
- 评测环节：本项目参考原脚本思路，使用外部强模型对“模型输出 vs 断言”进行打分；这里我们将 Claude 替换为 `glm-4.5`。
- 生产中建议准备更系统的自动化评测，避免单次打分的偶然性（可多次采样/多数投票/规则校验等）。

**常见问题**

- CUDA/驱动问题：请先确保 `torch` CUDA 版本与你的驱动匹配；或直接参考 PyTorch 官网的安装指令。
- 显存不足：尝试 `--batch-size 1`、开启 4bit（`load_in_4bit=True`）或降低 LoRA `rank`。
- 网络访问：首次运行会从 Hugging Face 拉取模型/数据，需网络可用且 `HF_TOKEN` 有效。

**后续**

- 你可以在训练完成后增加 `push_to_hub` 流程，将合并权重上传到你自己的仓库。
- 如需切换评测模型，只要改 `ZHIPUAI_MODEL`（默认 `glm-4.5`）。

