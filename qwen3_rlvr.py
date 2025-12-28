import os
import re
import random
from typing import Dict, List

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig, TaskType, get_peft_model
from swanlab.integration.transformers import SwanLabCallback

# ===================== #
# 0. Global config
# ===================== #

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_SEQ_LEN = 1024
SEED = 42

RESULTS_ROOT = "./logs"
RUN_NAME = "qwen3-0_6b-gsm8k-rlvr-think-answer"

RUN_DIR = os.path.join(RESULTS_ROOT, RUN_NAME)
OUTPUT_DIR = os.path.join(RUN_DIR, "checkpoints")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(SEED)


# ===================== #
# 1. Load tokenizer & model + LoRA
# ===================== #

print(">>> Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,   # If bf16 has issues, change to torch.float16
    device_map="auto",
    attn_implementation="flash_attention_2",
)

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    inference_mode=False,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


# ===================== #
# 2. GSM8K: split reasoning / final_answer
# ===================== #

def extract_reasoning_and_answer(example: Dict) -> Dict:
    """
    Split original GSM8K answer string into reasoning and final_answer.
    Format in HF gsm8k is usually:
      "<long reasoning>\n#### <final numeric answer>"
    """
    text = example["answer"]
    delim = "#### "
    if delim in text:
        reasoning, final_answer = text.split(delim, 1)
        example["reasoning"] = reasoning.strip()
        example["final_answer"] = final_answer.strip()
    else:
        example["reasoning"] = text.strip()
        example["final_answer"] = ""
    return example


print(">>> Loading GSM8K dataset...")
gsm8k = load_dataset("gsm8k", "main")
gsm8k = gsm8k.map(extract_reasoning_and_answer)

train_raw = gsm8k["train"].shuffle(seed=SEED)
print("Train size (raw):", len(train_raw))


# ===================== #
# 3. Build RL prompts (chat_template + <think>/<answer> instruction)
# ===================== #

def build_prompt(example: Dict) -> Dict:
    q = example["question"]

    # English instruction describing the required format
    user_content = (
        q
        + "\n\n"
          "Please solve this math problem step by step. "
          "First, write your full chain-of-thought inside <think>...</think>. "
          "Then, write only the final numeric answer inside <answer>...</answer>. "
          "The final answer must be a single Arabic numeral (e.g., 42) with no units or extra text."
    )

    conversation = [
        {"role": "user", "content": user_content}
    ]

    # For RL: we only provide the conversation up to the assistant start,
    # and let the model generate the assistant message.
    prompt = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True,
    )

    example["prompt"] = prompt
    return example


print(">>> Building RL prompts with chat template...")
train_ds = train_raw.map(build_prompt)

# Keep only fields needed by GRPOTrainer
train_ds = train_ds.remove_columns(
    [col for col in train_ds.column_names if col not in ["prompt", "final_answer"]]
)

print("Train size (RL):", len(train_ds))
print("Example prompt:")
print(train_ds[0]["prompt"])
print("Example final_answer:", train_ds[0]["final_answer"])


# ===================== #
# 4. Reward functions (RLVR)
# ===================== #

def format_reward_func(completions: List[str], **kwargs) -> List[float]:
    """
    Format reward:
    - +0.5 if <think>...</think> appears
    - +0.5 if <answer>...</answer> appears
    """
    rewards = []
    for text in completions:
        has_think = ("<think>" in text) and ("</think>" in text)
        has_answer = ("<answer>" in text) and ("</answer>" in text)

        r = 0.0
        if has_think:
            r += 0.5
        if has_answer:
            r += 0.5

        # 设置权重因子, 与正确性奖励不是1:1的关系
        r = r * 0.1
        rewards.append(r)
    return rewards


# Support numbers like 1,234.56
_ANSWER_NUM_PATTERN = re.compile(r"([\d,]+(?:\.\d+)?)")


def _normalize_number_str(s: str):
    """
    Extract and normalize the first numeric-looking substring in s.
    - Use regex ([\\d,]+(?:\\.\\d+)?)
    - Remove ',', '$', '%', 'g'
    Returns a cleaned string or None.
    """
    m = _ANSWER_NUM_PATTERN.search(s)
    if not m:
        return None

    num = m.group(1)
    for ch in [",", "$", "%", "g"]:
        num = num.replace(ch, "")
    return num


def correctness_reward_func(completions: List[str], final_answer: List[str], **kwargs) -> List[float]:
    """
    Correctness reward (aligned with GSM8K answer patterns):
    - For prediction: extract number from <answer>...</answer>, normalize.
    - For ground truth: extract number from final_answer, normalize.
    - Compare as floats with tolerance 1e-3.
    """
    rewards = []
    for text, gt in zip(completions, final_answer):
        # 1. Extract the <answer>...</answer> segment
        m_tag = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
        if not m_tag:
            rewards.append(0.0)
            continue

        ans_segment = m_tag.group(1).strip()

        # 2. Normalize prediction and ground truth
        pred_str = _normalize_number_str(ans_segment)
        gt_str = _normalize_number_str(gt)

        if pred_str is None or gt_str is None:
            rewards.append(0.0)
            continue

        try:
            pred_val = float(pred_str)
            gt_val = float(gt_str)
        except ValueError:
            rewards.append(0.0)
            continue

        rewards.append(1.0 if abs(pred_val - gt_val) < 1e-3 else 0.0)

    return rewards


reward_funcs = [format_reward_func, correctness_reward_func]


# ===================== #
# 5. GRPO config (single 4090)
# ===================== #

training_args = GRPOConfig(
    beta=0.01, # 开启kl约束
    output_dir=OUTPUT_DIR,
    run_name=RUN_NAME,

    learning_rate=2e-5,
    num_train_epochs=2,

    bf16=True,                          # If bf16 has issues, switch to fp16=False and use float16 in model
    per_device_train_batch_size=16,      # 0.6B + LoRA + 4 generations should be fine on 4090
    gradient_accumulation_steps=1,      # Effective batch size = 4 * 4 = 16
    num_generations=8,                  # Number of completions per prompt
    max_prompt_length=320,
    max_completion_length=320,

    logging_steps=1,
    save_steps=200,
    max_grad_norm=0.1,

    report_to="none",                   # You can change this to "wandb"/"swanlab" etc.
    seed=SEED,
)


SWANLAB_PROJECT = "Qwen3-0.6B-gsm8k-rlvr"
SWANLAB_EXPERIMENT = "Qwen3-0.6B-GSM8K-RLVR-think-answer"

swanlab_callback = SwanLabCallback(
    project=SWANLAB_PROJECT,
    experiment_name=SWANLAB_EXPERIMENT,
    description="Qwen3-0.6B on GSM8K with pure RLVR using <think>/<answer> format.",
    config={
        "model": MODEL_NAME,
        "dataset": "gsm8k/main",
        "train_size": len(train_ds),
        "lora_r": lora_config.r,
        "lora_alpha": lora_config.lora_alpha,
        "lora_dropout": lora_config.lora_dropout,
        "max_seq_len": MAX_SEQ_LEN,
        "learning_rate": training_args.learning_rate,
        "per_device_batch_size": training_args.per_device_train_batch_size,
        "gradient_accumulation_steps": training_args.gradient_accumulation_steps,
        "num_train_epochs": training_args.num_train_epochs,
        "num_generations": training_args.num_generations,
        "run_dir": RUN_DIR,
    },
)

# ===================== #
# 6. Build GRPOTrainer & train
# ===================== #

trainer = GRPOTrainer(
    model=model,
    processing_class=tokenizer,
    reward_funcs=reward_funcs,
    args=training_args,
    train_dataset=train_ds,
    callbacks=[swanlab_callback],
)

print(">>> Start GRPO training: Qwen3-0.6B + GSM8K + RLVR(<think>/<answer>)")
if torch.cuda.is_available():
    gpu_stats = torch.cuda.get_device_properties(0)
    print(f"GPU = {gpu_stats.name}, total memory = {round(gpu_stats.total_memory/1024/1024/1024, 2)} GB")

train_result = trainer.train()
print("Training finished:", train_result)


# ===================== #
# 7. Save LoRA adapter (or merged model)
# ===================== #

print(f"✅ RL checkpoints are saved in {OUTPUT_DIR}")

# Save only LoRA adapter
adapter_dir = os.path.join(OUTPUT_DIR, "lora_adapter")
trainer.model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)

# If you want a merged full model, uncomment below:
# merged_model = trainer.model.merge_and_unload()
# merged_dir = os.path.join(OUTPUT_DIR, "merged_model")
# merged_model.save_pretrained(merged_dir)
# tokenizer.save_pretrained(merged_dir)
# print(f"✅ Merged full model saved to {merged_dir}")

# ===================== #
# 7. 执行完后自动关机（AutoDL 封装脚本）
# ===================== #

os.system("/usr/bin/shutdown")
