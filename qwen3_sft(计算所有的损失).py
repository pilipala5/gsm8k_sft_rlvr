import os
from typing import Dict, List

import torch
from datasets import load_dataset, Dataset

from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, TaskType, get_peft_model

from swanlab.integration.transformers import SwanLabCallback


# ===================== #
# 0. 全局配置（统一放这里）
# ===================== #

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_SEQ_LEN = 1024
SEED = 42

RESULTS_ROOT = "./logs"
RUN_NAME = "qwen3-0_6b-gsm8k-lora-sft"

RUN_DIR = os.path.join(RESULTS_ROOT, RUN_NAME)
SFT_OUTPUT_DIR = os.path.join(RUN_DIR, "checkpoints")  # Trainer 的 output_dir

os.makedirs(SFT_OUTPUT_DIR, exist_ok=True)

# Deepspeed 配置文件（照抄你原来的）
# DS_CONFIG = "ds_z2_offload_config.json"

SWANLAB_PROJECT = "Qwen3-0.6B-gsm8k-sft"
SWANLAB_EXPERIMENT = "Qwen3-0.6B-GSM8K-CoT"

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ===================== #
# 1. 加载模型 & tokenizer
# ===================== #

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,  # 和 SFTConfig 里的 fp16=True 对齐
    device_map="auto",
)

# LoRA 配置：参考你贴的那版
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False,  # 训练模式
    r=8,                   # LoRA 秩
    lora_alpha=16,
    lora_dropout=0.1,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


# ===================== #
# 2. GSM8K：拆 reasoning / final_answer
# ===================== #

def extract_reasoning_and_answer(example: Dict) -> Dict:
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


print(">>> 加载 GSM8K 数据集...")
gsm8k = load_dataset("gsm8k", "main")
gsm8k = gsm8k.map(extract_reasoning_and_answer)

train_raw = gsm8k["train"].shuffle(seed=SEED)
eval_raw = gsm8k["test"]


# ===================== #
# 3. 构造对话，并显式 apply_chat_template → text
# ===================== #

def generate_conversation(examples: Dict) -> Dict:
    qs = examples["question"]
    rs = examples["reasoning"]
    ans = examples["final_answer"]

    conversations: List[List[Dict]] = []
    for q, r, a in zip(qs, rs, ans):
        conversations.append([
            {"role": "user", "content": q},
            {
                "role": "assistant",
                "content": f"<think>{r}</think>\n<answer>{a}</answer>",
            },
        ])
    return {"conversations": conversations}


def make_text_dataset(split_ds):
    conv_ds = split_ds.map(generate_conversation, batched=True)

    conversations = conv_ds["conversations"]   # List[List[Dict]]
    texts = [
        tokenizer.apply_chat_template(
            conv,
            tokenize=False,
            add_generation_prompt=False,  # SFT 场景：包含 assistant 全部内容
        )
        for conv in conversations
    ]

    return Dataset.from_dict({"text": texts})


print(">>> 构造 train / eval 文本（已套用 chat_template）...")
train_ds = make_text_dataset(train_raw)
eval_ds = make_text_dataset(eval_raw)

print("Train size:", len(train_ds), "Eval size:", len(eval_ds))
print("示例 text：")
print(train_ds[0]["text"])


# ===================== #
# 4. SFT 超参数
# ===================== #

sft_config = SFTConfig(
    output_dir=SFT_OUTPUT_DIR,
    per_device_train_batch_size=16,
    gradient_accumulation_steps=2,
    warmup_steps=5,
    num_train_epochs=5,
    learning_rate=1e-4,
    logging_steps=5,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=3407,
    report_to="none",
    fp16=True,
    max_grad_norm=1.0,
    logging_first_step=5,
    save_steps=100,

    # 🔹 关键：启用 eval
    eval_strategy="steps",   # 或 "epoch"
    eval_steps=100,          # 每 100 个优化 step 跑一次 eval
    save_strategy="steps",   # 可选：和 save_steps 对齐
)




# ===================== #
# 4.5 SwanLab Callback
# ===================== #

swanlab_callback = SwanLabCallback(
    project=SWANLAB_PROJECT,
    experiment_name=SWANLAB_EXPERIMENT,
    description="Qwen3-0.6B 在 GSM8K 上做带 <think>/<answer> 的 CoT LoRA 微调。",
    config={
        "model": MODEL_NAME,
        "dataset": "gsm8k/main",
        "train_data_number": len(train_ds),
        "lora_rank": lora_config.r,
        "lora_alpha": lora_config.lora_alpha,
        "lora_dropout": lora_config.lora_dropout,
        "max_seq_len": MAX_SEQ_LEN,
        "learning_rate": sft_config.learning_rate,
        "per_device_batch_size": sft_config.per_device_train_batch_size,
        "gradient_accumulation_steps": sft_config.gradient_accumulation_steps,
        "num_train_epochs": sft_config.num_train_epochs,
        "run_dir": RUN_DIR,
    },
)


# ===================== #
# 5. 构造 SFTTrainer 并训练
# ===================== #

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    args=sft_config,
    callbacks=[swanlab_callback],
)

print(">>> 开始训练 Qwen3-0.6B + GSM8K + LoRA")
gpu_stats = torch.cuda.get_device_properties(0)
print(f"GPU = {gpu_stats.name}, 总显存 = {round(gpu_stats.total_memory/1024/1024/1024, 2)} GB")

train_result = trainer.train()
print("训练结束:", train_result)


# ===================== #
# 6. 保存最终 LoRA 权重
# ===================== #
print(f"✅ 训练中间 checkpoint 保存在 {SFT_OUTPUT_DIR}")


# ===================== #
# 7. 执行完后自动关机（AutoDL 封装脚本）
# ===================== #

os.system("/usr/bin/shutdown")
