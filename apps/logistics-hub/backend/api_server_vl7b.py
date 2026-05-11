"""
Qwen2.5-VL-7B-Instruct 推理服务（端口 8001）
============================================
与现有 14B 服务 (端口 8000) 并行，互不干扰。

启动：
  conda activate agent
  python /root/autodl-tmp/Agent/scripts/backend/api_server_vl7b.py

验证：
  curl http://127.0.0.1:8001/api/v1/health
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from typing import List

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

# ── 配置 ──────────────────────────────────────────────────────
BASE_MODEL_PATH = "/root/autodl-tmp/Agent/models/qwen/Qwen2.5-VL-7B-Instruct"
LORA_PATH = os.environ.get("QWEN_VL7B_LORA", "")

tokenizer = None
model = None
gpu_semaphore = None
device = "cuda" if torch.cuda.is_available() else "cpu"


# ── 请求模型 ──────────────────────────────────────────────────
class ChatRequest(BaseModel):
    prompt: str
    temperature: float = 0.3
    max_tokens: int = 4096
    use_rag: bool = False


class Message(BaseModel):
    role: str
    content: str


class BotRequest(BaseModel):
    messages: List[Message]
    temperature: float = 0.3
    max_tokens: int = 4096
    use_rag: bool = False


# ── 系统提示词 ────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "你是一位国家物流枢纽评审专家，隶属于国家发改委物流枢纽建设评价体系。"
    "你的任务是基于结构化的排名数据和维度得分，生成专业、严谨、可汇报的分析报告。"
    "输出必须使用 Markdown 格式。请严格按用户要求的结构和字数要求输出。"
    "数据为真实评价引擎计算结果，严禁编造或修改任何数值。"
)


# ── 模型加载 ──────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, model, device, gpu_semaphore

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("=" * 60)
    print("🚀 Qwen2.5-VL-7B-Instruct API Server 启动中...")
    print(f"   模型: {BASE_MODEL_PATH}")
    print(f"   LoRA: {LORA_PATH or '无'}")
    print(f"   设备: {device}")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_PATH, trust_remote_code=True, use_fast=True,
    )

    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
        "low_cpu_mem_usage": True,
    }

    if device == "cuda":
        model_kwargs["torch_dtype"] = torch.bfloat16
    else:
        model_kwargs["torch_dtype"] = torch.float32
        model_kwargs.pop("device_map", None)

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH, **model_kwargs
    ).eval()

    if LORA_PATH and os.path.isdir(LORA_PATH):
        try:
            from peft import PeftModel
            print(f"🔧 加载 LoRA: {LORA_PATH}")
            model = PeftModel.from_pretrained(base_model, LORA_PATH).eval()
            print("✅ LoRA 加载成功")
        except Exception as e:
            print(f"⚠️ LoRA 加载失败，回退基础模型: {e}")
            model = base_model
    else:
        model = base_model

    if device != "cuda":
        model = model.to(device)

    gpu_semaphore = asyncio.Semaphore(1)

    if device == "cuda":
        mem = torch.cuda.memory_allocated() / 1024 / 1024
        print(f"📊 GPU 显存占用: {mem:.0f} MB")

    print("✅ 模型就绪，API 可用。")
    yield
    print("🛑 服务关闭。")


app = FastAPI(title="VL-7B LLM API", version="2.0.0", lifespan=lifespan)


# ── 健康检查 ──────────────────────────────────────────────────
@app.get("/api/v1/health")
def health():
    info = {
        "status": "ok",
        "service": "vl7b-llm-api",
        "provider": "qwen2.5-vl-7b-instruct",
        "device": device,
        "dtype": "bf16" if device == "cuda" else "fp32",
        "base_model": BASE_MODEL_PATH,
        "lora": LORA_PATH or None,
    }
    if device == "cuda":
        info["gpu_memory_mb"] = round(torch.cuda.memory_allocated() / 1024 / 1024)
    return info


# ── 核心推理 ──────────────────────────────────────────────────
def _generate(messages: list[dict], temperature: float, max_tokens: int) -> str:
    if tokenizer is None or model is None:
        raise RuntimeError("模型未加载")

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    do_sample = temperature > 0
    gen_kwargs = {
        "max_new_tokens": max_tokens,
        "do_sample": do_sample,
        "repetition_penalty": 1.02,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.85

    with torch.inference_mode():
        outputs = model.generate(**inputs, **gen_kwargs)

    return tokenizer.decode(
        outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True
    ).strip()


# ── /api/v1/generate ──────────────────────────────────────────
@app.post("/api/v1/generate")
async def generate_text(req: ChatRequest):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": req.prompt},
    ]
    async with gpu_semaphore:
        resp = await asyncio.wait_for(
            asyncio.to_thread(_generate, messages, req.temperature, req.max_tokens),
            timeout=600,
        )
    return {"status": "success", "response": resp}


# ── /api/v1/chat ──────────────────────────────────────────────
@app.post("/api/v1/chat")
async def chat_bot(req: BotRequest):
    try:
        total = sum(len(m.content) for m in req.messages)
        if total > 20000:
            return {"status": "error", "message": f"输入过长 ({total} chars)"}

        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for m in req.messages:
            if m.role in ("system", "user", "assistant"):
                msgs.append({"role": m.role, "content": m.content})

        async with gpu_semaphore:
            resp = await asyncio.wait_for(
                asyncio.to_thread(_generate, msgs, req.temperature, req.max_tokens),
                timeout=600,
            )

        del msgs[0]
        msgs.append({"role": "assistant", "content": resp})
        return {"status": "success", "response": resp, "messages": msgs}
    except asyncio.TimeoutError:
        return {"status": "error", "message": "生成超时"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
