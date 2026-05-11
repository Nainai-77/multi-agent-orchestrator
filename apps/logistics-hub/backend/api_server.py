from __future__ import annotations
import asyncio
import sys
import types
import importlib.machinery
from contextlib import asynccontextmanager
from typing import List


def _install_torchvision_stub_if_broken() -> None:
    try:
        import torchvision  # noqa: F401
        return
    except Exception:
        pass

    def _module(name: str):
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        return m

    tv = _module("torchvision")
    transforms = _module("torchvision.transforms")
    transforms_v2 = _module("torchvision.transforms.v2")
    transforms_v2_functional = _module("torchvision.transforms.v2.functional")
    io = _module("torchvision.io")
    datasets = _module("torchvision.datasets")
    models = _module("torchvision.models")
    ops = _module("torchvision.ops")
    utils = _module("torchvision.utils")
    meta = _module("torchvision._meta_registrations")

    class InterpolationMode:
        NEAREST = "nearest"
        NEAREST_EXACT = "nearest_exact"
        BOX = "box"
        BILINEAR = "bilinear"
        HAMMING = "hamming"
        BICUBIC = "bicubic"
        LANCZOS = "lanczos"

    transforms.InterpolationMode = InterpolationMode
    transforms.v2 = transforms_v2
    transforms_v2.functional = transforms_v2_functional

    tv.transforms = transforms
    tv.io = io
    tv.datasets = datasets
    tv.models = models
    tv.ops = ops
    tv.utils = utils
    tv._meta_registrations = meta

    for name, mod in {
        "torchvision": tv,
        "torchvision.transforms": transforms,
        "torchvision.transforms.v2": transforms_v2,
        "torchvision.transforms.v2.functional": transforms_v2_functional,
        "torchvision.io": io,
        "torchvision.datasets": datasets,
        "torchvision.models": models,
        "torchvision.ops": ops,
        "torchvision.utils": utils,
        "torchvision._meta_registrations": meta,
    }.items():
        sys.modules[name] = mod


_install_torchvision_stub_if_broken()

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForImageTextToText, AutoTokenizer
import uvicorn

# ============================================================
# 改动 1：换 VL-7B，去掉 LoRA 和量化相关 import
# ============================================================
BASE_MODEL_PATH = "/root/autodl-tmp/Agent/models/qwen/Qwen2.5-VL-7B-Instruct"

# 全局变量占位
tokenizer = None
model = None
gpu_semaphore = None
device = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 改动 2：max_tokens 从 1024 → 4096
# ============================================================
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


SYSTEM_PROMPT = "你是一位国家物流枢纽评审专家助手，请结合物流枢纽评价、排名、DEA效率诊断和项目落地要求，专业、准确、简洁地回答问题。"


# ============================================================
# 改动 3：去掉 LoRA 加载和 4-bit 量化，改 bf16 全精度
# ============================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, model, device, gpu_semaphore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 正在加载 Qwen2.5-VL-7B-Instruct bf16 全精度（device={device}）")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_PATH, trust_remote_code=True, use_fast=True,
    )

    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto" if device == "cuda" else None,
        "low_cpu_mem_usage": True,
    }

    if device == "cuda":
        # bf16 全精度 — 7B 约 14GB，RTX 4080 32GB 无压力
        model_kwargs["torch_dtype"] = torch.bfloat16
    else:
        model_kwargs["torch_dtype"] = torch.float32
        model_kwargs.pop("device_map", None)

    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_PATH, **model_kwargs
    ).eval()
    if device != "cuda":
        model = model.to(device)

    # GPU并发锁
    gpu_semaphore = asyncio.Semaphore(1)
    print("✅ Qwen2.5-VL-7B-Instruct bf16 加载完毕！API 服务已就绪。")
    yield
    print("🛑 服务关闭，释放资源。")


app = FastAPI(title="国家物流枢纽 Qwen VL-7B API", lifespan=lifespan)


# ============================================================
# 改动 4：health 接口更新 provider 名
# ============================================================
@app.get("/api/v1/health")
def health():
    info = {
        "status": "ok",
        "service": "local-llm-api",
        "provider": "qwen2.5-vl-7b-instruct",
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "base_model": BASE_MODEL_PATH,
    }
    if device == "cuda":
        info["gpu_memory_mb"] = round(torch.cuda.memory_allocated() / 1024 / 1024)
    return info


# 以下三个接口：/api/v1/generate、/api/v1/chat、_generate 完全不变
def _generate(messages: list[dict], temperature: float, max_tokens: int) -> str:
    if tokenizer is None or model is None:
        raise RuntimeError("model is not loaded")

    inputs_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([inputs_text], return_tensors="pt").to(
        model.device if hasattr(model, "device") else device
    )

    do_sample = temperature > 0
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature if do_sample else None,
            top_p=0.8 if do_sample else None,
            do_sample=do_sample,
            repetition_penalty=1.02,  # 稍微降低，减少 token 浪费
        )

    return tokenizer.decode(
        outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True
    ).strip()


@app.post("/api/v1/generate")
def generate_text(req: ChatRequest):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": req.prompt},
    ]
    response = _generate(messages, req.temperature, req.max_tokens)
    messages.append({"role": "assistant", "content": response})
    return {"status": "success", "response": response, "messages": messages}


@app.post("/api/v1/chat")
async def chat_bot(req: BotRequest):

    try:

        MAX_INPUT_CHARS = 12000

        total_chars = sum(len(msg.content) for msg in req.messages)

        if total_chars > MAX_INPUT_CHARS:
            return {
                "status": "error",
                "message": "输入过长"
            }

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        for msg in req.messages:

            if msg.role in {"system", "user", "assistant"}:

                messages.append({
                    "role": msg.role,
                    "content": msg.content
                })

        async with gpu_semaphore:

            response = await asyncio.wait_for(
                asyncio.to_thread(
                    _generate,
                    messages,
                    req.temperature,
                    req.max_tokens
                ),
                timeout=600  # 从 300 → 600，适配长报告生成
            )

        del messages[0]

        messages.append({
            "role": "assistant",
            "content": response
        })

        return {
            "status": "success",
            "response": response,
            "messages": messages
        }

    except asyncio.TimeoutError:

        return {
            "status": "error",
            "message": "生成超时"
        }

    except Exception as e:
        return { "status": "error", "message": str(e) }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
