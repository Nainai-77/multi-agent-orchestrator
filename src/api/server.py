"""Multi-Agent Orchestrator API"""
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .orchestrator.supervisor import Supervisor

app = FastAPI(title="Multi-Agent Orchestrator API", version="1.0.0")
_supervisor: Optional[Supervisor] = None


def get_supervisor():
    global _supervisor
    if _supervisor is None:
        _supervisor = Supervisor()
    return _supervisor


class ExecuteRequest(BaseModel):
    task: str
    verbose: bool = False


class ExecuteResponse(BaseModel):
    answer: str
    success: bool
    steps_count: int


@app.post("/execute", response_model=ExecuteResponse)
def execute(request: ExecuteRequest):
    result = get_supervisor().execute(request.task, verbose=request.verbose)
    return ExecuteResponse(
        answer=result["answer"],
        success=result["success"],
        steps_count=result.get("steps_count", 0),
    )


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.server:app", host="0.0.0.0", port=8000, reload=True)
