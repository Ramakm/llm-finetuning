"""A small OpenAI-style server: chat completions, streaming, keys and health.

    MODEL_PATH=../02-lora-qlora/runs/merged API_KEY=dev-key uvicorn serve.app:app --port 8000

It answers one request at a time, on purpose: see project 12 for what that costs under load.
"""
import json
import os
import secrets
import threading
import time
import uuid
from contextlib import closing
from typing import Literal

import anyio
import torch
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.concurrency import iterate_in_threadpool, run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import (AutoModelForCausalLM, AutoTokenizer, StoppingCriteria,
                          StoppingCriteriaList, TextIteratorStreamer)

PATH = os.environ.get("MODEL_PATH", "runs/merged")
KEY = os.environ.get("API_KEY")
NAME = os.environ.get("MODEL_NAME", "nimbu-desk")
MAX_CHARS = 8000                                  # longest conversation we accept
if not KEY:
    raise RuntimeError("Set API_KEY before starting the server")

tok = AutoTokenizer.from_pretrained(PATH)
model = AutoModelForCausalLM.from_pretrained(PATH, dtype=torch.float32).eval()
one_at_a_time = threading.Lock()
app = FastAPI(title=NAME)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model: str = NAME
    messages: list[Message] = Field(min_length=1)
    temperature: float = Field(0.0, ge=0, le=2)
    max_tokens: int = Field(128, ge=1, le=512)
    stream: bool = False


def check_key(authorization: str = Header("")):
    if not secrets.compare_digest(authorization.encode(), f"Bearer {KEY}".encode()):
        raise HTTPException(401, "Wrong or missing API key")


class StopWhen(StoppingCriteria):
    """Ends generation early when the client has gone away."""
    def __init__(self, event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), self.event.is_set(), device=input_ids.device)


def pieces(req, end):
    """Yield text as it is generated. end["reason"] becomes "length" if we ran out of tokens."""
    x = tok.apply_chat_template([m.model_dump() for m in req.messages], add_generation_prompt=True,
                                return_tensors="pt", return_dict=True)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    gone, result = threading.Event(), {}
    sample = dict(do_sample=True, temperature=req.temperature) if req.temperature else dict(do_sample=False)

    def work():
        try:
            result["ids"] = model.generate(**x, **sample, streamer=streamer, max_new_tokens=req.max_tokens,
                                           pad_token_id=tok.pad_token_id,
                                           stopping_criteria=StoppingCriteriaList([StopWhen(gone)]))
        except Exception as e:                    # hand the error to the request thread
            result["error"] = e
            streamer.end()

    with one_at_a_time:
        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        try:
            yield from (text for text in streamer if text)
        finally:                                  # also runs when the client disconnects
            gone.set()
            thread.join()
    if "error" in result:
        raise result["error"]
    if result["ids"][0, -1].item() != tok.eos_token_id:
        end["reason"] = "length"


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/models", dependencies=[Depends(check_key)])
def models():
    return {"object": "list", "data": [{"id": NAME, "object": "model", "created": 0, "owned_by": "nimbu"}]}


@app.post("/v1/chat/completions", dependencies=[Depends(check_key)])
def chat(req: ChatRequest):
    if req.model != NAME:
        raise HTTPException(404, f"Model {req.model!r} is not served here, use {NAME!r}")
    if sum(len(m.content) for m in req.messages) > MAX_CHARS:
        raise HTTPException(413, f"Messages are longer than {MAX_CHARS} characters")
    end = {"reason": "stop"}
    head = {"id": "chat-" + uuid.uuid4().hex[:12], "created": int(time.time()), "model": NAME}
    if not req.stream:
        message = {"role": "assistant", "content": "".join(pieces(req, end))}
        return head | {"object": "chat.completion", "choices": [
            {"index": 0, "message": message, "finish_reason": end["reason"]}]}

    def events():
        def chunk(delta, reason=None):
            body = head | {"object": "chat.completion.chunk", "choices": [
                {"index": 0, "delta": delta, "finish_reason": reason}]}
            return f"data: {json.dumps(body)}\n\n"
        yield chunk({"role": "assistant"})
        with closing(pieces(req, end)) as texts:
            for text in texts:
                yield chunk({"content": text})
        yield chunk({}, end["reason"])
        yield "data: [DONE]\n\n"

    async def stream():
        source = events()
        try:
            async for line in iterate_in_threadpool(source):
                yield line
        finally:                                  # the reader may be gone: stop writing now
            with anyio.CancelScope(shield=True):
                await run_in_threadpool(source.close)
    return StreamingResponse(stream(), media_type="text/event-stream")
