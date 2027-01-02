#!/usr/bin/env python3
"""05-om-api.py — OpenAI-style /v1 HTTP API around the Ascend310 OM (pyACL).

Engine = same convention as 04-om-ask.py (left-padded fixed window, per-token full
re-prefill — the graph has no KV cache). ALL pyACL work runs on ONE dedicated
thread (ACL device contexts are thread-bound); requests are queued to it and
streamed token-by-token back through a queue.

Endpoints (aliases without /v1 also served; Open WebUI fetches /v1/models/{id}):
  GET  /  /health /v1             -> status
  GET  /v1/models                 -> OpenAI model list
  GET  /v1/models/{model_id}      -> single model (Open WebUI needs this!)
  POST /v1/completions            -> stream + non-stream
  POST /v1/chat/completions       -> uses tokenizer.apply_chat_template (same as
                                     01-cpuonly.py) when the model ships a chat
                                     template; falls back to "問題：…\n答案：" shim.
                                     stop = generation_config eos_token_id.

Window caveat: OM is compiled for batch=1 x seq=64; longer prompts keep the TAIL
tokens only (left-pad semantics), so long system prompts get truncated.

Run (pangu-style container):
  python -u 05-om-api.py --om /path/model.om --port 18000
"""
import argparse
import ctypes
import json
import queue
import sys
import threading
import time

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--om", default="/data/workspace-270101/om_fp32_forcefp32/model.om")
parser.add_argument("--model-dir", default="/data/models/openpangu--openPangu-Embedded-1B-model")
parser.add_argument("--seq", type=int, default=64)
parser.add_argument("--host", default="0.0.0.0")
parser.add_argument("--port", type=int, default=18000)
parser.add_argument("--max-new", type=int, default=40)
args = parser.parse_args()

MODEL_ID = "openpangu-embedded-1b-om"

sys.path.insert(0, "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages")
import acl  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


class OmEngine:
    def __init__(self, om_path, model_dir, seq, max_new):
        self.tok = AutoTokenizer.from_pretrained(model_dir, use_fast=False,
                                                 trust_remote_code=True, local_files_only=True)
        self.seq, self.max_new = seq, max_new
        self.stop_ids = {self.tok.eos_token_id}
        try:  # 01-cpuonly.py passes eos_token_id=45892 explicitly; read it from config
            with open(f"{model_dir}/generation_config.json") as f:
                gc = json.load(f)
            eid = gc.get("eos_token_id")
            self.stop_ids |= set(eid if isinstance(eid, list) else [eid])
        except (OSError, ValueError):
            pass
        self.has_chat_tpl = bool(getattr(self.tok, "chat_template", None))
        self.stats = {"requests": 0, "tokens": 0, "last_ms": None}
        self.jobs = queue.Queue()
        self.ready = threading.Event()
        self.load_error = None
        threading.Thread(target=self._loop, args=(om_path,), daemon=True).start()
        self.ready.wait()
        if self.load_error:
            raise RuntimeError(self.load_error)

    # ---------------- ACL worker thread: owns everything device-side ----------------
    def _loop(self, om_path):
        try:
            assert acl.init() == 0 and acl.rt.set_device(0) == 0
            self.mid, ret = acl.mdl.load_from_file(om_path)
            assert ret == 0, f"load_from_file ret={ret}"
            self.desc = acl.mdl.create_desc()
            assert acl.mdl.get_desc(self.desc, self.mid) == 0
            self.n_in = acl.mdl.get_num_inputs(self.desc)
            self.h = [np.zeros((1, self.seq), dtype=np.int64) for _ in range(self.n_in)]
            self.dev_in, self.db_in = [], []
            self.ds_in = acl.mdl.create_dataset()
            for i in range(self.n_in):
                p, r = acl.rt.malloc(self.h[i].nbytes, 0)
                assert r == 0
                db = acl.create_data_buffer(p, self.h[i].nbytes)
                _, r = acl.mdl.add_dataset_buffer(self.ds_in, db)
                assert r == 0
                self.dev_in.append(p); self.db_in.append(db)
            self.osz = acl.mdl.get_output_size_by_index(self.desc, 0)
            self.op, r = acl.rt.malloc(self.osz, 0)
            assert r == 0
            self.ds_out = acl.mdl.create_dataset()
            _, r = acl.mdl.add_dataset_buffer(self.ds_out,
                                              acl.create_data_buffer(self.op, self.osz))
            assert r == 0
            self.out_dt = np.float16 if self.osz == len(self.tok) * 2 else np.float32
        except Exception as e:  # noqa: BLE001
            self.load_error = repr(e)
        self.ready.set()
        while True:
            job = self.jobs.get()
            if job is None:
                break
            ids, max_new, temperature, sink, streaming = job
            try:
                for item in self._gen(ids, max_new, temperature):
                    if streaming:
                        sink.put(item)
                if streaming:
                    sink.put(None)  # sentinel
                elif isinstance(item, tuple) and item[0] == "final":
                    sink.append(item[1])
            except Exception as e:  # noqa: BLE001
                sink.put(e) if streaming else sink.append(e)

    def _frame(self, ids):
        start = self.seq - len(ids)
        self.h[0][:] = 1
        self.h[0][0, start:] = ids
        self.h[1][:] = 0
        self.h[1][0, start:] = 1
        self.h[2][:] = 0
        self.h[2][0, start:] = np.arange(len(ids))
        for i in range(self.n_in):
            arr = np.ascontiguousarray(self.h[i])
            assert acl.rt.memcpy(self.dev_in[i], arr.nbytes, arr.ctypes.data, arr.nbytes, 3) == 0

    def _step(self):
        assert acl.mdl.execute(self.mid, self.ds_in, self.ds_out) == 0
        buf = (ctypes.c_char * self.osz)()
        assert acl.rt.memcpy(ctypes.addressof(buf), self.osz, self.op, self.osz, 2) == 0
        return np.frombuffer(buf, dtype=self.out_dt).astype(np.float32).reshape(-1)

    def _gen(self, ids, max_new, temperature):
        t0 = time.perf_counter()
        n0 = len(ids)
        gen, finish = list(ids), "length"
        for _ in range(min(max_new, self.seq - n0)):
            self._frame(gen)
            logits = self._step()
            if temperature and temperature > 0:
                x = logits / max(temperature, 1e-3)
                p = np.exp(x - x.max()); p /= p.sum()
                nxt = int(np.random.choice(logits.size, p=p))
            else:
                nxt = int(logits.argmax())
            if nxt in self.stop_ids:
                finish = "stop"
                break
            gen.append(nxt)
            yield ("delta", self.tok.decode([nxt]))
        ms = (time.perf_counter() - t0) * 1000
        self.stats["requests"] += 1
        self.stats["tokens"] += len(gen) - n0
        self.stats["last_ms"] = round(ms, 1)
        final = {"text": self.tok.decode(gen[n0:], skip_special_tokens=True),
                 "finish_reason": finish, "prompt_tokens": n0,
                 "completion_tokens": len(gen) - n0, "latency_ms": round(ms, 1),
                 "tok_per_s": round((len(gen) - n0) * 1000 / ms, 2) if ms else None}
        yield ("final", final)

    def submit(self, ids, max_new, temperature, streaming=False):
        ids = ids[-(self.seq - 2):] if len(ids) >= self.seq else ids
        max_new = min(max_new or self.max_new, self.max_new)
        if streaming:
            sink = queue.Queue()
            self.jobs.put((ids, max_new, temperature, sink, True))
            return sink
        sink = []
        self.jobs.put((ids, max_new, temperature, sink, False))
        while not sink:
            time.sleep(0.005)
        if isinstance(sink[0], Exception):
            raise sink[0]
        return sink[0]

    def encode_prompt(self, prompt=None, messages=None):
        if messages and self.has_chat_tpl:
            try:
                text = self.tok.apply_chat_template(messages, add_generation_prompt=True,
                                                    tokenize=False)
            except Exception:  # noqa: BLE001
                text = None
            if text:
                return self.tok(text, add_special_tokens=False)["input_ids"], "chat_template"
        if messages:  # fallback shim (base model, no template file)
            users = [m["content"] for m in messages if m.get("role") == "user"]
            prompt = f"問題：{users[-1] if users else ''}\n答案："
        return self.tok(prompt or "", add_special_tokens=False)["input_ids"], "prompt"


from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

app = FastAPI(title="Ascend310 OM inference", version="0.2")


class CompletionsReq(BaseModel):
    model: str = MODEL_ID
    prompt: str = ""
    max_tokens: int | None = None
    temperature: float = 0.0
    stream: bool = False


class ChatReq(BaseModel):
    model: str = MODEL_ID
    messages: list[dict]
    max_tokens: int | None = None
    temperature: float = 0.0
    stream: bool = False


engine: OmEngine = None  # set at startup


def _model_obj():
    return {"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local-ascend310",
            "owned_by_hw": "Ascend310 OM (pyACL)", "window_seq": engine.seq}


def _sse(payload):
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _stream_gen(q, req_id, obj, is_chat):
    created = int(time.time())
    first = True
    while True:
        item = q.get()
        if item is None:
            break
        if isinstance(item, Exception):
            yield _sse({"error": repr(item)})
            return
        kind, val = item
        if kind == "delta" and val:
            choice = ({"index": 0, "delta": {"role": "assistant", "content": val} if first
                       else {"index": 0, "delta": {"content": val}}}
                      if is_chat else {"index": 0, "text": val})
            first = False
            yield _sse({"id": req_id, "object": obj, "created": created,
                        "model": MODEL_ID, "choices": [choice]})
        elif kind == "final":
            fin = val["finish_reason"]
            tail = ({"index": 0, "delta": {}, "finish_reason": fin} if is_chat
                    else {"index": 0, "text": "", "finish_reason": fin})
            yield _sse({"id": req_id, "object": obj, "created": created, "model": MODEL_ID,
                        "choices": [tail],
                        "usage": {"prompt_tokens": val["prompt_tokens"],
                                  "completion_tokens": val["completion_tokens"],
                                  "total_tokens": val["prompt_tokens"] + val["completion_tokens"]}})
    yield "data: [DONE]\n\n"


def _status():
    return {"status": "ok", "model": MODEL_ID, "om": args.om, "window_seq": engine.seq,
            "chat_template": engine.has_chat_tpl, "stop_ids": sorted(
                x for x in engine.stop_ids if x is not None), "stats": engine.stats}


@app.get("/")
@app.get("/health")
@app.get("/v1")
def health():
    return _status()


@app.get("/models")
@app.get("/v1/models")
def models():
    return {"object": "list", "data": [_model_obj()]}


@app.get("/models/{model_id}")
@app.get("/v1/models/{model_id}")
def model_detail(model_id: str):
    if model_id != MODEL_ID:
        return {"error": f"unknown model {model_id}"}
    return _model_obj()


def _completion_response(req: CompletionsReq, messages=None):
    ids, route = engine.encode_prompt(prompt=req.prompt, messages=messages)
    req_id = f"{'chatcmpl' if messages is not None else 'cmpl'}-{int(time.time()*1000)}"
    if req.stream:
        obj = "chat.completion.chunk" if messages is not None else "text_completion"
        q = engine.submit(ids, req.max_tokens, req.temperature, streaming=True)
        return StreamingResponse(_stream_gen(q, req_id, obj, messages is not None),
                                 media_type="text/event-stream")
    r = engine.submit(ids, req.max_tokens, req.temperature)
    base = {"id": req_id, "created": int(time.time()), "model": req.model,
            "usage": {"prompt_tokens": r["prompt_tokens"],
                      "completion_tokens": r["completion_tokens"],
                      "total_tokens": r["prompt_tokens"] + r["completion_tokens"]},
            "x_ascend": {"latency_ms": r["latency_ms"], "tok_per_s": r["tok_per_s"],
                         "backend": "pyACL/OM on Ascend310", "kv_cache": False,
                         "prompt_route": route}}
    if messages is not None:
        base.update({"object": "chat.completion",
                     "choices": [{"index": 0, "finish_reason": r["finish_reason"],
                                  "message": {"role": "assistant", "content": r["text"]}}]})
    else:
        base.update({"object": "text_completion",
                     "choices": [{"index": 0, "text": r["text"],
                                  "finish_reason": r["finish_reason"], "logprobs": None}]})
    return base


@app.post("/completions")
@app.post("/v1/completions")
def completions(req: CompletionsReq):
    return _completion_response(req)


@app.post("/chat/completions")
@app.post("/v1/chat/completions")
async def chat(req: ChatReq):
    return _completion_response(CompletionsReq(max_tokens=req.max_tokens,
                                               temperature=req.temperature,
                                               stream=req.stream, model=req.model),
                                messages=req.messages)


if __name__ == "__main__":
    import uvicorn

    engine = OmEngine(args.om, args.model_dir, args.seq, args.max_new)
    print(f"ready: window={args.seq} out_dtype={np.dtype(engine.out_dt).name} "
          f"chat_template={engine.has_chat_tpl} stop={sorted(x for x in engine.stop_ids if x is not None)} "
          f"— serving on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
