"""Model switching in vLLM, measured inside the Dynamo container (vLLM 0.31):
- cold start, default (torch.compile + CUDA graphs) and with --enforce-eager;
- sleep mode level 1 (weights to CPU RAM, KV cache dropped) and wake up, which is
  vLLM's counterpart of VI0OS's evict and RAM -> VRAM.
Every time runs until the model has answered a one-token request.
Usage (in the container): python3 vllm_swap.py > results.json
"""
import json, os, subprocess, sys, time, urllib.request

PORT = 8001
MODELS = [
    ("llama3.2-1b", "AMead10/Llama-3.2-1B-Instruct-AWQ"),
    ("llama3.1-8b", "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"),
]


def post(path, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else b""
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    return urllib.request.urlopen(req, timeout=timeout).read()


def one_token(name):
    post("/v1/chat/completions", {"model": name, "messages": [{"role": "user", "content": "Hi"}],
                                  "max_tokens": 1, "temperature": 0})


def until_up(proc, name, t0, limit=900):
    while time.time() - t0 < limit:
        if proc.poll() is not None:
            return None
        try:
            one_token(name)
            return time.time() - t0
        except Exception:
            time.sleep(0.25)
    return None


def run(name, repo, eager):
    env = dict(os.environ, VLLM_SERVER_DEV_MODE="1", HF_HUB_OFFLINE="1")
    args = ["python3", "-m", "vllm.entrypoints.openai.api_server", "--model", repo,
            "--served-model-name", name, "--port", str(PORT), "--max-model-len", "4096",
            "--gpu-memory-utilization", "0.85", "--enable-sleep-mode"] + (["--enforce-eager"] if eager else [])
    log = open(f"/tmp/vllm-{name}-{'eager' if eager else 'default'}.log", "w")
    t0 = time.time()
    p = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
    row = {"model": name, "mode": "eager" if eager else "default", "start_s": until_up(p, name, t0)}
    if row["start_s"] is not None:
        sleeps, wakes, firsts = [], [], []
        for _ in range(3):
            t = time.time(); post("/sleep?level=1"); sleeps.append(time.time() - t)
            t = time.time(); post("/wake_up"); wakes.append(time.time() - t)
            one_token(name); firsts.append(time.time() - t)
        row.update(sleep_s=sleeps, wake_s=wakes, wake_to_answer_s=firsts)
    t = time.time()
    p.terminate()
    try:
        p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill(); p.wait()
    row["stop_s"] = time.time() - t
    print(json.dumps(row), flush=True)
    time.sleep(3)


for name, repo in MODELS:
    for eager in (False, True):
        run(name, repo, eager)
