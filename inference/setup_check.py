# Account setup check (GPU T4, short): internet, GPU, uv Python 3.9, NAVSIM v2 devkit install, torch CUDA.
# Output: /kaggle/working/setup_check.json
import json, subprocess, time
R = {}
def run(name, cmd):
    t0 = time.time()
    p = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    R[name] = {"ok": p.returncode == 0, "sec": round(time.time() - t0, 1), "tail": ((p.stdout or "") + (p.stderr or ""))[-1500:]}
    json.dump(R, open("/kaggle/working/setup_check.json", "w"), indent=1)
run("gpu", "nvidia-smi --query-gpu=name,memory.total --format=csv")
run("internet", "curl -sI https://huggingface.co | head -1")
run("env", "pip install -q uv && uv python install 3.9 && uv venv /tmp/venv --python 3.9 && "
           "git clone --depth 1 https://github.com/autonomousvision/navsim.git /tmp/navsim && "
           "uv pip install --python /tmp/venv/bin/python -e /tmp/navsim 2>&1 | tail -2")
run("torch_cuda", "/tmp/venv/bin/python -c \"import torch, navsim; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0))\"")
