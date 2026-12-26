#!/usr/bin/env bash
# Builds /home/t3-admin/voice/maya once: engine, weights and its own Python environment (about 5.5 GB).
set -euo pipefail
M=/home/t3-admin/voice/maya; B=/srv/hf-speech-to-speech/.venv
mkdir -p $M && cd $M
git clone -q https://github.com/MayaResearch/maya2-native engine
$B/bin/python -m venv v
v/bin/pip install -q --no-cache-dir --no-deps "transformers==5.6.2" "tokenizers==0.22.2" "speechbrain==1.1.2" hyperpyyaml "ruamel.yaml<0.19" joblib
echo $B/lib/python3.12/site-packages > v/lib/python3.12/site-packages/base.pth
# Load straight onto the graphics card and keep no second copy, which saves about 2 GB and 45 seconds while loading.
python3 - <<'P'
p="engine/maya3/engine.py";s=open(p).read()
s=s.replace("        self.model.depth.float()\n","",1).replace("        self._build_fast()\n","        self._build_fast()\n        self.model.depth.float()\n",1)
open(p,"w").write(s)
p="engine/tts/model/load_s3.py";s=open(p).read()
for a,b in (("    model = build_eval_model(model_cfg, anchor_cfg, amortize_frac, depth_grouped)\n","    import torch as _t\n    _t.set_default_dtype(_t.bfloat16)\n    try: model = build_eval_model(model_cfg, anchor_cfg, amortize_frac, depth_grouped)\n    finally: _t.set_default_dtype(_t.float32)\n"),
            ('load_file(f, device="cpu")','load_file(f, device="cuda")'),("model.load_state_dict(flat, strict=True) ","model.load_state_dict(flat, strict=True, assign=True) ")):
    assert s.count(a)==1,a;s=s.replace(a,b)
open(p,"w").write(s)
P
HF_HOME=$M/hf v/bin/python - <<'P'
from huggingface_hub import snapshot_download as get
get("maya-research/maya2-native",local_dir="weights",allow_patterns=["*.json","*.safetensors"])
get("kyutai/mimi",allow_patterns=["*.json","model.safetensors"]);get("speechbrain/spkrec-ecapa-voxceleb")
P
