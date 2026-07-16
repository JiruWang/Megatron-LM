#!/bin/bash
# Prepare OLMoE-mix-0924 medium subset for Megatron training
# Downloads 200 DCLM files + all other subsets (starcoder, pes2o, openwebmath, algebraic-stack, wiki)
# Processes in batches to avoid holding all raw files at once
set -euo pipefail

export PATH=/home/jiru/local/bin:/home/jiru/miniconda3/envs/swift_megatron/bin:$PATH
PYTHON=/home/jiru/miniconda3/envs/swift_megatron/bin/python
MEGATRON_PATH=/home/jiru/Megatron-LM
TOKENIZER_MODEL=/home/jiru/.cache/huggingface/hub/models--mistralai--Mixtral-8x7B-v0.1/snapshots/fc7ac94680e38d7348cfa806e51218e6273104b0/tokenizer.model
OUTPUT_DIR=/home/jiru/data/olmoe_mix
HF_TOKEN=$(cat /home/jiru/.cache/huggingface/token)

# DCLM: 200 files (each ~2B tokens, ~3.5GB compressed)
# Adjust NUM_DCLM to trade off data size vs disk usage
NUM_DCLM=${NUM_DCLM:-200}
DCLM_BATCH=${DCLM_BATCH:-20}   # files per Megatron shard
WORKERS=${WORKERS:-16}

mkdir -p "${OUTPUT_DIR}/megatron" "${OUTPUT_DIR}/tmp"

# ── helpers ──────────────────────────────────────────────────────────────────

run_preprocess() {
    local input=$1
    local prefix=$2
    echo "  [preprocess] $(basename ${input}) → $(basename ${prefix})"
    PYTHONPATH=${MEGATRON_PATH}:${PYTHONPATH:-} ${PYTHON} ${MEGATRON_PATH}/tools/preprocess_data.py \
        --input       "${input}" \
        --output-prefix "${prefix}" \
        --tokenizer-type Llama2Tokenizer \
        --tokenizer-model "${TOKENIZER_MODEL}" \
        --workers     ${WORKERS} \
        --partitions  1 \
        --append-eod
    rm -f "${input}"
}

# ── Step 1: DCLM ─────────────────────────────────────────────────────────────
echo "=== DCLM: ${NUM_DCLM} files in batches of ${DCLM_BATCH} ==="

for batch_start in $(seq 0 ${DCLM_BATCH} $((NUM_DCLM - 1))); do
    batch_end=$(( batch_start + DCLM_BATCH - 1 ))
    [[ ${batch_end} -ge ${NUM_DCLM} ]] && batch_end=$(( NUM_DCLM - 1 ))

    tag=$(printf "dclm_%04d_%04d" ${batch_start} ${batch_end})
    out_prefix="${OUTPUT_DIR}/megatron/${tag}"

    if [[ -f "${out_prefix}_text_document.bin" ]]; then
        echo "  Skip ${tag} (already done)"
        continue
    fi

    tmp_jsonl="${OUTPUT_DIR}/tmp/${tag}.jsonl"

    ${PYTHON} - <<PYEOF
import os, sys, requests, zstandard, json

token = "${HF_TOKEN}"
headers = {"Authorization": f"Bearer {token}"}
base = "https://huggingface.co/datasets/allenai/OLMoE-mix-0924/resolve/main/data/dclm/"

with open("${tmp_jsonl}", "w") as out:
    for i in range(${batch_start}, ${batch_end} + 1):
        fname = f"dclm-{i:04d}.json.zst"
        url = base + fname + "?download=true"
        print(f"  Downloading {fname} ...", flush=True)
        r = requests.get(url, headers=headers, stream=True, timeout=600)
        if r.status_code != 200:
            print(f"  WARN: {fname} returned {r.status_code}, skipping", flush=True)
            continue
        dctx = zstandard.ZstdDecompressor()
        count = 0
        with dctx.stream_reader(r.raw) as reader:
            buf = b""
            while True:
                chunk = reader.read(1 << 20)  # 1MB chunks
                if not chunk:
                    break
                buf += chunk
                lines = buf.split(b"\n")
                buf = lines[-1]
                for line in lines[:-1]:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        out.write(json.dumps({"text": obj["text"]}, ensure_ascii=False) + "\n")
                        count += 1
                    except Exception:
                        pass
        print(f"  {fname}: {count:,} docs", flush=True)
print("Batch download complete")
PYEOF

    run_preprocess "${tmp_jsonl}" "${out_prefix}"
    echo "  ${tag} done"
done

# ── Step 2: gz subsets (download all files, stream extract) ──────────────────

process_gz_subset() {
    local subset_name=$1    # e.g. "wiki", "pes2o"
    local out_name=$2       # output file prefix

    local out_prefix="${OUTPUT_DIR}/megatron/${out_name}"
    if [[ -f "${out_prefix}_text_document.bin" ]]; then
        echo "  Skip ${out_name} (already done)"
        return
    fi

    local tmp_jsonl="${OUTPUT_DIR}/tmp/${out_name}.jsonl"

    echo "  Downloading ${subset_name} ..."
    ${PYTHON} - <<PYEOF
import os, requests, gzip, json
from huggingface_hub import list_repo_files

token = "${HF_TOKEN}"
os.environ["HF_TOKEN"] = token
headers = {"Authorization": f"Bearer {token}"}
base = "https://huggingface.co/datasets/allenai/OLMoE-mix-0924/resolve/main/"

files = [f for f in list_repo_files("allenai/OLMoE-mix-0924", repo_type="dataset")
         if f.startswith("data/${subset_name}/") and f.endswith(".json.gz")]
files = sorted(files)
print(f"  {len(files)} files in ${subset_name}", flush=True)

# 断点续传：记录已完成的文件
progress_file = "${tmp_jsonl}.progress"
done_files = set()
if os.path.exists(progress_file):
    with open(progress_file) as pf:
        done_files = set(line.strip() for line in pf if line.strip())
    print(f"  Resuming: {len(done_files)} files already done, skipping them", flush=True)

# 如果 JSONL 已存在则追加，否则新建
jsonl_mode = "a" if os.path.exists("${tmp_jsonl}") and done_files else "w"

import time, tempfile

def download_with_retry(url, headers, max_retries=5, chunk_size=1<<20):
    """Stream-download to a temp file with retry on connection errors."""
    for attempt in range(1, max_retries + 1):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".gz")
        try:
            r = requests.get(url, headers=headers, stream=True, timeout=300)
            if r.status_code != 200:
                tmp.close()
                os.unlink(tmp.name)
                return None, r.status_code
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    tmp.write(chunk)
            tmp.flush()
            tmp.close()
            return tmp.name, 200
        except Exception as e:
            tmp.close()
            try: os.unlink(tmp.name)
            except: pass
            if attempt < max_retries:
                wait = 2 ** attempt
                print(f"  Attempt {attempt} failed: {e}. Retrying in {wait}s...", flush=True)
                time.sleep(wait)
            else:
                print(f"  All {max_retries} attempts failed for {url}: {e}", flush=True)
                return None, -1

with open("${tmp_jsonl}", jsonl_mode) as out:
    for rpath in files:
        if rpath in done_files:
            print(f"  Skip {rpath} (already done)", flush=True)
            continue
        url = base + rpath + "?download=true"
        tmp_path, status = download_with_retry(url, headers)
        if tmp_path is None:
            print(f"  WARN: {rpath} status={status}, skipping", flush=True)
            continue
        count = 0
        try:
            import io
            with gzip.open(tmp_path) as gz:
                for line in gz:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        out.write(json.dumps({"text": obj["text"]}, ensure_ascii=False) + "\n")
                        count += 1
                    except Exception:
                        pass
        except Exception as e:
            print(f"  WARN: {rpath}: {e}", flush=True)
            try: os.unlink(tmp_path)
            except: pass
            continue
        finally:
            try: os.unlink(tmp_path)
            except: pass
        # 记录该文件已完成
        with open(progress_file, "a") as pf:
            pf.write(rpath + "\n")
        print(f"  {rpath}: {count:,} docs", flush=True)
print("Done")
PYEOF

    run_preprocess "${tmp_jsonl}" "${out_prefix}"
    echo "  ${out_name} done"
}

echo ""
echo "=== Non-DCLM subsets ==="
process_gz_subset "wiki"            "wiki"
process_gz_subset "pes2o"           "pes2o"
process_gz_subset "open-web-math"   "open_web_math"
process_gz_subset "algebraic-stack" "algebraic_stack"
process_gz_subset "starcoder"       "starcoder"

# ── Step 3: Print data-path config for training ───────────────────────────────
echo ""
echo "=== Done! ==="
echo ""
echo "Megatron data path (OLMoE proportions, paste into run script):"
echo ""

${PYTHON} - <<'PYEOF'
import os, glob

base = "/home/jiru/data/olmoe_mix/megatron"

# Token fractions from OLMoE paper
weights = {
    "dclm":             0.9490,
    "starcoder":        0.0248,
    "pes2o":            0.0140,
    "open_web_math":    0.0031,
    "algebraic_stack":  0.0031,
    "wiki":             0.0009,
    # remaining DCLM shards share the dclm fraction equally
}

# Collect all megatron prefixes
prefixes = {}
for path in sorted(glob.glob(f"{base}/*_text_document.bin")):
    prefix = path.replace("_text_document.bin", "")
    name = os.path.basename(prefix)
    if name.startswith("dclm_"):
        prefixes.setdefault("dclm", []).append(prefix)
    elif name in ("starcoder", "pes2o", "open_web_math", "algebraic_stack", "wiki"):
        prefixes[name] = [prefix]

parts = []
for key, w in weights.items():
    if key not in prefixes:
        continue
    shards = prefixes[key]
    per_shard = round(w / len(shards), 6)
    for s in shards:
        parts.append(f"{per_shard} {s}_text_document")

print("export DATA_PATH=\"" + " \\\n    ".join(parts) + "\"")
PYEOF
