#!/usr/bin/env bash
set +x
set -euo pipefail
umask 077
rev=c63a836b7df3e5364acac50ea5de79d764979f85
shared=${ROLEMAS_PUBLIC_DIR:-/srv/rolemas/share}
base=${ROLEMAS_QWEN_DIR:-/srv/rolemas/models/Qwen3-4B-Instruct-2507}
swarm=${ROLEMAS_SWARM_DIR:-$shared/models/SearchSwarm-30B-A3B}

unset DEEPSEEK_API_KEY DEEPSEEK_KEY_FILE TAVILY_API_KEY TAVILY_KEY_FILE HF_TOKEN HUGGING_FACE_HUB_TOKEN
unset EXTRA SYSTEMS BENCHES MODES DEVICE PYTHONPATH PYTHONOPTIMIZE
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1
python_bin=${PY:-python}
export PY="$python_bin"
stage=${ROLEMAS_LOCAL_DIR:-/tmp/rolemas-c63a836-$(id -u)}
mkdir -p "$stage"
[[ -O "$stage" && ! -L "$stage" && $(stat -c '%a' "$stage") == 700 ]] || { echo '本机缓存目录需属于当前用户且权限为 700。' >&2; exit 2; }
exec 9>"$stage/prepare.lock"
flock -n 9 || { echo '此容器中的 RoleMAS 作业已启动。' >&2; exit 2; }
export HF_HOME="$stage/hf"
mkdir -p "$stage/repo" "$stage/models"
cd "$stage"
cp "$shared/source-c63a836.tar" repo.tar
echo 'eaccb08fc6e5b02f702ff06493045843376b9e17d136d4313cad9bc62eb931a2  repo.tar' | sha256sum -c -
tar -xf repo.tar --no-same-owner -C repo
cd repo
[[ $(git rev-parse HEAD) = "$rev" ]] || { echo '仓库提交版本不一致。' >&2; exit 2; }
git diff --quiet HEAD --
"$PY" -c 'import sys,torch; assert sys.version_info[:2] == (3,11), "离线依赖需要 Python 3.11"; print("Python",sys.version.split()[0],"Torch",torch.__version__); assert torch.__version__.split("+")[0]=="2.6.0","需要带 PyTorch 2.6.0 的 CUDA 镜像"'
# 依赖只装到本机的独立目录。镜像提供 CUDA、Torch 及其运行时。
if [[ ! -e "$stage/deps.ready" ]]; then
    mkdir -p "$stage/wheels"
    cp "$shared/cu124-python311-wheels.tar" "$stage/wheels.tar"
    echo "b5879c6a6ebfadd62adc3edcc34264958c493855d204587effbc7930bcaafaa1  $stage/wheels.tar" | sha256sum -c -
    tar -xf "$stage/wheels.tar" --no-same-owner -C "$stage/wheels"
    tail -n +3 requirements.txt > "$stage/packages.txt"
    PIP_CONFIG_FILE=/dev/null "$PY" -m pip --isolated install --no-index --target "$stage/deps" --upgrade --no-deps --find-links "$stage/wheels" -r "$stage/packages.txt"
    touch "$stage/deps.ready"
fi
export PYTHONPATH="$stage/repo:$stage/deps"
"$PY" -c 'import transformers,tokenizers,huggingface_hub,pyarrow,numpy,safetensors; from transformers import Qwen3ForCausalLM, Qwen3MoeForCausalLM; print("transformers",transformers.__version__,"pyarrow",pyarrow.__version__)'
if [[ -n "${ROLEMAS_QA_DIR:-}" ]]; then
    for f in browsecomp-plus/echo_bcp_{train,test}.parquet gaia/metadata.parquet browse_comp_test_set.csv; do
        mkdir -p "$stage/qa/$(dirname "$f")"
        cp "$ROLEMAS_QA_DIR/$f" "$stage/qa/$f"
    done
elif [[ -f "$shared/bcp-columns.pq" ]]; then
    # 从原始公开数据的三个加密/索引列还原同一份 BCP 划分。明文只存在于容器内。
    cp "$shared/bcp-columns.pq" "$stage/bcp-columns.pq"
    echo "5a35c8ddf30e607f5d3f9d7ae2e1259400c6c4ae5cc7126da1ce47cee2de0825  $stage/bcp-columns.pq" | sha256sum -c -
    "$PY" - "$stage" <<'PY'
from pathlib import Path
import json, runpy, sys
import pyarrow as pa
import pyarrow.parquet as pq
root = Path(sys.argv[1])
assets = runpy.run_path(str(root / "repo/scripts/download_assets.py"), run_name="rolemas_data_assets")
BCP_CANARY, SPLIT_FILE = assets["BCP_CANARY"], assets["SPLIT_FILE"]
from rolemas import data as D
raw = pq.read_table(root / "bcp-columns.pq").to_pylist()
indexed = {str(r["query_id"]): r for r in raw}
ids = json.loads(Path(SPLIT_FILE).read_text())
assert len(raw) == len(indexed) == 830 and set(indexed) == set(ids["train"] + ids["test"])
out = root / "qa/browsecomp-plus"
out.mkdir(parents=True, exist_ok=True)
for part in ("train", "test"):
    rows = [{"query_id": q, "query": D.decrypt(indexed[q]["query"], BCP_CANARY),
             "answer": D.decrypt(indexed[q]["answer"], BCP_CANARY)} for q in ids[part]]
    pq.write_table(pa.Table.from_pylist(rows), out / f"echo_bcp_{part}.parquet")
PY
fi
"$PY" scripts/download_assets.py --root "$stage/qa" --only bcp gaia browsecomp --gaia-source modelscope
source "$stage/qa/paths.sh"
export MODEL="../models/Qwen3-4B-Instruct-2507" SWARM="../models/SearchSwarm-30B-A3B"
"$PY" - "$base" "$swarm" <<'PY'
import concurrent.futures, hashlib, json, os, pathlib, sys
from rolemas import data as D

train = D.load_bcp_split(os.environ['BCP'], 'train')
test = D.load_bcp_split(os.environ['BCP'], 'test')
gaia = D.load_gaia(os.environ['GAIA'])
bc = D.load_browsecomp(os.environ['BC_CSV'])
for records, digest in [
    (train, '5104024dc3cbc986c7811412cefc3d328fea84288168659408b8a39af9aa10a0'),
    (test, '52984166e884ccb869f9d382d70a7e06ecf0493cb303e26df8aa36e9cd6a31b9'),
    (gaia, '8825315c72df997e40288506a71d8c2a4ba9a33b55fc56de62c4a2424045bd66'),
    (bc, 'ed6398a35afc54fed8063a5a77b269dd601152973fc76c0e7302ae3e199d4121'),
]:
    if hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest() != digest:
        raise SystemExit("题目或顺序与已核验数据不一致，已停止。")
subset = D.choose_subset(bc, 300, 2027, (r['question'] for r in train))
if subset != json.loads(pathlib.Path("data/browsecomp_eval300_seed2027.json").read_text()):
    raise SystemExit("抽题结果与仓库不符，已停止。")
print("GAIA 127 | BrowseComp 300 | 排除训练题 747")
# Hugging Face 发布文件的 Git 对象 ID 或 LFS SHA-256。
# Qwen cdbee75f17c01a7cc42f958dc650907174af0554
# SearchSwarm 3d9b3b649d89bf6ef901ef0a0b7a9b97e990cb22
manifest = {
    "Qwen3-4B-Instruct-2507": {
        "config.json": "6988f134db143052042f2bd6e0c897bc6a605189",
        "generation_config.json": "432531a002c181a19de338313d2375e9d7494d7e",
        "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
        "model-00001-of-00003.safetensors": "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
        "model-00002-of-00003.safetensors": "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
        "model-00003-of-00003.safetensors": "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d",
        "model.safetensors.index.json": "4747b0297d3109f14db49886972e3369c9a00b2a",
        "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
        "tokenizer_config.json": "51c1be0d9192e7f6e6596de71d0f07d58fbc32ac",
        "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569"
    },
    "SearchSwarm-30B-A3B": {
        "added_tokens.json": "b54f9135e44c1e81047e8d05cb027af8bc039eed",
        "args.json": "cc94bf22c711eb54229d0506448092f1c36a44d5",
        "chat_template.jinja": "01be9b307daa2d425f7c168c9fb145a286e0afb4",
        "config.json": "06ca45c3fb72ff070c6c6849a5b0e182dff84f01",
        "merges.txt": "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7",
        "model-00001-of-00013.safetensors": "a7b2311232aaa60a05c4dbdd7ed39278ec1f618b01830252f6f3cecf57898f76",
        "model-00002-of-00013.safetensors": "bdab0edc0823b4eaccb577d8998c52e8392e382cb852aefabe0ae2bbd3644939",
        "model-00003-of-00013.safetensors": "ebef5f307719e47647022bc462762bf46771f88f5adc26ce71a48fd0b4b2b285",
        "model-00004-of-00013.safetensors": "1997584e10e8d527f016b02ef9ecca7394db45c6a7121a693b8cba110ffd3ba8",
        "model-00005-of-00013.safetensors": "6afc1945a847a7a30b78fe8d902c1be6dab1dfdafa73b06fcfffefab0bc484ee",
        "model-00006-of-00013.safetensors": "9fae707198d2714ab42f1da911ed68273675541552eda8bdfb3970e3a4e6625d",
        "model-00007-of-00013.safetensors": "439db60dae538a420784f3b9e5456359d09ace94cdab019d6eafcf1c12608031",
        "model-00008-of-00013.safetensors": "73d4e5374189f861d41fd71bb16279e7ff81df961a3abd917547413895683c83",
        "model-00009-of-00013.safetensors": "e44201a4e900334c56c49bd29ef53182deb0f80ca32025f344e357f4267a3b9f",
        "model-00010-of-00013.safetensors": "f5641c8149d5fbc99587acfa16e320adae656a0f3439207eeb90328ecc3bc5ca",
        "model-00011-of-00013.safetensors": "61a6af10e356f043f10037ac5543ceae99e40637f2165c11d614261da8c3ef63",
        "model-00012-of-00013.safetensors": "fa8054700d924c62a08821ee8c302c3684c22bea7977ada5735bb79abfe123b3",
        "model-00013-of-00013.safetensors": "8398099be09c220cf52df75498a2242febaacf303cdb84cc81b611079aa6040f",
        "model.safetensors.index.json": "2f18e8653210dc4977d5a5280d3c6855becaa606",
        "special_tokens_map.json": "ac23c0aaa2434523c494330aeb79c58395378103",
        "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
        "tokenizer_config.json": "ddaf69808214a44fdd26d3785b66c1367c78277a",
        "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569"
    }
}
def copy_verified(task):
    src, dst, expected = task
    def digest(path, output=None):
        h = hashlib.sha256() if len(expected) == 64 else hashlib.sha1()
        if len(expected) == 40:
            h.update(f"blob {path.stat().st_size}\0".encode())
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8*1024*1024), b''):
                h.update(block)
                if output is not None:
                    output.write(block)
        return h.hexdigest()
    if dst.is_file() and digest(dst) == expected:
        return
    tmp = dst.with_suffix(dst.suffix+'.part')
    with tmp.open('wb') as out:
        got = digest(src, out)
    if got != expected:
        raise SystemExit(f"{src.name} 校验失败，未运行评测。")
    tmp.replace(dst)
    if dst.suffix == '.safetensors':
        print('verified',dst.parent.name,dst.name)
tasks = []
for source, var in zip(sys.argv[1:], ['MODEL','SWARM']):
    dst = pathlib.Path(os.environ[var])
    dst.mkdir(exist_ok=True)
    for name, oid in manifest[dst.name].items():
        tasks.append((pathlib.Path(source)/name, dst/name, oid))
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    list(pool.map(copy_verified,tasks))
print("模型权重、分词器与数据均已核验。")
PY
