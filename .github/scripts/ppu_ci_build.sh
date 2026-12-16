#!/usr/bin/env bash
set -eo pipefail
source /usr/local/pccl/envsetup.sh
set -u
: "${PPU_SOURCE_ROOT:?Missing source directory under test}"
: "${PPU_ARTIFACT_DIR:?Missing build artifact directory}"
: "${PPU_CONTROL_DIR:?Missing trusted control script directory}"
: "${PPU_TARGET_SHA:?Missing target commit SHA}"
: "${PPU_CONTROL_SHA:?Missing trusted control commit SHA}"
started_at=$(date +%s)
: "${PPU_ENVIRONMENT_DIGEST:?Missing trusted Dockerfile build digest}"
python3 -I "$PPU_CONTROL_DIR/ppu_ci_container.py" verify-image \
    --artifact "$PPU_ARTIFACT_DIR" --digest "$PPU_ENVIRONMENT_DIGEST" \
    --control-sha "$PPU_CONTROL_SHA" --target-sha "$PPU_TARGET_SHA" \
    --source-root "$PPU_SOURCE_ROOT" \
    --base-image-digest "${PPU_BASE_IMAGE_DIGEST:?Missing trusted base image digest}" \
    --image-digest "${PPU_IMAGE_DIGEST:?Missing trusted execution image digest}" \
    --archive "${PPU_RUNTIME_ARCHIVE:?Missing verified runtime archive}"
cd "$PPU_SOURCE_ROOT"
[[ ! -e .ppu-ci && ! -L .ppu-ci ]]
ln -s "$PPU_ARTIFACT_DIR" .ppu-ci
[[ -f .ppu-ci/manifest.json ]] || exit 1
export PATH="/opt/ppu-ci-venv/bin:$PATH"
export VIRTUAL_ENV=/opt/ppu-ci-venv UV_PROJECT_ENVIRONMENT=/opt/ppu-ci-venv
export PYTHONNOUSERSITE=1 UV_NO_SYNC=1 UV_PYTHON_DOWNLOADS=never
export TORCH_CPP_LOG_LEVEL=ERROR
python -m ppu_environment check
python -I - <<'PY'
import importlib
import importlib.metadata as md
import sys
from pathlib import Path

version = md.version('pla')
if version != '1.0.0+v0.1.0.ppu2.2.0':
    raise RuntimeError(f'PLA version does not match the PPU constraint: {version}')
for name in ('pla', 'pla.decode', 'pla.prefill.flashqla', 'pla.prefill.flashkdapro'):
    module = importlib.import_module(name)
    path = Path(module.__file__).resolve()
    if not path.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f'PLA module was not loaded from the build virtual environment: {name}: {path}')
    print('PLA import check passed:', name, version, path)
PY
python -I - <<'PY'
import importlib
import importlib.metadata as md
import inspect
import sys
from pathlib import Path

version = md.version('fla-core')
if version != '0.4.1+v0.1.0.ppu2.2.0':
    raise RuntimeError(f'FLA Core version does not match the PPU constraint: {version}')
required = {
    'fla': (),
    'fla.modules.convolution': ('causal_conv1d', 'causal_conv1d_update'),
    'fla.modules.l2norm': ('l2norm',),
    'fla.ops.gated_delta_rule': ('chunk_gated_delta_rule', 'fused_recurrent_gated_delta_rule'),
}
for name, symbols in required.items():
    module = importlib.import_module(name)
    path = Path(module.__file__).resolve()
    if not path.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f'FLA Core module was not loaded from the build virtual environment: {name}: {path}')
    for symbol in symbols:
        if not callable(getattr(module, symbol, None)):
            raise RuntimeError(f'FLA Core is missing a callable interface: {name}.{symbol}')
    if name == 'fla.modules.l2norm':
        inspect.signature(module.l2norm).bind(object(), dim=-1, eps=1e-6)
    print('FLA Core import check passed:', name, version, path)
PY
python -I - <<'PY'
import importlib
import importlib.metadata as md
from pathlib import Path
from packaging.requirements import Requirement
for line in Path('.ppu-ci/constraints.txt').read_text().splitlines():
    requirement = Requirement(line)
    installed = md.version(requirement.name)
    if not requirement.specifier.contains(installed, prereleases=True):
        raise RuntimeError(f'Dependency version violates constraint: {requirement}, installed {installed}')
    print(f'{requirement.name}=={installed}')
for name in (
    'numpy', 'scipy.linalg', 'sklearn.utils.murmurhash',
    'transformer_engine.pytorch', 'flash_attn.flash_attn_interface', 'flash_attn_2_cuda',
    'mamba_ssm.ops.triton.layernorm_gated', 'mamba_ssm.ops.triton.ssd_combined',
    'selective_scan_cuda', 'causal_conv1d', 'causal_conv1d_cuda',
    'zmq', 'msgpack', 'openai', 'fastapi', 'uvicorn', 'pyarrow', 'pyarrow.parquet', 'datasets', 'modelopt.torch',
):
    module = importlib.import_module(name)
    print('Dependency import check passed:', name, module.__file__)
import numpy as np
import pyarrow as pa
from datasets import Dataset
values = np.arange(4, dtype=np.int64)
np.testing.assert_array_equal(pa.array(values).to_numpy(), values)
assert Dataset.from_dict({'value': values}).to_dict() == {'value': values.tolist()}
print('NumPy, Arrow, and datasets conversion check passed')
import torch
from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import _ppu_zero_cp_padding
for dtype in (torch.float32, torch.bfloat16):
    for noncontiguous in (False, True):
        original = torch.arange(54, device='cuda', dtype=torch.float32).reshape(9, 2, 3).to(dtype)
        original[0, 0, 0] = float('nan')
        original[1, 0, 0] = float('inf')
        original[8, 0, 0] = float('nan')
        if noncontiguous:
            original = original.transpose(1, 2)
        gradient = original.clone()
        cu_seqlens = torch.tensor([0, 5], dtype=torch.int32, device='cuda')
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                _ppu_zero_cp_padding(gradient, cu_seqlens)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _ppu_zero_cp_padding(gradient, cu_seqlens)
        for end in (0, 1, 5, 9, 12):
            gradient.copy_(original)
            cu_seqlens[-1].fill_(end)
            graph.replay()
            expected = original.clone()
            expected[end:].zero_()
            torch.testing.assert_close(gradient, expected, rtol=0, atol=0, equal_nan=True)
        print('TE CP zero-padding graph capture and dynamic-boundary replay checks passed:', dtype, 'noncontiguous=', noncontiguous)
PY
make -q -C megatron/core/datasets
if python -c 'import json; raise SystemExit(json.load(open(".ppu-ci/manifest.json")).get("test_kind") not in ("functional", "combined"))'; then
    python -I "$PPU_CONTROL_DIR/ppu_functional_environment.py" --bundle "$PPU_ARTIFACT_DIR" --devices 1
fi
python -I - <<'PY'
import sys
from pathlib import Path
import torch
import megatron.core
import megatron.training
from megatron.core.datasets import helpers_cpp
from megatron.core.extensions import transformer_engine
from megatron.core.ssm import gated_delta_net, mamba_mixer
import megatron.core.inference.inference_client
import google.protobuf
from importlib.metadata import version
assert Path(google.protobuf.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert google.protobuf.__version__ == version('protobuf')
print('protobuf:', google.protobuf.__version__, google.protobuf.__file__)
assert transformer_engine.HAVE_TE, 'Megatron did not enable Transformer Engine'
assert mamba_mixer.HAVE_MAMBA_SSM, 'Megatron did not enable Mamba SSM'
assert mamba_mixer.causal_conv1d_fn is not None, 'Megatron did not enable causal-conv1d'
assert gated_delta_net.HAVE_FLA, 'Megatron did not enable PPU FLA Core'
print('Megatron FLA capabilities:', 'GDN=', gated_delta_net.HAVE_FLA, 'GDN2=', gated_delta_net.HAVE_FLA_GDN2)
assert Path(megatron.core.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert Path(helpers_cpp.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
print('megatron.core:', megatron.core.__version__, megatron.core.__file__)
print('torch:', torch.__version__, 'PPU device count visible to the build Pod:', torch.cuda.device_count())
print('PPU build and import checks passed:', helpers_cpp.__file__)
PY
python - <<'PY'
from pathlib import Path
import megatron.post_training
import megatron.rl
for module in (megatron.post_training, megatron.rl):
    assert Path(module.__file__).resolve().is_relative_to(Path.cwd().resolve())
    print('UT source import check passed:', module.__name__, module.__file__)
PY
mkdir -p .ppu-ci/data
if python -c 'import json; raise SystemExit(not json.load(open(".ppu-ci/manifest.json"))["config"]["unit_test"])'; then
    python -m tests.test_utils.python_scripts.download_unit_tests_dataset --assets-dir "$PWD/.ppu-ci/data"
    export HF_HOME="$PWD/.ppu-ci/data/huggingface-cache"
    export HF_HUB_CACHE="$HF_HOME/hub" HF_HUB_DISABLE_TELEMETRY=1
    HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 timeout --signal=TERM --kill-after=30s 900 python - <<'PY'
import json
import time
from pathlib import Path
from transformers import AutoTokenizer
from megatron.core.tokenizers.text.libraries.megatron_hf_tokenizer import MEGATRON_CONFIG_MAP
names = sorted({entry['tokenizer_name'] for entry in MEGATRON_CONFIG_MAP.values()})
for name in names:
    for attempt in range(3):
        try:
            AutoTokenizer.from_pretrained(name, trust_remote_code=False)
            print('UT tokenizer cache is ready:', name, flush=True)
            break
        except (OSError, RuntimeError):
            if attempt == 2:
                raise
            time.sleep(15 * (attempt + 1))
Path('.ppu-ci/data/hf-tokenizers.json').write_text(json.dumps(names))
PY
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python - <<'PY'
import json
from pathlib import Path
from transformers import AutoTokenizer
for name in json.loads(Path('.ppu-ci/data/hf-tokenizers.json').read_text()):
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True, trust_remote_code=False)
    assert tokenizer.encode('PPU CI tokenizer cache')
    print('UT tokenizer offline check passed:', name)
PY
    touch .ppu-ci/data/.ready
fi
[[ -s .ppu-ci/runtime-image.json && ! -e .ppu-ci/environment.tar.gz ]]
printf '%s\n' "$PPU_IMAGE_DIGEST" > .ppu-ci/image.txt
printf '%s\n' "$PPU_TARGET_SHA" > .ppu-ci/commit.txt
printf '%s\n' "$PPU_CONTROL_SHA" > .ppu-ci/control.txt
ended_at=$(date +%s)
printf '{"started_at":%s,"completed_at":%s,"elapsed_seconds":%s}\n' \
    "$started_at" "$ended_at" "$((ended_at - started_at))" > .ppu-ci/build-timing.json
python -I -B "$PPU_CONTROL_DIR/ppu_ci.py" seal-bundle --output "$PPU_ARTIFACT_DIR"
