"""
A two-card training run inside a container must report memory on both cards.

Why a container. The job's resource stream attributes GPU memory by matching NVML's process
list against the training process tree. On the host the PIDs agree; inside a container NVML
reports host PIDs, the container's ``NSpid`` has no host level to translate them, and nothing
matched. Only rank 0 samples, so its own torch figure was all that was left and every other
rank's card read 0 GB for the whole run (F-0153). The deployed service runs in exactly such a
container, while every other test runs on the host, where the bug cannot appear.

So this test starts the backend image with this checkout mounted, the way the deployment
does, runs a short LoRA job on ``gpu_indexes: [0, 1]`` through the real API, and asserts that
some training-phase ``resource`` event shows memory on both cards.

The checkout is mounted as an overlay (``:O``) and the venv read-only, so nothing the root
container writes (logs, registry, job events) lands in the working tree.

Auto-skips (with a reason) without two NVIDIA GPUs, without podman (``sudo -n podman`` or
``podman``), without the image, or without the small model in the local cache.

Environment:
    TESTS_CONTAINER_IMAGE  backend image (default localhost/trusta-ast-backend-cuda:latest)

Run just this file:
    pytest tests/smoke/test_multigpu_container_resource.py -m multigpu -s
"""

import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from gpu_fixtures import multi_gpu_skip_reason  # noqa: E402
from model_fixtures import ModelUnavailable, ensure_hf_model  # noqa: E402
from training_fixtures import short_text_dataset  # noqa: E402

pytestmark = [
    pytest.mark.finetune,
    pytest.mark.multigpu,
    pytest.mark.skipif(multi_gpu_skip_reason() is not None, reason=str(multi_gpu_skip_reason())),
]

DEFAULT_IMAGE = "localhost/trusta-ast-backend-cuda:latest"
CARDS = [0, 1]
# Sampling every second instead of five gives several training-phase samples from a
# run of a few seconds. Ranks other than 0 report on the same interval.
SAMPLE_INTERVAL_S = "1"
# Below this a card is "not reported": one rank's LoRA on a 0.5B model reserves ~1.9 GB.
MIN_REPORTED_GB = 0.1
START_TIMEOUT_S = 180
TRAIN_TIMEOUT_S = 600

# Runs inside the container: one HTTP call to the backend, JSON body on stdout.
_API_SNIPPET = """
import sys, urllib.request, urllib.error
method, path = sys.argv[1], sys.argv[2]
data = sys.argv[3].encode() if len(sys.argv) > 3 else None
req = urllib.request.Request("http://127.0.0.1:8000" + path, data=data, method=method,
                             headers={"Content-Type": "application/json"})
try:
    print(urllib.request.urlopen(req, timeout=60).read().decode())
except urllib.error.HTTPError as e:
    print(e.read().decode()); sys.exit(2)
except OSError as e:
    print(str(e)); sys.exit(3)
"""


def _podman() -> list[str] | None:
    """A podman command that can start GPU containers, or None."""
    for cmd in (["sudo", "-n", "podman"], ["podman"]):
        try:
            ok = subprocess.run([*cmd, "info"], capture_output=True, timeout=60, check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        if ok.returncode == 0:
            return cmd
    return None


@pytest.fixture(scope="module")
def podman() -> tuple[list[str], str]:
    """The podman command and the backend image, which must be present."""
    cmd = _podman()
    if cmd is None:
        pytest.skip("podman is not usable here (neither `sudo -n podman` nor `podman`)")
    image = os.environ.get("TESTS_CONTAINER_IMAGE", DEFAULT_IMAGE)
    exists = subprocess.run([*cmd, "image", "exists", image], capture_output=True, check=False)
    if exists.returncode != 0:
        pytest.skip(f"container image {image} is not on this host (TESTS_CONTAINER_IMAGE)")
    return cmd, image


@pytest.fixture(scope="module")
def model_snapshot() -> str:
    """Local snapshot directory of the small causal LM."""
    try:
        _repo, path = ensure_hf_model()
    except ModelUnavailable as e:
        pytest.skip(str(e))
    return path


@pytest.fixture
def backend(podman, model_snapshot, tmp_path):
    """A backend container on this checkout; yields a function that calls its API."""
    cmd, image = podman
    venv = Path(sys.prefix)
    # The venv's python links into the interpreter install, which must exist inside too. uv
    # links it through a minor-version alias (cpython-3.12-...) beside the real directory
    # (cpython-3.12.13-...), so mount the directory holding both, as the pods do.
    python_installs = Path(sys.base_prefix).parent
    hub = Path(model_snapshot).parents[2]  # <hub>/models--org--name/snapshots/<rev>
    data = tmp_path / "data"
    data.mkdir()
    short_text_dataset(data)
    name = f"trusta-ast-test-mgpu-{uuid.uuid4().hex[:8]}"

    run = [
        *cmd, "run", "-d", "--name", name,
        "--ipc=host", "--privileged", "--device", "nvidia.com/gpu=all",
        "-e", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", "TRUSTA_WORKDIR=/trusta",
        "-e", "TRUSTA_ACCEL=cuda",
        "-e", "TRUSTA_SKIP_UV_SYNC=true",
        "-e", "TRUSTA_REPAIR_VLLM_ENV=false",
        "-e", "TRUSTA_FORCE_SYNC_CONFIG=false",
        "-e", "HF_HOME=/tmp/hf",
        "-e", f"TRAINING_MEM_SAMPLE_INTERVAL={SAMPLE_INTERVAL_S}",
        "-v", f"{PROJECT_ROOT}:/trusta:O",
        "-v", f"{venv}:/trusta/.venv:ro",
        "-v", f"{python_installs}:{python_installs}:ro",
        "-v", f"{hub}:{hub}:ro",
        "-v", f"{data}:/data:ro",
        image,
    ]  # fmt: skip
    started = subprocess.run(run, capture_output=True, text=True, check=False)
    if started.returncode != 0:
        pytest.fail(f"could not start the container: {started.stderr.strip()}")

    def api(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        args = [*cmd, "exec", name, "/trusta/.venv/bin/python", "-c", _API_SNIPPET, method, path]
        if body is not None:
            args.append(json.dumps(body))
        out = subprocess.run(args, capture_output=True, text=True, timeout=120, check=False)
        try:
            return out.returncode, json.loads(out.stdout)
        except ValueError:
            return out.returncode or 1, {"raw": out.stdout.strip(), "stderr": out.stderr.strip()}

    def running() -> bool:
        state = subprocess.run(
            [*cmd, "inspect", "--format", "{{.State.Running}}", name],
            capture_output=True,
            text=True,
            check=False,
        )
        return state.stdout.strip() == "true"

    try:
        deadline = time.monotonic() + START_TIMEOUT_S
        while True:
            rc, health = api("GET", "/health")
            if rc == 0 and health.get("status") == "healthy":
                break
            exited = not running()
            if exited or time.monotonic() > deadline:
                logs = subprocess.run(
                    [*cmd, "logs", "--tail", "40", name], capture_output=True, text=True
                )
                why = "exited" if exited else f"not healthy in {START_TIMEOUT_S}s"
                pytest.fail(f"backend {why}:\n{logs.stdout}{logs.stderr}")
            time.sleep(2)
        yield api
    finally:
        subprocess.run([*cmd, "rm", "-f", name], capture_output=True, check=False)


def test_both_cards_report_memory_while_training_in_a_container(backend, model_snapshot) -> None:
    rc, started = backend(
        "POST",
        "/training/start",
        {
            "model_name": model_snapshot,
            "method": "lora",
            "dataset_path": "/data/text_short.jsonl",
            "output_dir": "/tmp/out",
            "num_train_epochs": 10,
            "per_device_train_batch_size": 2,
            "max_seq_length": 256,
            "logging_steps": 1,
            "save_steps": 1000,
            "gpu_indexes": CARDS,
        },
    )
    assert rc == 0, f"/training/start failed: {started}"

    # Wait until training itself is over; merging and GGUF conversion afterwards are not
    # what this test is about, and the container is removed with them still running.
    deadline = time.monotonic() + TRAIN_TIMEOUT_S
    status: dict = {}
    while time.monotonic() < deadline:
        _rc, status = backend("GET", "/training/status")
        total = status.get("total_steps") or 0
        if status.get("status") in ("error", "failed") or status.get("phase") == "error":
            pytest.fail(f"training failed: {status}")
        if total and status.get("current_step", 0) >= total:
            break
        time.sleep(2)
    else:
        pytest.fail(f"training did not finish in {TRAIN_TIMEOUT_S}s: {status}")

    job_id = status.get("job_id") or status.get("session_id")
    rc, log = backend("GET", f"/training/{job_id}/log")
    assert rc == 0, f"no event log for job {job_id}: {log}"

    series = []
    for ev in log.get("events", []):
        if ev.get("type") != "resource" or ev.get("phase") != "training":
            continue
        gpus = ((ev.get("data") or {}).get("gpu") or {}).get("gpus") or []
        series.append({g["index"]: g.get("used_gb") or 0.0 for g in gpus})

    assert series, "no resource event was sampled during the training phase"
    both = [s for s in series if all(s.get(card, 0.0) >= MIN_REPORTED_GB for card in CARDS)]
    assert both, (
        "no training-phase sample shows memory on every card of the run; "
        f"used_gb per sample (card -> GB): {series}"
    )
