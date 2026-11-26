import os
import sys
import runpod
import numpy as np

sys.path.insert(0, "/workspace/Isaac-GR00T")

# Obsługa zarówno nowej (N1.5/N1.6+), jak i starszej struktury repozytorium Isaac-GR00T
try:
    from gr00t.policy.gr00t_policy import Gr00tPolicy
except ImportError:
    try:
        from gr00t.policy import Gr00tPolicy
    except ImportError:
        from gr00t.model.policy import Gr00tPolicy

from gr00t.experiment.data_config import DATA_CONFIG_MAP

MODEL_PATH = os.environ.get("MODEL_PATH", "nvidia/GR00T-N1-2B")
EMBODIMENT_TAG = os.environ.get("EMBODIMENT_TAG", "gr1")
DATA_CONFIG_NAME = os.environ.get("DATA_CONFIG_NAME", "gr1_arms_only")

data_config = DATA_CONFIG_MAP[DATA_CONFIG_NAME]
policy = Gr00tPolicy(
    model_path=MODEL_PATH,
    modality_config=data_config.modality_config(),
    modality_transform=data_config.transform(),
    embodiment_tag=EMBODIMENT_TAG,
    device="cuda"
)

def handler(job):
    job_input = job["input"]
    obs = {
        "video.ego_view": np.array(job_input["video"], dtype=np.uint8),
        "state.single_arm": np.array(job_input["state"], dtype=np.float32),
        "annotation.human.action.task_description": [job_input["language"]]
    }
    action = policy.get_action(obs)
    return {k: v.tolist() for k, v in action.items()}

runpod.serverless.start({"handler": handler})
