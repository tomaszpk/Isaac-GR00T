import runpod
import numpy as np
from gr00t.model.policy import Gr00tPolicy
from gr00t.experiment.data_config import DATA_CONFIG_MAP

data_config = DATA_CONFIG_MAP["gr1_arms_only"]
policy = Gr00tPolicy(
    model_path="nvidia/GR00T-N1-2B",
    modality_config=data_config.modality_config(),
    modality_transform=data_config.transform(),
    embodiment_tag="gr1",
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
