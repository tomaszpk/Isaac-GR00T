import os
import sys
import inspect
import traceback
import runpod
import numpy as np

sys.path.insert(0, "/workspace/Isaac-GR00T")

policy = None

def load_policy():
    global policy
    if policy is not None:
        return policy

    try:
        from gr00t.policy.gr00t_policy import Gr00tPolicy
    except ImportError:
        from gr00t.policy import Gr00tPolicy

    model_path = os.environ.get("MODEL_PATH", "nvidia/GR00T-N1.5-3B")
    embodiment_tag = os.environ.get("EMBODIMENT_TAG", "gr1")

    # Dopasowanie argumentów do aktualnej sygnatury Gr00tPolicy w repozytorium
    sig = inspect.signature(Gr00tPolicy.__init__).parameters
    kwargs = {"model_path": model_path}
    if "embodiment_tag" in sig:
        kwargs["embodiment_tag"] = embodiment_tag
    if "device" in sig:
        kwargs["device"] = "cuda"

    policy = Gr00tPolicy(**kwargs)
    return policy

def handler(job):
    try:
        p = load_policy()
        job_input = job["input"]
        obs = {
            "video.ego_view": np.array(job_input["video"], dtype=np.uint8),
            "state.single_arm": np.array(job_input["state"], dtype=np.float32),
            "annotation.human.action.task_description": [job_input["language"]]
        }
        action = p.get_action(obs)
        return {k: v.tolist() if hasattr(v, "tolist") else v for k, v in action.items()}
    except Exception:
        err = traceback.format_exc()
        print("BŁĄD WYKONANIA:\n", err, flush=True)
        raise RuntimeError(err)

runpod.serverless.start({"handler": handler})
