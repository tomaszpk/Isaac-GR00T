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

    model_path = os.environ.get("MODEL_PATH", "nvidia/GR00T-N1.7-3B")
    embodiment_tag = os.environ.get("EMBODIMENT_TAG", "real_g1_relative_eef_relative_joints")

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

        if "obs" in job_input:
            obs = {}
            for modality, subdict in job_input["obs"].items():
                if modality == "language":
                    obs[modality] = subdict
                elif modality == "video":
                    obs[modality] = {k: np.array(v, dtype=np.uint8) for k, v in subdict.items()}
                else:
                    obs[modality] = {k: np.array(v, dtype=np.float32) for k, v in subdict.items()}
        else:
            obs = {"video": {}, "state": {}, "language": {}}
            mod_cfg = getattr(p, "modality_configs", getattr(p, "modality_config", {}))

            video_arr = np.array(job_input["video"], dtype=np.uint8)
            if video_arr.ndim == 4:
                video_arr = video_arr[None, ...]

            state_arr = np.array(job_input["state"], dtype=np.float32)
            if state_arr.ndim == 2:
                state_arr = state_arr[None, ...]

            video_keys = mod_cfg["video"].modality_keys if "video" in mod_cfg else ["ego_view"]
            state_keys = mod_cfg["state"].modality_keys if "state" in mod_cfg else ["single_arm"]
            lang_keys = mod_cfg["language"].modality_keys if "language" in mod_cfg else ["annotation.human.action.task_description"]

            for k in video_keys:
                obs["video"][k] = video_arr
            for k in state_keys:
                obs["state"][k] = state_arr
            for k in lang_keys:
                obs["language"][k] = [[job_input["language"]]]

        result = p.get_action(obs)
        action = result[0] if isinstance(result, tuple) else result

        def to_serializable(obj):
            if hasattr(obj, "tolist"):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: to_serializable(v) for k, v in obj.items()}
            return obj

        mod_cfg = getattr(p, "modality_configs", getattr(p, "modality_config", {}))
        return {
            "action": to_serializable(action),
            "modality_info": {
                m: list(cfg.modality_keys) for m, cfg in mod_cfg.items()
            }
        }

    except Exception:
        err = traceback.format_exc()
        mod_info = {}
        mod_cfg = getattr(policy, "modality_configs", getattr(policy, "modality_config", {})) if policy is not None else {}
        if mod_cfg:
            mod_info = {m: list(cfg.modality_keys) for m, cfg in mod_cfg.items()}
        raise RuntimeError(f"Oczekiwane klucze modality_configs: {mod_info}\n\n{err}")

runpod.serverless.start({"handler": handler})
