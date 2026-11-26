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

    # Domyślnie najnowszy model bazowy N1.7-3B oraz tag robota z listy Base model tags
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

        # Jeśli użytkownik przesłał gotowy słownik 'obs', użyj go bezpośrednio;
        # w przeciwnym razie zbuduj go automatycznie na podstawie modality_config modelu
        if "obs" in job_input:
            obs = {
                k: np.array(v) if isinstance(v, list) and k != "language" else v
                for k, v in job_input["obs"].items()
            }
        else:
            obs = {}
            mod_cfg = getattr(p, "modality_config", {})
            # Automatyczne dopasowanie kluczy video, state i language dla wybranego robota
            if "video" in mod_cfg:
                for key in mod_cfg["video"].modality_keys:
                    obs[key] = np.array(job_input["video"], dtype=np.uint8)
            else:
                obs["video.ego_view"] = np.array(job_input["video"], dtype=np.uint8)

            if "state" in mod_cfg:
                for key in mod_cfg["state"].modality_keys:
                    obs[key] = np.array(job_input["state"], dtype=np.float32)
            else:
                obs["state.single_arm"] = np.array(job_input["state"], dtype=np.float32)

            if "language" in mod_cfg:
                for key in mod_cfg["language"].modality_keys:
                    obs[key] = [job_input["language"]]
            else:
                obs["annotation.human.action.task_description"] = [job_input["language"]]

        result = p.get_action(obs)
        # N1.7 może zwracać krotkę (action_dict, info) lub sam słownik action_dict
        action = result[0] if isinstance(result, tuple) else result
        return {k: v.tolist() if hasattr(v, "tolist") else v for k, v in action.items()}

    except Exception:
        err = traceback.format_exc()
        print("BŁĄD WYKONANIA:\n", err, flush=True)
        raise RuntimeError(err)

runpod.serverless.start({"handler": handler})
