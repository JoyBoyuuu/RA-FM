import argparse
import copy
import json
import sys
from argparse import Namespace
from pathlib import Path

import munch
import torch
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tcfm_utils import TCFMDumpDataset, inject_lora, set_seed, tcfm_collate
from tools.training.train_tcfm_flowhead import compute_losses, to_device
from trainer import LanguageModeling


def count_parameters(module):
    return sum(parameter.numel() for parameter in module.parameters())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--conf_path", required=True)
    parser.add_argument("--dump", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.conf_path) as handle:
        conf = munch.munchify(yaml.safe_load(handle))
    model_args = type("Args", (), {})()
    model = LanguageModeling(model_args, conf)
    state = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    if "epoch" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad = False

    base_flowhead = copy.deepcopy(model.loss_fn.net).to(device).float().eval()
    flowhead = copy.deepcopy(base_flowhead)
    replaced = inject_lora(flowhead, rank=4, alpha=8, dropout=0.05)
    for name, parameter in flowhead.named_parameters():
        parameter.requires_grad = "lora_" in name

    dataset = TCFMDumpDataset(args.dump)
    batch = to_device(tcfm_collate([dataset[index] for index in range(min(4, len(dataset)))]), device)
    loss_args = Namespace(
        method="tcfm",
        t_dist=str(conf.optimizer.t_dist),
        boundary_frames=16,
        curvature_weight=0.5,
        direction_weight=0.1,
        q0_change_weight=0.25,
        lambda_transition=0.05,
        lambda_boundary=0.05,
        lambda_drift=0.05,
        trajectory_scale=1.0,
    )
    generator = torch.Generator(device=device).manual_seed(242)
    total, losses = compute_losses(
        flowhead,
        base_flowhead,
        batch,
        loss_args,
        float(conf.optimizer.sigma_min),
        resample_path=True,
        flow_generator=generator,
    )
    total.backward()
    trainable = [name for name, parameter in flowhead.named_parameters() if parameter.requires_grad]
    gradients = [name for name, parameter in flowhead.named_parameters() if parameter.grad is not None]
    non_lora_gradients = [name for name in gradients if "lora_" not in name]
    frozen_full_model = all(not parameter.requires_grad for parameter in model.parameters())
    only_lora_trainable = bool(trainable) and all("lora_" in name for name in trainable)
    gradient_only_lora = bool(gradients) and not non_lora_gradients
    report = {
        "device": str(device),
        "checkpoint": args.ckpt_path,
        "dump_records": len(dataset),
        "full_model_parameters": count_parameters(model),
        "flowhead_parameters": count_parameters(flowhead),
        "trainable_parameters": sum(parameter.numel() for parameter in flowhead.parameters() if parameter.requires_grad),
        "frozen_full_model": frozen_full_model,
        "only_lora_trainable": only_lora_trainable,
        "gradient_only_lora": gradient_only_lora,
        "lora_layers": replaced,
        "trainable_names": trainable,
        "non_lora_gradient_names": non_lora_gradients,
        "losses": {name: float(value.detach().item()) for name, value in losses.items()},
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "model_audit.json", "w") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
    with open(output_dir / "MODEL_AUDIT.md", "w") as handle:
        handle.write("# TCFM Model Audit\n\n")
        handle.write(f"- Full model frozen: `{frozen_full_model}`\n")
        handle.write(f"- Only LoRA parameters trainable: `{only_lora_trainable}`\n")
        handle.write(f"- Gradients restricted to LoRA: `{gradient_only_lora}`\n")
        handle.write(f"- LoRA layers: `{len(replaced)}`\n")
        handle.write(f"- Trainable parameters: `{report['trainable_parameters']}`\n")
        handle.write(f"- TCFM smoke loss: `{float(total.detach().item()):.6f}`\n")
    if not (frozen_full_model and only_lora_trainable and gradient_only_lora):
        raise SystemExit("model freeze/LoRA audit failed")
    print(output_dir / "MODEL_AUDIT.md", flush=True)


if __name__ == "__main__":
    main()
