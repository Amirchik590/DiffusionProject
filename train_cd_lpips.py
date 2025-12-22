import argparse
import copy
import json
import math
import os
import pickle
import random
import sys
import time
from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torchvision.utils import make_grid, save_image
import lpips as lpips_pkg


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir, os.pardir))
for path_entry in (_THIS_DIR, _REPO_ROOT):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def torch_save(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def to_onehot(labels: torch.Tensor, num_classes: int = 10) -> torch.Tensor:
    return F.one_hot(labels, num_classes=num_classes).to(torch.float32)


def make_karras_sigmas(num_steps: int, sigma_min: float, sigma_max: float, rho: float, device) -> torch.Tensor:
    i = torch.arange(num_steps, device=device, dtype=torch.float32)
    t = i / max(num_steps - 1, 1)
    sigmas = (sigma_max ** (1.0 / rho) + t * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))) ** rho
    return sigmas


def forward_no_autocast(net, x, sigma, class_labels):
    with torch.autocast(device_type="cuda", enabled=False):
        return net(x, sigma, class_labels)


@torch.no_grad()
def pf_ode_euler_step(teacher_net, x, sigma_from, sigma_to, class_labels):
    B = x.shape[0]
    s_from = sigma_from.view(B, 1, 1, 1)
    s_to = sigma_to.view(B, 1, 1, 1)
    den = forward_no_autocast(teacher_net, x, sigma_from, class_labels)
    d = (x - den) / torch.clamp(s_from, min=1e-12)
    return x + (s_to - s_from) * d


@torch.no_grad()
def pf_ode_heun_step(teacher_net, x, sigma_from, sigma_to, class_labels):
    B = x.shape[0]
    s_from = sigma_from.view(B, 1, 1, 1)
    s_to = sigma_to.view(B, 1, 1, 1)

    den1 = forward_no_autocast(teacher_net, x, sigma_from, class_labels)
    d1 = (x - den1) / torch.clamp(s_from, min=1e-12)
    x_euler = x + (s_to - s_from) * d1

    den2 = forward_no_autocast(teacher_net, x_euler, sigma_to, class_labels)
    d2 = (x_euler - den2) / torch.clamp(s_to, min=1e-12)

    return x + (s_to - s_from) * (0.5 * d1 + 0.5 * d2)


@dataclass
class PrecondInfo:
    name: str
    sigma_data: float = 0.5
    beta_d: float = 19.9
    beta_min: float = 0.1
    M: float = 1000.0
    u: Optional[torch.Tensor] = None

class ConsistencyPrecond(nn.Module):
    def __init__(self, base_model: nn.Module, precond: PrecondInfo, eps: float):
        super().__init__()
        self.model = base_model
        self.precond = precond
        self.eps = float(eps)

    @staticmethod
    def _vp_sigma_inv(sigma: torch.Tensor, beta_d: float, beta_min: float) -> torch.Tensor:
        b_d = float(beta_d)
        b_m = float(beta_min)
        return (torch.sqrt(b_m * b_m + 2.0 * b_d * torch.log1p(sigma * sigma)) - b_m) / b_d

    def forward(self, x: torch.Tensor, sigma: torch.Tensor, class_labels: Optional[torch.Tensor] = None, **model_kwargs):
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
        eps = float(self.eps)
        sd = float(self.precond.sigma_data)
        sd2 = sd * sd
        c_skip = sd2 / ((sigma - eps) ** 2 + sd2)
        c_out = (sd * (sigma - eps)) / torch.sqrt(sigma ** 2 + sd2)
        c_in = 1.0 / torch.sqrt(sigma ** 2 + sd2)
        c_noise = torch.log(torch.clamp(sigma, min=1e-12)) / 4.0
        x_in = (c_in * x).to(torch.float32)
        noise_in = c_noise.flatten()
        y = self.model(x_in, noise_in, class_labels=class_labels, **model_kwargs).to(torch.float32)
        out = c_skip * x + c_out * y
        return out


@torch.no_grad()
def consistency_multistep_sample(
    net: nn.Module,
    *,
    num: int,
    class_labels: torch.Tensor,
    sigma_max: float,
    sigmas_desc: torch.Tensor,
    eps: float,
    steps: int,
    device_index: int,
    seed: int = 0,
) -> torch.Tensor:
    if steps < 1:
        steps = 1
    if steps > len(sigmas_desc):
        steps = len(sigmas_desc)

    device = torch.device("cuda:" + str(device_index))

    if steps == 1:
        sigmas = sigmas_desc[:1]
    else:
        idx = torch.linspace(0, len(sigmas_desc) - 1, steps, device=device)
        idx = idx.round().long().clamp_(0, len(sigmas_desc) - 1)
        sigmas = torch.sort(sigmas_desc[idx], descending=True).values

    eps_f = float(eps)

    with torch.random.fork_rng(devices=[device_index]):
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))

        x = torch.randn(num, 3, 32, 32, device=device) * float(sigmas[0])

        for j in range(len(sigmas)):
            t = float(sigmas[j])
            sigma = torch.full([num], t, device=device)
            x = forward_no_autocast(net, x, sigma, class_labels)
            if j < len(sigmas) - 1:
                t_next = float(sigmas[j + 1])
                noise_std = math.sqrt(max(t_next * t_next - eps_f * eps_f, 0.0))
                x = x + torch.randn_like(x) * noise_std
    return x


def build_lpips(net_type: str, device: torch.device) -> Optional[nn.Module]:
    if lpips_pkg is None:
        return None
    lp = lpips_pkg.LPIPS(net=net_type)
    lp = lp.to(device).eval()
    for p in lp.parameters():
        p.requires_grad_(False)
    return lp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher_pkl", type=str, required=True)
    p.add_argument("--data", type=str, default="./data")
    p.add_argument("--outdir", type=str, default="runs/cd_sanity_single")
    p.add_argument("--download", action="store_true")

    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ema_decay", type=float, default=0.99)
    p.add_argument("--weight_decay", type=float, default=0.0)

    p.add_argument("--N", type=int, default=32)
    p.add_argument("--rho", type=float, default=7.0)
    p.add_argument("--sigma_min", type=float, default=0.002)
    p.add_argument("--sigma_max", type=float, default=80.0)
    p.add_argument("--eps", type=float, default=None)
    p.add_argument("--teacher_solver", type=str, default="euler", choices=["euler", "heun"])

    p.add_argument("--loss", type=str, default="lpips", choices=["lpips", "l2", "l1"])
    p.add_argument("--lpips_net", type=str, default="alex", choices=["alex", "vgg", "squeeze"])

    p.add_argument("--disable_aug", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--sample_every", type=int, default=200)
    p.add_argument("--sample_steps", type=int, default=8)
    p.add_argument("--sample_seed", type=int, default=0)
    p.add_argument("--sample_both", action="store_true")
    p.add_argument("--save_every", type=int, default=0)

    args = p.parse_args()

    device_index = torch.cuda.current_device()
    device = torch.device("cuda:" + str(device_index))

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    stats_path = os.path.join(args.outdir, "stats.jsonl")

    print(" Device:" + torch.cuda.get_device_name(device), flush=True)
    print(" Teacher:" + str(args.teacher_pkl), flush=True)

    with open(args.teacher_pkl, "rb") as f:
        obj = pickle.load(f)
    teacher = obj["ema"] if (isinstance(obj, dict) and "ema" in obj) else obj
    if not isinstance(teacher, nn.Module):
        return

    teacher = teacher.to(device).eval()
    for p_ in teacher.parameters():
        p_.requires_grad_(False)
    precond = PrecondInfo(name="edm", sigma_data=float(getattr(teacher, "sigma_data", 0.5)))

    t_sigma_min = float(getattr(teacher, "sigma_min", 0.0))
    t_sigma_max = float(getattr(teacher, "sigma_max", float("inf")))
    sigma_min = max(float(args.sigma_min), t_sigma_min)
    sigma_max = min(float(args.sigma_max), t_sigma_max)
    if not math.isfinite(sigma_max):
        sigma_max = float(args.sigma_max)
    eps = float(args.eps) if args.eps is not None else float(sigma_min)
    student_base = copy.deepcopy(teacher.model)
    ema_base = copy.deepcopy(teacher.model)

    student = ConsistencyPrecond(student_base, precond=precond, eps=eps).to(device).train()
    ema = ConsistencyPrecond(ema_base, precond=precond, eps=eps).to(device).eval()

    for p_ in student.parameters():
        p_.requires_grad_(True)
    for p_ in ema.parameters():
        p_.requires_grad_(False)

    lpips_fn = None
    if args.loss == "lpips":
        print("Lpips:" + str(args.lpips_net), flush=True)
        lpips_fn = build_lpips(args.lpips_net, device=device)
        if lpips_fn is None:
            args.loss = "l2"

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    aug = transforms.RandomHorizontalFlip() if (not args.disable_aug) else transforms.Lambda(lambda x: x)
    tfm = transforms.Compose(
        [
            aug,
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    ds = datasets.CIFAR10(root=args.data, train=True, download=args.download, transform=tfm)
    num_workers = 4
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )

    sigmas = make_karras_sigmas(args.N, sigma_min, sigma_max, args.rho, device=device)
    if hasattr(teacher, "round_sigma"):
        sigmas = teacher.round_sigma(sigmas)
    teacher_step = pf_ode_heun_step if args.teacher_solver == "heun" else pf_ode_euler_step
    with open(stats_path, "a") as f:
        f.write("")
    opt.zero_grad(set_to_none=True)
    t0 = time.time()
    last_log_t = t0
    step = 0
    while step < args.steps:
        for x0, y in loader:
            if step >= args.steps:
                break

            x0 = x0.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_oh = to_onehot(y, 10)
            B = x0.shape[0]
            i = torch.randint(low=0, high=args.N - 1, size=(B,), device=device)
            sigma_hi = sigmas[i]
            sigma_lo = sigmas[i + 1]
            z = torch.randn_like(x0)
            x_hi = x0 + sigma_hi.view(B, 1, 1, 1) * z

            with torch.no_grad():
                x_lo_hat = teacher_step(teacher, x_hi, sigma_hi, sigma_lo, y_oh)
                target = forward_no_autocast(ema, x_lo_hat, sigma_lo, y_oh)

            pred = forward_no_autocast(student, x_hi, sigma_hi, y_oh)

            if args.loss == "l2":
                loss = F.mse_loss(pred.float(), target.float())
            elif args.loss == "l1":
                loss = F.l1_loss(pred.float(), target.float())
            else:
                pred_img = pred.float().clamp(-1, 1)
                tgt_img = target.float().clamp(-1, 1)
                loss = lpips_fn(pred_img, tgt_img).mean()

            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

            with torch.no_grad():
                for p_ema, p_stu in zip(ema.parameters(), student.parameters()):
                    p_ema.data.mul_(args.ema_decay).add_(p_stu.data, alpha=1.0 - args.ema_decay)

            if step % args.log_every == 0:
                now = time.time()
                dt = now - last_log_t
                sps = (args.log_every / max(dt, 1e-6)) if step > 0 else 0.0
                print("[step {:6d}] loss={:.6f} steps/s={:.3f}".format(step, float(loss.item()), sps), flush=True)
                with open(stats_path, "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "step": int(step),
                                "loss": float(loss.item()),
                                "time_s": float(now - t0),
                                "steps_per_s": float(sps),
                            }
                        )
                        + "\n"
                    )
                last_log_t = now

            if args.sample_every > 0 and (step % args.sample_every == 0) and step > 0:
                student.eval()
                ema.eval()
                with torch.no_grad():
                    num = 64
                    ys = torch.arange(0, 10, device=device).repeat(int(math.ceil(num / 10)))[:num]
                    yoh = to_onehot(ys, 10)

                    samp_ema = consistency_multistep_sample(
                        ema,
                        num=num,
                        class_labels=yoh,
                        sigma_max=sigma_max,
                        sigmas_desc=sigmas,
                        eps=eps,
                        steps=args.sample_steps,
                        device_index=device_index,
                        seed=args.sample_seed,
                    ).clamp(-1, 1)
                    grid = make_grid((samp_ema + 1) / 2, nrow=8)
                    save_image(grid, os.path.join(args.outdir, "samples_ema_{:07d}.png".format(step)))

                    if args.sample_both:
                        samp_stu = consistency_multistep_sample(
                            student,
                            num=num,
                            class_labels=yoh,
                            sigma_max=sigma_max,
                            sigmas_desc=sigmas,
                            eps=eps,
                            steps=args.sample_steps,
                            device_index=device_index,
                            seed=args.sample_seed,
                        ).clamp(-1, 1)
                        grid2 = make_grid((samp_stu + 1) / 2, nrow=8)
                        save_image(grid2, os.path.join(args.outdir, "samples_student_{:07d}.png".format(step)))

                student.train()
            step += 1
    ckpt_path = os.path.join(args.outdir, "final.pt")
    torch_save(
        {"student": student.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "args": vars(args)},
        ckpt_path,
    )
    print("Done saved " + str(ckpt_path) + " wall={:.2f}h".format((time.time() - t0) / 3600.0), flush=True)


if __name__ == "__main__":
    main()
