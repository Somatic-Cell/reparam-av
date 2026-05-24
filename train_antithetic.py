"""Experimental antithetic training entry point for reparam25.

This script leaves the original ``train.py`` untouched.  It subclasses the
repository's ``ModelTrainer`` and replaces only the training loss with an
optional pair-aware objective:

    loss_single = -E[log h(z)]
    loss_pair   = -E[log 0.5 * (h(z) + h(A z))]

where h(z) is the reparameterized BRDF response already used by the paper's
training code and A is a measure-preserving antithetic map in the base Gaussian
domain.

Usage examples:

Baseline-compatible run through this file:
    python train_antithetic.py --experiment_name chm_mint_base \
        --config configs/rgl.yaml --device 0 --max_epochs 50

Pair-aware antithetic run:
    python train_antithetic.py --experiment_name chm_mint_av_neg \
        --config configs/rgl.yaml --device 0 --max_epochs 50 \
        --antithetic_mode negate --antithetic_pair_weight 1.0

Correlation probe without changing the loss:
    python train_antithetic.py --experiment_name chm_mint_probe \
        --config configs/rgl.yaml --device 0 --max_epochs 1 \
        --antithetic_mode negate --antithetic_probe
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import lightning as pl
import torch
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import OmegaConf

from models.neureparam import box_muller
from train import ModelTrainer
from utils.antithetic import (
    antithetic_gaussian,
    antithetic_variance_factor,
    equal_two_sample_factor,
    pair_correlation,
)


class AntitheticModelTrainer(ModelTrainer):
    """ModelTrainer with an optional antithetic pair-aware training objective."""

    def _reparameterized_response(
        self,
        f_rgb: torch.Tensor,
        wo: torch.Tensor,
        cond: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the same scalar reparameterized response as train.py.

        This mirrors the original training code:
            response = brdf * relu(detJ), blended with defensive sampling.
        Keeping it here avoids modifying the upstream file and makes the
        antithetic experiment easy to remove.
        """

        wi, detJ = self.model.detJ(cond, z)
        brdf = self.neumip.get_rgb(f_rgb, wo, wi).relu().mean(-1).add(1e-14)
        reparam = brdf * detJ.relu()  # clamp the Jacobian to enforce injectivity

        # Defensive sampling term from the original implementation.
        r2 = 1.0 + z.square().sum(-1)
        wi2 = z / r2.unsqueeze(-1).sqrt()
        detJ2 = 1.0 / r2.square()
        brdf2 = self.neumip.get_rgb(f_rgb, wo, wi2).relu().mean(-1).add(1e-14)
        reparam2 = brdf2 * detJ2

        alpha = float(self.hparams.alpha)
        return reparam * (1.0 - alpha) + reparam2 * alpha

    def training_step(self, batch, batch_idx):
        u, wo = batch["u"], batch["wo"]
        B = u.shape[0]

        # Neural feature and input condition, as in the original train.py.
        f_rgb = self.neumip.get_displace(u, wo)
        cond = self.model.encode_cond(wo, f_rgb).repeat_interleave(self.spp, dim=0)
        f_rgb = f_rgb.repeat_interleave(self.spp, dim=0)
        wo = wo.repeat_interleave(self.spp, dim=0)

        # Sample the prior distribution with the repository's stratification.
        sample2 = (self.strata + torch.rand(B, self.spp, 2, device=wo.device)) / self.spp_
        z = box_muller(sample2).reshape(-1, 2)

        reparam = self._reparameterized_response(f_rgb, wo, cond, z)
        loss_single = -torch.log(reparam).mean()

        mode = str(getattr(self.hparams, "antithetic_mode", "none"))
        pair_weight = float(getattr(self.hparams, "antithetic_pair_weight", 0.0))
        probe = bool(getattr(self.hparams, "antithetic_probe", False))

        use_pair = mode not in ("none", "identity") and (pair_weight > 0.0 or probe)

        if use_pair:
            z_av = antithetic_gaussian(z, mode)
            reparam_av = self._reparameterized_response(f_rgb, wo, cond, z_av)
            pair_reparam = 0.5 * (reparam + reparam_av)
            loss_pair = -torch.log(pair_reparam).mean()

            # pair_weight=0 gives a pure diagnostic run; pair_weight=1 gives
            # the pure pair-aware Jensen objective.
            loss = (1.0 - pair_weight) * loss_single + pair_weight * loss_pair

            with torch.no_grad():
                corr = pair_correlation(reparam, reparam_av)
                av_factor = antithetic_variance_factor(corr)
                equal_two_factor = equal_two_sample_factor(corr)

            self.log("train/loss_single", loss_single, prog_bar=False)
            self.log("train/loss_pair", loss_pair, prog_bar=False)
            self.log("train/av_corr", corr, prog_bar=True)
            self.log("train/av_var_factor_vs_one", av_factor, prog_bar=False)
            self.log("train/av_var_factor_vs_two_iid", equal_two_factor, prog_bar=False)
        else:
            loss = loss_single

        if loss.isnan() or loss.isinf():
            print("Get NAN!")
            return None

        self.log("train/loss", loss, prog_bar=True)
        return loss


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument("--config", type=str, default="configs/rgl.yaml")
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--log_path", type=str, default="./logs")
    parser.add_argument("--resume", dest="resume", action="store_true")
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--device", type=int, required=False, default=None)
    parser.set_defaults(resume=False)
    return parser


def main() -> None:
    parser = _build_parser()

    # Merge command-line arguments with YAML arguments, matching train.py.
    args0, _ = parser.parse_known_args()
    cfg = OmegaConf.load(args0.config)
    for key, value in cfg.items():
        parser.add_argument(f"--{key}", type=type(value), default=value)

    parser.add_argument(
        "--antithetic_mode",
        type=str,
        default="none",
        choices=[
            "none",
            "identity",
            "negate",
            "gaussian_neg",
            "flip_x",
            "flip_y",
            "radial",
            "radial_neg",
        ],
        help="Measure-preserving base-domain map A used for antithetic pairing.",
    )
    parser.add_argument(
        "--antithetic_pair_weight",
        type=float,
        default=0.0,
        help="Blend weight for pair loss. 0=baseline loss, 1=pair-aware loss.",
    )
    parser.add_argument(
        "--antithetic_probe",
        action="store_true",
        help="Log antithetic correlation without changing the loss.",
    )

    args = parser.parse_args()
    pl.seed_everything(args.seed)

    log_path = Path(args.log_path)
    logger = TensorBoardLogger(log_path, name=args.experiment_name)
    checkpoint_path = log_path / args.experiment_name
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        checkpoint_path,
        monitor="val/loss",
        save_top_k=8,
        save_last=True,
        every_n_epochs=1,
    )

    last_ckpt = checkpoint_path / "last.ckpt" if args.resume else None
    if last_ckpt is None or not last_ckpt.exists():
        last_ckpt = None
    else:
        last_ckpt = str(last_ckpt)

    model = AntitheticModelTrainer(args)
    trainer = Trainer(
        accelerator="gpu",
        devices=[args.device],
        logger=logger,
        callbacks=[checkpoint_callback],
        log_every_n_steps=1,
        max_epochs=args.max_epochs,
        check_val_every_n_epoch=1,
    )
    trainer.fit(model, ckpt_path=last_ckpt)


if __name__ == "__main__":
    main()
