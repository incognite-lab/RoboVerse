"""ResNet-18 + proprioception MLP + GRU for the 34-action ChairMan interface."""

from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torch.utils.checkpoint import checkpoint


# Matches SB3_chairman_env.upper_body_joint_names, followed by walk commands.
# This is action order, not the simulator's joint-observation order.
ACTION_GROUP_SIZES = (
    ("waist", 3),
    ("left_arm", 7),
    ("right_arm", 7),
    ("left_fingers", 7),
    ("right_fingers", 7),
    ("direction", 3),
)


class RecurrentVisionStudent(nn.Module):
    """Consume one step or a batch-first sequence and return actions + memory.

    RGB is float RGB in [0, 1]. Proprioception consists of all joint angles
    [rad], joint velocities [rad/s], IMU-frame angular velocity [rad/s] plus
    projected unit gravity in imu_in_pelvis (six IMU features), and the previous *executed*
    34-action vector in the environment's physical units.

    Single step: images [B,3,H,W], other inputs [B,D], reset_mask [B].
    Sequence: images [B,T,3,H,W], other inputs [B,T,D], reset_mask [B,T].
    True resets memory BEFORE the corresponding observation, including resets
    inside sequences. Hidden state is explicit [num_layers,B,hidden_size]; no
    state is retained in this module. Detach it at truncated-BPTT boundaries.
    """

    num_actions = 34
    imu_dim = 6

    def __init__(
        self,
        num_joints: int = 43,
        hidden_size: int = 256,
        num_layers: int = 1,
        proprio_embedding_size: int = 128,
        pretrained_visual: bool = False,
        visual_batch_size: int = 0,
        checkpoint_visual: bool = True,
        architecture_version: int = 2,
        visual_normalization: str | None = None,
        visual_bfloat16: bool = False,
    ):
        super().__init__()
        if min(num_joints, hidden_size, num_layers, proprio_embedding_size) <= 0:
            raise ValueError("Joint count and network dimensions must be positive")
        self.num_joints = num_joints
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        if visual_batch_size < 0:
            raise ValueError("visual_batch_size must be nonnegative (0 means no chunking)")
        self.visual_batch_size = visual_batch_size
        self.checkpoint_visual = checkpoint_visual
        self.visual_bfloat16 = visual_bfloat16
        if architecture_version not in (1, 2):
            raise ValueError("Unsupported recurrent architecture_version")
        self.architecture_version = architecture_version
        self.visual_normalization = visual_normalization or (
            "batchnorm" if pretrained_visual or architecture_version == 1 else "groupnorm")
        if self.visual_normalization not in ("batchnorm", "groupnorm"):
            raise ValueError("visual_normalization must be batchnorm or groupnorm")
        if pretrained_visual and self.visual_normalization != "batchnorm":
            raise ValueError("Pretrained ResNet requires its calibrated BatchNorm statistics")
        self.proprio_dim = 2 * num_joints + self.imu_dim + self.num_actions

        # No download by default. Opting into ImageNet weights may download them.
        weights = ResNet18_Weights.DEFAULT if pretrained_visual else None
        self.visual_encoder = resnet18(weights=weights)
        self.visual_encoder.fc = nn.Identity()
        if self.visual_normalization == "groupnorm":
            # Per-image statistics work for both streaming and sequence replay.
            # Frozen, uncalibrated BatchNorm made the old encoder explode and
            # saturated every input gate of the GRU (including proprioception).
            self._replace_batch_norm(self.visual_encoder)
        self.visual_norm = nn.LayerNorm(512) if architecture_version == 2 else nn.Identity()
        self.proprio_norm = (nn.LayerNorm(proprio_embedding_size)
                             if architecture_version == 2 else nn.Identity())
        self.last_diagnostics = {}
        self.collect_diagnostics = False
        self.proprio_encoder = nn.Sequential(
            nn.Linear(self.proprio_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, proprio_embedding_size),
            nn.ReLU(),
        )
        self.gru = nn.GRU(
            512 + proprio_embedding_size, hidden_size,
            num_layers=num_layers, batch_first=True,
        )
        self.action_heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(hidden_size, 128), nn.ReLU(), nn.Linear(128, size))
            for name, size in ACTION_GROUP_SIZES
        })
        self.action_slices = OrderedDict()
        start = 0
        for name, size in ACTION_GROUP_SIZES:
            self.action_slices[name] = slice(start, start + size)
            start += size

        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.register_buffer("proprio_mean", torch.zeros(self.proprio_dim))
        self.register_buffer("proprio_std", torch.ones(self.proprio_dim))
        self._freeze_batch_norm_statistics()

    @staticmethod
    def _replace_batch_norm(module):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                replacement = nn.GroupNorm(32, child.num_features, eps=child.eps)
                with torch.no_grad():
                    replacement.weight.copy_(child.weight)
                    replacement.bias.copy_(child.bias)
                setattr(module, name, replacement)
            else:
                RecurrentVisionStudent._replace_batch_norm(child)

    def _freeze_batch_norm_statistics(self):
        # Avoid dependence on future frames / other environments through batch
        # statistics, and allow one-frame inference at small resolutions.
        # Affine and convolution parameters are controlled by the separate
        # visual warmup schedule; eval() here freezes statistics only.
        for module in self.visual_encoder.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self._freeze_batch_norm_statistics()
        return self

    @torch.no_grad()
    def set_proprio_normalization(self, mean: torch.Tensor, std: torch.Tensor):
        """Install training-set statistics; saved with the model state_dict.

        Feature order: positions, velocities, IMU, previous executed actions.
        Defaults are identity; validation/evaluation must reuse training stats.
        """
        mean = torch.as_tensor(mean, device=self.proprio_mean.device, dtype=self.proprio_mean.dtype)
        std = torch.as_tensor(std, device=self.proprio_std.device, dtype=self.proprio_std.dtype)
        if mean.shape != self.proprio_mean.shape or std.shape != self.proprio_std.shape:
            raise ValueError(f"Normalization statistics must have shape ({self.proprio_dim},)")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError("Normalization statistics must be finite with strictly positive std")
        self.proprio_mean.copy_(mean)
        self.proprio_std.copy_(std)

    def initial_hidden(self, batch_size: int) -> torch.Tensor:
        """Allocate zero memory on the model's current device and dtype."""
        return self.gru.weight_ih_l0.new_zeros(self.num_layers, batch_size, self.hidden_size)

    def forward(
        self,
        images: torch.Tensor,
        joint_positions: torch.Tensor,
        joint_velocities: torch.Tensor,
        imu: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        single_step = images.ndim == 4
        if images.ndim not in (4, 5):
            raise ValueError("Images must be [B,3,H,W] or [B,T,3,H,W]")
        if not images.is_floating_point():
            raise ValueError("Images must be floating-point RGB in [0,1], not uint8")
        leading = images.shape[:-3]
        if images.shape[-3] != 3 or min(images.shape[-2:]) < 32 or min(leading) <= 0:
            raise ValueError("Expected a nonempty RGB batch with image height/width >= 32")
        for name, value, size in (
            ("joint_positions", joint_positions, self.num_joints),
            ("joint_velocities", joint_velocities, self.num_joints),
            ("imu", imu, self.imu_dim),
            ("previous_actions", previous_actions, self.num_actions),
        ):
            if value.shape != (*leading, size):
                raise ValueError(f"{name} must have shape {(*leading, size)}, got {tuple(value.shape)}")
        if reset_mask is not None:
            if reset_mask.shape != leading or reset_mask.dtype != torch.bool:
                raise ValueError(f"reset_mask must be boolean with shape {tuple(leading)}")
            reset_mask = reset_mask.to(device=images.device)
        batch_size = images.shape[0]
        steps = 1 if single_step else images.shape[1]
        if hidden is None:
            hidden = self.initial_hidden(batch_size)
        elif hidden.shape != (self.num_layers, batch_size, self.hidden_size):
            raise ValueError("Hidden state shape must be [num_layers,B,hidden_size]")

        rgb = images.reshape(-1, *images.shape[-3:])
        # ResNet convolutions consume the FULL image (e.g. 360x640), without
        # an input resize. Adaptive global pooling still yields 512 features.
        # Bound peak encoder memory independently of env/sequence batch size.
        chunk_size = self.visual_batch_size or rgb.shape[0]
        visual_chunks = []
        use_bfloat16 = self.visual_bfloat16 and rgb.is_cuda
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bfloat16):
            for chunk in rgb.split(chunk_size):
                normalized = (chunk - self.image_mean) / self.image_std
                if use_bfloat16:
                    normalized = normalized.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
                if self.visual_batch_size and self.checkpoint_visual and self.training and torch.is_grad_enabled():
                    encoded = checkpoint(self.visual_encoder, normalized, use_reentrant=False)
                else:
                    encoded = self.visual_encoder(normalized)
                visual_chunks.append(encoded.float())
        visual = self.visual_norm(torch.cat(visual_chunks, dim=0))
        proprio = torch.cat((joint_positions, joint_velocities, imu, previous_actions), dim=-1)
        proprio = self.proprio_norm(self.proprio_encoder((proprio - self.proprio_mean) / self.proprio_std))
        fused = torch.cat(
            (visual.reshape(batch_size, steps, 512), proprio.reshape(batch_size, steps, -1)), dim=-1
        )
        if self.collect_diagnostics:
            with torch.no_grad():
                gate_inputs = torch.nn.functional.linear(
                    fused.detach(), self.gru.weight_ih_l0, self.gru.bias_ih_l0)
                self.last_diagnostics = {
                    "visual_rms": visual.detach().square().mean().sqrt(),
                    "visual_abs_max": visual.detach().abs().max(),
                    "proprio_rms": proprio.detach().square().mean().sqrt(),
                    "gru_input_saturation_fraction": (gate_inputs.abs() > 10).float().mean(),
                }
        if reset_mask is None:
            features, hidden = self.gru(fused, hidden)
        else:
            resets = reset_mask.reshape(batch_size, steps)
            outputs = []
            for step in range(steps):
                hidden = hidden.masked_fill(resets[:, step].view(1, batch_size, 1), 0.0)
                output, hidden = self.gru(fused[:, step:step + 1], hidden)
                outputs.append(output)
            features = torch.cat(outputs, dim=1)
        actions = torch.cat([head(features) for head in self.action_heads.values()], dim=-1)
        if self.collect_diagnostics:
            self.last_diagnostics.update(
                hidden_saturation_fraction=(hidden.detach().abs() > .99).float().mean(),
                action_std_across_samples=actions.detach().reshape(-1, self.num_actions).std(0, unbiased=False).mean(),
            )
        # Raw physical action targets: clipping/rate limiting belongs to the
        # existing control wrapper. Output ranges mix angles and walk commands.
        return (actions[:, 0] if single_step else actions), hidden
