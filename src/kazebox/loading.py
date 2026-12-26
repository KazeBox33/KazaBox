"""Choose a checkpoint and backend before importing either device stack."""

from dataclasses import dataclass
from pathlib import Path

from kazebox import snapshot


@dataclass(frozen=True)
class ModelSpec:
    directory: Path
    variant: str
    backend: str

    @property
    def model_id(self):
        return snapshot.QWEN3 if self.variant == snapshot.QWEN3 else snapshot.QWEN4

    @classmethod
    def resolve(cls, model=None, backend=None, *, single=False):
        if isinstance(model, cls):
            if backend is not None and backend != model.backend:
                raise ValueError("Conflicting model and backend")
            return model
        if backend == "cuda" and model is None:
            model = snapshot.QWEN4_W4
        directory = snapshot.resolve(model)
        variant = snapshot.variant(directory)
        if backend == "cuda":
            if variant == snapshot.QWEN4:
                raise ValueError("CUDA requires Qwen4-35B-A3B-4bit or official BF16")
        elif variant == snapshot.QWEN4_BF16:
            raise ValueError("Official Qwen4 BF16 requires --backend cuda")
        elif variant == snapshot.QWEN3:
            backend = backend or "metal"
            if backend not in ("metal", "metal-base", "metal-w4") and not (
                single and backend == "mlx"
            ):
                raise ValueError("Qwen3 requires a Metal backend, CUDA or single-request MLX")
        else:
            backend = backend or ("mlx-native" if single else "mlx-hybrid")
            if backend not in ("mlx-hybrid", "mlx-replay", "mlx-native"):
                raise ValueError("Qwen4 uses mlx-hybrid, mlx-replay or mlx-native")
        return cls(directory, variant, backend)

    def load(
        self,
        *,
        projections=None,
        expert_cache_mib=None,
        expert_host_mib=0,
        warm_experts=False,
        expert_prefetch=False,
        expert_overlap=False,
        max_context=None,
        cuda_graphs=True,
        warm_ple=True,
    ):
        official = self.variant == snapshot.QWEN4_BF16
        if (expert_host_mib or warm_experts) and not official:
            raise ValueError(
                "--expert-host-mib and --warm-experts are for official Qwen4 BF16 on CUDA"
            )
        if self.variant == snapshot.QWEN3:
            if expert_cache_mib is not None or expert_prefetch or expert_overlap:
                raise ValueError("Expert streaming requires Qwen4")
            if self.backend != "cuda":
                if max_context is not None:
                    raise ValueError("Configurable max_context requires Qwen4")
                return self._load_qwen3(projections)
        if projections not in (None, "off"):
            raise ValueError("Projection fusion requires Qwen3 on Metal")

        if self.backend == "cuda":
            if expert_overlap and not warm_experts:
                raise ValueError("--expert-overlap requires --warm-experts on CUDA")
            if (not official and expert_cache_mib is not None) or expert_prefetch:
                raise ValueError(
                    "Use --expert-cache-mib only for official CUDA BF16. Prefetch requires MLX"
                )
            if self.variant == snapshot.QWEN3:
                from kazebox.cuda.qwen3 import Qwen3Cuda

                return Qwen3Cuda(self.directory, max_context=max_context, graphs=cuda_graphs)
            from kazebox.cuda.model import Qwen4Cuda

            return Qwen4Cuda(
                self.directory,
                max_context=max_context,
                graphs=cuda_graphs,
                warm_ple=warm_ple,
                expert_cache_mib=expert_cache_mib,
                expert_host_mib=expert_host_mib,
                warm_experts=warm_experts,
                expert_overlap=expert_overlap,
            )

        from kazebox.models.qwen4 import Qwen4

        return Qwen4.load(
            self.directory,
            stable=self.backend == "mlx-hybrid",
            replay=self.backend == "mlx-replay",
            expert_cache_mib=expert_cache_mib,
            expert_prefetch=expert_prefetch,
            expert_overlap=expert_overlap,
            max_context=max_context,
        )

    def _load_qwen3(self, projections):
        from kazebox.models.qwen3 import Qwen3

        if self.backend == "mlx":
            from kazebox.backends.mlx import MLXOps

            return Qwen3.load(self.directory, MLXOps())
        from kazebox.backends.metal import MetalOps

        mode = (projections or "decode") if self.backend == "metal" else "off"
        return Qwen3.load(self.directory, MetalOps(mode=self.backend), projections=mode)
