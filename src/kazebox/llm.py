"""Offline text generation, returning results in input order."""

from dataclasses import dataclass

from kazebox import snapshot
from kazebox.llm_engine import DEFAULT_PARAMS, LLMEngine, SamplingParams


@dataclass(frozen=True)
class Completion:
    text: str
    token_ids: tuple[int, ...]
    finish_reason: str


class LLM:
    def __init__(
        self,
        model=None,
        *,
        backend=None,
        projections=None,
        expert_cache_mib=None,
        expert_host_mib=0,
        warm_experts=False,
        expert_prefetch=False,
        expert_overlap=False,
        max_context=None,
        cuda_graphs=True,
        warm_ple=True,
        **limits,
    ):
        directory = snapshot.resolve(
            snapshot.QWEN4_W4 if backend == "cuda" and model is None else model
        )
        if (expert_host_mib or warm_experts) and (
            backend != "cuda" or not snapshot.is_official(directory)
        ):
            raise ValueError(
                "--expert-host-mib and --warm-experts are for official Qwen4 BF16 on CUDA"
            )
        self.tokenizer = snapshot.tokenizer(directory)
        if backend == "cuda":
            hybrid = snapshot.is_qwen4(directory)
            official = snapshot.is_official(directory)
            if hybrid and not (official or snapshot.is_w4(directory)):
                raise ValueError("CUDA requires Qwen4-35B-A3B-4bit or official BF16")
            if expert_overlap and not warm_experts:
                raise ValueError("--expert-overlap requires --warm-experts on CUDA")
            if (
                projections not in (None, "off")
                or (not official and expert_cache_mib is not None)
                or expert_prefetch
            ):
                raise ValueError(
                    "Use --expert-cache-mib only for official CUDA BF16. Prefetch and projection fusion require MLX"
                )
            if hybrid:
                from kazebox.cuda.model import Qwen4Cuda

                network = Qwen4Cuda(
                    directory,
                    max_context=max_context,
                    graphs=cuda_graphs,
                    warm_ple=warm_ple,
                    expert_cache_mib=expert_cache_mib,
                    expert_host_mib=expert_host_mib,
                    warm_experts=warm_experts,
                    expert_overlap=expert_overlap,
                )
            else:
                from kazebox.cuda.qwen3 import Qwen3Cuda

                network = Qwen3Cuda(directory, max_context=max_context, graphs=cuda_graphs)
            self.model_id = network.model_id
        elif snapshot.is_official(directory):
            raise ValueError("Official Qwen4 BF16 requires --backend cuda")
        elif snapshot.is_qwen4(directory):
            from kazebox.models.qwen4 import Qwen4

            if backend not in (
                None,
                "mlx-hybrid",
                "mlx-native",
                "mlx-replay",
            ) or projections not in (
                None,
                "off",
            ):
                raise ValueError(
                    "Use mlx-hybrid, mlx-replay or mlx-native without Qwen3 projection fusion"
                )
            if backend == "mlx-native" and limits.get("enable_prefix_caching", True):
                raise ValueError("mlx-native requires enable_prefix_caching=False")
            network = Qwen4.load(
                directory,
                stable=backend in (None, "mlx-hybrid"),
                replay=backend == "mlx-replay",
                expert_cache_mib=expert_cache_mib,
                expert_prefetch=expert_prefetch,
                expert_overlap=expert_overlap,
                max_context=max_context,
            )
            self.model_id = network.model_id
        else:
            from kazebox.backends.metal import MetalOps
            from kazebox.models.qwen3 import Qwen3

            if max_context is not None:
                raise ValueError("Configurable max_context requires Qwen4")
            if expert_cache_mib is not None or expert_prefetch or expert_overlap:
                raise ValueError("Expert streaming requires Qwen4")
            backend = backend or "metal"
            network = Qwen3.load(
                directory,
                MetalOps(mode=backend),
                projections=(projections or "decode") if backend == "metal" else "off",
            )
            self.model_id = "Qwen3-4B"
        try:
            self.engine = LLMEngine(network, **limits)
        except BaseException:
            if hasattr(network, "close"):
                network.close()
            raise

    def generate(self, prompts, sampling_params=DEFAULT_PARAMS) -> list[Completion]:
        """Accept raw strings or pre-tokenized prompts; use one policy or one per prompt."""
        if isinstance(prompts, str):
            raise TypeError("Pass a list of prompts")
        if self.engine.has_unfinished_requests():
            raise RuntimeError("Finish pending step() requests before generate()")
        if isinstance(sampling_params, SamplingParams):
            sampling_params = [sampling_params] * len(prompts)
        outputs = {}
        finished = {}
        try:
            for prompt, params in zip(prompts, sampling_params, strict=True):
                if isinstance(prompt, str):
                    prompt = self.tokenizer.encode(prompt, add_special_tokens=False).ids
                request_id = self.engine.add_request(prompt, params)
                outputs[request_id] = []
            while self.engine.has_unfinished_requests():
                for event in self.engine.step():
                    outputs[event.request_id].append(event.token_id)
                    if event.finish_reason:
                        finished[event.request_id] = event.finish_reason
        except BaseException:
            self.engine.close()
            raise
        return [
            Completion(self.tokenizer.decode(ids), tuple(ids), finished[i])
            for i, ids in outputs.items()
        ]

    def close(self):
        try:
            self.engine.close()
        finally:
            if hasattr(self.engine.model, "close"):
                self.engine.model.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
