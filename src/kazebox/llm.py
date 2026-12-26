"""Offline text generation, returning results in input order."""

from dataclasses import dataclass

from kazebox import snapshot
from kazebox.llm_engine import DEFAULT_PARAMS, LLMEngine, SamplingParams
from kazebox.loading import ModelSpec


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
        spec = ModelSpec.resolve(model, backend)
        if spec.backend == "mlx-native" and limits.get("enable_prefix_caching", True):
            raise ValueError("mlx-native requires enable_prefix_caching=False")
        self.tokenizer = snapshot.tokenizer(spec.directory)
        network = spec.load(
            projections=projections,
            expert_cache_mib=expert_cache_mib,
            expert_host_mib=expert_host_mib,
            warm_experts=warm_experts,
            expert_prefetch=expert_prefetch,
            expert_overlap=expert_overlap,
            max_context=max_context,
            cuda_graphs=cuda_graphs,
            warm_ple=warm_ple,
        )
        self.model_id = network.model_id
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
