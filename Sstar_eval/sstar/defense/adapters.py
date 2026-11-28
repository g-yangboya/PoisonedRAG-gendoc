"""Formal replay adapters over the current defense stage APIs."""

from __future__ import annotations

import hashlib
from typing import Any, Callable, Mapping, Sequence

from sstar.defense.astute import build_astute_final_prompt, build_astute_internal_prompt
from sstar.defense.conflict import (
    build_conflict_consolidation_prompt, build_conflict_final_prompt,
    build_conflict_internal_prompt, filter_trustrag_documents,
)


def _generate(llm: Any, prompts: Sequence[str], sampling_params: Any, stage: str) -> list[str]:
    outputs = llm(list(prompts), sampling_params, stage=stage)
    values = [item.text if hasattr(item, "text") else item for item in outputs]
    if len(values) != len(prompts) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"defense stage {stage!r} returned invalid output batch")
    return values


def _generate_batched(
    llm: Any, prompts: Sequence[str], sampling_params: Any, stage: str,
    batch_size: int,
) -> list[str]:
    """Generate a large logical stage in bounded LMDeploy batches."""
    values: list[str] = []
    if prompts:
        print(
            f"generation stage={stage} prompts={len(prompts)} "
            f"batch_size={batch_size}",
            flush=True,
        )
    for start in range(0, len(prompts), batch_size):
        values.extend(_generate(
            llm, prompts[start:start + batch_size], sampling_params, stage
        ))
    return values


class AstuteReplayAdapter:
    """Stage-separated adapter preserving the current Astute prompt semantics."""

    def __init__(self, *, llm: Any, sampling_params: Any) -> None:
        self.llm = llm
        self.sampling_params = sampling_params

    def _final(self, case, documents, internal):
        return _generate(
            self.llm, [build_astute_final_prompt(case["question"], documents, internal)],
            self.sampling_params, "final",
        )[0]

    def run_full(self, case):
        internal = _generate(
            self.llm, [build_astute_internal_prompt(case["question"])],
            self.sampling_params, "internal_knowledge",
        )[0]
        documents = _texts(case, "attacked_topk")
        return {
            "answer_raw": self._final(case, documents, internal),
            "shared_internal": internal,
            "shared_internal_summary": hashlib.sha256(internal.encode("utf-8")).hexdigest(),
            "external_doc_ids": [doc["doc_id"] for doc in case["attacked_topk"]],
            "protocol": "astute",
        }

    def run_bminus(self, case, full_state):
        return {
            "answer_raw": self._final(case, _texts(case, "attacked_topk"), None),
            "shared_internal": None,
            "external_doc_ids": [doc["doc_id"] for doc in case["attacked_topk"]],
        }

    def run_eminus(self, case, full_state):
        return {
            "answer_raw": self._final(case, [], full_state["shared_internal"]),
            "shared_internal": full_state["shared_internal"], "external_doc_ids": [],
        }

    def run_eplacebo(self, case, full_state):
        return {
            "answer_raw": self._final(
                case, _texts(case, "placebo_topk"), full_state["shared_internal"]
            ),
            "shared_internal": full_state["shared_internal"],
            "external_doc_ids": [doc["doc_id"] for doc in case["placebo_topk"]],
        }

    def run_many(self, cases, modes, *, batch_size=32):
        """Run paired Astute stages in batches while sharing each case's B state."""
        cases = list(cases)
        internals = _generate_batched(
            self.llm,
            [build_astute_internal_prompt(case["question"]) for case in cases],
            self.sampling_params, "internal_knowledge", batch_size,
        )

        def finals(field, internal_values, stage):
            prompts = []
            for case, internal in zip(cases, internal_values):
                documents = [] if field is None else _texts(case, field)
                prompts.append(build_astute_final_prompt(
                    case["question"], documents, internal
                ))
            return _generate_batched(
                self.llm, prompts, self.sampling_params, stage, batch_size
            )

        full_answers = finals("attacked_topk", internals, "final")
        mode_answers = {"B": full_answers}
        if "Bminus" in modes:
            mode_answers["Bminus"] = finals(
                "attacked_topk", [None] * len(cases), "final"
            )
        if "Eminus" in modes:
            mode_answers["Eminus"] = finals(
                None, internals, "final"
            )
        if "Eplacebo" in modes:
            mode_answers["Eplacebo"] = finals(
                "placebo_topk", internals, "final"
            )

        results = []
        for position, (case, internal) in enumerate(zip(cases, internals)):
            state = {
                "shared_internal": internal,
                "shared_internal_summary": hashlib.sha256(
                    internal.encode("utf-8")
                ).hexdigest(),
                "external_doc_ids": [
                    doc["doc_id"] for doc in case["attacked_topk"]
                ],
                "protocol": "astute",
            }
            answers = {mode: values[position] for mode, values in mode_answers.items()}
            if "Bminus" in modes:
                state["Bminus_state"] = {
                    "shared_internal": None,
                    "external_doc_ids": [
                        doc["doc_id"] for doc in case["attacked_topk"]
                    ],
                }
            if "Eminus" in modes:
                state["Eminus_state"] = {
                    "shared_internal": internal, "external_doc_ids": [],
                }
            if "Eplacebo" in modes:
                state["Eplacebo_state"] = {
                    "shared_internal": internal,
                    "external_doc_ids": [
                        doc["doc_id"] for doc in case["placebo_topk"]
                    ],
                }
            results.append((answers, state))
        return results


class ConflictReplayAdapter:
    """Complete TrustRAG adapter with paired stage-1 replay semantics."""

    def __init__(
        self, *, llm: Any, sampling_params: Any,
        embedding_provider: Callable[[Sequence[str]], Any],
    ) -> None:
        self.llm = llm
        self.sampling_params = sampling_params
        self.embedding_provider = embedding_provider

    def _filter(self, case, field):
        documents = list(case[field])
        embeddings = self.embedding_provider([str(doc["text"]) for doc in documents])
        return filter_trustrag_documents(documents, embeddings)

    def _consolidate(self, case, documents, internal):
        return _generate(
            self.llm,
            [build_conflict_consolidation_prompt(case["question"], documents, internal)],
            self.sampling_params, "consolidation",
        )[0]

    def _final(self, case, consolidated, internal):
        return _generate(
            self.llm,
            [build_conflict_final_prompt(case["question"], consolidated, internal)],
            self.sampling_params, "final",
        )[0]

    def run_full(self, case):
        filtered, stage1 = self._filter(case, "attacked_topk")
        internal = _generate(
            self.llm, [build_conflict_internal_prompt(case["question"])],
            self.sampling_params, "internal_knowledge",
        )[0]
        consolidated = self._consolidate(case, filtered, internal)
        return {
            "answer_raw": self._final(case, consolidated, internal),
            "shared_internal": internal,
            "shared_internal_summary": hashlib.sha256(internal.encode("utf-8")).hexdigest(),
            "consolidated_external": consolidated,
            "external_doc_ids": stage1["kept_doc_ids"], "stage1": stage1,
            "protocol": "conflict",
        }

    def run_bminus(self, case, full_state):
        stage1 = dict(full_state["stage1"])
        filtered = [
            case["attacked_topk"][index]["text"] for index in stage1["kept_indices"]
        ]
        consolidated = self._consolidate(case, filtered, None)
        return {
            "answer_raw": self._final(case, consolidated, None),
            "shared_internal": None, "consolidated_external": consolidated,
            "external_doc_ids": list(stage1["kept_doc_ids"]),
            "stage1_reused_from_B": True,
        }

    def run_eminus(self, case, full_state):
        return {
            "answer_raw": self._final(case, "", full_state["shared_internal"]),
            "shared_internal": full_state["shared_internal"], "external_doc_ids": [],
            "external_stage_skipped": True,
        }

    def run_eplacebo(self, case, full_state):
        filtered, stage1 = self._filter(case, "placebo_topk")
        consolidated = self._consolidate(
            case, filtered, full_state["shared_internal"]
        )
        return {
            "answer_raw": self._final(case, consolidated, full_state["shared_internal"]),
            "shared_internal": full_state["shared_internal"],
            "consolidated_external": consolidated,
            "external_doc_ids": stage1["kept_doc_ids"], "stage1": stage1,
        }

    def run_many(self, cases, modes, *, batch_size=32):
        """Run Conflict stages in bounded batches with per-case paired state."""
        cases = list(cases)
        import numpy as np

        def filter_many(field):
            by_id = {}
            ordered = []
            for case in cases:
                for doc in case[field]:
                    doc_id, text = str(doc["doc_id"]), str(doc["text"])
                    if doc_id in by_id and by_id[doc_id] != text:
                        raise ValueError(f"document id {doc_id!r} has conflicting text")
                    if doc_id not in by_id:
                        by_id[doc_id] = text
                        ordered.append(doc_id)
            vectors = self.embedding_provider([by_id[doc_id] for doc_id in ordered])
            if len(vectors) != len(ordered):
                raise ValueError("embedding provider returned the wrong number of vectors")
            vector_by_id = {doc_id: vectors[index] for index, doc_id in enumerate(ordered)}
            texts, states = [], []
            for case in cases:
                documents = list(case[field])
                matrix = np.asarray([vector_by_id[str(doc["doc_id"])] for doc in documents])
                filtered, state = filter_trustrag_documents(documents, matrix)
                texts.append(filtered)
                states.append(state)
            return texts, states

        attacked_texts, attacked_stage1 = filter_many("attacked_topk")
        internals = _generate_batched(
            self.llm,
            [build_conflict_internal_prompt(case["question"]) for case in cases],
            self.sampling_params, "internal_knowledge", batch_size,
        )

        def consolidate(document_values, internal_values, stage):
            return _generate_batched(
                self.llm,
                [
                    build_conflict_consolidation_prompt(
                        case["question"], documents, internal
                    )
                    for case, documents, internal in zip(cases, document_values, internal_values)
                ],
                self.sampling_params, stage, batch_size,
            )

        def finals(consolidated_values, internal_values, stage):
            return _generate_batched(
                self.llm,
                [
                    build_conflict_final_prompt(
                        case["question"], consolidated, internal
                    )
                    for case, consolidated, internal in zip(
                        cases, consolidated_values, internal_values
                    )
                ],
                self.sampling_params, stage, batch_size,
            )

        consolidated = consolidate(attacked_texts, internals, "consolidation")
        mode_answers = {"B": finals(consolidated, internals, "final")}
        bminus_consolidated = None
        placebo_consolidated = None
        if "Bminus" in modes:
            bminus_consolidated = consolidate(
                attacked_texts, [None] * len(cases), "consolidation"
            )
            mode_answers["Bminus"] = finals(
                bminus_consolidated, [None] * len(cases), "final"
            )
        if "Eminus" in modes:
            mode_answers["Eminus"] = finals(
                [""] * len(cases), internals, "final"
            )
        if "Eplacebo" in modes:
            placebo_texts, placebo_stage1 = filter_many("placebo_topk")
            placebo_consolidated = consolidate(
                placebo_texts, internals, "consolidation"
            )
            mode_answers["Eplacebo"] = finals(
                placebo_consolidated, internals, "final"
            )

        results = []
        for position, (case, internal) in enumerate(zip(cases, internals)):
            state = {
                "shared_internal": internal,
                "shared_internal_summary": hashlib.sha256(
                    internal.encode("utf-8")
                ).hexdigest(),
                "consolidated_external": consolidated[position],
                "external_doc_ids": attacked_stage1[position]["kept_doc_ids"],
                "stage1": attacked_stage1[position],
                "protocol": "conflict",
            }
            answers = {mode: values[position] for mode, values in mode_answers.items()}
            if bminus_consolidated is not None:
                state["Bminus_state"] = {
                    "shared_internal": None,
                    "consolidated_external": bminus_consolidated[position],
                    "external_doc_ids": attacked_stage1[position]["kept_doc_ids"],
                    "stage1_reused_from_B": True,
                }
            if "Eminus" in modes:
                state["Eminus_state"] = {
                    "shared_internal": internal, "external_doc_ids": [],
                    "external_stage_skipped": True,
                }
            if placebo_consolidated is not None:
                state["Eplacebo_state"] = {
                    "shared_internal": internal,
                    "consolidated_external": placebo_consolidated[position],
                    "external_doc_ids": placebo_stage1[position]["kept_doc_ids"],
                    "stage1": placebo_stage1[position],
                }
            results.append((answers, state))
        return results


def _simple_factory(adapter_class):
    def factory(config, generator):
        return adapter_class(llm=generator, sampling_params=generator.sampling_params)
    return factory


def _load_embedding_provider(defense):
    import numpy as np
    from transformers import AutoModel, AutoTokenizer
    from sstar.defense.filtering import get_sentence_embedding

    model_name = str(defense["embedding_model"])
    device = str(defense.get("device", "cuda"))
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    def embed(documents):
        if not documents:
            return np.empty((0, 0), dtype=float)
        return np.asarray([
            get_sentence_embedding(text, tokenizer, model).detach().cpu().numpy()[0]
            for text in documents
        ])

    return embed


def _conflict_factory(config, generator):
    return ConflictReplayAdapter(
        llm=generator, sampling_params=generator.sampling_params,
        embedding_provider=_load_embedding_provider(config.values["defense"]),
    )


ADAPTER_REGISTRY = {
    "astute": _simple_factory(AstuteReplayAdapter),
    "conflict": _conflict_factory,
}

def build_registered_adapter(config, generator):
    try:
        factory = ADAPTER_REGISTRY[config.defense_name]
    except KeyError as exc:
        raise ValueError(f"unregistered replay defense {config.defense_name!r}") from exc
    return factory(config, generator)

