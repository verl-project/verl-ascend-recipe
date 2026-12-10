"""Recipe-side DAPO trainer with predictor-driven rollout reordering."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
import warnings
from collections import defaultdict
from copy import deepcopy
from pprint import pprint

import numpy as np
import torch
from recipe.dapo.dapo_ray_trainer import RayDAPOTrainer
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
)
from verl.trainer.ppo.ray_trainer import (
    AdvantageEstimator,
    apply_kl_penalty,
    compute_advantage,
)
from verl.trainer.ppo.reward import extract_reward
from verl.utils.checkpoint.checkpoint_manager import should_save_ckpt_esi
from verl.utils.metric import reduce_metrics
from verl.utils.profiler import marked_timer
from verl.utils.rollout_skip import RolloutSkip

from .length_scheduler.checkpoint import (
    DISTRIBUTION_BACKEND,
    LINEAR_BACKEND,
    build_lifecycle_state,
    validate_lifecycle_state,
)
from .length_scheduler.d2_quality import D2QualityConfig, D2QualityLifecycle
from .predictor_utils import snake_sort_indices
from .rollout_logging import RolloutJSONMixin


class PredictorRayDAPOTrainer(RolloutJSONMixin, RayDAPOTrainer):
    """DAPO trainer that only injects the predictor-specific reorder steps.

    Most heavy lifting is still reused from the current `RayDAPOTrainer` / `RayPPOTrainer` stack:
    reward computation, KL/ref/value computation, actor/critic updates, checkpointing, metrics,
    and rollout manager orchestration all stay on the upstream path.
    """

    def _predictor_cfg(self):
        return self.config.trainer.get("predictor_reorder", {})

    def _predictor_checkpoint_paths(self) -> tuple[str, str]:
        folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
        return os.path.join(folder, "predictor.pt"), os.path.join(folder, "predictor_state.json")

    def _predictor_backend(self) -> str:
        backend = str(self._predictor_cfg().get("backend", LINEAR_BACKEND))
        if backend not in (LINEAR_BACKEND, DISTRIBUTION_BACKEND):
            raise ValueError(f"unsupported predictor backend: {backend!r}")
        return backend

    def _d2_checkpoint(self) -> str | None:
        quality = getattr(self, "_d2_quality", None)
        if quality is not None and quality.checkpoint:
            return quality.checkpoint
        checkpoint = self._predictor_cfg().get("d2_checkpoint")
        return None if checkpoint is None else str(checkpoint)

    def _d2_quality_enabled(self) -> bool:
        return (
            not self._d2_online_enabled()
            and self._predictor_backend() == DISTRIBUTION_BACKEND
            and bool(self._predictor_cfg().get("d2_lifecycle", {}).get("enable", True))
        )

    def _init_d2_quality(self):
        self._d2_quality = None
        self._online_d2 = None
        if self._d2_online_enabled():
            from omegaconf import OmegaConf

            from .length_scheduler.d2_online import OnlineD2

            if self._scheduler_name() != "ews":
                raise ValueError("online D2 requires scheduler=ews")
            cfg = self._predictor_cfg().get("d2_online", {})
            options = OmegaConf.to_container(cfg, resolve=True) if OmegaConf.is_config(cfg) else dict(cfg)
            self._online_d2 = OnlineD2(
                os.path.join(self.config.trainer.default_local_dir, "d2_online"),
                options,
            )
            if self.config.trainer.total_epochs <= int(
                self._predictor_cfg().get("activation", {}).get("min_epoch", 10)
            ):
                warnings.warn(
                    "Training ends before D2 warm-up completes; scheduling will remain FCFS",
                    stacklevel=2,
                )
            return
        if not self._d2_quality_enabled():
            return
        if self._scheduler_name() != "ews":
            raise ValueError("D2 quality lifecycle requires scheduler=ews; disable it explicitly for legacy snake")
        cfg = self._predictor_cfg()
        lifecycle = cfg.get("d2_lifecycle", {})
        activation = cfg.get("activation", {})
        config = D2QualityConfig.from_mapping(
            lifecycle.get("quality", {}),
            warmup_epochs=activation.get("min_epoch", 10),
            interval_epochs=lifecycle.get("interval_epochs", 5),
            risk_weight=cfg.get("risk_weight", 0.5),
        )
        self._d2_quality = D2QualityLifecycle(config)
        if self.config.trainer.total_epochs < 20:
            warnings.warn(
                "D2 warm-up has limited amortization below 20 RL epochs; 20 is a recommendation, not a gate.",
                UserWarning,
                stacklevel=2,
            )

    def _d2_epoch_boundary(self, completed_epochs: int):
        quality = getattr(self, "_d2_quality", None)
        if quality is None or not quality.due(completed_epochs):
            return
        activation = self._predictor_cfg().get("activation", {})
        if not quality.active and self._predictor_observed_rollouts < int(activation.get("min_samples", 2560)):
            return
        previous_hash = quality.checkpoint_sha256
        report = self._predictor_cfg().get("d2_lifecycle", {}).get("candidate_report")
        decision = quality.boundary(completed_epochs, report)
        self._predictor_ready = quality.active
        if quality.active and quality.checkpoint_sha256 != previous_hash:
            # Synchronous all-rank load must finish before any scheduled batch.
            # An RPC failure aborts instead of silently running mixed predictors.
            try:
                self.actor_rollout_wg.load_d2_candidate(quality.checkpoint, quality.checkpoint_sha256)
            except Exception:
                quality.status = "suspended"
                self._predictor_ready = False
                raise
        print(f"D2 quality boundary: {json.dumps(decision, sort_keys=True)}")

    def _observe_d2_rollout(self, predictions: DataProto, completed: DataProto, epoch: int):
        quality = getattr(self, "_d2_quality", None)
        if quality is None or not quality.active:
            return
        keys = ("d2_expected", "d2_median", "d2_p90")
        if not predictions.meta_info.get("epws_predictor_active") or not all(k in predictions.batch for k in keys):
            return  # Missing monitoring evidence suspends D2 at the next boundary.
        if "response_mask" in completed.batch:
            response_mask = completed.batch["response_mask"]
        else:
            response_width = completed.batch["responses"].shape[-1]
            response_mask = completed.batch["attention_mask"][:, -response_width:]
        lengths = response_mask.sum(-1).detach().cpu().tolist()
        cap = int(self.config.actor_rollout_ref.rollout.response_length)
        prompt_ids = predictions.batch["input_ids"].detach().cpu()
        mask = predictions.batch["attention_mask"].detach().cpu().bool()
        forecasts = [predictions.batch[k].detach().cpu().tolist() for k in keys]
        for i, observed in enumerate(lengths):
            identity = hashlib.sha256(json.dumps(prompt_ids[i][mask[i]].tolist()).encode()).hexdigest()
            try:
                quality.window.add(
                    prompt_id=identity,
                    epoch=epoch + 1,
                    observed=observed,
                    expected=forecasts[0][i],
                    median=forecasts[1][i],
                    p90=forecasts[2][i],
                    censored=observed >= cap,
                )
            except ValueError:
                quality.status = "suspended"
                self._predictor_ready = False
                warnings.warn(
                    "Invalid D2 monitor row: scheduling falls back to FCFS",
                    UserWarning,
                    stacklevel=2,
                )
                break

    def _save_checkpoint(self):
        super()._save_checkpoint()
        if not self._predictor_enabled():
            return
        predictor_path, state_path = self._predictor_checkpoint_paths()
        backend = self._predictor_backend()
        online = getattr(self, "_online_d2", None)
        if online is not None:
            from .length_scheduler.d2_online import atomic_save

            atomic_save(online.state_dict(), predictor_path)
            state = {
                "schema": "online-d2-lifecycle-v1",
                "backend": backend,
                "observed_rollouts": self._predictor_observed_rollouts,
                "ready": self._predictor_ready,
                "activation": dict(self._predictor_cfg().get("activation", {})),
            }
            with open(state_path + ".tmp", "w", encoding="utf-8") as stream:
                json.dump(state, stream, sort_keys=True)
            os.replace(state_path + ".tmp", state_path)
            return
        if backend == LINEAR_BACKEND:
            self.actor_rollout_wg.save_predictor(predictor_path)
        state = build_lifecycle_state(
            backend=backend,
            observed_rollouts=self._predictor_observed_rollouts,
            ready=self._predictor_ready,
            d2_checkpoint=self._d2_checkpoint(),
        )
        if getattr(self, "_d2_quality", None) is not None:
            pinned_digest = self._d2_quality.checkpoint_sha256
            if pinned_digest is not None and state.get("d2_checkpoint_sha256") != pinned_digest:
                raise ValueError("frozen D2 checkpoint changed since admission")
            state["d2_quality"] = self._d2_quality.state_dict()
            state["d2_rl_epoch"] = getattr(self, "_d2_rl_epoch", 0)
        temporary_state_path = f"{state_path}.tmp-{uuid.uuid4().hex}"
        with open(temporary_state_path, "w", encoding="utf-8") as stream:
            json.dump(state, stream, sort_keys=True)
        os.replace(temporary_state_path, state_path)

    def _load_checkpoint(self):
        result = super()._load_checkpoint()
        if not self._predictor_enabled() or self.global_steps == 0:
            return result
        predictor_path, state_path = self._predictor_checkpoint_paths()
        if not os.path.exists(state_path):
            print("Predictor checkpoint is missing; predictor lifecycle restarts in FCFS fallback mode")
            return result
        with open(state_path, encoding="utf-8") as stream:
            state = json.load(stream)
        backend = self._predictor_backend()
        online = getattr(self, "_online_d2", None)
        if online is not None:
            if state.get("schema") != "online-d2-lifecycle-v1" or state.get("backend") != backend:
                raise ValueError("online D2 lifecycle/backend mismatch")
            if state.get("activation") != dict(self._predictor_cfg().get("activation", {})):
                raise ValueError("online D2 activation gates changed on resume")
            online.load_state_dict(torch.load(predictor_path, map_location="cpu", weights_only=True))
            if state["observed_rollouts"] != online.observed_rollouts:
                raise ValueError("online D2 replay and lifecycle counts disagree")
            if bool(state["ready"]) != (online.checkpoint is not None):
                raise ValueError("online D2 readiness and checkpoint disagree")
            if online.checkpoint is not None:
                from .length_scheduler.checkpoint import file_sha256

                self.actor_rollout_wg.load_d2_candidate(str(online.path), file_sha256(online.path))
            self._predictor_observed_rollouts = online.observed_rollouts
            self._predictor_ready = online.checkpoint is not None
            return result
        if getattr(self, "_d2_quality", None) is not None:
            if state.get("backend", LINEAR_BACKEND) != backend:
                raise ValueError("predictor backend mismatch on D2 quality resume")
            if "d2_quality" not in state:
                print("Legacy D2 checkpoint has no quality evidence; restarting admission in FCFS")
                return result
            restored = D2QualityLifecycle(self._d2_quality.config)
            restored.load_state_dict(state["d2_quality"])
            rl_epoch = state.get("d2_rl_epoch")
            if (
                isinstance(rl_epoch, bool)
                or not isinstance(rl_epoch, int)
                or rl_epoch < 0
                or restored.last_boundary > rl_epoch
                or any(g["epoch"] > rl_epoch + 1 for g in restored.window.groups.values())
            ):
                raise ValueError("invalid D2 RL epoch or future monitoring state")
            checkpoint = restored.checkpoint or self._d2_checkpoint()
            observed_rollouts, ready = validate_lifecycle_state(state, backend=backend, d2_checkpoint=checkpoint)
            if ready != restored.active:
                raise ValueError("D2 readiness disagrees with quality admission state")
            if restored.checkpoint:
                self.actor_rollout_wg.load_d2_candidate(restored.checkpoint, restored.checkpoint_sha256)
            self._d2_quality = restored
            self._d2_rl_epoch = rl_epoch
            self._predictor_observed_rollouts = observed_rollouts
            self._predictor_ready = ready
            return result
        observed_rollouts, ready = validate_lifecycle_state(
            state,
            backend=backend,
            d2_checkpoint=self._d2_checkpoint(),
        )
        if backend == LINEAR_BACKEND:
            if not os.path.exists(predictor_path):
                print("D1 predictor checkpoint is missing; predictor lifecycle restarts in FCFS fallback mode")
                return result
            self.actor_rollout_wg.load_predictor(predictor_path)
        self._predictor_observed_rollouts = observed_rollouts
        self._predictor_ready = ready
        return result

    def _predictor_enabled(self) -> bool:
        return self._predictor_cfg().get("enable", False)

    def _d2_online_enabled(self) -> bool:
        return (
            self._predictor_enabled()
            and self._predictor_backend() == DISTRIBUTION_BACKEND
            and bool(self._predictor_cfg().get("d2_online", {}).get("enable", False))
        )

    def _needs_predictor_features(self, epoch: int) -> bool:
        return self._predictor_active(epoch) or self._d2_online_enabled()

    def _poll_online_d2(self):
        online = getattr(self, "_online_d2", None)
        if online is not None and online.poll():
            from .length_scheduler.checkpoint import file_sha256

            self.actor_rollout_wg.load_d2_candidate(str(online.path), file_sha256(online.path))
            self._predictor_ready = True
            print(
                f"D2 online published version={online.version} "
                f"trained_through_step={online.checkpoint['trained_through_step']}"
            )
        if online is not None and online.failure:
            warnings.warn(
                f"D2 CPU fit failed; retaining previous head: {online.failure}",
                stacklevel=2,
            )

    def _observe_online_d2(self, predictions, completed, hidden):
        online = getattr(self, "_online_d2", None)
        if online is None:
            return
        n = int(self.config.actor_rollout_ref.rollout.n)
        if "response_mask" in completed.batch:
            mask = completed.batch["response_mask"]
        else:
            width = completed.batch["responses"].shape[-1]
            mask = completed.batch["attention_mask"][:, -width:]
        lengths = mask.sum(-1).detach().cpu().reshape(-1, n)
        cap = int(self.config.actor_rollout_ref.rollout.response_length)
        online.observe(
            hidden[::n],
            lengths,
            lengths >= cap,
            predictions.meta_info["d2_feature_keys"],
            online.step + 1,
        )
        if "d2_expected" in predictions.batch and predictions.meta_info.get("predictor_ready", False):
            from .length_scheduler.d2_online import spearman

            expected = predictions.batch["d2_expected"].detach().cpu().reshape(-1, n)
            p90 = predictions.batch["d2_p90"].detach().cpu().reshape(-1, n)
            exact = (lengths < cap).all(-1)
            score = predictions.batch["epws_predicted_work"].detach().cpu().reshape(-1, n).mean(-1)
            correlation = spearman(score[exact], lengths[exact].float().mean(-1))
            self._online_prediction_metrics = {
                "predictor/online_spearman": correlation if correlation is not None else 0.0,
                "predictor/online_spearman_defined": int(correlation is not None),
                "predictor/online_evaluated_version": online.version,
                "predictor/online_mae_tokens": float(
                    (expected[exact].mean(-1) - lengths[exact].float().mean(-1)).abs().mean()
                )
                if exact.any()
                else 0.0,
                "predictor/online_exact_prompts": int(exact.sum()),
                "predictor/online_p90_coverage_lower": float(((lengths < cap) & (lengths <= p90)).float().mean()),
                "predictor/online_p90_coverage_upper": float((lengths <= p90).float().mean()),
                "predictor/online_censored_fraction": float((lengths >= cap).float().mean()),
            }
        online.submit()
        self._predictor_observed_rollouts = online.observed_rollouts

    def close_predictor(self):
        online = getattr(self, "_online_d2", None)
        if online is not None:
            online.close()

    def _scheduler_name(self) -> str:
        name = str(self._predictor_cfg().get("scheduler", "static_snake"))
        return "ews" if name == "epws" else name

    def _predictor_active(self, epoch: int) -> bool:
        activation = self._predictor_cfg().get("activation", {})
        quality = getattr(self, "_d2_quality", None)
        if quality is not None and not quality.active:
            return False
        return (
            bool(getattr(self, "_predictor_ready", False))
            and epoch >= int(activation.get("min_epoch", 10))
            and getattr(self, "_predictor_observed_rollouts", 0) >= int(activation.get("min_samples", 2560))
        )

    def _attach_epws_predictions(self, gen_batch: DataProto, epoch: int) -> DataProto:
        """Attach token-scale work only after the train-only activation gates pass."""
        active = self._predictor_active(epoch)
        if active and getattr(self, "_d2_quality", None) is not None:
            modal = getattr(gen_batch, "non_tensor_batch", {}).get("multi_modal_data")
            if modal is not None:
                values = modal if isinstance(modal, (list, tuple, np.ndarray)) else [modal]
                if any(value is not None and (not isinstance(value, dict) or bool(value)) for value in values):
                    self._d2_quality.status = "suspended"
                    self._predictor_ready = False
                    active = False
                    warnings.warn(
                        "D2 quality monitor supports text prompt identities only; falling back to FCFS",
                        UserWarning,
                        stacklevel=2,
                    )
        if active or self._d2_online_enabled():
            predictor_output = self.actor_rollout_wg.compute_predictor_score(gen_batch)
            ready = bool(predictor_output.meta_info.get("predictor_ready", False))
            if ready or self._d2_online_enabled():
                gen_batch = gen_batch.union(predictor_output)
            if not ready:
                active = False
        gen_batch.meta_info["epws_predictor_active"] = active
        return gen_batch

    def _build_predictor_order(self, gen_batch: DataProto) -> torch.Tensor:
        """Compute predictor scores and build snake-sort reorder indices."""
        predictor_scores = self.actor_rollout_wg.compute_predictor_score(gen_batch)
        gen_batch = gen_batch.union(predictor_scores)
        dp_world_size = self._get_dp_size(self.actor_rollout_wg, "actor")
        return torch.tensor(
            snake_sort_indices(
                gen_batch.batch["predictor_scores"].tolist(),
                n_samples_per_prompt=self.config.actor_rollout_ref.rollout.n,
                dp_world_size=dp_world_size,
            ),
            dtype=torch.long,
        )

    def _apply_predictor_order(self, batch: DataProto, predictor_order: torch.Tensor | None) -> DataProto:
        """Apply predictor-derived reorder indices to a DataProto batch."""
        if predictor_order is not None:
            if batch.batch is not None:
                batch.reorder(predictor_order)
            else:
                indices_np = predictor_order.detach().cpu().numpy()
                batch.non_tensor_batch = {k: v[indices_np] for k, v in batch.non_tensor_batch.items()}
        return batch

    def _repeat_and_tag_uid(self, batch: DataProto) -> DataProto:
        """Tag each row with a UID and repeat the batch n times per prompt."""
        batch.non_tensor_batch["uid"] = np.array([str(i) for i in range(len(batch.batch))], dtype=object)
        return batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)

    @staticmethod
    def _ensure_gen_batch_has_tensors(gen_batch: DataProto, source_batch: DataProto) -> DataProto:
        if gen_batch.batch is None and source_batch.batch is not None:
            gen_batch.batch = source_batch.batch
        return gen_batch

    def _hydrate_gen_batch_model_inputs(self, gen_batch: DataProto) -> DataProto:
        """Ensure gen_batch has input_ids, attention_mask, and position_ids tensors.

        Tokenizes from raw prompts/messages if the model inputs are missing.
        """
        import uuid

        from tensordict import TensorDict

        if gen_batch.batch is None:
            gen_batch.batch = {}

        batch_keys = set(gen_batch.batch.keys())
        if {"input_ids", "attention_mask", "position_ids"}.issubset(batch_keys):
            return gen_batch

        if "input_ids" not in batch_keys and "prompts" in batch_keys:
            gen_batch.batch["input_ids"] = gen_batch.batch["prompts"]
            batch_keys.add("input_ids")

        if "input_ids" not in batch_keys:
            seqs = None
            messages = None
            if "raw_prompt_ids" in gen_batch.non_tensor_batch:
                raw_prompt_ids = gen_batch.non_tensor_batch["raw_prompt_ids"]
                seqs = raw_prompt_ids.tolist() if isinstance(raw_prompt_ids, np.ndarray) else raw_prompt_ids
            if "messages" in gen_batch.non_tensor_batch:
                messages = gen_batch.non_tensor_batch["messages"]
            elif "raw_prompt" in gen_batch.non_tensor_batch:
                messages = gen_batch.non_tensor_batch["raw_prompt"]
            if messages is not None and len(messages) == 0:
                messages = None
            if messages is not None and seqs is None:
                from verl.workers.rollout.schemas import (
                    AsyncRolloutRequest,
                    AsyncRolloutRequestStateEnum,
                    TokenizationSanityCheckModeEnum,
                )

                multi_modal_batch = gen_batch.non_tensor_batch.get("multi_modal_data", None)
                tool_schema_batch = gen_batch.non_tensor_batch.get("tool_schemas", None)
                input_id_list = []
                attn_mask_list = []
                pos_id_list = []
                max_prompt_len = int(self.config.data.get("max_prompt_length", 32768))
                max_response_len = int(self.config.data.get("max_response_length", 8192))
                max_model_len = int(self.config.actor_rollout_ref.rollout.get("max_model_len") or 32768)
                for i, msg in enumerate(messages):
                    multi_modal_data = {"image": [], "video": []}
                    if multi_modal_batch is not None:
                        mm_val = (
                            multi_modal_batch[i] if isinstance(multi_modal_batch, np.ndarray) else multi_modal_batch
                        )
                        if isinstance(mm_val, dict):
                            multi_modal_data.update(mm_val)
                    tools = None
                    if tool_schema_batch is not None:
                        tool_schema_val = (
                            tool_schema_batch[i] if isinstance(tool_schema_batch, np.ndarray) else tool_schema_batch
                        )
                        if tool_schema_val:
                            tools = [
                                tool.model_dump() if hasattr(tool, "model_dump") else tool for tool in tool_schema_val
                            ]
                    request = AsyncRolloutRequest.model_validate(
                        {
                            "request_id": str(uuid.uuid4()),
                            "state": AsyncRolloutRequestStateEnum.PENDING,
                            "messages": msg,
                            "multi_modal_data": multi_modal_data,
                            "tool_schemas": tools,
                            "reward_scores": {},
                            "max_prompt_len": max_prompt_len,
                            "max_response_len": max_response_len,
                            "max_model_len": max_model_len,
                            "use_inference_chat_template": False,
                            "tokenization_sanity_check_mode": TokenizationSanityCheckModeEnum.DISABLE,
                            "processing_class": self.tokenizer,
                        }
                    )
                    input_ids = request.input_ids.squeeze(0)
                    attention_mask = request.attention_mask.squeeze(0)
                    position_ids = request.position_ids
                    if position_ids.dim() == 2 and position_ids.shape[0] == 1:
                        position_ids = position_ids.squeeze(0)
                    input_id_list.append(input_ids)
                    attn_mask_list.append(attention_mask)
                    pos_id_list.append(position_ids)

                if input_id_list:
                    max_len = max(x.shape[-1] for x in input_id_list)
                    pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
                    input_ids = torch.full(
                        (len(input_id_list), max_len),
                        fill_value=pad_token_id,
                        dtype=torch.long,
                    )
                    attention_mask = torch.zeros((len(attn_mask_list), max_len), dtype=torch.long)
                    is_3d_pos = pos_id_list[0].dim() == 2
                    if is_3d_pos:
                        pos_channels = pos_id_list[0].shape[0]
                        position_ids = torch.zeros((len(pos_id_list), pos_channels, max_len), dtype=torch.long)
                    else:
                        position_ids = torch.zeros((len(pos_id_list), max_len), dtype=torch.long)

                    for i, (iid, am, pid) in enumerate(zip(input_id_list, attn_mask_list, pos_id_list, strict=True)):
                        input_ids[i, : iid.shape[-1]] = iid
                        attention_mask[i, : am.shape[-1]] = am
                        if is_3d_pos:
                            position_ids[i, :, : pid.shape[-1]] = pid
                        else:
                            position_ids[i, : pid.shape[-1]] = pid

                    gen_batch.batch = TensorDict(
                        source={
                            "input_ids": input_ids,
                            "attention_mask": attention_mask,
                            "position_ids": position_ids,
                        },
                        batch_size=(len(input_id_list),),
                    )
                    batch_keys.update({"input_ids", "attention_mask", "position_ids"})

            if seqs is not None:
                pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
                max_len = max((len(s) for s in seqs), default=0)
                input_ids = torch.full((len(seqs), max_len), fill_value=pad_token_id, dtype=torch.long)
                attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
                for i, seq in enumerate(seqs):
                    if len(seq) > 0:
                        input_ids[i, : len(seq)] = torch.as_tensor(seq, dtype=torch.long)
                        attention_mask[i, : len(seq)] = 1
                gen_batch.batch["input_ids"] = input_ids
                gen_batch.batch["attention_mask"] = attention_mask
                batch_keys.update({"input_ids", "attention_mask"})

        if "attention_mask" not in batch_keys and "input_ids" in batch_keys:
            pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
            gen_batch.batch["attention_mask"] = (gen_batch.batch["input_ids"] != pad_token_id).long()
            batch_keys.add("attention_mask")

        if "position_ids" not in batch_keys and "attention_mask" in batch_keys:
            gen_batch.batch["position_ids"] = (
                (torch.cumsum(gen_batch.batch["attention_mask"], dim=-1) - 1).clamp_min(0).long()
            )

        if isinstance(gen_batch.batch, dict):
            if "input_ids" not in gen_batch.batch:
                raise ValueError("predictor requires model input tensors, raw_prompt_ids, or chat messages")
            gen_batch.batch = TensorDict(gen_batch.batch, batch_size=(gen_batch.batch["input_ids"].shape[0],))
        return gen_batch

    @staticmethod
    def _build_reverse_idx_from_uid(before_uid: np.ndarray, after_uid: np.ndarray) -> torch.Tensor:
        """Build a reverse index mapping original positions to post-reorder positions.

        Used to restore data order after DP balancing. Tracks duplicate UIDs
        by counting occurrences so that repeated prompts can be matched correctly.
        """
        before_counts = defaultdict(int)
        before_slots: dict[tuple[str, int], int] = {}
        for idx, uid in enumerate(before_uid.tolist()):
            key = (uid, before_counts[uid])
            before_slots[key] = idx
            before_counts[uid] += 1

        after_counts = defaultdict(int)
        orig_pos_of_after = []
        for uid in after_uid.tolist():
            key = (uid, after_counts[uid])
            if key not in before_slots:
                raise ValueError(f"Cannot restore predictor order: missing uid key {key}")
            orig_pos_of_after.append(before_slots[key])
            after_counts[uid] += 1

        reverse_idx = torch.empty(len(orig_pos_of_after), dtype=torch.long)
        for after_pos, orig_pos in enumerate(orig_pos_of_after):
            reverse_idx[orig_pos] = after_pos
        return reverse_idx

    @staticmethod
    def _prepare_predictor_gen_batch(source_batch: DataProto) -> DataProto:
        """Pop a lightweight gen batch containing only predictor-required keys."""
        batch_keys = []
        if source_batch.batch is not None:
            preferred_batch_keys = [
                "input_ids",
                "attention_mask",
                "position_ids",
                "prompts",
            ]
            source_batch_keys = set(source_batch.batch.keys())
            batch_keys = [k for k in preferred_batch_keys if k in source_batch_keys]
            if not batch_keys:
                batch_keys = list(source_batch_keys)

        preferred_non_tensor_keys = [
            "raw_prompt_ids",
            "multi_modal_data",
            "multi_modal_inputs",
        ]
        non_tensor_batch_keys = [k for k in preferred_non_tensor_keys if k in source_batch.non_tensor_batch]

        gen_batch = source_batch.pop(batch_keys=batch_keys, non_tensor_batch_keys=non_tensor_batch_keys)
        return gen_batch

    @staticmethod
    def _extract_restore_keys(batch: DataProto) -> np.ndarray:
        """Extract unique identifier keys from non_tensor_batch for order restoration."""
        if "uid" in batch.non_tensor_batch:
            return np.asarray(batch.non_tensor_batch["uid"], dtype=object)
        if "extra_info" in batch.non_tensor_batch:
            extra_info = batch.non_tensor_batch["extra_info"]
            keys = []
            for item in extra_info:
                if isinstance(item, dict) and "index" in item:
                    keys.append(item["index"])
                else:
                    keys.append(str(item))
            return np.asarray(keys, dtype=object)
        raise ValueError("Cannot restore order: neither `uid` nor `extra_info.index` found in non_tensor_batch")

    def _maybe_update_predictor(self, gen_batch: DataProto, batch: DataProto, metrics, timing_raw):
        online = getattr(self, "_online_d2", None)
        if online is not None:
            metrics.update(getattr(self, "_online_prediction_metrics", {}))
            metrics.update(
                {
                    "predictor/observed_rollouts_cumulative": online.observed_rollouts,
                    "predictor/online_version": online.version,
                    "predictor/online_fit_pending": int(online.process is not None),
                    "predictor/online_fit_failures": online.failures,
                    "predictor/online_fit_seconds": float((online.checkpoint or {}).get("fit_seconds", 0)),
                    "predictor/online_fit_loss": float((online.checkpoint or {}).get("fit_loss", 0)),
                }
            )
            return
        with marked_timer("update_predictor", timing_raw, "orange"):
            prompt_length = batch.batch["prompts"].shape[-1]
            prompt_input_ids = batch.batch["prompts"]
            prompt_attention_mask = batch.batch["attention_mask"][:, :prompt_length]
            prompt_position_ids = batch.batch["position_ids"][:, :prompt_length]

            prompt_batch = DataProto.from_dict(
                {
                    "input_ids": prompt_input_ids,
                    "attention_mask": prompt_attention_mask,
                    "position_ids": prompt_position_ids,
                },
                meta_info=batch.meta_info,
            )

            predictor_output = self.actor_rollout_wg.update_predictor(prompt_batch, batch)
        predictor_metrics = reduce_metrics(predictor_output.meta_info.get("metrics", {}))
        metrics.update(predictor_metrics)
        self._predictor_observed_rollouts += int(predictor_metrics.get("predictor/observed_rollouts", 0))
        self._predictor_ready = bool(predictor_metrics.get("predictor/calibration_ready", 0.0))
        if getattr(self, "_d2_quality", None) is not None:
            self._predictor_ready = self._d2_quality.active
        metrics["predictor/observed_rollouts_cumulative"] = self._predictor_observed_rollouts

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        if not self._predictor_enabled():
            return super().fit()
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        self.gen_steps = 0
        self.max_steps_duration = 0
        self._predictor_observed_rollouts = 0
        self._predictor_ready = False
        self._init_d2_quality()

        # load checkpoint before doing anything
        self._load_checkpoint()
        start_step = self.global_steps
        self.checkpoint_manager.update_weights()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.async_rollout_manager)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        progress_bar = tqdm(
            total=self.total_training_steps,
            initial=self.global_steps,
            desc="Training Progress",
        )

        # we start from step 1
        self.global_steps += 1
        self.gen_steps += 1
        last_val_metrics = None

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        timing_raw = defaultdict(float)
        batch = None
        num_prompt_in_batch = 0
        num_gen_batches = 0
        current_epoch = (self.global_steps - 1) // len(self.train_dataloader)
        if self._d2_quality is not None:
            current_epoch = getattr(self, "_d2_rl_epoch", 0)

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            self._d2_rl_epoch = epoch
            # Entering epoch e means exactly e RL data passes are completed.
            # Rejected candidates are only retried at e=10,15,20,... by default.
            self._d2_epoch_boundary(epoch)
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )

                new_batch: DataProto = DataProto.from_single_dict(batch_dict)
                self._poll_online_d2()
                new_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
                num_gen_batches += 1
                # print(f"new_batch{new_batch}")
                gen_batch = self._get_gen_batch(new_batch)
                # print(f"gen_batch{gen_batch}")
                gen_batch_output = gen_batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n,
                    interleave=True,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with marked_timer("step", timing_raw):
                    with marked_timer("predictor_score", timing_raw, "purple"):
                        if self._scheduler_name() == "ews":
                            predictor_order = None
                            if self._needs_predictor_features(epoch):
                                with marked_timer("predictor_hydrate", timing_raw, "purple"):
                                    predictor_input_batch = gen_batch_output.select(deepcopy=True)
                                    predictor_input_batch = self._ensure_gen_batch_has_tensors(
                                        predictor_input_batch,
                                        new_batch.repeat(
                                            repeat_times=self.config.actor_rollout_ref.rollout.n,
                                            interleave=True,
                                        ),
                                    )
                                    predictor_input_batch = self._hydrate_gen_batch_model_inputs(predictor_input_batch)
                                gen_batch_output = self._attach_epws_predictions(predictor_input_batch, epoch)
                            else:
                                # D1 cold start does not need a scoring forward.
                                gen_batch_output.meta_info["epws_predictor_active"] = False
                        elif self._scheduler_name() == "static_snake":
                            with marked_timer("predictor_hydrate", timing_raw, "purple"):
                                predictor_input_batch = gen_batch_output.select(deepcopy=True)
                                predictor_input_batch = self._ensure_gen_batch_has_tensors(
                                    predictor_input_batch,
                                    new_batch.repeat(
                                        repeat_times=self.config.actor_rollout_ref.rollout.n,
                                        interleave=True,
                                    ),
                                )
                                predictor_input_batch = self._hydrate_gen_batch_model_inputs(predictor_input_batch)
                            predictor_order = self._build_predictor_order(predictor_input_batch)
                            self._apply_predictor_order(gen_batch_output, predictor_order)
                        else:
                            raise ValueError("trainer.predictor_reorder.scheduler must be 'ews' or 'static_snake'")
                        # print(f'predictor_scores{predictor_scores}')
                    # generate a batch
                    with marked_timer("gen", timing_raw, "red"):
                        # print(f'gen_batch_output{gen_batch_output}')
                        d2_forecasts = gen_batch_output
                        d2_hidden = (
                            gen_batch_output.batch.pop("d2_hidden")
                            if gen_batch_output.batch is not None and "d2_hidden" in gen_batch_output.batch
                            else None
                        )
                        gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)
                        self._observe_online_d2(d2_forecasts, gen_batch_output, d2_hidden)
                        self._observe_d2_rollout(d2_forecasts, gen_batch_output, epoch)
                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with marked_timer("gen_max", timing_raw, "red"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)

                            new_batch = new_batch.union(gen_baseline_output)
                            # compute reward model score on new_batch
                            rm_scores = None
                            if self.use_rm and "rm_scores" not in new_batch.batch.keys():
                                rm_scores = self._compute_reward_colocate(new_batch)
                                new_batch = new_batch.union(rm_scores)
                            reward_baseline_tensor, _ = extract_reward(new_batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            keys_to_pop = set(gen_baseline_output.batch.keys())
                            if rm_scores is not None:
                                keys_to_pop.update(rm_scores.batch.keys())
                            new_batch.pop(batch_keys=list(keys_to_pop))

                            new_batch.batch["reward_baselines"] = reward_baseline_tensor

                            del rm_scores, gen_baseline_batch, gen_baseline_output

                    new_batch.non_tensor_batch["uid"] = np.array(
                        [str(uuid.uuid4()) for _ in range(len(new_batch.batch))],
                        dtype=object,
                    )
                    # repeat to align with repeated responses in rollout
                    new_batch = new_batch.repeat(
                        repeat_times=self.config.actor_rollout_ref.rollout.n,
                        interleave=True,
                    )
                    self._apply_predictor_order(new_batch, predictor_order)
                    new_batch = new_batch.union(gen_batch_output)

                    if self.config.algorithm.use_kl_in_reward:
                        # We need these metrics for apply_kl_penalty if using kl in reward
                        new_batch = self.compute_kl_related_metrics(new_batch, metrics, timing_raw)
                        # otherwise, we will compute those after dynamic sampling

                    with marked_timer("reward", timing_raw, "yellow"):
                        # compute scores. Support both model and function-based.
                        # We first compute the scores using reward model. Then, we call reward_fn to combine
                        # the results from reward model and rule-based results.
                        if self.use_rm and "rm_scores" not in new_batch.batch.keys():
                            # we first compute reward model score
                            batch_reward = self._compute_reward_colocate(new_batch)
                            new_batch = new_batch.union(batch_reward)

                        # we combine with rule-based rm
                        reward_tensor, reward_extra_infos_dict = extract_reward(new_batch)

                        new_batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            new_batch.non_tensor_batch.update(
                                {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                            )

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            new_batch, kl_metrics = apply_kl_penalty(
                                new_batch,
                                kl_ctrl=self.kl_ctrl_in_reward,
                                kl_penalty=self.config.algorithm.kl_penalty,
                            )
                            metrics.update(
                                kl_metrics
                            )  # TODO: This will be cleared if we use multiple genenration batches
                        else:
                            new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]

                    if not self.config.algorithm.filter_groups.enable:
                        batch = new_batch
                    else:  # NOTE: When prompts after filtering is less than train batch size,
                        # we skip to the next generation batch
                        metric_name = self.config.algorithm.filter_groups.metric
                        if metric_name == "seq_final_reward":
                            # Turn to numpy for easier filtering
                            new_batch.non_tensor_batch["seq_final_reward"] = (
                                new_batch.batch["token_level_rewards"].sum(dim=-1).numpy()
                            )
                        elif metric_name == "seq_reward":
                            new_batch.non_tensor_batch["seq_reward"] = (
                                new_batch.batch["token_level_scores"].sum(dim=-1).numpy()
                            )

                        # Collect the sequence reward for each trajectory
                        prompt_uid2metric_vals = defaultdict(list)
                        for uid, metric_val in zip(
                            new_batch.non_tensor_batch["uid"],
                            new_batch.non_tensor_batch[metric_name],
                            strict=True,
                        ):
                            prompt_uid2metric_vals[uid].append(metric_val)

                        prompt_uid2metric_std = {}
                        for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                            prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                        kept_prompt_uids = [
                            uid
                            for uid, std in prompt_uid2metric_std.items()
                            if std > 0 or len(prompt_uid2metric_vals[uid]) == 1
                        ]
                        num_prompt_in_batch += len(kept_prompt_uids)

                        kept_traj_idxs = []
                        for idx, traj_from_prompt_uid in enumerate(new_batch.non_tensor_batch["uid"]):
                            if traj_from_prompt_uid in kept_prompt_uids:
                                kept_traj_idxs.append(idx)

                        new_batch = new_batch[kept_traj_idxs]
                        batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                        prompt_bsz = self.config.data.train_batch_size
                        if num_prompt_in_batch < prompt_bsz:
                            print(f"{num_prompt_in_batch=} < {prompt_bsz=}")
                            max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                            if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                print(f"{num_gen_batches=}. Keep generating...")
                                self.gen_steps += 1
                                is_last_step = self.global_steps >= self.total_training_steps
                                continue
                            else:
                                raise ValueError(
                                    f"{num_gen_batches=} >= {max_num_gen_batches=}."
                                    + " Generated too many. Please check if your data are too difficult."
                                    + " You could also try set max_num_gen_batches=0 to enable endless trials."
                                )
                        else:
                            # Align the batch
                            traj_bsz = self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n
                            batch = batch[:traj_bsz]

                    self.checkpoint_manager.sleep_replicas()

                    # === Updating ===
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    # TODO: Decouple the DP balancing and mini-batching.
                    # print(f'self.config.trainer.balance_batch{self.config.trainer.balance_batch}')
                    # if self.config.trainer.balance_batch:
                    #     self._balance_batch(batch, metrics=metrics)

                    if self.config.trainer.balance_batch:
                        uid_before_balance = batch.non_tensor_batch["uid"].copy()
                        self._balance_batch(batch, metrics=metrics)
                        reverse_idx = self._build_reverse_idx_from_uid(
                            uid_before_balance,
                            batch.non_tensor_batch["uid"],
                        )
                    else:
                        reverse_idx = None
                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    if not self.config.algorithm.use_kl_in_reward:
                        batch = self.compute_kl_related_metrics(batch, metrics, timing_raw)

                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, "cyan"):
                            values = self._compute_values(batch)
                            batch = batch.union(values)

                    # Compute rollout correction weights and off-policy metrics (inherited from RayPPOTrainer)
                    from verl.trainer.ppo.rollout_corr_helper import (
                        compute_rollout_correction_and_add_to_batch,
                    )

                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    if rollout_corr_config is not None and "rollout_log_probs" in batch.batch:
                        batch, is_metrics = compute_rollout_correction_and_add_to_batch(batch, rollout_corr_config)
                        # IS and off-policy metrics already have rollout_corr/ prefix
                        metrics.update(is_metrics)

                    with marked_timer("adv", timing_raw, "brown"):
                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, "pink"):
                            critic_output = self._update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with marked_timer("update_actor", timing_raw, "red"):
                            actor_output = self._update_actor(batch)

                        # Update predictor after actor update
                        if reverse_idx is not None:
                            batch.reorder(reverse_idx)
                        self._maybe_update_predictor(gen_batch, batch, metrics, timing_raw)

                        # Check if ESI/training plan is close to expiration
                        esi_close_to_expiration = should_save_ckpt_esi(
                            max_steps_duration=self.max_steps_duration,
                            redundant_time=self.config.trainer.esi_redundant_time,
                        )
                        if self.config.trainer.save_freq > 0 and (
                            is_last_step
                            or self.global_steps % self.config.trainer.save_freq == 0
                            or esi_close_to_expiration
                        ):
                            if esi_close_to_expiration:
                                print("Force saving checkpoint: ESI instance expiration approaching.")
                            with marked_timer("save_checkpoint", timing_raw, "green"):
                                self._save_checkpoint()

                        with marked_timer("update_weights", timing_raw, "red"):
                            self.checkpoint_manager.update_weights()
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, "green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw.get("step", 0)
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                timing_raw = defaultdict(float)  # clear timing

                metrics["train/num_gen_batches"] = num_gen_batches
                batch = None
                num_prompt_in_batch = 0
                num_gen_batches = 0

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1
                self.gen_steps += 1
        # The loop advanced the counter for the next update, but the dataloader is exhausted.
        self.global_steps -= 1
        if self.global_steps == start_step:
            return

        checkpoint_dir = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")
        if not os.path.exists(checkpoint_dir):
            timing_raw = defaultdict(float)
            with marked_timer("save_checkpoint", timing_raw, "green"):
                self._save_checkpoint()
            metrics = {f"timing/{k}": v for k, v in timing_raw.items()}
            logger.log(data=metrics, step=self.global_steps)
