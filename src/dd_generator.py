"""Generation routines and evaluation metric accumulators for discrete diffusion."""

import math
from dataclasses import dataclass, field

import numpy as np
import sacrebleu
import torch
import torch.distributions as dists
from rouge import Rouge
from torch.nn.utils.rnn import pad_sequence

try:
    import jiwer
except ImportError:
    jiwer = None


@dataclass
class DiscreteDiffusionGeneratorArguments:
    """Arguments configuring generation behavior and evaluation metrics."""

    max_iterations: int = field(default=10)
    mbr: int = field(default=1)
    length_beam: int = field(default=1)
    oracle_length: bool = field(default=False)
    strategy: str = field(default="reparam-uncond-deterministic-cosine")
    argmax_decoding: bool = field(default=True)
    bpe: str = field(default="sentencepiece")
    bleu_tokenize: str = field(default="13a")
    return_history: bool = field(default=False)
    temperature: float = field(default=0.8)
    infer_buffer_ratio: float | None = field(default=None)
    infer_buffer_min: int | None = field(default=None)


def topk_masking(scores, cutoff_len, stochastic=False, temp=1.0):
    """Compute top-k lowest score mask for tokens.

    Args:
        scores: [b, n] tensor of scores.
        cutoff_len: [b, 1] cutoff indices.
        stochastic: bool, whether to add noise to select top_k or not.
        temp: Temperature for stochastic sampling.

    Returns:
        mask: [b, n], with 1 if the token is in top-k lowest scores, 0 otherwise.
    """
    if stochastic:
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(scores) + 1e-8) + 1e-8)
        _scores = scores + temp * gumbel_noise
    else:
        _scores = scores
    sorted_index = _scores.sort(-1)[0]
    cutoff = sorted_index.gather(dim=-1, index=cutoff_len)  # + 1e-10
    # cutoff_len = k -> select k + 1 tokens
    masking = _scores < cutoff
    assert (~(cutoff_len == 0).all()) | (~masking).all()
    return masking


class MergeBLEU:
    """Aggregator for BLEU score across distributed evaluation batches."""

    def __call__(self, evalpreds):
        """Compute aggregate BLEU score from prediction statistics.

        Args:
            evalpreds: Tuple of (sys_stats, ref_stats).

        Returns:
            Dictionary containing computed BLEU score.
        """
        # if torch.distributed.get_rank() == 0:
        #     import ipdb; ipdb.set_trace()
        # else:
        #     import time; time.sleep(120)
        import inspect

        sys_stats, ref_stats = evalpreds[0], evalpreds[1]

        sys_stats = sys_stats.reshape(-1, 5).astype("long").sum(0).tolist()
        ref_stats = ref_stats.reshape(-1, 5).astype("long").sum(0).tolist()
        try:
            from sacrebleu.metrics import BLEU

            comp_bleu = BLEU.compute_bleu
        except ImportError:
            comp_bleu = sacrebleu.compute_bleu
        fn_sig = inspect.getfullargspec(comp_bleu)[0]
        if "smooth_method" in fn_sig:
            smooth = {"smooth_method": "exp"}
        else:
            smooth = {"smooth": "exp"}
        return {
            "bleu": comp_bleu(
                correct=sys_stats[:4],
                total=ref_stats[:4],
                sys_len=sys_stats[-1],
                ref_len=ref_stats[-1],
                **smooth,
            ).score
        }


class MergeRouge:
    """Aggregator for ROUGE score across evaluation batches."""

    def __call__(self, evalpreds):
        """Compute aggregate ROUGE score from prediction statistics.

        Args:
            evalpreds: Tuple of (avg_rouge, batch_size).

        Returns:
            Dictionary containing computed ROUGE score.
        """
        # if torch.distributed.get_rank() == 0:
        #     import ipdb; ipdb.set_trace()
        # else:
        #     import time; time.sleep(120)

        # sys
        avg_rouge, batch_size = evalpreds[0], evalpreds[1]

        rouge = (avg_rouge * batch_size).sum() / batch_size.sum()

        return {"rouge": rouge}


class MergeWER:
    """Word Error Rate metric aggregator.

    evalpreds[0]: float32 tensor of shape [N] containing per-batch WER numerators
                  (total edit distance across the batch).
    evalpreds[1]: float32 tensor of shape [N] containing per-batch WER denominators
                  (total reference word count across the batch).

    WER = sum(edit_distances) / sum(ref_word_counts)  (lower is better).
    """

    def __call__(self, evalpreds):
        """Compute corpus-level WER from aggregated edit distances and reference counts.

        Args:
            evalpreds: Tuple of (numerators, denominators) tensors.

        Returns:
            Dictionary containing computed WER score.
        """
        numerators = evalpreds[0].astype("float64")  # [N]
        denominators = evalpreds[1].astype("float64")  # [N]

        total_edits = numerators.sum()
        total_refs = denominators.sum()

        wer = (total_edits / total_refs) if total_refs > 0 else 0.0

        return {"wer": float(wer)}


# ---------------------------------------------------------------------------
# Multi-metric aggregator
# ---------------------------------------------------------------------------
# Fixed number of stat slots reserved for each metric.
# Both sys_stat and ref_stat use the same layout.
_METRIC_SLOT_SIZES = {
    "bleu": 5,  # [c1, c2, c3, c4, sys/ref_len]
    "wer": 1,  # [edit_dist / ref_word_count]
    "rouge": 1,  # [weighted_sum / batch_count]
}


class MultiMetric:
    """Compute multiple evaluation metrics in a single evaluation pass.

    ``prediction_step`` packs all metric stats into one concatenated tensor.
    This class unpacks them and delegates to the individual Merge* classes.

    Parameters
    ----------
    metrics : list[str]
        Ordered list of metric names, e.g. ``["wer", "bleu"]``.
        The order must match the order used in ``prediction_step``.
    """

    def __init__(self, metrics: list):
        """Initialize MultiMetric aggregator.

        Args:
            metrics: Ordered list of metric names.
        """
        self.metrics = metrics
        # Validate & compute slot layout
        for m in metrics:
            if m not in _METRIC_SLOT_SIZES:
                raise ValueError(
                    f"Unknown metric '{m}'. Supported: {list(_METRIC_SLOT_SIZES)}"
                )
        self._delegates = {
            "bleu": MergeBLEU(),
            "wer": MergeWER(),
            "rouge": MergeRouge(),
        }

    def __call__(self, evalpreds):
        """Unpack concatenated statistics and compute each metric.

        Args:
            evalpreds: Tuple of concatenated sys_stats and ref_stats tensors.

        Returns:
            Dictionary mapping metric names to their aggregate scores.
        """
        sys_stats, ref_stats = evalpreds  # [N, total_slots] each
        results = {}
        offset = 0
        for metric in self.metrics:
            size = _METRIC_SLOT_SIZES[metric]
            sys_slice = sys_stats[..., offset : offset + size]
            ref_slice = ref_stats[..., offset : offset + size]
            results.update(self._delegates[metric]((sys_slice, ref_slice)))
            offset += size
        return results


class DiscreteDiffusionGenerator:
    """Generator executing iterative discrete diffusion decoding for inference."""

    def __init__(self, args, dictionary=None, tokenizer=None) -> None:
        """Initialize DiscreteDiffusionGenerator.

        Args:
            args: Generator configuration arguments.
            dictionary: Fairseq-style dictionary if used.
            tokenizer: HuggingFace tokenizer instance if used.
        """
        self.args = args
        self.dictionary = dictionary
        self.tokenizer = tokenizer
        self.write_prediction = None

        assert (dictionary is not None) or (tokenizer is not None)
        assert (dictionary is None) ^ (tokenizer is None)

        self.retain_history = args.return_history

        if dictionary is not None:
            self.pad_id = dictionary.pad()
            self.bos_id = dictionary.bos()
            self.eos_id = dictionary.eos()
            self.mask_id = dictionary.mask_index
        else:
            self.pad_id = tokenizer.pad_token_id
            self.bos_id = tokenizer.bos_token_id
            self.eos_id = tokenizer.eos_token_id
            self.mask_id = tokenizer.mask_token_id

        self.rouge = Rouge(["rouge-l"])

    def set_write_to(self, path):
        """Set output file path for streaming decoded predictions.

        Args:
            path: Destination file path.
        """
        self.write_prediction = path

    def _reparam_decoding(
        self,
        output_tokens,
        output_scores,
        cur_tokens,
        cur_scores,
        decoding_strategy,
        xt_neq_x0,
        non_special_sym_mask,
        t,
        max_step,
        noise,
    ):
        """This function is used to perform reparameterized decoding."""
        # output_tokens: [B, N]
        # output_scores: [B, N]
        # cur_tokens: [B, N]
        # cur_scores: [B, N]
        # xt_neq_x0: equivalent to not_b_t [B, N]
        # non_special_sym_mask: [B, N]
        # noise: either [B, N] or scalar (if using the mask noise)

        # decoding_strategy needs to take the form of "reparam-<conditioning>-<topk_mode>-<schedule>"
        _, condition, topk_mode, schedule = decoding_strategy.split("-")

        # first set the denoising rate according to the schedule
        if schedule == "linear":
            rate = 1 - t / max_step
        elif schedule == "cosine":
            rate = np.cos(t / max_step * np.pi * 0.5)
        else:
            raise NotImplementedError

        # compute the cutoff length for denoising top-k positions
        cutoff_len = (
            non_special_sym_mask.sum(1, keepdim=True).type_as(output_scores) * rate
        ).long()
        # set the scores of special symbols to a large value so that they will never be selected
        _scores_for_topk = cur_scores.masked_fill(~non_special_sym_mask, 1000.0)

        # the top-k selection can be done in two ways: stochastic by injecting Gumbel noise or deterministic
        if topk_mode.startswith("stochastic"):
            noise_scale = float(topk_mode.replace("stochastic", ""))
            lowest_k_mask = topk_masking(
                _scores_for_topk, cutoff_len, stochastic=True, temp=noise_scale * rate
            )
        elif topk_mode == "deterministic":
            lowest_k_mask = topk_masking(_scores_for_topk, cutoff_len, stochastic=False)
        else:
            raise NotImplementedError

        # Various choices to generate v_t := [v1_t, v2_t].
        # Note that
        #   v1_t governs the outcomes of tokens where b_t = 1,
        #   v2_t governs the outcomes of tokens where b_t = 0.

        # #### the `uncond` mode ####
        # In our reparameterized decoding,
        # both v1_t and v2_t can be fully determined by the current token scores .

        # #### the `cond` mode ####
        # However, we can also impose some conditional constraints on v1_t so that
        # the decoding can be performed in a more conservative manner.
        # For example, we can set v1_t = 0 only when
        # (the newly output tokens are the same as previous denoised results, AND
        # the current token score becomes lower, AND
        # the current token score is not in the top-k share among all tokens).
        if condition == "cond":
            not_v1_t = (
                (cur_tokens == output_tokens)
                & (cur_scores < output_scores)
                & lowest_k_mask
            )
        elif condition == "uncond":
            not_v1_t = lowest_k_mask
        else:
            raise NotImplementedError

        # for b_t = 0, the token is set to noise if it is in the lowest k scores.
        not_v2_t = lowest_k_mask

        masked_to_noise = (~xt_neq_x0 & not_v1_t) | (xt_neq_x0 & not_v2_t)
        if isinstance(noise, torch.Tensor):
            output_tokens.masked_scatter_(masked_to_noise, noise[masked_to_noise])
        elif isinstance(noise, (int, float)):
            output_tokens.masked_fill_(masked_to_noise, noise)
        else:
            raise NotImplementedError("noise should be either a tensor or a scalar")
        output_scores.masked_fill_(masked_to_noise, -math.inf)

        masked_to_x0 = xt_neq_x0 & ~not_v2_t
        output_tokens.masked_scatter_(masked_to_x0, cur_tokens[masked_to_x0])
        output_scores.masked_scatter_(masked_to_x0, cur_scores[masked_to_x0])
        # b_{t} = (b_{t+1} & u_t) | v_t
        # For convenience, save the NOT of b_t for the next iteration
        # NOT_b_{t} = (NOT_b_{t+1} | not_v1_t) & not_v2_t
        new_xt_neq_x0 = (xt_neq_x0 | not_v1_t) & not_v2_t
        return new_xt_neq_x0

    def denoise_step(
        self,
        model,
        decoder_out,
        partial_masks,
        audio_features=None,
        audio_attention_mask=None,
        precomputed_audio_embeds=None,
        precomputed_audio_mask=None,
    ):
        """Perform one iterative denoising step on the canvas.

        Args:
            model: Discrete diffusion model.
            decoder_out: Current decoder state namedtuple.
            partial_masks: Mask of context/prefix tokens.
            audio_features: Optional raw audio features.
            audio_attention_mask: Optional audio attention mask.
            precomputed_audio_embeds: Optional precomputed audio embeddings.
            precomputed_audio_mask: Optional precomputed audio mask.

        Returns:
            Updated decoder_out state namedtuple.
        """
        raw_model = model.module if hasattr(model, "module") else model
        if getattr(raw_model, "remask_head", None) is not None:
            if self.retain_history and decoder_out.history is None:
                decoder_out = decoder_out._replace(history=[])
            return raw_model.learned_denoise_step(
                decoder_out,
                partial_masks,
                audio_features=audio_features,
                audio_attention_mask=audio_attention_mask,
                precomputed_audio_embeds=precomputed_audio_embeds,
                precomputed_audio_mask=precomputed_audio_mask,
            )
        output_tokens = decoder_out.output_tokens
        output_scores = decoder_out.output_scores
        prev_step, cur_step = decoder_out.step, decoder_out.step + 1
        max_step = decoder_out.max_step
        temperature = self.args.temperature
        # temperature = (
        #     -0.05 * (cur_step / (max_step - 1)) + 0.5
        #     if self.temperature_annealing
        #     else self.temperature
        # )

        # t = torch.LongTensor(
        #     [(max_step - prev_step) * (model.num_diffusion_timesteps // max_step)] * output_tokens.size(0)
        # ).to(output_tokens)
        use_buffer = (
            hasattr(raw_model, "_is_train_buffer_enabled")
            and raw_model._is_train_buffer_enabled()
        )
        attn_mask = (
            (partial_masks | decoder_out.non_fixed_sym_masks).int()
            if use_buffer
            else None
        )
        logits = model(
            output_tokens,
            partial_masks,
            attention_mask=attn_mask,
            audio_features=audio_features,
            audio_attention_mask=audio_attention_mask,
            precomputed_audio_embeds=precomputed_audio_embeds,
            precomputed_audio_mask=precomputed_audio_mask,
        )

        logits[..., self.mask_id] = -math.inf
        scores = torch.log_softmax(logits, dim=-1)

        if self.args.strategy == "cmlm":
            # get the mask
            # <bos>, <eos> are ignored in this case since
            # they are not equal to unk.
            output_masks = output_tokens.eq(self.mask_id)
            unmask_prob = 1 / (max_step - prev_step)
            # where to unmask
            changes = (
                torch.rand(output_tokens.shape, device=output_tokens.device)
                < unmask_prob
            )
            # don't unmask somewhere already unmasked
            changes = torch.bitwise_and(changes, output_masks)

            if self.args.argmax_decoding:
                output_scores, new_tokens = scores.max(-1)
            else:
                new_tokens = dists.Categorical(logits=scores / temperature).sample()
                output_scores = torch.gather(
                    scores, -1, new_tokens.unsqueeze(-1)
                ).squeeze(-1)
            output_tokens[changes] = new_tokens[changes]
        elif self.args.strategy == "ar":
            output_masks = output_tokens.eq(self.mask_id)
            unmask_indices = (
                output_tokens.ne(self.mask_id)
                & output_tokens.ne(self.eos_id)
                & output_tokens.ne(self.pad_id)
            ).sum(dim=-1)
            indices = (
                torch.arange(output_tokens.size(-1))
                .expand(output_tokens.shape)
                .to(output_masks.device)
            )
            if self.args.argmax_decoding:
                output_scores, new_tokens = scores.max(-1)
            else:
                new_tokens = dists.Categorical(logits=scores / temperature).sample()
                output_scores = torch.gather(
                    scores, -1, new_tokens.unsqueeze(-1)
                ).squeeze(-1)
            output_tokens[unmask_indices[:, None] == indices] = new_tokens[
                unmask_indices[:, None] == indices
            ]
            # output_tokens[changes] = new_tokens[changes]
        else:
            if self.args.argmax_decoding:
                cur_scores, cur_tokens = scores.max(-1)
            else:
                cur_tokens = dists.Categorical(logits=scores / temperature).sample()
                cur_scores = torch.gather(scores, -1, cur_tokens.unsqueeze(-1)).squeeze(
                    -1
                )
            cur_scores = cur_scores.to(output_scores)

            output_masks = self._reparam_decoding(
                output_tokens=output_tokens,
                output_scores=output_scores,
                cur_tokens=cur_tokens,
                cur_scores=cur_scores,
                decoding_strategy=self.args.strategy,
                xt_neq_x0=decoder_out.output_masks,
                non_special_sym_mask=decoder_out.non_fixed_sym_masks,
                t=cur_step,
                max_step=max_step,
                noise=self.mask_id,
            )
        if self.retain_history:
            history = ([] if decoder_out.history is None else decoder_out.history) + [
                output_tokens.clone()
            ]
        else:
            history = None
        # history = (
        #     decoder_out.history + [output_tokens.clone()]
        #     if self.retain_history
        #     else None
        # )
        return decoder_out._replace(
            step=cur_step,
            output_tokens=output_tokens,
            output_scores=output_scores,
            output_masks=output_masks,
            history=history,
        )

    def decode(self, seqs_tensors, preserve_special=False):
        """Convert tensor of token IDs into list of text strings.

        Args:
            seqs_tensors: Tensor of token IDs.
            preserve_special: Whether to keep special tokens in output.

        Returns:
            List of decoded text strings.
        """
        seqs_tensors[seqs_tensors < 0] = self.pad_id
        if self.dictionary is not None:
            seqs = [
                self.dictionary.string(seq, self.args.bpe).strip()
                for seq in seqs_tensors
            ]
            if not preserve_special:
                seqs = [seq.replace(self.dictionary.pad_word, "") for seq in seqs]
        else:
            seqs = self.tokenizer.batch_decode(
                seqs_tensors, skip_special_tokens=(not preserve_special)
            )
        return [seq.lower() for seq in seqs]

    def compute_bleu(self, hyps, refs):
        """Compute SacreBLEU score between hypotheses and references.

        Args:
            hyps: List or tensor of hypothesis texts.
            refs: List or tensor of reference texts.

        Returns:
            SacreBLEU score object.
        """
        if isinstance(hyps, torch.Tensor):
            hyps = self.decode(hyps)
        if isinstance(refs, torch.Tensor):
            refs = self.decode(refs)
        return sacrebleu.corpus_bleu(hyps, [refs], tokenize=self.args.bleu_tokenize)

    def compute_rouge(self, hyps, refs):
        """Compute ROUGE-L F1 score between hypotheses and references.

        Args:
            hyps: List or tensor of hypothesis texts.
            refs: List or tensor of reference texts.

        Returns:
            Float ROUGE-L F1 score.
        """
        if isinstance(hyps, torch.Tensor):
            hyps = self.decode(hyps)
        if isinstance(refs, torch.Tensor):
            refs = self.decode(refs)
        return self.rouge.get_scores(hyps, [[ref] for ref in refs])["rouge-l"]["f"]

    def compute_wer(self, hyps, refs):
        """Return (total_edit_distance, total_ref_word_count) for the batch.

        Uses jiwer when available; falls back to a simple word-split approach.
        These two scalars are then aggregated across all batches inside
        MergeWER.__call__ to compute corpus-level WER.
        """
        if isinstance(hyps, torch.Tensor):
            hyps = self.decode(hyps)
        if isinstance(refs, torch.Tensor):
            refs = self.decode(refs)

        total_edit = 0.0
        total_ref_words = 0

        for hyp, ref in zip(hyps, refs):
            ref_words = ref.split()
            total_ref_words += len(ref_words)
            if jiwer is not None:
                # jiwer >= 3.x: use jiwer.wer(reference, hypothesis) directly
                if hasattr(jiwer, "wer"):
                    wer_val = jiwer.wer(ref, hyp)
                else:
                    # older jiwer: compute_measures
                    wer_val = jiwer.compute_measures(ref, hyp)["wer"]
                total_edit += wer_val * len(ref_words)
            else:
                # Fallback: word-level Levenshtein
                hyp_words = hyp.split()
                n, m = len(ref_words), len(hyp_words)
                dp = list(range(n + 1))
                for j in range(1, m + 1):
                    new_dp = [j] + [0] * n
                    for i in range(1, n + 1):
                        cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
                        new_dp[i] = min(new_dp[i - 1] + 1, dp[i] + 1, dp[i - 1] + cost)
                    dp = new_dp
                total_edit += dp[n]

        return total_edit, total_ref_words

    def stepwise_generate(self, model, inputs):
        """Yield intermediate canvas states at each diffusion denoising step.

        Args:
            model: Discrete diffusion model.
            inputs: Model input dictionary.

        Yields:
            Intermediate decoder_out namedtuple states.
        """
        src_tokens = inputs["net_input"]["src_tokens"]
        partial_masks = inputs["net_input"]["partial_masks"]
        # assert src_tokens.size(-1) < 514
        # assert partial_masks.size(-1) < 514
        # target = inputs["target"]
        raw_model = model.module if hasattr(model, "module") else model
        if "prefix_masks" in inputs["net_input"]:
            prefix_masks = inputs["net_input"]["prefix_masks"]
        else:
            prefix_masks = partial_masks

        # Extract audio features if present
        audio_features = inputs["net_input"].get("audio_features", None)
        audio_attention_mask = inputs["net_input"].get("audio_attention_mask", None)
        precomputed_audio_embeds = inputs["net_input"].get(
            "precomputed_audio_embeds", None
        )
        precomputed_audio_mask = inputs["net_input"].get("precomputed_audio_mask", None)

        # TODO: FIXME: to support general blockwise generation.
        partial_masks, prev_decoder_out = raw_model.initialize_decode_samples(
            src_tokens,
            partial_masks,
            prefix_masks,
            oracle_length=self.args.oracle_length,
            length_beam=self.args.length_beam,
            mbr=self.args.mbr,
            audio_features=audio_features,
            audio_attention_mask=audio_attention_mask,
            precomputed_audio_embeds=precomputed_audio_embeds,
            precomputed_audio_mask=precomputed_audio_mask,
            infer_buffer_ratio=getattr(self.args, "infer_buffer_ratio", None),
            infer_buffer_min=getattr(self.args, "infer_buffer_min", None),
        )
        repeat_factor = max(1, int(self.args.length_beam)) * max(1, int(self.args.mbr))
        if repeat_factor > 1:
            if audio_features is not None:
                audio_features = audio_features.repeat_interleave(repeat_factor, dim=0)
            if audio_attention_mask is not None:
                audio_attention_mask = audio_attention_mask.repeat_interleave(
                    repeat_factor, dim=0
                )
            if precomputed_audio_embeds is not None:
                precomputed_audio_embeds = precomputed_audio_embeds.repeat_interleave(
                    repeat_factor, dim=0
                )
            if precomputed_audio_mask is not None:
                precomputed_audio_mask = precomputed_audio_mask.repeat_interleave(
                    repeat_factor, dim=0
                )
        prev_decoder_out = prev_decoder_out._replace(
            step=0, max_step=self.args.max_iterations
        )
        for step in range(self.args.max_iterations):
            prev_decoder_out = self.denoise_step(
                model,
                prev_decoder_out,
                partial_masks,
                audio_features=audio_features,
                audio_attention_mask=audio_attention_mask,
                precomputed_audio_embeds=precomputed_audio_embeds,
                precomputed_audio_mask=precomputed_audio_mask,
            )
            yield prev_decoder_out
            if (
                getattr(raw_model, "remask_head", None) is not None
                and not prev_decoder_out.output_tokens.eq(self.mask_id).any()
                and not prev_decoder_out.output_masks.any()
            ):
                break

    @torch.no_grad()
    def generate(self, model, inputs):
        """Execute complete diffusion denoising process to produce final output.

        Args:
            model: Discrete diffusion model.
            inputs: Model input dictionary.

        Returns:
            Final decoder_out state namedtuple.
        """
        src_tokens = inputs["net_input"]["src_tokens"]
        partial_masks = inputs["net_input"]["partial_masks"]
        # assert src_tokens.size(-1) < 514
        # assert partial_masks.size(-1) < 514
        # target = inputs["target"]
        # TODO: FIXME: to support general blockwise generation.
        if "prefix_masks" in inputs["net_input"]:
            prefix_masks = inputs["net_input"]["prefix_masks"]
        else:
            prefix_masks = partial_masks

        # Extract audio features if present
        audio_features = inputs["net_input"].get("audio_features", None)
        audio_attention_mask = inputs["net_input"].get("audio_attention_mask", None)
        precomputed_audio_embeds = inputs["net_input"].get(
            "precomputed_audio_embeds", None
        )
        precomputed_audio_mask = inputs["net_input"].get("precomputed_audio_mask", None)

        raw_model = model.module if hasattr(model, "module") else model
        partial_masks, prev_decoder_out = raw_model.initialize_decode_samples(
            src_tokens,
            partial_masks,
            prefix_masks,
            oracle_length=self.args.oracle_length,
            length_beam=self.args.length_beam,
            mbr=self.args.mbr,
            audio_features=audio_features,
            audio_attention_mask=audio_attention_mask,
            precomputed_audio_embeds=precomputed_audio_embeds,
            precomputed_audio_mask=precomputed_audio_mask,
            infer_buffer_ratio=getattr(self.args, "infer_buffer_ratio", None),
            infer_buffer_min=getattr(self.args, "infer_buffer_min", None),
        )
        repeat_factor = max(1, int(self.args.length_beam)) * max(1, int(self.args.mbr))
        if repeat_factor > 1:
            if audio_features is not None:
                audio_features = audio_features.repeat_interleave(repeat_factor, dim=0)
            if audio_attention_mask is not None:
                audio_attention_mask = audio_attention_mask.repeat_interleave(
                    repeat_factor, dim=0
                )
            if precomputed_audio_embeds is not None:
                precomputed_audio_embeds = precomputed_audio_embeds.repeat_interleave(
                    repeat_factor, dim=0
                )
            if precomputed_audio_mask is not None:
                precomputed_audio_mask = precomputed_audio_mask.repeat_interleave(
                    repeat_factor, dim=0
                )
        prev_decoder_out = prev_decoder_out._replace(
            step=0, max_step=self.args.max_iterations
        )

        for step in range(self.args.max_iterations):
            prev_decoder_out = self.denoise_step(
                model,
                prev_decoder_out,
                partial_masks,
                audio_features=audio_features,
                audio_attention_mask=audio_attention_mask,
                precomputed_audio_embeds=precomputed_audio_embeds,
                precomputed_audio_mask=precomputed_audio_mask,
            )
            raw_model = model.module if hasattr(model, "module") else model
            if (
                getattr(raw_model, "remask_head", None) is not None
                and not prev_decoder_out.output_tokens.eq(self.mask_id).any()
                and not prev_decoder_out.output_masks.any()
            ):
                break

        def finalized_hypos(tokens, scores, partial_mask, history=None):
            stop_mask = (~partial_mask) & (
                (tokens == self.eos_id) | (tokens == self.pad_id)
            )
            stop_positions = stop_mask.nonzero(as_tuple=True)[0]
            if len(stop_positions) > 0:
                first_stop = stop_positions[0].item()
                tokens = tokens[:first_stop]
                if scores is not None:
                    scores = scores[:first_stop]
                partial_mask = partial_mask[:first_stop]

            cutoff = (
                tokens.ne(self.pad_id)
                & tokens.ne(self.bos_id)
                & tokens.ne(self.eos_id)
                & (~partial_mask)
            )
            tokens = tokens[cutoff]
            if scores is None:
                score = None
            else:
                scores = scores[cutoff]
                score = scores.mean().item() if len(scores) > 0 else float("-inf")
            ret_dict = {
                "tokens": tokens,
                "positional_scores": scores,
                "score": score,
                "alignment": None,
            }
            if history is not None:
                ret_dict["history"] = [
                    finalized_hypos(history_tokens, None, partial_mask, history=None)
                    for history_tokens in history
                ]
            return ret_dict

        def mbr_select(hyps):
            index = np.argmax(
                np.array(
                    [
                        self.rouge.get_scores([hyps[i]], [[hyps[j]]])["rouge-l"]["f"]
                        for j in range(len(hyps))
                        if i != j
                    ]
                ).mean()
                for i in range(len(hyps))
            )
            return hyps[index]

        def score_select(hyps):
            index = np.argmax([hyp["score"] for hyp in hyps])
            return hyps[index]

        output_tokens, output_scores = (
            prev_decoder_out.output_tokens,
            prev_decoder_out.output_scores,
        )
        if self.retain_history:
            full_history = prev_decoder_out.history
            histories = [
                [full_history[j][i] for j in range(self.args.max_iterations)]
                for i in range(output_tokens.size(0))
            ]
            hyps = []
            for tokens, scores, partial_mask, history in zip(
                output_tokens, output_scores, partial_masks, histories
            ):
                hyps.append(finalized_hypos(tokens, scores, partial_mask, history))
            # hyps = [
            #     finalized_hypos(tokens, scores, partial_mask, history)
            #     for tokens, scores, partial_mask, history in zip(output_tokens, output_scores, partial_masks, histories)
            # ]
        else:
            hyps = [
                finalized_hypos(tokens, scores, partial_mask, None)
                for tokens, scores, partial_mask in zip(
                    output_tokens, output_scores, partial_masks
                )
            ]
        repeatition = self.args.mbr * self.args.length_beam
        if repeatition > 1:
            hyps = [
                score_select(hyps[i : i + repeatition])
                for i in range(0, len(hyps), repeatition)
            ]
            # hyps = [mbr_select(hyps[i:i+repeatition])for i in range(0, len(hyps), repeatition)]

        finalized = pad_sequence(
            [h["tokens"] for h in hyps], batch_first=True, padding_value=self.pad_id
        )
        history = (
            [[item["tokens"] for item in h["history"]] for h in hyps]
            if self.retain_history
            else None
        )
        return finalized, history
