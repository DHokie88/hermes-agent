"""Pre-LLM summary skips for ContextCompressor: compact deterministically without calling a summary model."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List

from agent.context_compressor_prune import _changed_rows
from agent.context_compressor_tail import with_pruned_row_skill_safety_rule
from agent.context_compressor_window import summary_view
from agent.model_metadata import estimate_messages_tokens_rough
from persistence.workers.vocabulary import FALLBACK_PROBE_AT_MODEL_CONFIG_KEY

if TYPE_CHECKING:
    from agent.context_compressor import ContextCompressor

logger = logging.getLogger(__name__)

# Skip the LLM call when the compressible middle is below this fraction of the
# threshold (and a prior ineffectiveness strike exists); dropping alone suffices.
# See #60451.
_FEASIBILITY_SKIP_MIDDLE_FRACTION = 0.10
# Pruning alone settles a compaction that lands at or below this share of the trigger. It stays under the
# prepared-summary band (88%) and the rapid-refill watch's marginal line (90%), so the result neither asks for
# a summary at once nor counts as a refill, and every such rewrite reclaims at least 15% of the trigger: a
# session cannot break its prompt cache for a sliver turn after turn.
_PRUNE_ONLY_MAX_FILL = 0.85


class PreLlmSkipMixin:
    """Decides, before the summary call, whether compress() should skip the summary model."""

    def _pruning_suffices(
        self: ContextCompressor, originals: list[dict[str, Any]], kept: list[dict[str, Any]], start: int, end: int,
        request_tokens: int,
    ) -> bool:
        """Whether *kept* (the pruned transcript with its middle ``[start, end)`` whole) needs no summary: the
        middle is too small to matter and the request lands clearly below the trigger. The rough reclaim is
        taken off the caller's figure, which also holds the system prompt and tool schemas. A strike means
        the last rewrite did not clear the trigger by the provider's count, so estimates no longer decide."""
        if self._ineffective_compression_count >= 1:
            return False
        middle = [row for row in kept[start:end] if not self._is_context_summary_message(row)]
        if estimate_messages_tokens_rough(middle) >= int(self.threshold_tokens * _FEASIBILITY_SKIP_MIDDLE_FRACTION):
            return False
        after = estimate_messages_tokens_rough(kept)
        projected = max(after, request_tokens - (estimate_messages_tokens_rough(originals) - after))
        return projected <= int(self.threshold_tokens * _PRUNE_ONLY_MAX_FILL)

    def _prune_only_compaction(
        self: ContextCompressor, originals: list[dict[str, Any]], plan: list[dict[str, Any]], start: int, end: int,
        request_tokens: int, spare_pending_images: bool,
    ) -> list[dict[str, Any]] | None:
        """The finished compaction when pruning old tool results is enough, else None (summarize as usual).
        No summary model is called or waited for and no row is dropped: the middle and any earlier handoff
        stay as they are, and each shortened result is archived first."""
        if request_tokens < self.threshold_tokens:
            return None  # not size-triggered (idle, message count): the caller wants a summary
        kept = summary_view(plan, originals, start, end)
        if not self._pruning_suffices(originals, kept, start, end, request_tokens):
            return None
        from agent.context_compressor import _COMPACTION_TAIL_MARKER, _estimate_msg_budget_tokens
        from agent.conversation_compression import _raise_if_stale_attempt

        _raise_if_stale_attempt(self)
        rows, _ = self._commit_window(originals, kept, _changed_rows(originals, kept), end, end)
        if not self._pruning_suffices(originals, rows, start, end, request_tokens):
            return None  # failed archive writes kept too many results whole
        if self.prepared_compaction is not None:
            self.prepared_compaction.discard("pruning alone was enough", "superseded")
        self._record_compression_regions(
            head_messages=rows[:start], tail_messages=rows[end:],
            middle_messages=[row for row in rows[start:end] if not self._is_context_summary_message(row)],
        )
        self._last_feasibility_skip = True  # says nothing about the summary model's health
        self._prellm_skip_count += 1
        # Every row is carried, so every original is superseded by its copy, not summarized history.
        carried = [
            row if row.get("role") == "system" else {**row, _COMPACTION_TAIL_MARKER: True}
            for row in with_pruned_row_skill_safety_rule(originals, rows)
        ]
        compressed = self._finalize_compressed(
            carried, originals, len(originals), spare_pending_images, _changed_rows(originals, rows),
        )
        if self.proactive_prune_tokens > 0:  # finalize rearmed the proactive prune; this WAS its rewrite
            before, after = (sum(map(_estimate_msg_budget_tokens, side)) for side in (originals, compressed))
            self._proactive_prune_rearm_tokens = after + max(
                before - after, self.proactive_prune_tokens, self.proactive_prune_min_reclaim_tokens)
        if (telemetry := self._active_compression_telemetry) is not None:
            telemetry.update(method="deterministic_prune", prellm_skip_count=self._prellm_skip_count)
        if not self.quiet_mode:
            logger.info(
                "Compression: pruning old tool results was enough (~%d tokens in messages, trigger %d) — kept the "
                "small middle (messages %d-%d), no summary model called",
                estimate_messages_tokens_rough(compressed), self.threshold_tokens, start, end,
            )
        return compressed

    def _set_fallback_probe_at(self, at: float) -> None:
        """Set the summary-model probe deadline, persisting on change only (0 = unarmed) so a rebuilt
        compressor resumes the bench window instead of restarting it (same contract as #100185)."""
        if at == self._fallback_probe_at:
            return
        self._fallback_probe_at = at
        self._durable_write(
            "patch_session_model_config", "summary-model probe deadline", {FALLBACK_PROBE_AT_MODEL_CONFIG_KEY: at or None},
        )

    def _load_fallback_probe_at(self) -> None:
        self._load_durable(
            "_fallback_probe_at", "get_session_model_config_value", "summary-model probe deadline",
            float, 0.0, FALLBACK_PROBE_AT_MODEL_CONFIG_KEY, 0.0,
        )

    def _fallback_streak_skip(self, telemetry: dict[str, Any]) -> bool:
        """Pre-LLM skip while two summaries in a row fell back: compact deterministically instead of
        paying for a summary model that keeps failing (#63008). One probe per recovery window; a
        healthy summary resets the streak, another fallback benches it again."""
        if self._fallback_compression_streak < 2:
            self._set_fallback_probe_at(0.0)
            return False
        # Wall clock: the deadline is persisted on the session row so a gateway rebuild resumes the window.
        now = time.time()
        if self._fallback_probe_at and now >= self._fallback_probe_at:
            self._set_fallback_probe_at(0.0)
            if not self.quiet_mode:
                logger.info(
                    "Compression: probing the summary model again after %d fallback summaries in a row",
                    self._fallback_compression_streak,
                )
            return False
        if not self._fallback_probe_at or self._fallback_probe_at - now > self._ANTI_THRASH_RECOVERY_SECONDS:
            self._set_fallback_probe_at(now + self._ANTI_THRASH_RECOVERY_SECONDS)
        self._last_feasibility_skip = True
        telemetry["failure_class"] = "summary_model_benched"
        if not self.quiet_mode:
            logger.warning(
                "Compression: %d fallback summaries in a row — skipping LLM summarization, proceeding with "
                "deterministic message dropping. Next summary-model probe in %.0fs.",
                self._fallback_compression_streak, max(0.0, self._fallback_probe_at - now),
            )
        return True

    def _feasibility_skip(
        self, telemetry: dict[str, Any], turns_to_summarize: list[dict[str, Any]],
        compress_start: int, compress_end: int,
    ) -> bool:
        """Pre-LLM skip after a real-usage ineffectiveness strike (reads the counter, never writes)."""
        if self._ineffective_compression_count < 1:
            return False
        # Reuse the telemetry estimate so log and telemetry agree; None means the regions helper
        # no-op'd (0 is valid).
        middle_tokens = telemetry.get("middle_window_tokens")
        middle_tokens = estimate_messages_tokens_rough(turns_to_summarize) if middle_tokens is None else middle_tokens
        if middle_tokens >= int(self.threshold_tokens * _FEASIBILITY_SKIP_MIDDLE_FRACTION):
            return False
        self._last_feasibility_skip = True
        self._prellm_skip_count += 1
        telemetry["prellm_skip_count"] = self._prellm_skip_count
        if not self.quiet_mode:
            logger.warning(
                "Compression: middle section (%d tokens at indices %d-%d) is below %.0f%% of threshold (%d tokens) — "
                "skipping LLM summarization, proceeding with deterministic message dropping. prellm_skip_count=%d",
                middle_tokens, compress_start, compress_end,
                _FEASIBILITY_SKIP_MIDDLE_FRACTION * 100,
                self.threshold_tokens, self._prellm_skip_count,
            )
        return True
