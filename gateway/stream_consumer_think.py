"""Think-block filtering for GatewayStreamConsumer.

Some models emit inline <think>...</think> blocks in content.  The agent strips
them from the final response, but intermediate edits go out before that, so this
mirrors the CLI's _stream_delta state machine; tag primitives and the bounded
mid-line hold are shared with ``agent/think_scrubber.py`` so the progressive
display matches the post-stream scrubber."""

from __future__ import annotations

import logging

from agent.think_scrubber import THINK_CLOSE_TAGS, THINK_OPEN_TAGS, resolve_midline_hold
from agent.think_scrubber import StreamingThinkScrubber as _Scrubber

logger = logging.getLogger("gateway.stream_consumer")


class StreamThinkFilterMixin:
    """Progressive <think>-tag suppression over streamed deltas."""

    _OPEN_THINK_TAGS = THINK_OPEN_TAGS
    _CLOSE_THINK_TAGS = THINK_CLOSE_TAGS

    def _at_block_boundary(self, buf: str, idx: int) -> bool:
        """Tag at ``idx`` starts a block: start of text, or newline + optional whitespace.

        Prose that merely *mentions* a tag must not trigger.
        """
        acc_boundary = not self._accumulated or self._accumulated.endswith("\n")
        if idx == 0:
            return acc_boundary
        preceding = buf[:idx]
        last_nl = preceding.rfind("\n")
        if last_nl == -1:
            return acc_boundary and preceding.strip() == ""
        return preceding[last_nl + 1:].strip() == ""

    def _earliest_open_tag(self, buf: str, lower_buf: str) -> tuple[int, int]:
        """(index, length) of the earliest block-boundary opening tag, or (-1, 0)."""
        best_idx, best_len = -1, 0
        for tag in self._OPEN_THINK_TAGS:
            tag_lower = tag.lower()
            search_start = 0
            while (idx := lower_buf.find(tag_lower, search_start)) != -1:
                if self._at_block_boundary(buf, idx):
                    if best_idx == -1 or idx < best_idx:
                        best_idx, best_len = idx, len(tag)
                    break  # first boundary hit for this tag is enough
                search_start = idx + 1
        return best_idx, best_len

    def _filter_and_accumulate(self, text: str) -> None:
        """Append a delta to the buffer, discarding think blocks.

        Partial tags at buffer boundaries are held in ``_think_buffer`` until
        enough characters arrive to decide.
        """
        buf = self._think_buffer + text
        self._think_buffer = ""

        while buf or self._pending_midline:
            if self._pending_midline:
                pending = self._pending_midline + buf
                self._pending_midline = ""
                resolved = resolve_midline_hold(pending)
                if resolved is None:
                    self._pending_midline = pending
                    return
                visible, _hidden, buf = resolved
                if visible:
                    self._append_accumulated(visible)
                continue

            # Case-insensitive: models emit <Think>, <THINKING>, …
            lower_buf = buf.lower()
            if self._in_think_block:
                best_idx, best_len = _Scrubber._find_first_tag(buf, self._CLOSE_THINK_TAGS)
                if best_len:
                    self._in_think_block = False
                    buf = buf[best_idx + best_len:]
                else:
                    # Hold a tail that could be a partial close tag; discard the rest.
                    max_tag = max(len(t) for t in self._CLOSE_THINK_TAGS)
                    self._think_buffer = buf[-max_tag:] if len(buf) > max_tag else buf
                    return
            else:
                # Same priorities as the agent scrubber: a closed pair anywhere is stripped (also
                # when it lands whole in one delta), unless a block-boundary open comes first.
                pair = _Scrubber._find_earliest_closed_pair(buf)
                best_idx, best_len = self._earliest_open_tag(buf, lower_buf)
                if pair is not None and (best_len == 0 or pair[0] <= best_idx):
                    self._append_accumulated(buf[:pair[0]])
                    buf = buf[pair[1]:]
                    continue
                if best_len:
                    self._append_accumulated(buf[:best_idx])
                    self._in_think_block = True
                    buf = buf[best_idx + best_len:]
                else:
                    any_open_idx, _ = _Scrubber._find_first_tag(buf, self._OPEN_THINK_TAGS)
                    if any_open_idx != -1:
                        # Open tag with no block boundary: hold it, bounded, like the agent scrubber.
                        self._append_accumulated(buf[:any_open_idx])
                        self._pending_midline = buf[any_open_idx:]
                        buf = ""
                        continue
                    # Hold back a partial open tag at the tail.
                    held_back = _Scrubber._max_partial_suffix(buf, self._OPEN_THINK_TAGS)
                    if held_back:
                        self._append_accumulated(buf[:-held_back])
                        self._think_buffer = buf[-held_back:]
                    else:
                        # An orphan </think> (thinking-mode toggle dropped the open, or
                        # incomplete upstream stripping) is noise.
                        self._append_accumulated(self._strip_orphan_close_tags(buf))
                    return

    @staticmethod
    def _strip_orphan_close_tags(text: str) -> str:
        """Remove close tags (plus trailing whitespace) that have no matching open."""
        return _Scrubber._strip_orphan_close_tags(text)

    def _flush_think_buffer(self) -> None:
        """On stream end, flush text held back waiting for a possible open tag."""
        if self._pending_midline:
            self._append_accumulated(self._pending_midline)
            self._pending_midline = ""
        if self._think_buffer and not self._in_think_block:
            self._append_accumulated(self._strip_orphan_close_tags(self._think_buffer))
            self._think_buffer = ""
