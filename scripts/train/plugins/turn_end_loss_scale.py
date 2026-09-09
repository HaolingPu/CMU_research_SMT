"""Supervise the end-of-turn token on every assistant turn, including empty ones.

Load with `--external_plugins <this file> --loss_scale train_turn_end`.

Why this exists
---------------
ms-swift tags the chat separator that closes a non-final assistant turn
(`chat_sep`, i.e. "<|im_end|>\n" for Qwen) as `ContextType.OTHER`, so it carries
no loss. `Template._add_dynamic_eos` compensates by re-labelling an "<|im_end|>"
that begins a masked gap -- but it detects a gap only via
`labels[i - 1] >= 0`, which needs a *labelled* token right before it.

An assistant turn whose content is "" contributes zero tokens, so its
"<|im_end|>" never begins a gap and is never re-labelled. Such a turn ends up
with no supervised token at all: emitting nothing is exactly the WAIT action,
and it is invisible to the loss. Measured on our matched-12,500 consensus
manifest: 19,545 of 84,896 assistant turns (23.0%).

This plugin closes that by giving the chat separator loss directly, so the
turn-final "<|im_end|>" is trained whether or not the turn produced text.

Scope of the change
-------------------
Compared with stock ms-swift this supervises a strict superset of positions:
  * empty turns    -- "<|im_end|>\n" gains loss (this is the fix);
  * non-empty turns-- "<|im_end|>" already had loss via `_add_dynamic_eos`;
                      the trailing "\n" gains it too.
Nothing else moves: prefix, system prompt, user turns and the audio placeholder
stay masked, because only the context whose whole text is the separator matches.
"""
from swift.llm.template.utils import ContextType
from swift.plugin.loss_scale.loss_scale import LossScale, loss_scale_map

# Qwen-family chat separator. Kept as a set so a template whose separator omits
# the newline is matched too.
_TURN_SEPARATORS = {'<|im_end|>\n', '<|im_end|>'}


class TrainTurnEndLossScale(LossScale):
    """Default behaviour, plus loss on the separator that closes each turn."""

    def get_loss_scale(self, context, context_type, is_last_round, **kwargs):
        if context_type == ContextType.OTHER and isinstance(context, str) and context in _TURN_SEPARATORS:
            return [context], [1.]
        return super().get_loss_scale(context, context_type, is_last_round, **kwargs)


loss_scale_map['train_turn_end'] = TrainTurnEndLossScale
TrainTurnEndLossScale.name = 'train_turn_end'
