# ms-swift loss-scale plugins (vendored)

`assistant_turn_end.py` and `weighted_turn_end.py` are copied **verbatim** from
`LeiLiLab/Open-LiveTranslate` `main`, `finetune/scripts/swift_plugins/`. Siqi wrote them;
do not edit them here. Re-sync with:

    git -C ../Open-LiveTranslate show origin/main:finetune/scripts/swift_plugins/<f>.py

They exist because stock ms-swift gives an intermediate **empty** assistant turn no
supervised token at all, so the "wait" decision is never trained
(see `data_synthesis/wiki/entities/megatron-swift.md`).

Names they register, selected with `--loss_scale`:

| name | what carries loss on a turn end |
|---|---|
| `assistant_turn_end` | every assistant `<\|im_end\|>` at weight 1 |
| `empty_turn_end_w<w>` | only an **empty** turn's end token at weight w; ends after content stay at 1 |
| `turn_end_w<w>` | every assistant end token at weight w |

`w` in 0.1, 0.2, 0.25, 0.5, 0.75.

**Use `empty_turn_end_w0.5` unless you have a reason not to.** Their m=1 sweep
(Open-LiveTranslate `finetune/README.md`, "Follow-up 1") measured weight 1 as the *worst*
of the fixed policies — it over-waits. See the wiki page for the table.
