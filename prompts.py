"""The instruction text put in front of each line, per model family and direction. Pure, no torch.

The prompt is part of what a model is trained on: preprocess.py writes it into the training rows and
lf_tools.chat_messages uses it for eval, so both read it from here. resonance-stream must send the same
text (stream-contract.md, section 1).
"""

# TranslateGemma: the instruction its own chat template builds from language codes, newline, the line.
# Copied from the shipped model's training file (maintainer's sample, 2026-10-01).
_TG = (
    "You are a professional {src} ({s}) to {dst} ({d}) translator. Your goal is to accurately convey the meaning "
    "and nuances of the original {src} text while adhering to {dst} grammar, vocabulary, and cultural sensitivities.\n"
    "Produce only the {dst} translation, without any additional explanations or commentary. "
    "Please translate the following {src} text into {dst}:\n{{text}}"
)

# Hy-MT2: its documented "Default Translation" prompt (README); the ko-ja variant only changes the language name.
_HY = (
    "Translate the following text into {dst}. Note that you should only output the translated "
    "result without any additional explanation:\n\n{{text}}"
)

# Hy-MT3: the English "Terminology" prompt of its README (tencent/Hy-MT3-1.8B, <br> = one newline): one line per
# glossary name of the line, a blank line, then the instruction (it says "must ONLY", the Default one "should only").
_HY_TERM_HEAD = "Reference the following translations:\n"
_HY_TERM_LINE = "{ja} translates to {ko}\n"
_HY_TERM_TAIL = (
    "\nTranslate the following text into {dst}. Note that you must ONLY output the translated result "
    "without any additional explanation:\n\n"
)

STYLES = {
    "translategemma": {
        "ja-ko": _TG.format(src="Japanese", s="ja", dst="Korean", d="ko"),
        "ko-ja": _TG.format(src="Korean", s="ko", dst="Japanese", d="ja"),
    },
    "hy": {
        "ja-ko": _HY.format(dst="Korean"),
        "ko-ja": _HY.format(dst="Japanese"),
    },
    # Hy-MT3 with term hints: a line with glossary names gets the Terminology prompt (build_prompt's `terms`), a line
    # without them the hy Default text. ja->ko only.
    "hy-term": {
        "ja-ko": _HY.format(dst="Korean"),
    },
}
# The styles that take `terms`, and the language their Terminology prompt names.
TERM_STYLES = {"hy-term": "Korean"}

# Which style a LLaMA-Factory template is trained with.
TEMPLATE_STYLES = {"gemma3": "translategemma", "hy_dense_1_8b": "hy", "hy_dense_7b": "hy"}


def build_prompt(style, direction, text, terms=()):
    """`text` with the instruction of `style` for `direction` ("ja-ko" / "ko-ja"); style None = the line alone.

    `terms`, (Japanese, Korean) pairs listed in the order given, only for a style of TERM_STYLES: with some, the
    model's Terminology prompt; without, the style's plain text.
    """
    if style is None and not terms:
        return text
    if style not in STYLES:
        raise ValueError(f"unknown prompt style {style!r}; choose one of: {', '.join(sorted(STYLES))}")
    if direction not in STYLES[style]:
        raise ValueError(f"unknown direction {direction!r}; choose one of: {', '.join(sorted(STYLES[style]))}")
    if not terms:
        return STYLES[style][direction].format(text=text)
    if style not in TERM_STYLES:
        raise ValueError(f"style {style!r} takes no terms; styles with a terminology prompt: {', '.join(sorted(TERM_STYLES))}")
    listed = "".join(_HY_TERM_LINE.format(ja=ja, ko=ko) for ja, ko in terms)
    return _HY_TERM_HEAD + listed + _HY_TERM_TAIL.format(dst=TERM_STYLES[style]) + text


def styles_for_template(template):
    """The prompt styles a training file may have for `template`: its own, and for a Hy template also hy-term (whose
    lines without a glossary name are the hy text)."""
    style = style_for_template(template)
    return (style, "hy-term") if style == "hy" else (style,)


def style_for_template(template):
    if template not in TEMPLATE_STYLES:
        raise ValueError(f"no prompt style for template {template!r}; known: {', '.join(sorted(TEMPLATE_STYLES))}")
    return TEMPLATE_STYLES[template]
