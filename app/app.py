"""Local demo: paste text in any language, see people, organisations and places highlighted.

    python app/app.py --model runs/uner_multi_xlmr-base__seed42/model

The model folder is any run's ``model/`` directory (see the README for where to
get trained weights).
"""

from __future__ import annotations

import argparse
import os

import gradio as gr
import langid
from languages import language_name
from theme import CSS_PATH, ENTITY_COLORS, build_theme

from mner.infer import Tagger

EXAMPLES = [
    "Angela Merkel met Emmanuel Macron in Brussels to discuss the European Union budget.",
    "राहुल गांधी ने दिल्ली में कांग्रेस की एक रैली को संबोधित किया।",
    "La Organización Mundial de la Salud abrió una oficina en Buenos Aires.",
    "Владимир Путин прибыл в Пекин на встречу с Си Цзиньпином.",
    "马云在杭州创办了阿里巴巴集团。",
    "Lars Løkke Rasmussen besøgte Aarhus Universitet i tirsdags.",
]
LABEL_NAMES = {"PER": "Person", "ORG": "Organisation", "LOC": "Location"}

INTRO = """
<header class="intro">
  <h1>Multilingual named entity recognition</h1>
  <p>Marks the people, organisations and places in a sentence. The model is XLM-RoBERTa trained on
  gold Universal NER data in 8 languages. Other languages run zero-shot, with lower accuracy.
  Per-language scores are in the report.</p>
</header>
"""
CJK_NOTE = (
    "Chinese and Japanese text is split per character, so entity boundaries there can be off by a character."
)


def _summary(lang_code: str, n_entities: int) -> str:
    noun = "entity" if n_entities == 1 else "entities"
    return f"{language_name(lang_code)} · {n_entities} {noun}"


def build(tagger: Tagger) -> gr.Blocks:
    def analyse(text: str):
        text = text.strip()
        if not text:
            return [], "", []
        entities = tagger(text)
        highlighted, cursor = [], 0
        for e in entities:
            if e.start > cursor:
                highlighted.append((text[cursor : e.start], None))
            highlighted.append((e.text, LABEL_NAMES[e.type]))
            cursor = e.end
        if cursor < len(text):
            highlighted.append((text[cursor:], None))
        lang, _ = langid.classify(text)
        table = [[e.text, LABEL_NAMES[e.type], f"{e.start}–{e.end}"] for e in entities]
        return highlighted, _summary(lang, len(entities)), table

    with gr.Blocks(title="Multilingual NER") as demo:
        with gr.Column(elem_id="page"):
            gr.HTML(INTRO)
            with gr.Row(equal_height=False, elem_id="workspace"):
                with gr.Column(scale=5, min_width=320):
                    text = gr.Textbox(
                        value=EXAMPLES[0], label="Text", lines=5, max_lines=12, placeholder="Paste a sentence"
                    )
                    button = gr.Button("Find entities", variant="primary")
                    gr.Examples(EXAMPLES, inputs=text, label="Examples")
                with gr.Column(scale=7, min_width=360):
                    summary = gr.Markdown(elem_id="summary")
                    out = gr.HighlightedText(
                        label="Annotated text",
                        color_map=ENTITY_COLORS,
                        show_legend=True,
                        combine_adjacent=False,
                        elem_id="annotated",
                    )
                    table = gr.Dataframe(
                        headers=["Entity", "Type", "Characters"],
                        label="Entities",
                        interactive=False,
                        wrap=True,
                        elem_id="spans",
                    )
                    gr.Markdown(CJK_NOTE, elem_classes="note")
        outputs = [out, summary, table]
        button.click(analyse, text, outputs)
        text.submit(analyse, text, outputs)
        demo.load(analyse, text, outputs)
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=os.environ.get("MNER_MODEL"), help="a run's model/ folder")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()
    if not args.model:
        p.error("pass --model or set MNER_MODEL")
    build(Tagger(args.model)).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        theme=build_theme(),
        css=CSS_PATH.read_text(encoding="utf-8"),
    )


if __name__ == "__main__":
    main()
