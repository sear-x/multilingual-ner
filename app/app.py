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
COLORS = {"Person": "#f4a261", "Organisation": "#8ab17d", "Location": "#7fb7d9"}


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
        table = [[e.text, LABEL_NAMES[e.type], e.start, e.end] for e in entities]
        return highlighted, f"Detected language: **{lang}** · {len(entities)} entities", table

    with gr.Blocks(title="Multilingual NER") as demo:
        gr.Markdown(
            "## Multilingual named entity recognition\n"
            "Finds **people**, **organisations** and **locations** in text in any language the "
            "underlying encoder was pretrained on. Accuracy varies by language: see the report."
        )
        text = gr.Textbox(label="Text", lines=4, placeholder="Type or paste a sentence…")
        button = gr.Button("Find entities", variant="primary")
        lang = gr.Markdown()
        out = gr.HighlightedText(label="Entities", color_map=COLORS, show_legend=True)
        table = gr.Dataframe(headers=["Entity", "Type", "Start", "End"], label="Spans", wrap=True)
        gr.Examples(EXAMPLES, inputs=text)
        button.click(analyse, text, [out, lang, table])
        text.submit(analyse, text, [out, lang, table])
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=os.environ.get("MNER_MODEL"), help="a run's model/ folder")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()
    if not args.model:
        p.error("pass --model or set MNER_MODEL")
    build(Tagger(args.model)).launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()
