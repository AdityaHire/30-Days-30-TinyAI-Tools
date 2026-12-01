import gradio as gr
from transformers import pipeline

# 1. Load a pre-trained sentiment model (downloads once, then cached)
classifier = pipeline("sentiment-analysis")

# 2. The function Gradio will call
def analyze(text):
    result = classifier(text)[0]          # e.g. {'label': 'POSITIVE', 'score': 0.99}
    label, score = result["label"], result["score"]
    other = "NEGATIVE" if label == "POSITIVE" else "POSITIVE"
    return {label: score, other: 1 - score}

# 3. Build the web interface
demo = gr.Interface(
    fn=analyze,
    inputs=gr.Textbox(lines=3, placeholder="Type a sentence..."),
    outputs=gr.Label(num_top_classes=2),
    title="Day 1: Sentiment Checker",
    description="Is this text positive or negative?",
    examples=[
        "I love learning Technologies!",
        "The wifi was terrible and the class was boring.",
        "Oh great, another Monday morning.",
    ],
)

demo.launch()