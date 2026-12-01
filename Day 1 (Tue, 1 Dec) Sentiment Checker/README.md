# Day 1: Sentiment Checker

Type a sentence and the app predicts Positive or Negative, with a model score.

Part of the **30 Days, 30 Tiny AI Tools** challenge with Fortune Cloud Technologies.

## Demo
<video src="./Day%201%20Demo.mp4" controls autoplay muted playsinline>
  <a href="./Day%201%20Demo.mp4">Watch the demo video</a>
</video>

## What it does
- Takes a sentence as input
- Returns a sentiment label and a score
- Built with Python, Hugging Face Transformers and Gradio

## How it works
1. The text is split into tokens and mapped to token IDs.
2. A pre-trained Transformer, fine-tuned for sentiment classification, processes them.
3. The model returns a label and a score.

I did not train the model. I used a pre-trained one through the Hugging Face `pipeline`.

## Run it
pip install gradio transformers torch
python app.py

Then open http://127.0.0.1:7860 in your browser.

## Built it, broke it

| Sentence | Result |
|---|---|
| Oh great, another Monday morning. | Positive, 99.83% (wrong, it is sarcastic) |

**Issue:** sarcasm detection. The model reads words like "great" as positive and misses the tone. A high score shows confidence, not correctness.

### Second model test (`neutral_test.py`)
I tried `cardiffnlp/twitter-roberta-base-sentiment-latest`, which has a Neutral label.

| Label | Score |
|---|---|
| Positive | 61.42% |
| Neutral | 25.18% |
| Negative | 13.40% |

It was less confident but still leaned Positive, so a Neutral label alone did not fix it.

## Ways to reduce it further
- A larger LLM that reads context
- A dedicated sarcasm or irony model
- Fine-tuning on sarcastic examples
- Human review for low-confidence results

None of these remove the problem completely. They only lower the error rate.

## Files
- `app.py`: the Gradio app
- `neutral_test.py`: compares scores using a model with a Neutral label

## AI help
I used AI tools to help write and debug the code, and I can explain every line.
