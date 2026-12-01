from transformers import pipeline

clf = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest",
    top_k=None,  # return the scores for all 3 labels
)

texts = [
    "Oh great, another Monday morning.",
    "I love learning technologies!",
    "The wifi was terrible and the class was boring.",
]

for text, scores in zip(texts, clf(texts)):
    print(text)
    for s in scores:
        print(f"   {s['label']}: {s['score']:.2%}")