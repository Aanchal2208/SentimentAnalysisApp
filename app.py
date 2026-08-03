import gradio as gr
from transformers import pipeline

# Load sentiment analysis model
classifier = pipeline("sentiment-analysis")

def predict_sentiment(text):
    # Handle empty input
    if not text.strip():
        return "No Input", "Please enter some text."

    result = classifier(text)[0]

    label = result["label"]
    score = f"{result['score'] * 100:.2f}%"

    return label, score


demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(
        lines=4,
        placeholder="Enter your text here..."
    ),
    outputs=[
        gr.Textbox(label="Sentiment"),
        gr.Textbox(label="Confidence Score")
    ],
    title="Sentiment Analysis using Transformers",
    description="Enter text to analyze its sentiment."
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
