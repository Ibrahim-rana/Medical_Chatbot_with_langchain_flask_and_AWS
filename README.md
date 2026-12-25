# Medical Chatbot (RAG with LangChain, Pinecone, Flask and AWS)

A question-answering chatbot that answers medical questions from a reference PDF. It finds the most relevant passages in Pinecone and gives them to GPT-4o, which answers only from that text and says when it doesn't know.

> **Credit:** I built this by following the tutorial by [Boktiar Ahmed Bappy (entbappy)](https://github.com/entbappy/Build-a-Complete-Medical-Chatbot-with-LLMs-LangChain-Pinecone-Flask-AWS). The application code is his. It is used under the Apache 2.0 licence, which is included in this repository.

## What I changed

- **GitHub Actions deployment:** replaced the manual `docker build` and `docker push` commands with `docker/setup-buildx-action` and `docker/build-push-action`, to fix a failing image build before it is pushed to Amazon ECR.

This is a learning project. For AI work I designed myself, see [AI-Powered Research Assistant](https://github.com/Ibrahim-rana/-AI-Powered-Research-Assistant-Python-FastAPI-LangGraph-React).

## How it works

1. `store_index.py` loads the PDF, splits it into 500-character chunks with a 20-character overlap, and turns them into embeddings with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
2. The embeddings are stored in a Pinecone index called `medical-chatbot`, using cosine similarity.
3. `app.py` retrieves the 3 closest chunks for each question and sends them to GPT-4o through a LangChain retrieval chain.
4. The system prompt limits answers to three sentences and tells the model to say when it doesn't know.

## Run it locally

```bash
git clone https://github.com/Ibrahim-rana/Medical_Chatbot_with_langchain_flask_and_AWS.git
cd Medical_Chatbot_with_langchain_flask_and_AWS
conda create -n medibot python=3.10 -y
conda activate medibot
pip install -r requirements.txt
```

Create a `.env` file in the project folder:

```ini
PINECONE_API_KEY="your-key"
OPENAI_API_KEY="your-key"
```

Put your own reference PDF in the `data/` folder, then run:

```bash
python store_index.py
python app.py
```

Open http://localhost:8080

## Deployment

A push to `main` runs a GitHub Actions workflow that builds the Docker image, pushes it to Amazon ECR, and runs it on an EC2 machine set up as a self-hosted runner.

It needs these GitHub secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `ECR_REPO`, `PINECONE_API_KEY` and `OPENAI_API_KEY`.

## Tech stack

Python, LangChain, OpenAI GPT-4o, Hugging Face embeddings, Pinecone, Flask, Docker, GitHub Actions, AWS (ECR and EC2)

## Note

For learning only. It does not give medical advice.
