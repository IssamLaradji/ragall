import os
import json
import numpy as np
import pandas as pd
import requests
from flask import Flask, render_template, request, jsonify
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
import plotly.express as px
import plotly.graph_objects as go

app = Flask(__name__)

# Load KB
KB_PATH = "knowledge_base.json"
with open(KB_PATH, "r") as f:
    knowledge_base = json.load(f)

# Initialize Model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Initial Embeddings
def refresh_embeddings():
    global chunk_texts, chunk_embeddings
    chunk_texts = [c["text"] for c in knowledge_base]
    if chunk_texts:
        chunk_embeddings = model.encode(chunk_texts, normalize_embeddings=True)
    else:
        chunk_embeddings = np.array([])


refresh_embeddings()


def chunk_text(text, chunk_size=40):
    words = text.split()
    return [
        " ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)
    ]


def save_kb():
    with open(KB_PATH, "w") as f:
        json.dump(knowledge_base, f, indent=2)


def get_tsne_plot(
    embeddings,
    labels,
    query_point=None,
    query_text=None,
    top_indices=None,
    bottom_indices=None,
):
    n_samples = len(embeddings)
    perplexity = max(2, min(10, n_samples - 1))

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=42,
        init="random",
        learning_rate="auto",
    )

    if query_point is not None:
        all_embeddings = np.vstack([embeddings, query_point])
        points_2d = tsne.fit_transform(all_embeddings)
        chunk_pts = points_2d[:-1]
        query_pt = points_2d[-1]
    else:
        chunk_pts = tsne.fit_transform(embeddings)
        query_pt = None

    df = pd.DataFrame(
        {
            "x": chunk_pts[:, 0],
            "y": chunk_pts[:, 1],
            "text": [t[:50] + "..." for t in chunk_texts],
            "doc_id": [c["doc_id"] for c in knowledge_base],
            "color": "blue",
        }
    )

    if top_indices is not None:
        df.loc[top_indices, "color"] = "red"
    if bottom_indices is not None:
        df.loc[bottom_indices, "color"] = "black"

    fig = px.scatter(
        df,
        x="x",
        y="y",
        color="color",
        hover_data=["doc_id", "text"],
        color_discrete_map={"blue": "blue", "red": "red", "black": "black"},
        title="t-SNE Visualization of Knowledge Base",
    )

    if query_pt is not None:
        fig.add_trace(
            go.Scatter(
                x=[query_pt[0]],
                y=[query_pt[1]],
                mode="markers",
                marker=dict(
                    size=15,
                    color="gold",
                    symbol="star",
                    line=dict(width=2, color="black"),
                ),
                name="Query",
                text=[f"Query: {query_text}"],
                hoverinfo="text",
            )
        )

    fig.update_layout(showlegend=False)
    return fig.to_json()


def build_rag_prompt(query, chunks):
    context = "\n\n".join(
        f"[Doc {c['doc_id']} · Chunk {c['chunk_id']}]\n{c['text']}" for c in chunks
    )
    return f"""
Answer the question using ONLY the context below.
Cite sources as [Doc X · Chunk Y].

Context:
{context}

Question:
{query}

Answer:
""".strip()


def prompt_llm(prompt):
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return "Error: OPENROUTER_API_KEY not found in environment."

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "openai/gpt-4o-mini",
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    if response.status_code != 200:
        return f"Error from OpenRouter: {response.text}"
    return response.json()["choices"][0]["message"]["content"]


@app.route("/")
def index():
    # Group by doc_id for the sidebar
    docs = {}
    for c in knowledge_base:
        if c["doc_id"] not in docs:
            docs[c["doc_id"]] = []
        docs[c["doc_id"]].append(c["text"])

    grouped_docs = [{"doc_id": k, "full_text": " ".join(v)} for k, v in docs.items()]

    # Default view
    plot_json = get_tsne_plot(chunk_embeddings, chunk_texts)
    return render_template(
        "index.html",
        knowledge_base=knowledge_base,
        grouped_docs=grouped_docs,
        plot_json=plot_json,
    )


@app.route("/query", methods=["POST"])
def handle_query():
    query_text = request.form.get("query")
    if not query_text:
        return jsonify({"error": "No query provided"}), 400

    if chunk_embeddings.size == 0:
        return jsonify({"error": "Knowledge base is empty"}), 400

    query_embedding = model.encode([query_text], normalize_embeddings=True)
    similarities = cosine_similarity(query_embedding, chunk_embeddings)[0]

    # Update knowledge base with similarities
    results = []
    for i, (chunk, sim) in enumerate(zip(knowledge_base, similarities)):
        chunk_copy = chunk.copy()
        chunk_copy["similarity"] = float(sim)
        results.append(chunk_copy)

    # Sort to find top 3 and bottom 3
    sorted_indices = np.argsort(similarities)
    k = min(3, len(similarities))
    top_indices = sorted_indices[-k:][::-1].tolist()
    bottom_indices = sorted_indices[:k].tolist()

    # Generate Plot
    plot_json = get_tsne_plot(
        chunk_embeddings,
        chunk_texts,
        query_point=query_embedding,
        query_text=query_text,
        top_indices=top_indices,
        bottom_indices=bottom_indices,
    )

    # RAG Step
    top_chunks = [results[i] for i in top_indices]
    rag_prompt = build_rag_prompt(query_text, top_chunks)
    rag_response = prompt_llm(rag_prompt)

    return jsonify(
        {
            "results": results,
            "top_indices": top_indices,
            "bottom_indices": bottom_indices,
            "plot_json": plot_json,
            "rag_response": rag_response,
        }
    )


@app.route("/add_doc", methods=["POST"])
def add_doc():
    text = request.form.get("text")
    if not text:
        return jsonify({"error": "No text provided"}), 400

    doc_ids = [c["doc_id"] for c in knowledge_base]
    new_doc_id = max(doc_ids) + 1 if doc_ids else 0

    chunks = chunk_text(text)
    for i, chunk in enumerate(chunks):
        knowledge_base.append({"doc_id": new_doc_id, "chunk_id": i, "text": chunk})

    save_kb()
    refresh_embeddings()
    return jsonify({"success": True})


@app.route("/edit_doc", methods=["POST"])
def edit_doc():
    doc_id = request.form.get("doc_id", type=int)
    text = request.form.get("text")
    if doc_id is None or not text:
        return jsonify({"error": "Invalid data"}), 400

    # Remove old chunks for this doc_id
    global knowledge_base
    knowledge_base = [c for c in knowledge_base if c["doc_id"] != doc_id]

    # Add new chunks
    chunks = chunk_text(text)
    for i, chunk in enumerate(chunks):
        knowledge_base.append({"doc_id": doc_id, "chunk_id": i, "text": chunk})

    save_kb()
    refresh_embeddings()
    return jsonify({"success": True})


@app.route("/delete_doc", methods=["POST"])
def delete_doc():
    doc_id = request.form.get("doc_id", type=int)
    if doc_id is None:
        return jsonify({"error": "No doc_id provided"}), 400

    global knowledge_base
    knowledge_base = [c for c in knowledge_base if c["doc_id"] != doc_id]

    save_kb()
    refresh_embeddings()
    return jsonify({"success": True})


if __name__ == "__main__":
    app.run(debug=True, port=5001)
