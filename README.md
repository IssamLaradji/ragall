# RAG Knowledge Base Explorer

A minimal Flask-based Retrieval-Augmented Generation (RAG) application that allows you to manage a knowledge base and visualize semantic relationships between documents and queries.

### Key Features
- **Semantic Search & RAG**: Query your knowledge base to retrieve the most relevant chunks and generate LLM-powered responses via OpenRouter.
- **Interactive Visualization**: Explore the semantic space of your data through a real-time t-SNE plot that maps documents and queries.
- **Dynamic KB Management**: Add, edit, and delete documents directly from the sidebar with automatic re-chunking and re-embedding.

### Quick Start
1. **Install dependencies**: `pip install flask sentence-transformers scikit-learn plotly numpy pandas requests`
2. **Set API Key**: `export OPENROUTER_API_KEY='your_api_key'`
3. **Run**: `python app.py`
4. **Access**: Open `http://127.0.0.1:5001` in your browser.
