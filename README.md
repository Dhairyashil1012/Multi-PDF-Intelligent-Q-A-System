# 📘 Multi-PDF Intelligent Q&A System (DocuMind AI)

An **AI-powered multi-PDF Question Answering system** built with **LangChain, HuggingFace embeddings, ChromaDB, PyMuPDF, and GPT models**.  
It can handle **both text-based PDFs and scanned PDFs**, extract their content, store them in a vector database, and let you **ask natural language questions** with accurate answers.

---

## 🚀 Features
- 📂 Process **multiple PDFs** at once.  
- 🔎 Handle **scanned PDFs** using GPT-4o vision (OCR-like extraction).  
- ✂️ Automatic **chunking and embeddings** for retrieval.  
- 💾 **Local persistent vector DB** with ChromaDB.  
- 🤖 Ask **questions in natural language** about your PDFs.  
- 🌍 **Multilingual support** with HuggingFace `paraphrase-multilingual-mpnet-base-v2`.  
- 🖥️ Extensible to **Streamlit/Gradio UI** in future.

---

## 🛠️ Tech Stack
- **Python 3.9+**  
- [LangChain](https://python.langchain.com/)  
- [PyMuPDF (fitz)](https://pymupdf.readthedocs.io/)  
- [ChromaDB](https://www.trychroma.com/)  
- [HuggingFace Embeddings](https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2)  
- [OpenAI GPT Models](https://platform.openai.com/)  

---

## 📂 Project Structure
```
├── main.py              # Main script (PDF extraction + QA loop)
├── requirements.txt     # Python dependencies
├── README.md            # Documentation
```

---

## ⚙️ Installation & Setup

1. **Clone or download this repository.**

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add your API key in a `.env` file:**
   ```env
   OPENAI_API_KEY=your_api_key_here
   ```

4. **Place your PDFs inside the folder** (default in code is `D:\Sagar_testing\data_pdf`).  
   You can change the path in `main.py`.

---

## ▶️ Usage

Run the main script:

```bash
python main.py
```

You will see:

```
📦 Building vector database for all extracted PDFs...
✅ Vector DB built successfully.
📢 Reached question loop
```

Now you can ask questions:

```
Ask a question about the PDFs (or type 'exit'): What is mentioned in page 2?
🤖 Answer: ...
```

Type `exit` to quit.

---

## 📝 Example Use Cases
- 📚 Research papers summarization  
- ⚖️ Multi-document **legal/finance Q&A**  
- 🧾 Extracting knowledge from **scanned invoices**  
- 🏥 Medical/academic book-based **Q&A chatbot**  

---

## 🔮 Future Improvements
- Add **Streamlit/Gradio UI** for user-friendly interaction.  
- Support **drag-and-drop PDF upload**.  
- Implement **hybrid retrieval (BM25 + dense)**.  
- Add **voice-based Q&A**.  

---

## 👨‍💻 Author
**Dhairyashil Narute**  
- [LinkedIn](https://www.linkedin.com/in/dhairyashil-kishorkumar-narute-6b517b22b)  
- [GitHub](https://github.com/Dhairyashil1012)  
