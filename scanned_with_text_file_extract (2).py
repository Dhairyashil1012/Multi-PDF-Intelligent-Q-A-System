import fitz  # PyMuPDF
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain_community.document_loaders import PyMuPDFLoader
import fitz  # PyMuPDF
from openai import OpenAI
import io
import base64
from langchain_community.embeddings import HuggingFaceEmbeddings
 
load_dotenv()
 
openai_api_key = os.getenv("OPENAI_API_KEY")
embeddings=os.getenv("embeddings")
 
 
 
def text_extract(pdf_path):
    # Load the PDF
    loader = PyMuPDFLoader(pdf_path)
 
    # Extract text as Documents
    documents = loader.load()
    # print("document:",documents)
    # # Optional: Show extracted content
    text=""
    for i, doc in enumerate(documents):
        # print(f"\n--- Page {i+1} ---\n")
        text += doc.page_content
    return text
 
 
 
 
MAX_BATCH_SIZE = 30
 
 
 
def extract_text_with_mask_from_pdf_pymupdf(pdf_path: str, api_key: str, model: str = "gpt-4o", dpi: int = 200, batch_size: int = MAX_BATCH_SIZE) -> str:
    from openai import OpenAI
    import fitz
    import base64
 
    client = OpenAI(api_key=api_key)
    doc = fitz.open(pdf_path)
 
    results = []
    batch = []
 
    def process_batch(batch_b64, batch_start_page):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    f"Extract all visible text and markdown tables from these document images (Pages {batch_start_page + 1} to {batch_start_page + len(batch_b64)}). "
                                    "If anything is missing, blurred or illegible, replace it with most similar text or possible context."
                                ),
                            },
                            *[
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64_img}"}
                                }
                                for b64_img in batch_b64
                            ],
                        ],
                    }
                ],
            )
            text_out = response.choices[0].message.content.strip()
            return [f"--- Pages {batch_start_page + 1}-{batch_start_page + len(batch_b64)} ---\n{text_out}"]
 
        except Exception as e:
            return [f"Error processing batch starting from page {batch_start_page + 1}: {e}"]
 
    # Iterate through pages
    for i, page in enumerate(doc):
        pix = page.get_pixmap(dpi=dpi)
        img_data = pix.tobytes("png")
        base64_img = base64.b64encode(img_data).decode("utf-8")
 
        batch.append(base64_img)
 
        if len(batch) == batch_size:
            results.extend(process_batch(batch, i - len(batch) + 1))
            batch = []
 
    # Remaining pages
    if batch:
        results.extend(process_batch(batch, len(doc) - len(batch)))
 
    doc.close()
    return "\n\n".join(results)
 
 
 
# ---------- STEP 2: Check PDF Type ----------
def check_pdf_type(pdf_path):
    try:
        doc = fitz.open(pdf_path)
        has_text = False
        has_image = False
 
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            if text.strip():
                has_text = True
 
            img_list = page.get_images(full=True)
            if img_list:
                has_image = True
                break
 
        if has_image:
            print("its scanned pdf.................... ")
            text=extract_text_with_mask_from_pdf_pymupdf(pdf_path,openai_api_key)
            print("Scanned pdf text:",text)
            return text
        elif has_text:
            print("it's text pdf.......................")
            text = text_extract(pdf_path)
            print("text:",text)
            return text
        else:
            return "Empty PDF (no text or images)"
 
    except Exception as e:
        return f"Error reading PDF: {e}"
 
 
 
 
 
def build_vector_db(text, persist_path="chroma_db"):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = splitter.create_documents([text])
    embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-mpnet-base-v2")
    vectordb = Chroma.from_documents(documents=docs, embedding=embeddings, persist_directory=persist_path)
    vectordb.persist()
    return vectordb
 
# ---------- STEP 4: Ask Questions ----------
def ask_questions(vectordb, question):
    llm = ChatOpenAI(model="gpt-4o", temperature=0.5)  # Still using GPT for answering
    retriever = vectordb.as_retriever()
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    return qa.run(question)
 
def get_pdfs_from_folder(folder_path):
    pdf_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.lower().endswith('.pdf')]
    return pdf_files
 
 
 
def process_multiple_pdfs(pdf_paths):
    results = {}
 
    for pdf_path in pdf_paths:
        if not pdf_path.lower().endswith('.pdf'):
            print(f"Skipping non-PDF file: {pdf_path}")
            continue
 
        print(f"\nProcessing: {pdf_path}")
        result = check_pdf_type(pdf_path)
        results[pdf_path] = result
 
    return results
 
 
# ---------- MAIN ----------
if __name__ == "__main__":
    pdf_path = r"D:\Sagar_testing\data_pdf"
 
    # Step 1: Get list of PDF files in the folder
    pdf_list = get_pdfs_from_folder(pdf_path)
 
    # Step 2: Extract text from all PDFs
    result = process_multiple_pdfs(pdf_list)
 
    # Step 3: Combine all extracted text
    all_text = []
    for pdf_file, extracted_text in result.items():
        if isinstance(extracted_text, str) and extracted_text.strip():
            print(f"✅ Text extracted from {pdf_file}")
            all_text.append(extracted_text)
        else:
            print(f"❌ Failed to extract text from {pdf_file}")
 
    # ⬇️ Only do this once after all PDFs are processed
    if all_text:
        combined_text = "\n\n".join(all_text)
        print("📦 Building vector database for all extracted PDFs...")
 
        try:
            vectordb = build_vector_db(combined_text, persist_path="chroma_db")
            print("✅ Vector DB built successfully.")
        except Exception as e:
            print(f"❌ Error building vector DB: {e}")
            exit(1)
        print("📢 Reached question loop")  # <- DEBUG PRINT
 
        while True:
            try:
                question = input("\nAsk a question about the PDFs (or type 'exit'): ").strip()
                print(f"[Debug] You typed: {question}")
                if question.lower() == "exit":
                    print("👋 Exiting.")
                    break
 
                answer = ask_questions(vectordb, question)
                print(f"🤖 Answer: {answer}")
 
            except Exception as e:
                print(f"⚠️ Error answering question: {e}")
 