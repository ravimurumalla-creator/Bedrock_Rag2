# main.py
from bedrock_client import chat, embed_texts
from rag_pipeline import extract_pdf_text, chunk_text, RagIndex


def build_index(
    pdf_path: str,
    index_path: str = "index.faiss",
    meta_path: str = "meta.pkl",
):
    pages = extract_pdf_text(pdf_path)
    print(f"Extracted {len(pages)} pages")

    chunks = chunk_text(pages)
    print(f"Created {len(chunks)} chunks")

    # Get embedding dimension from first chunk
    dim = embed_texts([chunks[0]["text"]]).shape[1]
    rag_index = RagIndex(dim)
    rag_index.add_chunks(chunks)
    rag_index.save(index_path, meta_path)
    print(f"Indexed and saved to {index_path}, {meta_path}")


def answer_question(
    question: str,
    index_path: str = "index.faiss",
    meta_path: str = "meta.pkl",
) -> str:
    rag_index = RagIndex.load(index_path, meta_path)
    retrieved = rag_index.search(question, k=4)

    context = "\n\n".join(
        [f"[Page {r['page']}]\n{r['text']}" for r in retrieved]
    )

    system_prompt = (
        "You are a helpful assistant answering questions based only on the provided PDF context. "
        "If the answer is not in the context, say you don't know."
    )

    user_message = f"Context:\n{context}\n\nQuestion:\n{question}"

    answer = chat(system_prompt, user_message)
    return answer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("pdf_path", help="Path to PDF to index")
    args = parser.parse_args()

    build_index(args.pdf_path)

    while True:
        q = input("\nAsk a question (or 'exit'): ")
        if q.lower() == "exit":
            break
        ans = answer_question(q)
        print("\nAnswer:", ans)
        