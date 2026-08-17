from backend.rag.resume_vector_store import resume_vector_store


resume_retriever = resume_vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 6,
        "fetch_k": 20,
        "lambda_mult": 0.5
    }
)