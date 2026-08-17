from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.runnables import RunnableParallel
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from backend.utils.file_handler import save_file
from backend.rag.document_splitter import document_splitter
from backend.rag.resume_vector_store import resume_vector_store
from backend.rag.resume_retriever import resume_retriever
from backend.rag.company_retriever import company_retriever
from backend.rag.template import system_template, query_template

import logging
import os


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)

load_dotenv()


app = FastAPI(
    title="AI Job/CV Research Assistant",
    description="RAG-based company and job research assistant powered by LangChain & ChromaDB",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


ALLOWED_EXTENSIONS = {".pdf"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

messages = []



@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "An unexpected server error occurred. Please try again.",
            "detail": str(exc)
        }
    )


def format_context(documents: list) -> str:
    if not documents:
        return "No relevant context found."
    return "\n\n".join(doc.page_content for doc in documents)


def validate_file(file: UploadFile) -> None:
    """Raise HTTPException if the uploaded file is not a valid PDF."""
    if file is None:
        raise HTTPException(
            status_code=400,
            detail="Resume file is required for the first message."
        )

    extension = os.path.splitext(file.filename or "")[-1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{extension}'. Only PDF files are accepted."
        )

    if file.filename == "" or file.filename is None:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file has no filename."
        )


def validate_query(query: str) -> None:
    """Raise HTTPException if the query is empty or too long."""
    if not query or not query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty."
        )
    if len(query) > 2000:
        raise HTTPException(
            status_code=400,
            detail="Query is too long. Maximum allowed length is 2000 characters."
        )



hf_token = os.getenv("HF_TOKEN")
if not hf_token:
    logger.warning("HF_TOKEN not found in environment variables. LLM calls will fail.")

try:
    llm = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        task="text-generation",
        temperature=0.2
    )
    model = ChatHuggingFace(llm=llm)
    logger.info("LLM initialized successfully.")
except Exception as e:
    logger.error(f"Failed to initialize LLM: {e}")
    model = None



@app.post("/api/chat")
async def chat(
    query: str = Form(...),
    file: UploadFile | None = File(None)
):
   
    validate_query(query)
    logger.info(f"Received query: {query!r}")


    if model is None:
        raise HTTPException(
            status_code=503,
            detail="LLM model is not available. Check your HF_TOKEN and server logs."
        )

    if not messages:
        validate_file(file)

        contents = await file.read()
        if len(contents) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File too large. Maximum allowed size is {MAX_FILE_SIZE_MB} MB."
            )

        try:
            file_path = await save_file(file=file, contents=contents)
        except Exception as e:
            logger.error(f"File save failed: {e}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Failed to save the uploaded file. Please try again."
            )

        try:
            loader = PyPDFLoader(file_path)
            documents = loader.load()
        except Exception as e:
            logger.error(f"PDF loading failed for {file_path}: {e}", exc_info=True)
            raise HTTPException(
                status_code=422,
                detail="Could not read the uploaded PDF. Make sure it is a valid, non-corrupted PDF file."
            )

        if not documents:
            raise HTTPException(
                status_code=422,
                detail="The uploaded PDF appears to be empty or could not be parsed."
            )

    
        try:
            chunks = document_splitter(documents)
            resume_vector_store.add_documents(chunks)
            logger.info(f"Resume indexed: {len(chunks)} chunks added to vector store.")
        except Exception as e:
            logger.error(f"Resume indexing failed: {e}", exc_info=True)
            raise HTTPException(
                status_code=500,
                detail="Failed to index the resume. Please try again."
            )

       
        system_prompt = system_template.format()
        messages.append(SystemMessage(content=system_prompt))


    try:
        context_pipeline = RunnableParallel(
            {
                "company_context": company_retriever | format_context,
                "resume_context": resume_retriever | format_context,
            }
        )
        retrieved_context = context_pipeline.invoke(query)
        logger.info("Context retrieved successfully from both retrievers.")
    except Exception as e:
        logger.error(f"Retrieval failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve relevant context. Please try again."
        )

    
    try:
        current_query = query_template.invoke(
            {
                "company_context": retrieved_context["company_context"],
                "resume_context": retrieved_context["resume_context"],
                "query": query
            }
        )

        messages.append(HumanMessage(content=current_query.text))

        result = model.invoke(messages)

        messages.append(AIMessage(content=result.content))
        logger.info("LLM response generated successfully.")
    except Exception as e:
      
        if messages and isinstance(messages[-1], HumanMessage):
            messages.pop()
        logger.error(f"LLM inference failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=502,
            detail="The AI model failed to generate a response. Please try again later."
        )

    return {
        "message": "Response generated successfully",
        "Ai_reply": result.content,
        "turn": len([m for m in messages if isinstance(m, HumanMessage)])
    }


@app.delete("/api/chat/reset")
async def reset_chat():
    """Clear the conversation history and resume vector store."""
    global messages
    messages = []
    try:
        resume_vector_store.reset_collection()
        logger.info("Chat session reset successfully.")
    except Exception as e:
        logger.warning(f"Could not reset resume vector store: {e}")
    return {"message": "Chat session reset successfully."}


@app.get("/")
def root():
    return {
        "message": "AI Job/CV Research Assistant API is running",
        "docs": "/docs",
        "version": "1.0.0"
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "llm_ready": model is not None,
        "conversation_turns": len([m for m in messages if isinstance(m, HumanMessage)])
    }
