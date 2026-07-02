"""FastAPI application for the SHL Assessment Recommender."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.models import ChatRequest, ChatResponse, HealthResponse
from app.catalog import Catalog
from app.embeddings import VectorStore
from app.agent import SHLAgent


# Global instances
catalog = Catalog()
vector_store = VectorStore()
agent: SHLAgent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize catalog and vector store on startup."""
    global agent

    print("Starting SHL Assessment Recommender...")

    # Load catalog
    catalog.load()

    # Build vector store
    vector_store.build(catalog)

    # Initialize agent
    agent = SHLAgent(catalog, vector_store)

    print("SHL Assessment Recommender is ready!")
    yield
    print("Shutting down SHL Assessment Recommender...")


app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational agent for recommending SHL assessments",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a chat message and return the agent's response."""
    if agent is None:
        raise HTTPException(
            status_code=503,
            detail="Service is still initializing. Please try again in a moment.",
        )

    try:
        response = await agent.chat(request.messages)
        return response
    except Exception as e:
        print(f"Error processing chat: {e}")
        import traceback
        traceback.print_exc()
        # Return a graceful error response that still matches the schema
        return ChatResponse(
            reply="I apologize, but I encountered an error processing your request. Could you please try rephrasing?",
            recommendations=[],
            end_of_conversation=False,
        )


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=True)
