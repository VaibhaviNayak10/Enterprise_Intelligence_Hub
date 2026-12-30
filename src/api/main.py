
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from src.agents.graph import build_graph

from src.api.routes.auth import router as auth_router
from src.api.routes.chat import router as chat_router
from src.api.routes.admin import router as admin_router

from src.api.services.chat_service import (
    initialize_conversation_database
)


# --------------------------------------------------
# Logging
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_PATH = (
    PROJECT_ROOT / "data" / "agent_checkpoints.sqlite"
)


# --------------------------------------------------
# Application Lifecycle
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize shared application resources during startup
    and release them during shutdown.
    """

    logger.info("Starting Enterprise Intelligence Hub API...")

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Initialize conversation metadata database.
    initialize_conversation_database()

    logger.info("Conversation database initialized.")

    # Initialize LangGraph checkpointer.
    async with AsyncSqliteSaver.from_conn_string(
        str(DATABASE_PATH)
    ) as checkpointer:

        await checkpointer.setup()

        logger.info("LangGraph checkpoint database initialized.")

        graph = build_graph(checkpointer)

        app.state.checkpointer = checkpointer
        app.state.graph = graph

        logger.info("LangGraph application compiled successfully.")

        try:
            yield

        finally:
            app.state.graph = None
            app.state.checkpointer = None

            logger.info(
                "Enterprise Intelligence Hub API shutting down."
            )


# --------------------------------------------------
# FastAPI Application
# --------------------------------------------------

app = FastAPI(
    title="Enterprise Intelligence Hub API",
    description=(
        "REST API for the Enterprise Intelligence Hub, "
        "powered by LangGraph, RAG and MCP."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# --------------------------------------------------
# Register API Routers
# --------------------------------------------------

app.include_router(
    auth_router,
    prefix="/api/v1"
)

app.include_router(
    chat_router,
    prefix="/api/v1"
)

app.include_router(
    admin_router,
    prefix="/api/v1"
)


# --------------------------------------------------
# Health Check
# --------------------------------------------------

@app.get("/health")
async def health_check():
    """Check API and LangGraph application readiness."""

    graph_ready = getattr(
        app.state,
        "graph",
        None
    ) is not None

    return {
        "status": "ok",
        "service": "Enterprise Intelligence Hub API",
        "graph_ready": graph_ready
    }
