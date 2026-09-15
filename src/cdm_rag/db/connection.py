from qdrant_client import AsyncQdrantClient
import logging
from ..config import Settings

logger = logging.getLogger(__name__)

def create_qdrant_client(settings: Settings) -> AsyncQdrantClient:
    """
    Create a local or cloud Qdrant client from validated settings

    :param settings: Settings from the config file
    :return: AsyncQdrantClient
    """
    secret = settings.qdrant_api_key
    api_key = secret.get_secret_value().strip() if secret is not None else None
    if api_key:
        logger.info("Using cloud Qdrant client")
    else:
        logger.info("Using local Qdrant client")
    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=api_key or None,
        timeout=settings.qdrant_timeout,
    )
