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
    if settings.qdrant_api_key is None:
        logger.info("Using local Qdrant client")
    else:
        logger.info("Using cloud Qdrant client")
    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=api_key,
    )