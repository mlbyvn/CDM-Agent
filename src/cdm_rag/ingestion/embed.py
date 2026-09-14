import logging
import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
import tiktoken

from cdm_rag.data_models.chunks import Chunk

logger = logging.getLogger(__name__)

class OpenAIEmbeddingsModel:
    """
    Initializes OpenAI embedding client and provides access to it
    """
    def __init__(
            self,
            model_name: str,
    ):
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required")
        self.model_name = model_name
        self.client = OpenAIEmbeddings(
            model=model_name,
            openai_api_key=api_key,
        )
        logger.info(f"OpenAI embedding model initialized: {model_name}")

    async def embed_chunks(
            self,
            chunks: list[Chunk],
    ) -> list[list[float]]:
        """
        Embeds the natural language description of a chunk

        :param chunks: List of chunks to embed
        :return: Embedded vectors for each chunk
        """
        texts = [chunk.content for chunk in chunks]
        return await self.client.aembed_documents(texts)

    async def embed_query(
            self,
            query: str,
    ) -> list[float]:
        """
        Embeds a query

        :param query: User query to embed
        :return: Embedded query vector
        """
        return await self.client.aembed_query(query)

    def count_tokens(
            self,
            chunks: list[Chunk],
    ) -> int:
        """
        Count embedding input tokens

        :param chunks: List of chunks whose content will be embedded
        :return: Total number of embedding input tokens
        """
        try:
            encoding = tiktoken.encoding_for_model(self.model_name)
        except KeyError:
            logger.warning(
                "No tiktoken encoding registered for %s; "
                "using cl100k_base",
                self.model_name,
            )
            encoding = tiktoken.get_encoding("cl100k_base")

        token_count = 0
        for chunk in chunks:
            content = chunk.content
            if self.model_name.endswith("001"):
                content = content.replace("\n", " ")
            token_count += len(encoding.encode_ordinary(content))

        return token_count
