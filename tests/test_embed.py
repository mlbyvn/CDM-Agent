import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cdm_rag.ingestion.embed import OpenAIEmbeddingsModel


class OpenAIEmbeddingsModelTests(unittest.TestCase):
    def test_count_tokens_uses_embedding_model_encoding(self) -> None:
        model = OpenAIEmbeddingsModel.__new__(OpenAIEmbeddingsModel)
        model.model_name = "text-embedding-3-large"
        encoding = Mock()
        encoding.encode_ordinary.side_effect = (
            lambda text: list(range(len(text.split())))
        )
        chunks = [
            SimpleNamespace(content="one two"),
            SimpleNamespace(content="three four five"),
        ]

        with patch(
            "cdm_rag.ingestion.embed.tiktoken.encoding_for_model",
            return_value=encoding,
        ) as encoding_for_model:
            token_count = model.count_tokens(chunks)

        self.assertEqual(5, token_count)
        encoding_for_model.assert_called_once_with(
            "text-embedding-3-large"
        )


if __name__ == "__main__":
    unittest.main()
