from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from scimmr.inference.core.compression import OpenAICompatiblePageTextCompressor, default_page_text_compressor


class PageCompressionConfigTests(unittest.TestCase):
    def test_default_page_text_compressor_uses_openai_api_key(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OPENAI_BASE_URL": "https://example.com/v1",
                "OPENAI_API_KEY": "openai-key",
                "COMPRESS_MODEL": "compress-model",
            },
            clear=False,
        ):
            compressor = default_page_text_compressor()

        self.assertIsInstance(compressor, OpenAICompatiblePageTextCompressor)
        assert compressor is not None
        self.assertEqual(compressor.api_key, "openai-key")


if __name__ == "__main__":
    unittest.main()
