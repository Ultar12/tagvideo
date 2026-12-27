import importlib
import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


class OllamaProxyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.env_patch = patch.dict(os.environ, {
            "VIDEO_ENGINE_TOKEN": "test-token",
            "VIDEO_JOBS_DIR": cls.temp_dir.name,
            "OLLAMA_URL": "http://ollama-host:11434",
        })
        cls.env_patch.start()
        sys.modules.pop("api_server", None)
        cls.api = importlib.import_module("api_server")
        cls.client = cls.api.app.test_client()

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("api_server", None)
        cls.env_patch.stop()
        cls.temp_dir.cleanup()

    def test_requires_video_engine_bearer_token(self):
        response = self.client.post("/v1/ollama/api/chat", json={"model": "gemma4:e4b", "messages": []})
        self.assertEqual(response.status_code, 401)

    def test_forwards_chat_to_local_ollama(self):
        upstream = Mock(status_code=200, content=b'{"message":{"content":"Hello"}}', headers={"Content-Type": "application/json"})
        payload = {"model": "gemma4:e4b", "stream": False, "messages": [{"role": "user", "content": "Hello"}]}
        with patch.object(self.api.requests, "post", return_value=upstream) as post:
            response = self.client.post(
                "/v1/ollama/api/chat",
                json=payload,
                headers={"Authorization": "Bearer test-token"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["message"]["content"], "Hello")
        post.assert_called_once_with(
            "http://ollama-host:11434/api/chat",
            json=payload,
            timeout=900,
        )

    def test_accepts_raw_json_without_content_type_header(self):
        upstream = Mock(status_code=200, content=b'{"message":{"content":"Hello"}}', headers={"Content-Type": "application/json"})
        raw_payload = b'{"model":"gemma4:e4b","stream":false,"messages":[{"role":"user","content":"Hello"}]}'
        with patch.object(self.api.requests, "post", return_value=upstream) as post:
            response = self.client.post(
                "/v1/ollama/api/chat",
                data=raw_payload,
                headers={"Authorization": "Bearer test-token"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(post.call_args.kwargs["json"]["model"], "gemma4:e4b")


if __name__ == "__main__":
    unittest.main()
