import http.client
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import app as brainai


class OllamaHandler(BaseHTTPRequestHandler):
    status = 200
    response = {"message": {"role": "assistant", "content": "Hello there!"}}
    requests = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.requests.append((self.path, json.loads(body)))
        self.send_response(self.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(self.response).encode())

    def log_message(self, format, *args):
        pass


class OllamaChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), OllamaHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def setUp(self):
        self.client = brainai.app.test_client()
        self.tempdir = tempfile.TemporaryDirectory()
        self.old_state, self.old_file = brainai.state, brainai.STATE_FILE
        brainai.state = {"history": []}
        brainai.STATE_FILE = os.path.join(self.tempdir.name, "state.json")
        OllamaHandler.requests = []
        OllamaHandler.status = 200
        OllamaHandler.response = {"message": {"role": "assistant", "content": "Hello there!"}}
        original_connection = http.client.HTTPConnection
        self.connection_patch = patch.object(
            brainai.http.client, "HTTPConnection",
            side_effect=lambda host, port, timeout: original_connection(
                host, self.server.server_port, timeout=timeout
            ),
        )
        self.connection_patch.start()

    def tearDown(self):
        self.connection_patch.stop()
        brainai.state, brainai.STATE_FILE = self.old_state, self.old_file
        self.tempdir.cleanup()

    def chat(self, message):
        return self.client.post(
            "/api/chat", json={"message": message, "provider": "ollama"},
            headers={"X-BrainAI-Request": "1"},
        )

    def test_chat_sends_history_and_persists_successful_turns(self):
        self.assertEqual(self.chat("Hi").json, {"reply": "Hello there!"})
        self.assertEqual(self.chat("How are you?").status_code, 200)
        path, payload = OllamaHandler.requests[-1]
        self.assertEqual(path, "/api/chat")
        self.assertEqual(payload["model"], "llama3.2:3b")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["messages"], [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello there!"},
            {"role": "user", "content": "How are you?"},
        ])
        with open(brainai.STATE_FILE, encoding="utf-8") as file:
            self.assertEqual(len(json.load(file)["history"]), 4)

    def test_missing_model_and_invalid_response_do_not_save_turns(self):
        OllamaHandler.status = 404
        response = self.chat("Hello")
        self.assertEqual(response.status_code, 503)
        self.assertIn("ollama pull llama3.2:3b", response.json["error"])
        OllamaHandler.status = 200
        OllamaHandler.response = {"message": {"content": ""}}
        self.assertEqual(self.chat("Hello").status_code, 502)
        self.assertEqual(brainai.state["history"], [])
        self.assertFalse(os.path.exists(brainai.STATE_FILE))

    def test_unavailable_ollama_reports_error(self):
        with patch.object(brainai, "ollama_reply", side_effect=ConnectionRefusedError):
            response = self.chat("Hello")
        self.assertEqual(response.status_code, 503)
        self.assertIn("Start Ollama", response.json["error"])
        self.assertEqual(brainai.state["history"], [])


if __name__ == "__main__":
    unittest.main()
