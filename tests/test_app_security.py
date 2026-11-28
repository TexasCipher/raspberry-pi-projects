import io
import os
import runpy
import sys
import tempfile
import types
import unittest
import wave
from unittest.mock import patch

import app as brainai


class LocalServerTests(unittest.TestCase):
    def setUp(self):
        self.client = brainai.app.test_client()
        self.tempdir = tempfile.TemporaryDirectory()
        self.old_state = brainai.state
        self.old_state_file = brainai.STATE_FILE
        brainai.state = {"history": []}
        brainai.STATE_FILE = os.path.join(self.tempdir.name, "state.json")
        self.headers = {"X-BrainAI-Request": "1"}

    def tearDown(self):
        brainai.state = self.old_state
        brainai.STATE_FILE = self.old_state_file
        self.tempdir.cleanup()

    def test_local_chat_and_security_headers(self):
        response = self.client.post(
            "/api/chat", json={"message": "Hello", "dry_run": True},
            headers={**self.headers, "Origin": "http://localhost"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("[DRY RUN]", response.json["reply"])
        self.assertEqual(response.headers["X-Frame-Options"], "DENY")
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertTrue(os.path.exists(brainai.STATE_FILE))

    def test_remote_peer_and_untrusted_hosts_are_rejected(self):
        self.assertEqual(self.client.get("/", environ_overrides={"REMOTE_ADDR": "192.0.2.1"}).status_code, 403)
        self.assertEqual(self.client.get("/", headers={"Host": "attacker.example"}).status_code, 403)
        self.assertEqual(self.client.get("/", headers={"Host": "localhost.attacker.example"}).status_code, 403)
        self.assertEqual(self.client.get("/", headers={"Host": "127.0.0.1:5000"}).status_code, 200)

    def test_development_server_starts_with_safe_defaults(self):
        with patch("flask.Flask.run") as run:
            runpy.run_path(brainai.__file__, run_name="__main__")
        run.assert_called_once_with(host="127.0.0.1", port=5000, debug=False, use_reloader=False)

    def test_cross_origin_and_missing_header_are_rejected(self):
        for headers in ({}, {"Origin": "http://attacker.example", **self.headers},
                        {"Origin": "null", **self.headers}):
            with self.subTest(headers=headers):
                response = self.client.post("/api/chat", json={"message": "Hello"}, headers=headers)
                self.assertEqual(response.status_code, 403)
        self.assertEqual(brainai.state["history"], [])

    def test_invalid_json_and_oversized_requests(self):
        response = self.client.post("/api/chat", json=["not an object"], headers=self.headers)
        self.assertEqual(response.status_code, 400)
        response = self.client.post("/api/chat", data=b"x" * (10 * 1024 * 1024 + 1),
                                    content_type="application/json", headers=self.headers)
        self.assertEqual(response.status_code, 413)

    def test_transcription_rejects_bad_audio(self):
        with patch.object(brainai.os.path, "exists", return_value=True):
            response = self.client.post("/api/transcribe", data=b"not a wav", headers=self.headers)
            self.assertEqual(response.status_code, 400)
            audio = io.BytesIO()
            with wave.open(audio, "wb") as wav:
                wav.setnchannels(2)
                wav.setsampwidth(2)
                wav.setframerate(16000)
                wav.writeframes(b"\x00" * 4)
            response = self.client.post("/api/transcribe", data=audio.getvalue(), headers=self.headers)
            self.assertEqual(response.status_code, 400)

    def test_valid_audio_transcription(self):
        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00" * 4)
        recognizer = types.SimpleNamespace(
            AcceptWaveform=lambda data: False,
            FinalResult=lambda: '{"text": "hello"}',
        )
        vosk = types.SimpleNamespace(
            Model=lambda path: object(),
            KaldiRecognizer=lambda model, rate: recognizer,
        )
        with patch.object(brainai.os.path, "exists", return_value=True), \
                patch.dict(sys.modules, {"vosk": vosk}):
            response = self.client.post("/api/transcribe", data=audio.getvalue(), headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["text"], "hello")


if __name__ == "__main__":
    unittest.main()
