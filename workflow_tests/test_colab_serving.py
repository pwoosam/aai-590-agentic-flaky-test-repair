import ast
import asyncio
import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from urllib.error import HTTPError

from src.workflow.__main__ import live_setup, verify_live_models
from src.workflow.providers import ProviderFailure, Qwen

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "serve_3B_colab.ipynb"
TOKEN = "loopback-test-only"
DIGEST = "b" * 64


class ColabServing(unittest.TestCase):
    def setUp(self):
        cells = {
            cell["id"]: "".join(cell["source"])
            for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
        }
        self.ns = {}
        self.cells = cells
        for cell_id in ("model-profile", "api", "tunnel"):
            exec(compile(cells[cell_id], f"{NOTEBOOK}:{cell_id}", "exec"), self.ns)
        self.requests = []
        self.endpoint = self.start_server(self.infer)
        self.origin = self.endpoint.removesuffix("/v1/chat/completions")

    def start_server(self, infer):
        server = self.ns["build_server"](infer, TOKEN, DIGEST)
        worker = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}
        )
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}/v1/chat/completions"

    def infer(self, adapted, messages, limit):
        self.requests.append((adapted, messages, limit))
        return ("adapted" if adapted else "base"), 5, 1, "stop"

    def api(self, **fields):
        return self.ns["api_json"](
            self.endpoint,
            TOKEN,
            {
                "model": self.ns["BASE_MODEL_ID"],
                "messages": self.ns["READY_MESSAGES"],
                **fields,
            },
        )

    def test_notebook_smoke_and_workflow_client(self):
        self.ns["check_api"](self.origin, TOKEN, DIGEST)
        live = {
            "QWEN_ENDPOINT": self.endpoint,
            "QWEN_BASE_MODEL": self.ns["BASE_MODEL_ID"],
            "QWEN_ADAPTED_MODEL": self.ns["ADAPTED_MODEL_ID"],
            "QWEN_ADAPTER_SHA256": DIGEST,
        }
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / ".env").write_text(
                "\n".join(f"{key}='{value}'" for key, value in live.items())
                + f"\nQWEN_API_KEY='{TOKEN}'\n",
                encoding="utf-8",
            )
            with patch("src.workflow.__main__.ROOT", root), patch.dict(
                os.environ, clear=True
            ):
                asyncio.run(verify_live_models(live_setup()))
        with patch.dict(os.environ, {"QWEN_API_KEY": TOKEN}):
            provider = Qwen(
                self.endpoint, self.ns["ADAPTED_MODEL_ID"], adapter_sha256=DIGEST
            )
            text = asyncio.run(provider.propose(self.ns["READY_MESSAGES"]))
            self.assertEqual(text, "adapted")
            mismatched = Qwen(self.endpoint, self.ns["ADAPTED_MODEL_ID"], "a" * 64)
            with self.assertRaisesRegex(ProviderFailure, "response_mismatch"):
                asyncio.run(mismatched.propose(self.ns["READY_MESSAGES"]))
        self.assertEqual(
            [r[0] for r in self.requests], [False, True] * 2 + [True, True]
        )
        self.assertEqual([r[2] for r in self.requests], [16] * 4 + [2048, 2048])

    def test_openai_response_shape(self):
        reply = self.api(max_completion_tokens=16, stream=False)
        self.assertEqual(reply["object"], "chat.completion")
        self.assertTrue(reply["id"].startswith("chatcmpl-"))
        self.assertEqual(
            reply["choices"],
            [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "base"},
                    "finish_reason": "stop",
                }
            ],
        )
        self.assertEqual(reply["usage"]["total_tokens"], 6)
        self.assertIsNone(reply["reproflake_model"]["adapter_sha256"])

    def test_authentication_and_request_errors_do_not_call_gpu(self):
        for path, body in (("/v1/models", None), ("/v1/chat/completions", {})):
            with self.subTest(path=path):
                with self.assertRaises(HTTPError) as response:
                    self.ns["api_json"](self.origin + path, "incorrect", body)
                self.assertEqual(response.exception.code, 401)
                response.exception.close()
        for fields, status in (
            ({"model": "not-served"}, 404),
            ({"temperature": 0.1}, 400),
            ({"stream": True}, 400),
            ({"messages": None}, 400),
            ({"max_tokens": 2049}, 400),
            ({"max_tokens": True}, 400),
            ({"max_tokens": 1, "max_completion_tokens": 1}, 400),
        ):
            with self.subTest(fields=tuple(fields)):
                with self.assertRaises(HTTPError) as response:
                    self.api(**fields)
                self.assertEqual(response.exception.code, status)
                with response.exception as body:
                    self.assertIn("error", json.load(body))
        self.assertEqual(self.requests, [])

    def test_oversized_content_length_is_rejected_before_body_is_sent(self):
        connection = http.client.HTTPConnection(
            self.origin.removeprefix("http://"), timeout=2
        )
        self.addCleanup(connection.close)
        connection.putrequest("POST", "/v1/chat/completions")
        connection.putheader("Authorization", "Bearer " + TOKEN)
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Content-Length", str(self.ns["MAX_BODY_BYTES"] + 1))
        connection.endheaders()
        with connection.getresponse() as response:
            self.assertEqual(response.status, 413)
            self.assertIn("error", json.load(response))
        self.assertEqual(self.requests, [])

    def test_full_context_and_output_reservation(self):
        self.assertEqual(self.ns["CONTEXT_LIMIT"], 32_768)
        self.assertEqual(self.ns["MAX_NEW_TOKENS"], 2_048)
        check = self.ns["check_context_budget"]
        check(30_720, 2_048)
        with self.assertRaisesRegex(self.ns["RequestError"], "32768") as response:
            check(30_721, 2_048)
        self.assertEqual(response.exception.status, 400)

    def test_long_request_can_reach_inference_past_the_old_transport_limit(self):
        messages = [{"role": "user", "content": "class Example {}\n" * 5_000}]
        self.assertGreater(len(json.dumps(messages)), 64 * 1024)
        self.api(messages=messages)
        self.assertEqual(self.requests, [(False, messages, 2_048)])

    def test_accepts_chunked_json_from_http_transport(self):
        payload = json.dumps(
            {
                "model": self.ns["ADAPTED_MODEL_ID"],
                "messages": self.ns["READY_MESSAGES"],
                "max_tokens": 1,
            }
        ).encode()
        connection = http.client.HTTPConnection(
            self.origin.removeprefix("http://"), timeout=2
        )
        self.addCleanup(connection.close)
        connection.request(
            "POST",
            "/v1/chat/completions",
            body=[payload[:30], payload[30:]],
            headers={
                "Authorization": f"Bearer {TOKEN}",
                "Content-Type": "application/json",
            },
            encode_chunked=True,
        )
        with connection.getresponse() as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(
                json.load(response)["reproflake_model"]["adapter_sha256"], DIGEST
            )

    def test_busy_rejects_without_switching_adapter(self):
        with self.ns["INFERENCE_LOCK"]:
            with self.assertRaises(HTTPError) as response:
                self.api(model=self.ns["ADAPTED_MODEL_ID"])
            self.assertEqual(response.exception.code, 429)
            response.exception.close()
        self.assertEqual(self.requests, [])
        self.assertEqual(self.api()["model"], self.ns["BASE_MODEL_ID"])

    def test_adapter_digest_is_of_the_staged_weights(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            source = root / "train" / "adapter"
            source.mkdir(parents=True)
            staged = root / "staged"
            staged.mkdir()
            config = {
                "dry_run": False,
                "config": {
                    "model_id": self.ns["BASE"],
                    "revision": self.ns["REVISION"],
                    "precision": "fp16",
                },
                "quantization": {
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_use_double_quant": True,
                    "bnb_4bit_compute_dtype": "fp16",
                    "llm_int8_skip_modules": None,
                },
            }
            metadata = source.parent / "run_config.json"
            metadata.write_text(json.dumps(config), encoding="utf-8")
            (source / "adapter_config.json").write_text(
                '{"peft_type": "LORA"}', encoding="utf-8"
            )
            (source / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            source_weights = source / "adapter_model.safetensors"
            source_weights.write_bytes(b"synthetic adapter")
            digest = self.ns["stage_adapter"](source, staged)
            source_weights.write_bytes(b"changed")
            self.assertEqual(
                digest, self.ns["file_sha256"](staged / source_weights.name)
            )
            self.assertNotEqual(digest, self.ns["file_sha256"](source_weights))
            config["dry_run"] = True
            metadata.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-dry-run"):
                self.ns["stage_adapter"](source, staged)

    def test_public_readiness_checks_the_bearer_challenge_without_credentials(self):
        self.ns["check_public_route"](self.origin)
        route = Mock(return_value={})
        with patch.dict(self.ns, {"api_json": route}):
            with self.assertRaisesRegex(RuntimeError, "unauthenticated request"):
                self.ns["check_public_route"]("https://example.ngrok-free.dev")
        route.assert_called_once_with("https://example.ngrok-free.dev/v1/models")

    def test_ngrok_opens_https_and_closes_if_the_probe_fails(self):
        public = "https://example.ngrok-free.dev"
        listener = SimpleNamespace(url=Mock(return_value=public), close=AsyncMock())
        forward = AsyncMock(return_value=listener)
        probe = Mock()
        with patch.dict(self.ns, {"check_public_route": probe}):
            opened = asyncio.run(self.ns["open_ngrok"](forward, self.origin, TOKEN))
            self.assertEqual(opened, (listener, public))
            forward.assert_awaited_once_with(
                self.origin, authtoken=TOKEN, schemes=["HTTPS"]
            )
            probe.assert_called_once_with(public)
            probe.side_effect = RuntimeError("Probe failed")
            with self.assertRaisesRegex(RuntimeError, "Probe failed"):
                asyncio.run(self.ns["open_ngrok"](forward, self.origin, TOKEN))
            listener.close.assert_awaited_once()

            listener.url.return_value = public + "/wrong"
            probe.reset_mock()
            with self.assertRaisesRegex(RuntimeError, "valid HTTPS origin"):
                asyncio.run(self.ns["open_ngrok"](forward, self.origin, TOKEN))
            probe.assert_not_called()
            self.assertEqual(listener.close.await_count, 2)

    def test_ngrok_secret_and_startup_errors_do_not_display_credentials(self):
        class NoSecret(Exception):
            pass

        userdata = SimpleNamespace(
            SecretNotFoundError=NoSecret,
            NotebookAccessError=NoSecret,
            get=Mock(side_effect=NoSecret),
        )
        with self.assertRaisesRegex(RuntimeError, "Colab Secrets"):
            self.ns["read_ngrok_token"](userdata)
        userdata.get.assert_called_once_with("NGROK_AUTHTOKEN")
        forward = AsyncMock(side_effect=ValueError(f"ERR_NGROK_105 {TOKEN}"))
        with self.assertRaisesRegex(RuntimeError, "ERR_NGROK_105") as caught:
            asyncio.run(self.ns["open_ngrok"](forward, self.origin, TOKEN))
        self.assertNotIn(TOKEN, str(caught.exception))

    def exec_async_cell(self, name, source=None):
        code = compile(
            self.cells[name] if source is None else source,
            name,
            "exec",
            flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
        )
        asyncio.run(eval(code, self.ns))

    def test_notebook_start_connection_and_cleanup(self):
        self.ns.update(generate=self.infer, adapter_digest=DIGEST)
        output = StringIO()

        def cleanup_notebook():
            with redirect_stdout(output):
                self.exec_async_cell("cleanup")

        self.addCleanup(cleanup_notebook)
        with redirect_stdout(output):
            exec(self.cells["start-api"], self.ns)
            tunnel_cell = self.cells["start-tunnel"].replace(
                "OPEN_PUBLIC_TUNNEL = True", "OPEN_PUBLIC_TUNNEL = False"
            )
            self.exec_async_cell("start-tunnel", tunnel_cell)
            exec(self.cells["connection-url"], self.ns)
            self.assertTrue(self.ns["QWEN_ENDPOINT"].startswith("http://127.0.0.1:"))
            self.assertIn(
                f"export QWEN_ENDPOINT='{self.ns['QWEN_ENDPOINT']}'", output.getvalue()
            )

            public = "https://example.ngrok-free.dev"
            listener = SimpleNamespace(url=Mock(return_value=public), close=AsyncMock())
            userdata = SimpleNamespace(get=Mock(return_value=TOKEN))
            colab = SimpleNamespace(userdata=userdata)
            ngrok = SimpleNamespace(forward=AsyncMock(return_value=listener))
            modules = {
                "google": SimpleNamespace(colab=colab),
                "google.colab": colab,
                "ngrok": ngrok,
            }
            self.ns["check_public_route"] = Mock()
            with patch.dict(sys.modules, modules):
                self.exec_async_cell(
                    "start-tunnel",
                    tunnel_cell.replace(
                        "OPEN_PUBLIC_TUNNEL = False", "OPEN_PUBLIC_TUNNEL = True"
                    ),
                )
                userdata.get.assert_called_once_with("NGROK_AUTHTOKEN")
                ngrok.forward.assert_awaited_once_with(
                    self.ns["LOCAL_ORIGIN"], authtoken=TOKEN, schemes=["HTTPS"]
                )
                self.assertIs(self.ns["TUNNEL"], listener)
            exec(self.cells["connection-url"], self.ns)
            self.assertEqual(self.ns["OPENAI_BASE_URL"], public + "/v1")
        self.assertNotIn(self.ns["API_TOKEN"], output.getvalue())
        cleanup_notebook()
        listener.close.assert_awaited_once()
        self.assertIsNone(self.ns["TUNNEL"])
        self.assertIsNone(self.ns["API_TOKEN"])
        self.assertFalse(self.ns["worker"].is_alive())
