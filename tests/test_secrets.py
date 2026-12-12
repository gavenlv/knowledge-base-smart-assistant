"""Centralised secret management tests.

User requirement: **all API keys live in one file**, loaded at startup, and that file must be
ignored by .gitignore.

Four things are locked down here:
1. one file serves LLM / embeddings / rerank at once, no need to fill in three places;
2. precedence is "environment variable > secrets file > settings file", so CI and ad-hoc debugging
   can still override;
3. a missing file is not an error (you can run on environment variables alone), but a malformed
   file must fail at startup;
4. the template file is committable with empty values, and the real file is in .gitignore.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from support_assistant.settings import Settings  # noqa: E402

RELEVANT_ENV = ("LLM_API_KEY", "DEEPSEEK_API_KEY", "EMBED_API_KEY", "RERANK_API_KEY", "SA_SECRETS")


@contextmanager
def isolated_env(**values: str):
    """Clear all relevant environment variables first, then set them as needed, so keys on this
    machine cannot interfere with the assertions."""
    previous = {name: os.environ.pop(name, None) for name in RELEVANT_ENV}
    os.environ.update({name: value for name, value in values.items() if value is not None})
    try:
        yield
    finally:
        for name in RELEVANT_ENV:
            os.environ.pop(name, None)
        for name, value in previous.items():
            if value is not None:
                os.environ[name] = value


class SecretsTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.settings_path = self.root / "settings.yaml"
        self.secrets_path = self.root / "secrets.yaml"

    def write(self, path: Path, text: str) -> None:
        path.write_text(text, encoding="utf-8")

    def write_settings(self) -> None:
        self.write(
            self.settings_path,
            "\n".join(
                [
                    "llm:",
                    "  base_url: http://127.0.0.1:9/v1",
                    "  model: chat-test",
                    "  api_key: yaml-llm-key",
                    "rerank:",
                    "  l1:",
                    "    url: http://127.0.0.1:9/v1/rerank",
                    "embed:",
                    "  enabled: true",
                    "  model: embed-test",
                ]
            ),
        )

    def load(self) -> Settings:
        return Settings.load(self.settings_path)

    def test_one_file_supplies_all_keys(self) -> None:
        self.write_settings()
        self.write(
            self.secrets_path,
            "\n".join(
                [
                    "llm:",
                    "  api_key: secret-llm",
                    "embed:",
                    "  api_key: secret-embed",
                    "rerank:",
                    "  api_key: secret-rerank",
                ]
            ),
        )

        with isolated_env(SA_SECRETS=str(self.secrets_path)):
            settings = self.load()

        self.assertTrue(settings.secrets.loaded)
        self.assertEqual(settings.secrets.source_path, self.secrets_path)
        # secrets override the legacy values left in settings
        self.assertEqual(settings.api_key, "secret-llm")
        self.assertEqual(settings.embed.resolved_api_key(), "secret-embed")
        endpoint = settings.rerank_l1.to_endpoint_config()
        assert endpoint is not None
        self.assertEqual(endpoint.api_key, "secret-rerank")

    def test_flat_layout_is_supported(self) -> None:
        self.write_settings()
        self.write(
            self.secrets_path,
            "\n".join(
                ["llm_api_key: flat-llm", "embed_api_key: flat-embed", "rerank_api_key: flat-rerank"]
            ),
        )
        with isolated_env(SA_SECRETS=str(self.secrets_path)):
            settings = self.load()
        self.assertEqual(settings.api_key, "flat-llm")
        self.assertEqual(settings.embed.resolved_api_key(), "flat-embed")
        endpoint = settings.rerank_l1.to_endpoint_config()
        assert endpoint is not None
        self.assertEqual(endpoint.api_key, "flat-rerank")

    def test_env_overrides_secrets_file(self) -> None:
        self.write_settings()
        self.write(self.secrets_path, "llm:\n  api_key: secret-llm\nembed:\n  api_key: secret-embed\n")

        with isolated_env(
            SA_SECRETS=str(self.secrets_path),
            LLM_API_KEY="env-llm",
            EMBED_API_KEY="env-embed",
            RERANK_API_KEY="env-rerank",
        ):
            settings = self.load()
            # Resolution is lazy (the environment is inspected on every read), so the values must be
            # read while the environment is still in effect
            api_key = settings.api_key
            embed_key = settings.embed.resolved_api_key()
            endpoint = settings.rerank_l1.to_endpoint_config()

        self.assertEqual(api_key, "env-llm")
        self.assertEqual(embed_key, "env-embed")
        assert endpoint is not None
        self.assertEqual(endpoint.api_key, "env-rerank")

    def test_embed_reuses_llm_key_when_not_set(self) -> None:
        self.write_settings()
        self.write(self.secrets_path, "llm:\n  api_key: only-llm\n")
        with isolated_env(SA_SECRETS=str(self.secrets_path)):
            settings = self.load()
        self.assertEqual(settings.embed.resolved_api_key(), "only-llm")

    def test_missing_secrets_file_falls_back_to_settings(self) -> None:
        self.write_settings()
        with isolated_env(SA_SECRETS=str(self.root / "does-not-exist.yaml")):
            settings = self.load()
        self.assertFalse(settings.secrets.loaded)
        self.assertEqual(settings.api_key, "yaml-llm-key")

    def test_malformed_secrets_file_fails_fast(self) -> None:
        self.write_settings()
        self.write(self.secrets_path, "- 这不是映射\n- 而是列表\n")
        with isolated_env(SA_SECRETS=str(self.secrets_path)):
            with self.assertRaises(ValueError) as context:
                self.load()
        # The error only reports the path and the error type, never the file content (it may hold keys)
        self.assertIn("secrets file must be a YAML mapping", str(context.exception))
        self.assertNotIn("这不是映射", str(context.exception))


class SecretsTemplateTest(unittest.TestCase):
    def test_example_template_is_committable_and_empty(self) -> None:
        template = ROOT / "config" / "secrets.example.yaml"
        self.assertTrue(template.exists(), "a committable secrets template must be provided")
        payload = yaml.safe_load(template.read_text(encoding="utf-8"))
        self.assertIsInstance(payload, dict)
        for section in ("llm", "embed", "rerank"):
            self.assertEqual(payload[section]["api_key"], "", f"{section}.api_key must be left empty")

    def test_gitignore_covers_runtime_secrets(self) -> None:
        ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("config/secrets.yaml", ignored)
        self.assertIn("config/secrets.*.yaml", ignored)
        # The template must be explicitly allowed, otherwise newcomers get no setup instructions
        self.assertIn("!config/secrets.example.yaml", ignored)


if __name__ == "__main__":
    unittest.main()
