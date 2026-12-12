"""Jira client tests: auth, ADF reading, search endpoint fallback, comment writes and error masking."""

from __future__ import annotations

import base64
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fake_jira import FakeJira  # noqa: E402

from support_assistant.jira import JiraClient, JiraConfig, JiraError, adf_text, to_adf  # noqa: E402

BASIC = "Basic " + base64.b64encode(b"bot@example.com:token-123").decode("ascii")


def config(base_url: str, *, auth: str = "basic", version: int = 2, token: str = "token-123") -> JiraConfig:
    return JiraConfig(
        base_url=base_url,
        auth=auth,
        email="bot@example.com",
        token=token,
        api_version=version,
        timeout_s=5.0,
    )


class JiraClientTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fake = FakeJira().start()
        self.addCleanup(self.fake.stop)

    def test_basic_auth_and_plain_description(self) -> None:
        self.fake.expected_auth = BASIC
        self.fake.add_issue("SUP-1", "就绪探针一直失败", "容器启动后 /healthz 返回 500")
        client = JiraClient(config(self.fake.base_url))

        issue = client.get_issue("SUP-1")

        self.assertEqual(issue.key, "SUP-1")
        self.assertIn("/healthz", issue.description)
        self.assertEqual(issue.project, "SUP")
        self.assertEqual(issue.status_category, "new")
        self.assertTrue(issue.url.endswith("/browse/SUP-1"))
        self.assertEqual(self.fake.auth_headers[-1], BASIC)

    def test_bearer_auth(self) -> None:
        self.fake.expected_auth = "Bearer pat-123"
        self.fake.add_issue("SUP-2", "登录失败", "401")
        client = JiraClient(config(self.fake.base_url, auth="bearer", token="pat-123"))

        issue = client.get_issue("SUP-2")
        self.assertEqual(issue.summary, "登录失败")
        self.assertEqual(self.fake.auth_headers[-1], "Bearer pat-123")

    def test_missing_credentials_fail_fast(self) -> None:
        with self.assertRaises(ValueError):
            JiraConfig(base_url="https://example.atlassian.net", auth="basic", email="", token="")
        with self.assertRaises(ValueError):
            JiraConfig(base_url="ftp://example.atlassian.net", auth="none")

    def test_adf_description_is_flattened(self) -> None:
        adf = {
            "type": "doc",
            "version": 1,
            "content": [
                {"type": "paragraph", "content": [{"type": "text", "text": "第一行"}]},
                {"type": "paragraph", "content": [{"type": "text", "text": "第二行"}]},
                {
                    "type": "codeBlock",
                    "content": [{"type": "text", "text": "kubectl get pods"}],
                },
            ],
        }
        self.fake.add_issue("SUP-3", "ADF 工单", adf)
        issue = JiraClient(config(self.fake.base_url, version=3)).get_issue("SUP-3")

        self.assertIn("第一行", issue.description)
        self.assertIn("kubectl get pods", issue.description)
        self.assertNotIn('"type"', issue.description)

    def test_search_falls_back_to_new_endpoint(self) -> None:
        self.fake.add_issue("SUP-4", "同步失败", "ERR_SYNC_1")
        self.fake.search_legacy_status = 404
        client = JiraClient(config(self.fake.base_url))

        issues = client.search_issues("project = SUP", max_results=5)

        self.assertEqual([issue.key for issue in issues], ["SUP-4"])
        self.assertEqual(
            self.fake.search_paths,
            ["/rest/api/2/search", "/rest/api/2/search/jql"],
        )

    def test_search_requires_jql(self) -> None:
        with self.assertRaises(ValueError):
            JiraClient(config(self.fake.base_url)).search_issues("   ")

    def test_comment_plain_for_api_v2(self) -> None:
        self.fake.add_issue("SUP-5", "评论", "描述")
        client = JiraClient(config(self.fake.base_url))

        client.add_comment("SUP-5", "第一段\n\n第二段")

        self.assertEqual(self.fake.comment_bodies("SUP-5"), ["第一段\n\n第二段"])

    def test_comment_wrapped_in_adf_for_api_v3(self) -> None:
        self.fake.add_issue("SUP-6", "评论", "描述")
        client = JiraClient(config(self.fake.base_url, version=3))

        client.add_comment("SUP-6", "第一段\n\n第二段")

        body = self.fake.comments["SUP-6"][0]["body"]
        self.assertEqual(body["type"], "doc")
        self.assertEqual(len(body["content"]), 2)

    def test_add_label_is_idempotent(self) -> None:
        self.fake.add_issue("SUP-7", "标签", "描述")
        client = JiraClient(config(self.fake.base_url))

        client.add_label("SUP-7", "ai-assisted")
        client.add_label("SUP-7", "ai-assisted")

        self.assertEqual(self.fake.labels["SUP-7"], ["ai-assisted"])

    def test_error_message_never_contains_token(self) -> None:
        self.fake.add_issue("SUP-8", "错误", "描述")
        self.fake.comment_status = 500
        client = JiraClient(config(self.fake.base_url))

        with self.assertRaises(JiraError) as context:
            client.add_comment("SUP-8", "内容")

        self.assertEqual(context.exception.status, 500)
        self.assertNotIn("token-123", str(context.exception))
        self.assertNotIn(BASIC, str(context.exception))

    def test_missing_issue_is_404(self) -> None:
        with self.assertRaises(JiraError) as context:
            JiraClient(config(self.fake.base_url)).get_issue("SUP-404")
        self.assertEqual(context.exception.status, 404)


class AdfTest(unittest.TestCase):
    def test_text_and_hard_break(self) -> None:
        text = adf_text(
            {
                "type": "doc",
                "content": [
                    {
                        "type": "paragraph",
                        "content": [
                            {"type": "text", "text": "a"},
                            {"type": "hardBreak"},
                            {"type": "text", "text": "b"},
                        ],
                    }
                ],
            }
        )
        self.assertIn("a", text)
        self.assertIn("b", text)

    def test_unknown_node_still_keeps_children(self) -> None:
        text = adf_text({"type": "futureNode", "content": [{"type": "text", "text": "不能丢"}]})
        self.assertIn("不能丢", text)

    def test_to_adf_keeps_paragraphs(self) -> None:
        payload = to_adf("第一段\n\n第二段")
        self.assertEqual(payload["type"], "doc")
        self.assertEqual(len(payload["content"]), 2)


if __name__ == "__main__":
    unittest.main()
