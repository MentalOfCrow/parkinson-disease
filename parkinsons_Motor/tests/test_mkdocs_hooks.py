"""Link rewriting should leave fenced examples ready to copy."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

HOOK_PATH = Path(__file__).resolve().parents[2] / "scripts" / "mkdocs_hooks.py"
SPEC = importlib.util.spec_from_file_location("mkdocs_hooks", HOOK_PATH)
assert SPEC is not None and SPEC.loader is not None
hooks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hooks)

PAGE = SimpleNamespace(file=SimpleNamespace(src_uri="GUIDE.md"))


@pytest.mark.parametrize(
    ("opening", "closing"), [("```", "```"), ("```md", "```"), ("~~~ markdown", "~~~")]
)
def test_links_are_rewritten_only_outside_fences(opening, closing):
    example = f"{opening}\n[example](../README.md)\n{closing}\n"
    markdown = (
        "[before](../README.md#setup)\n"
        f"{example}"
        "[after](../LICENSE) [here](#setup) [web](https://example.org)"
    )

    assert hooks.on_page_markdown(markdown, PAGE, None, None) == (
        f"[before]({hooks.REPO}README.md#setup)\n"
        f"{example}"
        f"[after]({hooks.REPO}LICENSE) [here](#setup) [web](https://example.org)"
    )


def test_only_a_matching_fence_without_trailing_text_ends_the_example():
    example = (
        "  ````markdown\r\n```\r\n~~~~\r\n````python\r\n[example](../README.md)\r\n  `````  \r\n"
    )
    markdown = example + "[after](../README.md)"

    assert hooks.on_page_markdown(markdown, PAGE, None, None) == (
        example + f"[after]({hooks.REPO}README.md)"
    )


def test_unclosed_fence_preserves_the_rest_of_the_page():
    markdown = "~~~\n[example](../README.md)"

    assert hooks.on_page_markdown(markdown, PAGE, None, None) == markdown


def test_inline_backticks_do_not_start_a_fenced_block():
    markdown = "```example```\n[guide](../README.md)"

    assert hooks.on_page_markdown(markdown, PAGE, None, None) == (
        f"```example```\n[guide]({hooks.REPO}README.md)"
    )
