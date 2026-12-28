from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from paper_voice import simple_llm_enhancer as enhancer
from paper_voice import tts


def response(reason, text):
    choice = SimpleNamespace(
        finish_reason=reason, message=SimpleNamespace(content=text)
    )
    return SimpleNamespace(choices=[choice])


@pytest.mark.parametrize("length", [1, 4, 4000])
def test_prefix_cannot_bypass_limit(length):
    text = "A. " + "x" * 4500 + ". End. "
    chunks = tts._split_text_for_tts(text, length)
    assert all(0 < len(c) <= length for c in chunks)
    assert "".join(chunks) == text


def test_failed_context_requests_shrink_and_stop(monkeypatch):
    sizes = []

    def reject(chunk, *args):
        sizes.append(len(chunk))
        if len(sizes) > 10:
            pytest.fail("too many requests")
        raise RuntimeError("context_length_exceeded")

    monkeypatch.setattr(enhancer, "enhance_with_simple_llm", reject)
    with pytest.raises(RuntimeError, match="context_length_exceeded"):
        enhancer.enhance_document_simple("a" * 180001, "key")
    assert sizes == [32768, 16384, 8192, 4096, 2048]


def test_truncated_response_is_replaced_in_order(monkeypatch):
    client = Mock()
    create = client.chat.completions.create
    create.side_effect = [
        response("length", "partial"),
        response("stop", "first"),
        response("stop", "second"),
    ]
    monkeypatch.setattr(enhancer, "OpenAI", Mock(return_value=client))
    result = enhancer.enhance_document_simple("aaaabbbb", "key")
    assert result == "first\n\nsecond"
    for call, text in zip(create.call_args_list[1:], ["aaaa", "bbbb"], strict=True):
        assert f"\n{text}\n" in call.kwargs["messages"][1]["content"]


def test_no_retries_on_other_failures(monkeypatch):
    enhance = Mock(side_effect=RuntimeError("authentication failed"))
    monkeypatch.setattr(enhancer, "enhance_with_simple_llm", enhance)
    with pytest.raises(RuntimeError, match="authentication"):
        enhancer.enhance_document_simple("x" * 180001, "key")
    enhance.assert_called_once()


def test_short_rejection_cannot_retry_single_character(monkeypatch):
    enhance = Mock(side_effect=RuntimeError("context_length_exceeded"))
    monkeypatch.setattr(enhancer, "enhance_with_simple_llm", enhance)
    with pytest.raises(RuntimeError, match="context_length_exceeded"):
        enhancer.enhance_document_simple("x", "key")
    enhance.assert_called_once()


def test_latex_section_stays_with_heading(monkeypatch):
    enhance = Mock(side_effect=lambda text, *_: text)
    monkeypatch.setattr(enhancer, "enhance_with_simple_llm", enhance)
    prefix = "a" * 26000
    section = r"\section{Test}" + "b" * 12000
    enhancer.enhance_document_simple(prefix + "\n" + section, "key")
    assert [call.args[0] for call in enhance.call_args_list] == [prefix, section]


def test_no_key_leaves_long_content_intact():
    text = " " + "a" * 180001 + " "
    assert enhancer.enhance_document_simple(text, "") == text


def test_missing_audio_backend_fails_before_synthesis(monkeypatch, tmp_path):
    synth = Mock()
    monkeypatch.setattr(tts, "synthesize_speech", synth)
    monkeypatch.setattr(tts, "AudioSegment", None)
    with pytest.raises(RuntimeError, match="pydub"):
        tts.synthesize_speech_chunked(
            "a" * 5000, str(tmp_path / "out.mp3"), use_openai=True, api_key="key"
        )
    synth.assert_not_called()


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_limit(limit):
    with pytest.raises(ValueError, match="positive"):
        tts._split_text_for_tts("text", limit)


@pytest.mark.parametrize(("reason", "text"), [("stop", " "), ("content_filter", "x")])
def test_fallback_rejects_incomplete_response(monkeypatch, reason, text):
    client = Mock()
    create = client.chat.completions.create
    create.return_value = response(reason, text)
    monkeypatch.setattr(enhancer, "OpenAI", Mock(return_value=client))
    with pytest.raises(Exception, match="Simple LLM enhancement failed"):
        enhancer.enhance_with_chunking_fallback("source", "key")
    create.assert_called_once()


def test_no_synthesis_of_whitespace_suffix(monkeypatch, tmp_path):
    synth = Mock()
    monkeypatch.setattr(tts, "synthesize_speech", synth)
    sentence = "a" * 3998 + ". "
    tts.synthesize_speech_chunked(
        sentence + " ", str(tmp_path / "audio.mp3"), use_openai=True, api_key="key"
    )
    synth.assert_called_once()
    assert synth.call_args.args[0] == sentence


def test_split_at_paragraph_or_word():
    assert tts._split_text_for_tts("First!\nSecond.", 9) == ["First!\n", "Second."]
    assert tts._split_text_for_tts("First second", 7) == ["First ", "second"]


def test_initial_chunk_budget_includes_output(monkeypatch):
    enhance = Mock(side_effect=lambda text, *_: text)
    monkeypatch.setattr(enhancer, "enhance_with_simple_llm", enhance)
    enhancer.enhance_document_simple("a" * 100000, "key")
    parts = [c.args[0] for c in enhance.call_args_list]
    assert "".join(parts) == "a" * 100000
    assert all(len(part) / 3 * 1.5 <= 16384 for part in parts)
