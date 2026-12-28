"""Simple LLM enhancer - just prompt + LLM, no manual processing.

This module takes the entire document text and sends it to the LLM with
a comprehensive prompt to convert math expressions to natural language
and provide clear audio narration. No manual LaTeX processing.
"""

from collections.abc import Callable

from openai import OpenAI


class _TruncatedResponseError(RuntimeError):
    """An incomplete response must never become part of the narration."""


def enhance_with_simple_llm(
    content: str,
    api_key: str,
    progress_callback: Callable[[str], None] | None = None,
) -> str:
    """Simple enhancement: just pass all text to LLM with comprehensive prompt.

    No manual LaTeX processing, no selective enhancement, no chunking.
    Just send everything to LLM and let it handle the conversion.

    Args:
        content: The entire document text (LaTeX, PDF-extracted, etc.).
            Returned unchanged if ``api_key`` is empty or blank.
        api_key: OpenAI API key used to construct the client.
        progress_callback: Called with a human-readable status message at
            each step; no calls are made when it is None.

    Returns:
        Enhanced text ready for audio narration.

    Raises:
        _TruncatedResponseError: If the output reaches the token limit.
        ValueError: If the OpenAI response is incomplete or empty.
            Caught internally and re-raised as ``Exception``.
        Exception: If the request fails, if the model returns the input
            unchanged, or if at least 80% of the inline or display math
            delimiters survive the conversion.
    """
    if not api_key or api_key.strip() == "":
        if progress_callback:
            progress_callback("No API key provided, returning original content")
        return content

    if progress_callback:
        progress_callback("Starting simple LLM enhancement...")

    client = OpenAI(api_key=api_key)

    # One comprehensive prompt to handle everything.
    # S608 is a false positive: this is an LLM prompt, not a SQL query.
    prompt = (
        "You are converting an academic paper into clear, "  # noqa: S608
        "natural audio narration. "
        "Your job is to take this raw document text and make it perfect for "
        "text-to-speech audio.\n"
        "\n"
        "CRITICAL REQUIREMENTS:\n"
        "1. Convert ALL mathematical expressions to clear natural language\n"
        "2. Replace complex tables with comprehensive spoken summaries\n"
        "3. Clean up all LaTeX commands and formatting artifacts\n"
        "4. Keep ALL content - don't summarize or skip anything\n"
        "5. Make everything flow naturally for audio narration\n"
        "\n"
        "MATHEMATICAL CONVERSION - Speak like a professor explaining at the board:\n"
        "\n"
        "SUBSCRIPTS AND NOTATION (explain meaning, not just symbols):\n"
        '- \\(p_C\\) → "p underscore capital C, the proportion of compliers" or '
        '"the complier share"\n'
        '- \\(F_{1C}\\) → "F underscore one capital C, the outcome distribution for '
        'treated compliers"\n'
        '- \\(F_{0C}\\) → "F underscore zero capital C, the outcome distribution for '
        'control compliers"\n'
        '- \\(F_{Y|Z=z}\\) → "the distribution of Y when the instrument takes value '
        'z"\n'
        '- \\(\\hat{\\theta}\\) → "theta-hat, our estimate of theta"\n'
        '- \\(X_i\\) → "X underscore i" or "X for individual i"\n'
        '- \\(\\beta_1\\) → "beta underscore one, the treatment effect coefficient"\n'
        '- \\(e(X)\\) → "e of X, the probability that the instrument equals one given '
        'covariates X"\n'
        '- \\(p_z(X)\\) → "p underscore z of X, the expected treatment status when '
        'the instrument takes value z, given covariates X"\n'
        "\n"
        "CAPITALIZATION AND VARIABLES (TTS cannot distinguish Z vs z):\n"
        '- \\(Z = z\\) → "when the instrument capital-Z takes value lowercase-z" or '
        '"when the instrument takes value z"\n'
        '- \\(Z \\in \\{0,1\\}\\) → "the instrument takes values zero or one"\n'
        '- Random variables: Use descriptive names ("the instrument" not just '
        '"Z")\n'
        '- Specific values: "when Z equals zero" or "under treatment assignment"\n'
        "\n"
        "EQUATIONS AND RELATIONSHIPS (break into natural speech):\n"
        '- \\(Y = \\beta X + \\epsilon\\) → "Y equals beta times X plus the error '
        'term epsilon"\n'
        '- \\(\\sum_{i=1}^n X_i\\) → "the sum of X sub-i from i equals 1 to n"\n'
        '- \\(E[Y|X]\\) → "the expected value of Y given X"\n'
        '- \\(\\frac{a}{b}\\) → "the ratio of a to b" or "a over b"\n'
        "\n"
        "PROFESSOR-STYLE NARRATION:\n"
        '- First mention: "Let p_C denote the proportion of compliers"\n'
        '- Subsequent: "the complier share" or just "p_C"\n'
        "- Complex expressions: Break into meaningful parts\n"
        '- Estimates: "our estimate of" or "the estimated value"\n'
        '- Conditional notation: "when", "given that", "conditional on"\n'
        "\n"
        "CRITICAL EXAMPLES - Transform robotic to natural:\n"
        "\n"
        'WRONG (robotic): "F subscript 1C and the estimated F subscript 0C"\n'
        'RIGHT (natural): "the outcome distributions for treated and control '
        'compliers"\n'
        "\n"
        'WRONG: "p subscript C times the difference between F subscript 1C of y and F '
        'subscript 0C of y"\n'
        'RIGHT: "p underscore capital C, the complier share, times the difference in '
        'outcome distributions between treated and control compliers"\n'
        "\n"
        'WRONG: "the difference between F subscript Y given Z equals 1 and F '
        'subscript Y given Z equals 0"\n'
        'RIGHT: "the difference between outcome distributions under treatment '
        'assignment versus control assignment"\n'
        "\n"
        'WRONG: "Define e of X as the probability that Z equals one given X, p '
        'subscript z of X as the expected value of D given Z equals z and X"\n'
        'RIGHT: "Define e of X as the probability that the instrument equals one, '
        "conditional on covariates X. Define p underscore z of X as the expected "
        "treatment status when the instrument takes value z, conditional on covariates "
        'X"\n'
        "\n"
        "CONTEXT-AWARE CONVERSION:\n"
        'First mention: "Define p_C as the proportion of compliers in the '
        'population"\n'
        'Later references: "the complier share" or "this proportion"\n'
        "\n"
        "TABLE PROCESSING:\n"
        "- Replace LaTeX table environments (\\begin{tabular}, "
        "\\begin{threeparttable}) with clear spoken descriptions\n"
        '- Example: "Table shows regression results. The first column presents '
        'coefficients for the baseline model..."\n'
        "- Include all key information from the table in narrative form\n"
        "\n"
        "LATEX CLEANUP:\n"
        '- \\section{Introduction} → "Introduction"\n'
        '- \\subsection{Methods} → "Methods"\n'
        "- Remove \\cite{}, \\ref{}, \\label{} commands\n"
        "- Remove \\toprule, \\midrule, \\bottomrule\n"
        '- Clean up broken citations like "bin1996}"\n'
        "- Remove LaTeX environments but keep the content\n"
        "\n"
        "OUTPUT REQUIREMENTS:\n"
        "- Natural flowing text perfect for audio\n"
        "- No LaTeX commands remaining\n"
        "- All math in clear English\n"
        "- All tables described comprehensively\n"
        "- Preserve the full content and meaning\n"
        "- Ready for text-to-speech conversion\n"
        "\n"
        "DOCUMENT TO CONVERT:\n"
        f"{content}\n\n"
        "Convert this entire document into clear, natural audio narration text:"
    )

    try:
        if progress_callback:
            progress_callback(
                f"Sending {len(content)} chars to LLM (may take 30-60 seconds)..."
            )

        # Calculate appropriate max_tokens based on OpenAI limits
        estimated_input_tokens = len(content) // 3  # Rough estimate: 3 chars per token
        # Reserve reasonable space for output (1.5x input, but cap at 16k
        # which is GPT-4o max output)
        max_output_tokens = min(16384, max(4000, int(estimated_input_tokens * 1.5)))

        if progress_callback:
            progress_callback(
                f"Using max_tokens={max_output_tokens} for this request..."
            )
            progress_callback(
                f"Prompt length: {len(prompt):,} chars,"
                f" Content length: {len(content):,} chars"
            )
            progress_callback("🚀 Making API call to OpenAI...")

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert at converting academic"
                    " documents into clear, natural audio narration text."
                    " Convert mathematical expressions to natural language and"
                    " make everything perfect for text-to-speech.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=max_output_tokens,
            timeout=60,  # 1 minute timeout
        )

        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise _TruncatedResponseError("Output reached the token limit")
        if choice.finish_reason != "stop":
            raise ValueError(f"Incomplete narration ({choice.finish_reason})")
        message = choice.message.content
        if not message or not message.strip():
            raise ValueError("OpenAI returned no message content")
        result = message.strip()

        if progress_callback:
            progress_callback(f"LLM response received: {len(result)} characters")

        # Validate that enhancement actually worked
        if result == content:
            raise Exception("LLM returned identical content - enhancement failed")

        # Check if critical math expressions were converted
        # Count original vs remaining math expressions
        original_inline = content.count("\\(")
        original_display = content.count("\\[")
        remaining_inline = result.count("\\(")
        remaining_display = result.count("\\[")

        # If most math wasn't converted, that's a failure
        if original_inline > 0 and remaining_inline >= original_inline * 0.8:
            raise Exception(
                f"Inline math not converted - {remaining_inline}/{original_inline}"
                " expressions remain"
            )
        if original_display > 0 and remaining_display >= original_display * 0.8:
            raise Exception(
                f"Display math not converted - {remaining_display}/{original_display}"
                " expressions remain"
            )

        return result

    except _TruncatedResponseError:
        raise
    except Exception as e:
        error_msg = f"Simple LLM enhancement failed: {e!s}"
        if progress_callback:
            progress_callback(error_msg)

        # For debugging, show more details
        if "timeout" in str(e).lower():
            error_msg += " (Request timed out - content may be too large)"
        elif "tokens" in str(e).lower():
            error_msg += f" (Token limit issue - content was {len(content)} chars)"
        elif "rate_limit" in str(e).lower():
            error_msg += " (Rate limit exceeded - try again in a moment)"
        elif "authentication" in str(e).lower() or "api_key" in str(e).lower():
            error_msg += " (API key issue - check your OpenAI key)"

        if progress_callback:
            progress_callback(f"Detailed error: {error_msg}")

        # RAISE the error instead of hiding it
        raise Exception(error_msg) from e


def _break_at(text: str, limit: int) -> int:
    """Prefer a natural break near the limit, leaving a heading intact."""
    for marker in ("\n\\section{", "\n\\subsection{", "\n\\begin{", "\n\n", ". ", ", "):
        pos = text.rfind(marker, 0, limit)
        if pos > limit * 0.6:
            return pos + (1 if marker.startswith("\n\\") else len(marker))
    return limit


def _enhance_segment(
    text: str,
    api_key: str,
    progress_callback: Callable[[str], None] | None,
    retries: int = 4,
) -> str:
    """Bisect the rejected text itself, bounding both depth and request count."""
    try:
        return enhance_with_simple_llm(text, api_key, progress_callback)
    except Exception as exc:
        if not isinstance(exc, _TruncatedResponseError) and (
            "context_length_exceeded" not in str(exc)
        ):
            raise
        if retries == 0 or len(text) < 2:
            raise

    if progress_callback:
        progress_callback("Input or output limit reached. Retrying smaller parts.")
    cut = _break_at(text, len(text) // 2)
    return "\n\n".join(
        _enhance_segment(part, api_key, progress_callback, retries - 1)
        for part in (text[:cut], text[cut:])
        if part.strip()
    )


def enhance_with_intelligent_chunking(
    content: str,
    api_key: str,
    progress_callback: Callable[[str], None] | None = None,
) -> str:
    """Split large documents at natural boundaries before enhancement."""
    if not api_key or not api_key.strip():
        return content

    max_chars = 180000
    enhanced = []
    start = 0
    while start < len(content):
        chunk = content[start : start + max_chars]
        if start + len(chunk) < len(content):
            chunk = chunk[: _break_at(chunk, max_chars)]
        start += len(chunk)
        if chunk.strip():
            if progress_callback:
                progress_callback(f"Processing chunk {len(enhanced) + 1}...")
            enhanced.append(_enhance_segment(chunk.strip(), api_key, progress_callback))

    return "\n\n".join(enhanced)


def enhance_with_chunking_fallback(
    content: str,
    api_key: str,
    progress_callback: Callable[[str], None] | None = None,
) -> str:
    """Use the same completion checks for requests that exceed the initial budget."""
    return enhance_with_intelligent_chunking(content, api_key, progress_callback)


def enhance_document_simple(
    content: str,
    api_key: str,
    progress_callback: Callable[[str], None] | None = None,
) -> str:
    """Main entry point for simple LLM enhancement.

    Based on actual OpenAI limits:
    - GPT-4o: 128,000 tokens total (input + output)
    - GPT-4.1: 1,000,000 tokens total
    - Rule of thumb: ~3-4 characters per token
    """
    if progress_callback:
        progress_callback(f"Starting enhancement for {len(content)} characters...")

    # Calculate estimated tokens (conservative estimate: 3 chars per token)
    estimated_input_tokens = len(content) // 3
    estimated_output_tokens = estimated_input_tokens * 1.5  # Assume 1.5x expansion
    total_estimated_tokens = estimated_input_tokens + estimated_output_tokens

    # GPT-4o limit: 128,000 tokens total
    gpt4o_token_limit = 128000

    if total_estimated_tokens <= gpt4o_token_limit:
        if progress_callback:
            progress_callback(
                f"Using SINGLE LLM call ({estimated_input_tokens:,} input +"
                f" {estimated_output_tokens:,} estimated output ="
                f" {total_estimated_tokens:,} tokens,"
                f" within {gpt4o_token_limit:,} limit)"
            )

        return _enhance_segment(content, api_key, progress_callback)
    if progress_callback:
        progress_callback(
            f"Content too large ({total_estimated_tokens:,} tokens >"
            f" {gpt4o_token_limit:,} limit). Using intelligent chunking..."
        )

    return enhance_with_intelligent_chunking(content, api_key, progress_callback)
