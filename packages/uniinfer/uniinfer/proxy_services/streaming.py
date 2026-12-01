import asyncio
import json
import logging
import os
import time
import uuid
from typing import Any, AsyncGenerator

from uniinfer.errors import ProviderError, RateLimitError, UniInferError, format_wait
from uniinfer.proxy_schemas.chat import (
    ChoiceDelta,
    StreamingChatCompletionChunk,
    StreamingChoice,
)
from uniinfer.proxy_services.glm_leak_repair import GlmLeakInterceptor

# Prime-timeout telemetry (best-effort): the RC#5 first-token windows are the
# streaming layer's own failure mode; they surface through the TU telemetry
# singleton in /health so "client saw a timeout" is findable without log diving.
try:  # pragma: no cover - import guard mirrors proxy_app.py
    from uniinfer.providers.tu import _TU_TELEMETRY as _PRIME_TELEMETRY
except Exception:  # noqa: BLE001
    _PRIME_TELEMETRY = None


def _note_prime_retry(model: str) -> None:
    if _PRIME_TELEMETRY is not None:
        try:
            _PRIME_TELEMETRY.note_prime_retry(model)
        except Exception:
            pass


def _note_prime_timeout(model: str) -> None:
    if _PRIME_TELEMETRY is not None:
        try:
            _PRIME_TELEMETRY.note_prime_timeout(model)
        except Exception:
            pass

logger = logging.getLogger("uniioai_proxy")


class _StreamPrimeTimeout(Exception):
    """Priming timed out twice — raised into the relay so it emits a LOUD,
    recognizable ``stream_timeout``/504 error chunk instead of the generic
    ``internal_server_error``/``code: null`` disguise (RC#5).

    A mid-200-stream error chunk with a generic type is invisible to every
    status-code-based retry on the client side — this sentinel keeps the
    failure identifiable (and the stats status honest at 504).
    """


def _absorb_close_result(task: asyncio.Future) -> None:
    """Retrieve a finished background close so the event loop never logs
    'Task exception was never retrieved' for it (the asyncgen GC finalizer
    crashes on exactly that when a generator is left half-closed)."""
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.debug("Background upstream close error: %r", exc)


async def _close_upstream_stream(async_iter: Any) -> None:
    """Close an upstream async iterator without racing its in-flight work.

    CPython raises ``RuntimeError('aclose(): asynchronous generator is
    already running')`` when ``aclose()`` lands on a generator that is still
    executing — e.g. a cancelled ``__anext__()`` unwinding a network
    ``finally``, or a concurrent close after a client disconnect. The close
    runs in its own task behind ``asyncio.shield`` so outer cancellation
    cannot abandon it half-run (an abandoned athrow is what leaves the
    generator marked "running" for the GC finalizer to crash on); a losing
    concurrent close is absorbed because the winner finishes the job.
    """
    if async_iter is None:
        return
    aclose = getattr(async_iter, "aclose", None)
    if aclose is None:
        return
    close_task = asyncio.ensure_future(aclose())
    close_task.add_done_callback(_absorb_close_result)
    try:
        await asyncio.shield(close_task)
    except RuntimeError:
        logger.debug("Upstream close raced an in-flight operation; already closing")
    except Exception:
        logger.debug("Upstream close failed", exc_info=True)


def is_openai_strict_mode() -> bool:
    return False


def normalize_nonstream_content(content: Any, tool_calls: Any) -> str | None:
    if tool_calls:
        return content
    if content is None and is_openai_strict_mode():
        return ""
    return content


def format_chunk_to_openai(response, provider_model: str, completion_id: str) -> dict[str, Any]:
    """Format a raw ChatCompletionResponse chunk into an OpenAI-compatible dict.

    The proxy SSE layer consumes OpenAI-shaped chunks; Target yields raw
    ChatCompletionResponse, so this conversion sits at the proxy seam. The
    completion_id is reused across every chunk of one completion (OpenAI's id
    is stable per completion) — a fresh uuid per chunk was needless allocation
    at high chunk rates.
    """
    chunk_data = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": provider_model,
        "choices": [],
    }
    delta: dict[str, Any] = {}
    if response.message:
        if response.message.content:
            delta["content"] = response.message.content
        if response.message.tool_calls:
            delta["tool_calls"] = response.message.tool_calls
        if response.message.role:
            delta["role"] = response.message.role
    if getattr(response, "reasoning_details", None):
        delta["reasoning_details"] = response.reasoning_details
    if getattr(response, "thinking", None):
        delta["thinking"] = response.thinking
    choice_data: dict[str, Any] = {"index": 0, "delta": delta}
    if getattr(response, "finish_reason", None):
        choice_data["finish_reason"] = response.finish_reason
    chunk_data["choices"] = [choice_data]
    if getattr(response, "usage", None):
        chunk_data["usage"] = response.usage
    return chunk_data


async def astream_response_generator(
    *,
    target,
    messages: list[dict],
    temp: float,
    max_tok: int,
    tools: list[dict] | None = None,
    tool_choice: Any | None = None,
    request_id: str | None = None,
    reasoning_effort: str | None = None,
    chat_template_kwargs: dict | None = None,
    extra: dict | None = None,
    usage_note=None,
) -> AsyncGenerator[str, None]:
    completion_id = f"chatcmpl-{uuid.uuid4()}"
    created_time = int(time.time())
    model_name = target.provider_model

    stream_label = f"[{request_id}] " if request_id else ""
    logger.debug("%sAsync stream start for %s", stream_label, model_name)
    _stats_t0 = time.monotonic()
    _stats_usage: dict = {}
    _stats_status = 200
    _stats_ttft_ms: float | None = None  # first UPSTREAM chunk (not the welcome chunk)
    chunk_count = 0
    heartbeat_count = 0
    last_yield_time = time.monotonic()
    heartbeat_interval = float(
        os.getenv("UNIINFER_STREAM_HEARTBEAT", "120")
    )  # Increased for reasoning models
    idle_timeout = float(
        os.getenv("UNIINFER_STREAM_IDLE_TIMEOUT", "300")
    )  # Increased for reasoning models
    prime_keepalive = float(
        os.getenv("UNIINFER_STREAM_PRIME_KEEPALIVE", "15")
    )  # SSE comment interval during the priming-retry window (RC#5)

    first_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "choices": [{"index": 0, "delta": {"role": "assistant"}}],
    }

    # PRIME the upstream stream BEFORE committing the SSE 200: pull the first
    # upstream chunk (or its open-time error) so that an upstream 429
    # (RateLimitError) propagates to the caller as a real HTTP 429 (transparent
    # rate-limit transport) instead of a 200-with-error-chunk. Non-429 open
    # errors fall through to the normal error-chunk path after commit. The
    # first upstream chunk is held in _pending and fed to the relay loop below.
    #
    # RC#5: a first-token (priming) TIMEOUT retries the upstream ONCE — the
    # reasoning model is usually just thinking long, not wedged. Because the
    # second window is just as silent, the SSE 200 + welcome chunk are
    # committed early and comment heartbeats (``: keep-alive``) keep the
    # client's read timeout from firing meanwhile. Only a second timeout
    # fails — loudly, as a recognizable stream_timeout/504 chunk.
    _pending: list = []
    _prime_error: BaseException | None = None
    welcome_committed = False
    _async_iter: Any = None

    def _open_upstream() -> Any:
        return target.astream_complete(
            messages,
            temperature=temp,
            max_tokens=max_tok,
            tools=tools,
            tool_choice=tool_choice,
            reasoning_effort=reasoning_effort,
            chat_template_kwargs=chat_template_kwargs,
            extra=extra,
        ).__aiter__()

    try:
        try:
            _async_iter = _open_upstream()
            _pending.append(
                await asyncio.wait_for(_async_iter.__anext__(), timeout=heartbeat_interval)
            )
            _stats_ttft_ms = (time.monotonic() - _stats_t0) * 1000
        except RateLimitError:
            raise  # no SSE committed — caller returns HTTP 429
        except StopAsyncIteration:
            pass  # empty upstream: loop sees StopAsyncIteration next and finishes cleanly
        except asyncio.TimeoutError:
            # First-token timeout — retry the upstream once (RC#5).
            _note_prime_retry(model_name)
            yield f"data: {json.dumps(first_chunk)}\n\n"  # commit early + keep the client fed
            welcome_committed = True
            try:
                await _close_upstream_stream(_async_iter)  # release the wedged upstream iterator
                _async_iter = _open_upstream()
                # Poll the (undisturbed) first-chunk pull while feeding the client
                # comment heartbeats — asyncio.wait never cancels the pull, unlike
                # per-slice wait_for, whose cancel kills the upstream generator.
                _pull = asyncio.ensure_future(_async_iter.__anext__())
                try:
                    _prime_deadline = time.monotonic() + heartbeat_interval
                    while True:
                        _budget = _prime_deadline - time.monotonic()
                        if _budget <= 0:
                            raise asyncio.TimeoutError
                        _done, _ = await asyncio.wait({_pull}, timeout=min(prime_keepalive, _budget))
                        if _done:
                            break
                        yield ": keep-alive\n\n"
                    _pending.append(_pull.result())
                    _stats_ttft_ms = (time.monotonic() - _stats_t0) * 1000
                finally:
                    # Never abandon an in-flight pull: a GeneratorExit at the
                    # keep-alive yield (client disconnect) used to leak it, leaving
                    # the upstream generator "running" so the GC finalizer's
                    # aclose() crashed with 'asynchronous generator is already
                    # running' (the deepseek-hang follow-up noise in the journal).
                    if not _pull.done():
                        _pull.cancel()
                    await asyncio.gather(_pull, return_exceptions=True)
            except RateLimitError as e:
                _prime_error = e  # SSE 200 already committed — rate-limit chunk after commit
            except StopAsyncIteration:
                pass
            except asyncio.TimeoutError:
                # 2nd failure — loud + recognizable, never the generic disguise.
                _note_prime_timeout(model_name)
                _prime_error = _StreamPrimeTimeout(
                    f"Stream priming timeout: no first token from upstream "
                    f"after 2 attempts ({heartbeat_interval:.0f}s each)"
                )
        except BaseException as e:  # noqa: BLE001
            _prime_error = e  # non-429 open error — error chunk after commit

        if not welcome_committed:
            yield f"data: {json.dumps(first_chunk)}\n\n"

        seen_tool_calls = False
        sent_finish_reason = False

        # GLM-5.x leak repair: detects leaked XML tool-calls in streamed content
        # and reconstructs them as structured tool_calls. Only active when tools
        # are offered; harmless for normal chat.
        leak_repair = GlmLeakInterceptor(tools=tools, model=model_name)
        # The TU vLLM glm47 tool parser also leaks <tool_call> XML into
        # reasoning_content (thinking). Strip it there too so the agent's thinking
        # renderer doesn't display raw XML; we don't reconstruct tool_calls from
        # reasoning leaks (the content path / structured deltas handle that).
        reasoning_leak_repair = GlmLeakInterceptor(tools=tools, model=model_name)

        try:
            if _prime_error is not None:
                raise _prime_error
            while True:
                try:
                    raw_chunk = (
                        _pending.pop(0)
                        if _pending
                        else await asyncio.wait_for(
                            _async_iter.__anext__(), timeout=heartbeat_interval
                        )
                    )
                    # Capture usage if the backend emits it (often on the final chunk).
                    _raw = getattr(raw_chunk, "raw_response", None)
                    _chunk_usage = getattr(raw_chunk, "usage", None)
                    if isinstance(_chunk_usage, dict) and _chunk_usage:
                        _stats_usage = _chunk_usage
                    elif isinstance(_raw, dict) and isinstance(_raw.get("usage"), dict):
                        _stats_usage = _raw["usage"]
                    # Target yields raw ChatCompletionResponse; convert to the
                    # OpenAI-dict shape the chunk-shaping logic below consumes.
                    chunk = format_chunk_to_openai(raw_chunk, model_name, completion_id)
                except asyncio.TimeoutError:
                    now = time.monotonic()
                    idle_for = now - last_yield_time
                    if idle_for >= idle_timeout:
                        _stats_status = 504
                        error_chunk = {
                            "error": {
                                "message": f"Stream idle timeout after {idle_for:.2f}s",
                                "type": "stream_timeout",
                                "code": 504,
                            }
                        }
                        yield f"data: {json.dumps(error_chunk)}\n\n"
                        sent_finish_reason = True
                        break

                    heartbeat_count += 1
                    yield ": keep-alive\n\n"
                    continue
                except StopAsyncIteration:
                    break

                if isinstance(chunk, dict):
                    choice = chunk.get("choices", [{}])[0]
                    delta = (
                        choice.get("delta", {})
                        if isinstance(choice.get("delta", {}), dict)
                        else {}
                    )

                    # Apply GLM leak repair to streamed content (only when tools offered).
                    raw_content = delta.get("content") if delta else None
                    extra_tc_chunks = []
                    if raw_content:
                        safe, leak_done = leak_repair.feed(raw_content)
                        if safe is None:
                            # Interceptor is buffering a tail; hold ALL content back.
                            delta.pop("content", None)
                        elif safe == "":
                            delta.pop("content", None)
                        else:
                            delta["content"] = safe
                        if leak_done:
                            tcs = leak_repair.reconstructed_tool_calls()
                            if tcs:
                                extra_tc_chunks.append(tcs)
                    if delta.get("tool_calls"):
                        seen_tool_calls = True
                        leak_repair.note_structured_tool_calls()

                    # normalise thinking -> reasoning_content
                    if delta:
                        if is_openai_strict_mode():
                            delta.pop("reasoning_content", None)
                            delta.pop("thinking", None)
                        else:
                            if delta.get("thinking") and not delta.get("reasoning_content"):
                                delta["reasoning_content"] = delta["thinking"]
                            delta.pop("thinking", None)
                            # Strip leaked tool-call XML from reasoning_content too
                            # (the glm47 parser leaks into thinking as well as content).
                            raw_reasoning = delta.get("reasoning_content")
                            if raw_reasoning:
                                rsafe, _ = reasoning_leak_repair.feed(raw_reasoning)
                                if rsafe is None or rsafe == "":
                                    delta.pop("reasoning_content", None)
                                else:
                                    delta["reasoning_content"] = rsafe

                    if choice.get("finish_reason"):
                        # The provider is signalling completion. Flush any content
                        # still held in the leak-repair rolling tail BEFORE we emit
                        # the finish chunk, otherwise the buffered tail is lost
                        # (the post-loop flush_tail() only runs when no finish_reason
                        # was ever sent).
                        tail = leak_repair.flush_tail()
                        if tail:
                            tail_chunk = {
                                "id": chunk.get("id", completion_id),
                                "object": "chat.completion.chunk",
                                "created": chunk.get("created", created_time),
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {"content": tail}}],
                            }
                            yield f"data: {json.dumps(tail_chunk)}\n\n"
                            chunk_count += 1
                            last_yield_time = time.monotonic()
                        rtail = reasoning_leak_repair.flush_tail()
                        if rtail:
                            rtail_chunk = {
                                "id": chunk.get("id", completion_id),
                                "object": "chat.completion.chunk",
                                "created": chunk.get("created", created_time),
                                "model": model_name,
                                "choices": [
                                    {"index": 0, "delta": {"reasoning_content": rtail}}
                                ],
                            }
                            yield f"data: {json.dumps(rtail_chunk)}\n\n"
                            chunk_count += 1
                            last_yield_time = time.monotonic()
                        sent_finish_reason = True

                    # Yield the (possibly repaired) content chunk if it still has something.
                    if delta or choice.get("finish_reason"):
                        yield f"data: {json.dumps(chunk)}\n\n"
                        chunk_count += 1
                        last_yield_time = time.monotonic()

                    # Emit any reconstructed tool_calls as their own delta(s).
                    for tcs in extra_tc_chunks:
                        tc_obj = {
                            "id": chunk.get("id", completion_id),
                            "object": "chat.completion.chunk",
                            "created": chunk.get("created", created_time),
                            "model": model_name,
                            "choices": [{"index": 0, "delta": {"tool_calls": tcs}}],
                        }
                        yield f"data: {json.dumps(tc_obj)}\n\n"
                        chunk_count += 1
                        last_yield_time = time.monotonic()
                        seen_tool_calls = True
                else:
                    chunk_finish_reason = getattr(chunk, "finish_reason", None)

                    # Handle error finish_reason from provider (e.g., preemption detection)
                    if chunk_finish_reason == "error":
                        error_msg = "Stream error"
                        if chunk.raw_response and isinstance(chunk.raw_response, dict):
                            error_msg = chunk.raw_response.get("error", error_msg)
                        error_chunk = {
                            "error": {
                                "message": error_msg,
                                "type": "provider_error",
                                "code": None,
                            }
                        }
                        yield f"data: {json.dumps(error_chunk)}\n\n"
                        sent_finish_reason = True
                        continue

                    if chunk.message:
                        choice_kwargs = {}
                        if chunk.message.tool_calls:
                            choice_kwargs["tool_calls"] = chunk.message.tool_calls
                            seen_tool_calls = True
                            leak_repair.note_structured_tool_calls()

                        # GLM leak repair: route content through the interceptor
                        # so leaked XML never reaches the client as prose.
                        raw_content = chunk.message.content
                        if raw_content:
                            safe, leak_done = leak_repair.feed(raw_content)
                            if safe is not None:
                                choice_kwargs["content"] = safe
                            if leak_done:
                                # Emit any reconstructed tool_calls as a delta.
                                tcs = leak_repair.reconstructed_tool_calls()
                                if tcs:
                                    tc_chunk_data = StreamingChatCompletionChunk(
                                        id=completion_id,
                                        created=created_time,
                                        model=model_name,
                                        choices=[
                                            StreamingChoice(
                                                delta=ChoiceDelta(tool_calls=tcs)
                                            )
                                        ],
                                    )
                                    yield f"data: {tc_chunk_data.model_dump_json(exclude_none=True)}\n\n"
                                    chunk_count += 1
                                    last_yield_time = time.monotonic()
                                    seen_tool_calls = True
                        else:
                            # No content this chunk; make sure the interceptor has a
                            # chance to see a (rare) empty-but-marker situation.
                            pass

                        if chunk.thinking and not is_openai_strict_mode():
                            rsafe, _ = reasoning_leak_repair.feed(chunk.thinking)
                            if rsafe is not None and rsafe != "":
                                choice_kwargs["reasoning_content"] = rsafe

                        choice_kwargs_with_delta = {
                            "delta": ChoiceDelta(**choice_kwargs)
                            if choice_kwargs
                            else ChoiceDelta()
                        }
                        if chunk_finish_reason:
                            # Flush any content still held in the leak-repair rolling
                            # tail before signalling completion (see dict branch).
                            tail = leak_repair.flush_tail()
                            if tail:
                                tail_chunk_data = StreamingChatCompletionChunk(
                                    id=completion_id,
                                    created=created_time,
                                    model=model_name,
                                    choices=[
                                        StreamingChoice(delta=ChoiceDelta(content=tail))
                                    ],
                                )
                                yield f"data: {tail_chunk_data.model_dump_json(exclude_none=True)}\n\n"
                                chunk_count += 1
                                last_yield_time = time.monotonic()
                            rtail = reasoning_leak_repair.flush_tail()
                            if rtail:
                                rtail_chunk_data = StreamingChatCompletionChunk(
                                    id=completion_id,
                                    created=created_time,
                                    model=model_name,
                                    choices=[
                                        StreamingChoice(
                                            delta=ChoiceDelta(reasoning_content=rtail)
                                        )
                                    ],
                                )
                                yield f"data: {rtail_chunk_data.model_dump_json(exclude_none=True)}\n\n"
                                chunk_count += 1
                                last_yield_time = time.monotonic()
                            choice_kwargs_with_delta["finish_reason"] = chunk_finish_reason
                            sent_finish_reason = True

                        if choice_kwargs or chunk_finish_reason:
                            chunk_data = StreamingChatCompletionChunk(
                                id=completion_id,
                                created=created_time,
                                model=model_name,
                                choices=[StreamingChoice(**choice_kwargs_with_delta)],
                            )
                            yield f"data: {chunk_data.model_dump_json(exclude_none=True)}\n\n"
                            chunk_count += 1
                            last_yield_time = time.monotonic()

            if not sent_finish_reason:
                # Flush any leftover pending content (e.g. a tail kept for
                # split-marker detection that never turned into a leak).
                tail = leak_repair.flush_tail()
                if tail:
                    tail_chunk_data = StreamingChatCompletionChunk(
                        id=completion_id,
                        created=created_time,
                        model=model_name,
                        choices=[StreamingChoice(delta=ChoiceDelta(content=tail))],
                    )
                    yield f"data: {tail_chunk_data.model_dump_json(exclude_none=True)}\n\n"
                    chunk_count += 1
                rtail = reasoning_leak_repair.flush_tail()
                if rtail:
                    rtail_chunk_data = StreamingChatCompletionChunk(
                        id=completion_id,
                        created=created_time,
                        model=model_name,
                        choices=[
                            StreamingChoice(delta=ChoiceDelta(reasoning_content=rtail))
                        ],
                    )
                    yield f"data: {rtail_chunk_data.model_dump_json(exclude_none=True)}\n\n"
                    chunk_count += 1
                finish_reason = (
                    "tool_calls" if (seen_tool_calls or leak_repair.has_leak()) else "stop"
                )
                final_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
                yield f"data: {json.dumps(final_chunk)}\n\n"

            # OpenAI streaming contract: when the client requested
            # stream_options.include_usage, emit a terminal chunk with empty
            # choices and the accumulated usage, immediately before [DONE].
            # Without this, streaming consumers (pi, etc.) never see token counts
            # and cannot track context-window fill / cost.
            # NB: deliberately OUTSIDE the `not sent_finish_reason` gate above so it
            # runs even when the provider sent its own finish_reason (the normal case).
            if _stats_usage:
                _stream_opts = (extra or {}).get("stream_options") or {}
                if _stream_opts.get("include_usage"):
                    usage_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created_time,
                        "model": model_name,
                        "choices": [],
                        "usage": _stats_usage,
                    }
                    yield f"data: {json.dumps(usage_chunk)}\n\n"

        except _StreamPrimeTimeout as e:
            # RC#5: both priming attempts timed out — loud + recognizable.
            _stats_status = 504
            # Visible at default log level: this error otherwise only exists as
            # an SSE chunk on the client while stats lag up to 50 records —
            # operators must be able to correlate "client saw timeout" with the
            # server side (model, request id) immediately.
            logger.warning(
                "%sStream priming timeout for %s — no first token after 2 attempts, relaying 504",
                stream_label,
                model_name,
            )
            error_chunk = {
                "error": {
                    "message": str(e),
                    "type": "stream_timeout",
                    "code": 504,
                }
            }
            yield f"data: {json.dumps(error_chunk)}\n\n"
            sent_finish_reason = True
        except (UniInferError, ValueError) as e:
            _stats_status = int(getattr(e, "status_code", 500) or 500)
            message = str(e)
            if isinstance(e, ProviderError) and e.response_body:
                message = f"{message} | Provider Response: {e.response_body}"
            _code = getattr(e, "status_code", None)
            if _code is None and isinstance(e, RateLimitError):
                _code = 429  # a rate-limit error IS a 429, whatever the ctor got
            # Rate-limit wait budget in the chunk: the SSE stream is already
            # committed, so a Retry-After HEADER is impossible — the body
            # carries it, and the message names the wait in plain text.
            _retry_after = getattr(e, "retry_after", None)
            if _retry_after and isinstance(e, RateLimitError):
                message = f"{message} (wait ~{format_wait(_retry_after)})"
            error_chunk = {
                "error": {
                    "message": message,
                    "type": type(e).__name__,
                    "code": _code,
                    **({"retry_after": _retry_after} if _retry_after else {}),
                }
            }
            yield f"data: {json.dumps(error_chunk)}\n\n"
        except Exception as e:
            _stats_status = 500
            error_chunk = {
                "error": {
                    "message": f"Unexpected server error: {type(e).__name__}",
                    "type": "internal_server_error",
                    "code": None,
                }
            }
            yield f"data: {json.dumps(error_chunk)}\n\n"
        logger.debug(
            "%sAsync stream end for %s (chunks=%s, heartbeats=%s)",
            stream_label,
            model_name,
            chunk_count,
            heartbeat_count,
        )
        yield "data: [DONE]\n\n"
    finally:
        # Always record — runs on success, error, and early client disconnect.
        # The wrapper (not the relay try) owns this so disconnects during the
        # PRIMING/keep-alive yields — which sit before the relay try — are
        # recorded too (they previously bypassed stats AND the closes below).
        try:
            from uniinfer.proxy_services.stats import get_stats

            get_stats().record(
                model_name,
                status=_stats_status,
                latency_ms=(time.monotonic() - _stats_t0) * 1000,
                usage=_stats_usage or None,
                ttft_ms=_stats_ttft_ms,
            )
        except Exception:
            pass
        # Per-key usage attribution: note when the stream REACHED the upstream
        # (chunks, TTFT, or an upstream error status) — a disconnect during
        # priming never touched the provider and burns no quota.
        if usage_note and (chunk_count or _stats_ttft_ms is not None or _stats_status >= 400):
            try:
                usage_note()
            except Exception:
                pass
        # Close the upstream iterator deterministically — on early exits
        # (client disconnect, error chunks) it can still be suspended with an
        # open httpx stream. A raw aclose() here can race a still-unwinding
        # __anext__, so it goes through the race-safe closer.
        await _close_upstream_stream(_async_iter)
        # Release the per-request provider + its httpx client (Target owns one;
        # without this every stream leaks a connection pool).
        try:
            await target.aclose()
        except Exception:
            pass
