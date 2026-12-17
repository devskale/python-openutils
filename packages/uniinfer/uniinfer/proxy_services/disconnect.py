"""Ends upstream work for a complete (non-streaming) answer when its client has gone.

Starlette cancels a *streaming* response on disconnect, but lets an ordinary
handler run to the end: the model kept generating for nobody and blocked the
GPU for everyone else.
"""
from __future__ import annotations

import asyncio
from typing import Any, Coroutine

from fastapi import HTTPException, Request

CLIENT_CLOSED_REQUEST = 499  # nginx convention, only ever seen in our logs


async def run_while_connected(request: Request, work: Coroutine[Any, Any, Any]) -> Any:
    """Await ``work``; cancel it as soon as the client disconnects."""

    async def client_gone() -> None:
        while (await request.receive())["type"] != "http.disconnect":
            pass

    task = asyncio.ensure_future(work)
    watcher = asyncio.ensure_future(client_gone())
    try:
        await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            return task.result()
        raise HTTPException(status_code=CLIENT_CLOSED_REQUEST, detail="client disconnected")
    finally:
        for pending in (task, watcher):
            pending.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)
