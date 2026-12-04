"""The user's own API and email."""
from __future__ import annotations

from ..integrations.base import CheckFailed
from .services import API, EMAIL
from .base import ToolContext, ToolFailed


def _api_call(args: dict, ctx: ToolContext) -> dict:
    from ..integrations.base import CheckFailed
    try:
        return API.call(ctx.integration_config(API.id), args.get("method", "GET"), args.get("path", ""),
                        args.get("body", ""))
    except CheckFailed as exc:
        raise ToolFailed(str(exc)) from None


# ---------------------------------------------------------------- email
def _email_unread(args: dict, ctx: ToolContext) -> dict:
    return EMAIL.unread(ctx.integration_config(EMAIL.id), int(args.get("limit", 5)))


def _email_search(args: dict, ctx: ToolContext) -> dict:
    return EMAIL.search(ctx.integration_config(EMAIL.id), args["query"], int(args.get("limit", 5)))
