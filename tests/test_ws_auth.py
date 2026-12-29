"""How a WebSocket handshake authenticates: the header, or the URL's ``token``
for the clients that can't set headers."""
from __future__ import annotations

import uuid
from datetime import timedelta

import pytest
from starlette.requests import HTTPConnection

from luna_core.core.security import create_access_token, user_id_from_ws

USER = uuid.uuid4()


def _handshake(query: str = "", authorization: str | None = None) -> HTTPConnection:
    headers = [(b"authorization", authorization.encode())] if authorization is not None else []
    return HTTPConnection(
        {"type": "websocket", "path": "/", "query_string": query.encode(), "headers": headers}
    )


def test_the_header_or_the_url():
    token = create_access_token(USER)
    assert user_id_from_ws(_handshake(authorization=f"Bearer {token}")) == USER
    assert user_id_from_ws(_handshake(authorization=f"bearer {token}")) == USER
    assert user_id_from_ws(_handshake(query=f"token={token}")) == USER


def test_the_header_wins_even_when_it_is_no_good():
    token = create_access_token(USER)
    other = create_access_token(uuid.uuid4())
    assert user_id_from_ws(_handshake(f"token={other}", f"Bearer {token}")) == USER
    assert user_id_from_ws(_handshake(f"token={token}", "Bearer nope")) is None
    assert user_id_from_ws(_handshake(f"token={token}", "Bearer ")) is None


@pytest.mark.parametrize("token", ["", "nope", create_access_token(USER, timedelta(minutes=-5)),
                                   create_access_token("not-a-user")])
def test_no_good_in_either_form(token):
    assert user_id_from_ws(_handshake(query=f"token={token}")) is None
    assert user_id_from_ws(_handshake(authorization=f"Bearer {token}")) is None


def test_nothing_sent():
    assert user_id_from_ws(_handshake()) is None
