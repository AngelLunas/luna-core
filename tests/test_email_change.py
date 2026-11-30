"""Correcting the address of an account that has not verified it."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy.exc import IntegrityError

from luna_core.services.email_change import EmailChangeRefusal, change_unverified_email

pytestmark = pytest.mark.asyncio


class _Db:
    def __init__(self, taken: bool = False, race: bool = False) -> None:
        self.taken = taken
        self.race = race
        self.committed = False
        self.rolled_back = False

    async def scalar(self, _stmt):
        return uuid.uuid4() if self.taken else None

    async def commit(self) -> None:
        if self.race:
            raise IntegrityError("insert", {}, Exception("duplicate"))
        self.committed = True

    async def rollback(self) -> None:
        self.rolled_back = True

    async def refresh(self, _obj) -> None:
        pass


def _user(verified: bool = False):
    return SimpleNamespace(id=uuid.uuid4(), email="camila@hotmial.com", is_verified=verified)


async def test_an_unverified_account_takes_the_new_address():
    user, db = _user(), _Db()
    assert await change_unverified_email(db, user, "  Camila@Hotmail.com ") is None
    assert user.email == "camila@hotmail.com"
    assert db.committed


async def test_a_verified_address_is_not_changed_here():
    user, db = _user(verified=True), _Db()
    assert await change_unverified_email(db, user, "other@mail.com") is EmailChangeRefusal.ALREADY_VERIFIED
    assert user.email == "camila@hotmial.com"
    assert not db.committed


async def test_an_address_another_account_has_is_refused():
    user, db = _user(), _Db(taken=True)
    assert await change_unverified_email(db, user, "taken@mail.com") is EmailChangeRefusal.EMAIL_TAKEN
    assert user.email == "camila@hotmial.com"


async def test_losing_the_race_for_an_address_is_refused_too():
    user, db = _user(), _Db(race=True)
    assert await change_unverified_email(db, user, "new@mail.com") is EmailChangeRefusal.EMAIL_TAKEN
    assert db.rolled_back


async def test_the_same_address_again_changes_nothing():
    user, db = _user(), _Db(taken=True)
    assert await change_unverified_email(db, user, "CAMILA@hotmial.com") is None
    assert not db.committed
