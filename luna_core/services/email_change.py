"""Correcting the address of an account that has not verified it yet.

Someone who mistyped their email at sign-up, or whose code never reaches them,
is stuck on the "confirm your email" screen: the code goes to an address they
cannot read. Until the account is verified the address proves nothing, so they
may replace it; the caller then mails a fresh code to the new one. A verified
address is proof of ownership and is not changed here.
"""
from __future__ import annotations

from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from luna_core.models.user import User


class EmailChangeRefusal(StrEnum):
    """Stable codes the client words."""

    ALREADY_VERIFIED = "already_verified"
    EMAIL_TAKEN = "email_taken"


async def change_unverified_email(
    db: AsyncSession, user: User, new_email: str
) -> EmailChangeRefusal | None:
    """Give an unverified ``user`` the address ``new_email``. The same address
    again is no change and no refusal: the caller still sends a new code."""
    if user.is_verified:
        return EmailChangeRefusal.ALREADY_VERIFIED
    email = new_email.lower().strip()
    if email == user.email:
        return None
    taken = await db.scalar(select(User.id).where(User.email == email, User.id != user.id))
    if taken is not None:
        return EmailChangeRefusal.EMAIL_TAKEN
    user.email = email
    try:
        await db.commit()
    except IntegrityError:
        # Someone signed up with that address between the check and the write.
        await db.rollback()
        return EmailChangeRefusal.EMAIL_TAKEN
    await db.refresh(user)
    return None
