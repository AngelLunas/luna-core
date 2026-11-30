import logging

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Cookie,
    HTTPException,
    Request,
    Response,
    status,
)
from sqlalchemy import select

from luna_core.core.config import settings
from luna_core.core.dependencies import (
    CurrentUser,
    CurrentUserAllowUnverified,
    DBSession,
    RedisClient,
    get_client_ip,
)
from luna_core.core.rate_limit import check_rate_limit, reset_rate_limit
from luna_core.models.user import User
from luna_core.schemas.auth import (
    AppleNotification,
    AppleSignInRequest,
    ChangeEmailRequest,
    ChangePasswordRequest,
    ForgotPasswordRequest,
    GoogleSignInRequest,
    LoginRequest,
    MessageResponse,
    RefreshRequest,
    RegisterRequest,
    ResetPasswordRequest,
    TokenResponse,
    VerifyEmailRequest,
)
from luna_core.schemas.user import UserRead
from luna_core.services import password as passwords
from luna_core.services import social_auth
from luna_core.services.auth import (
    IssuedTokens,
    authenticate_user,
    issue_tokens,
    register_user,
    revoke_refresh_token,
    rotate_refresh_token,
)
from luna_core.services.email_change import change_unverified_email
from luna_core.services.password import PasswordEmail, PasswordRefusal
from luna_core.services.verification import (
    CodeCheck,
    create_verification_code,
    verify_code,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])

# verify_code reasons that are the user's fault → 400 with a stable code the
# client maps to localized copy.
_VERIFY_ERROR_STATUS = {
    "invalid": status.HTTP_400_BAD_REQUEST,
    "expired": status.HTTP_400_BAD_REQUEST,
    "no_code": status.HTTP_400_BAD_REQUEST,
    "too_many_attempts": status.HTTP_429_TOO_MANY_REQUESTS,
}


def _primary_language(accept_language: str | None) -> str | None:
    """The primary language subtag from an Accept-Language header.

    "es-419,es;q=0.9,en;q=0.8" -> "es". Returns None when absent so the host
    sender falls back to its own default.
    """
    if not accept_language:
        return None
    first = accept_language.split(",")[0].strip()
    code = first.split(";")[0].split("-")[0].strip().lower()
    return code or None


async def _dispatch_verification_email(
    request: Request, db: DBSession, background: BackgroundTasks, user: User
) -> None:
    """Mint a verification code and hand it to the host app's e-mail hook.

    No-op unless verification is required AND the host registered a sender on
    ``app.state.send_verification_email`` (signature:
    ``async (email, code, *, lang)``). ``lang`` comes from the client's
    Accept-Language so the email matches the UI language. Sending runs in a
    background task so the request stays snappy.
    """
    if not settings.email_verification_required:
        return
    sender = getattr(request.app.state, "send_verification_email", None)
    if sender is None:
        logger.warning("email_verification_required but no send_verification_email hook")
        return
    lang = _primary_language(request.headers.get("accept-language"))
    raw_code = await create_verification_code(db, user)
    background.add_task(sender, user.email, raw_code, lang=lang)


def _set_refresh_cookie(response: Response, tokens: IssuedTokens) -> None:
    max_age = settings.refresh_token_expire_days * 24 * 60 * 60
    response.set_cookie(
        key=settings.refresh_cookie_name,
        value=tokens.refresh_token,
        max_age=max_age,
        expires=max_age,
        path=settings.api_v1_prefix + "/auth",
        domain=settings.refresh_cookie_domain,
        secure=settings.refresh_cookie_secure,
        httponly=True,
        samesite=settings.refresh_cookie_samesite,
    )


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(
        key=settings.refresh_cookie_name,
        path=settings.api_v1_prefix + "/auth",
        domain=settings.refresh_cookie_domain,
    )


def _token_response(tokens: IssuedTokens) -> TokenResponse:
    return TokenResponse(
        access_token=tokens.access_token,
        token_type="bearer",
        expires_in=tokens.access_expires_in,
        refresh_token=tokens.refresh_token,
        user=UserRead.model_validate(tokens.user),
    )


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    background: BackgroundTasks,
    db: DBSession,
) -> TokenResponse:
    user = await register_user(db, payload.email, payload.password)
    # Tokens are issued even when unverified: the client lands on the "confirm
    # your email" screen with a live session (it can poll /me and log out). The
    # verification gate keeps every other protected route 403 until verified.
    tokens = await issue_tokens(db, user)
    await _dispatch_verification_email(request, db, background, user)
    _set_refresh_cookie(response, tokens)
    return _token_response(tokens)


async def _login_refusal(db: DBSession, email: str) -> str | dict:
    """Why a password did not sign in. An account with no password, opened
    with Google or Apple, says so (with a code the client words), instead of
    reading as a wrong password."""
    user = await db.scalar(select(User).where(User.email == email.lower().strip()))
    if user is not None and user.is_active and user.password_hash is None:
        providers = await social_auth.providers_of(db, user.id)
        if providers:
            return {
                "code": "password_not_set",
                "providers": providers,
                "message": "This account signs in with " + " or ".join(providers),
            }
    return "Invalid email or password"


async def _social_rate_limit(request: Request, redis: RedisClient) -> None:
    rate = await check_rate_limit(
        redis,
        f"rl:social:{get_client_ip(request)}",
        limit=settings.login_rate_limit_attempts,
        window_seconds=settings.login_rate_limit_window_seconds,
    )
    if not rate.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many sign-in attempts. Please try again later.",
            headers={"Retry-After": str(rate.retry_after)},
        )


@router.post("/google", response_model=TokenResponse)
async def sign_in_with_google(
    payload: GoogleSignInRequest,
    request: Request,
    response: Response,
    db: DBSession,
    redis: RedisClient,
) -> TokenResponse:
    await _social_rate_limit(request, redis)
    claims = await social_auth.verify_google(payload.id_token)
    await social_auth.claim_token_once(redis, payload.id_token)
    user = await social_auth.sign_in(db, claims)
    tokens = await issue_tokens(db, user)
    _set_refresh_cookie(response, tokens)
    return _token_response(tokens)


@router.post("/apple", response_model=TokenResponse)
async def sign_in_with_apple(
    payload: AppleSignInRequest,
    request: Request,
    response: Response,
    db: DBSession,
    redis: RedisClient,
) -> TokenResponse:
    await _social_rate_limit(request, redis)
    claims = await social_auth.verify_apple(payload.identity_token, payload.nonce)
    await social_auth.claim_token_once(redis, payload.identity_token)
    user = await social_auth.sign_in(db, claims)
    await social_auth.store_apple_refresh_token(db, claims, payload.authorization_code)
    tokens = await issue_tokens(db, user)
    _set_refresh_cookie(response, tokens)
    return _token_response(tokens)


@router.post("/apple/notifications", response_model=MessageResponse)
async def apple_notifications(payload: AppleNotification, db: DBSession) -> MessageResponse:
    """Sign in with Apple's server-to-server notifications (registered on the
    App ID). Always 200 once the signature checks, so Apple does not retry
    an event we chose to ignore."""
    await social_auth.handle_apple_notification(db, payload.payload)
    return MessageResponse(message="ok")


@router.post("/login", response_model=TokenResponse)
async def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    db: DBSession,
    redis: RedisClient,
) -> TokenResponse:
    ip = get_client_ip(request)
    rate_key = f"rl:login:{ip}"
    rate = await check_rate_limit(
        redis,
        rate_key,
        limit=settings.login_rate_limit_attempts,
        window_seconds=settings.login_rate_limit_window_seconds,
    )
    if not rate.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many login attempts. Please try again later.",
            headers={"Retry-After": str(rate.retry_after)},
        )

    user = await authenticate_user(db, payload.email, payload.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=await _login_refusal(db, payload.email),
        )

    await reset_rate_limit(redis, rate_key)

    tokens = await issue_tokens(db, user)
    _set_refresh_cookie(response, tokens)
    return _token_response(tokens)


@router.post("/refresh", response_model=TokenResponse)
async def refresh(
    response: Response,
    db: DBSession,
    body: RefreshRequest | None = None,
    cookie_token: str | None = Cookie(
        default=None, alias=settings.refresh_cookie_name
    ),
) -> TokenResponse:
    # Mobile sends the token in the body; web relies on the httpOnly cookie.
    refresh_token = (body.refresh_token if body else None) or cookie_token
    if not refresh_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing refresh token",
        )
    tokens = await rotate_refresh_token(db, refresh_token)
    _set_refresh_cookie(response, tokens)
    return _token_response(tokens)


@router.post("/logout", response_model=MessageResponse)
async def logout(
    response: Response,
    db: DBSession,
    body: RefreshRequest | None = None,
    cookie_token: str | None = Cookie(
        default=None, alias=settings.refresh_cookie_name
    ),
) -> MessageResponse:
    refresh_token = (body.refresh_token if body else None) or cookie_token
    if refresh_token:
        await revoke_refresh_token(db, refresh_token)
    _clear_refresh_cookie(response)
    return MessageResponse(message="Logged out")


@router.get("/me", response_model=UserRead)
async def me(current_user: CurrentUserAllowUnverified) -> UserRead:
    # Allow-unverified: the client reads ``is_verified`` here to drive the
    # "confirm your email" screen, so this must answer before verification.
    return UserRead.model_validate(current_user)


@router.post("/verify-email", response_model=UserRead)
async def verify_email(
    payload: VerifyEmailRequest,
    db: DBSession,
    redis: RedisClient,
    current_user: CurrentUserAllowUnverified,
) -> UserRead:
    """The app posts the code the user typed from the email. On a match the
    account flips to verified and the (now verified) user is returned."""
    # Defence-in-depth on top of the per-code attempt cap: throttle total guesses.
    rate = await check_rate_limit(
        redis, f"rl:verify-email:{current_user.id}", limit=15, window_seconds=600
    )
    if not rate.allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many attempts. Please wait and request a new code.",
            headers={"Retry-After": str(rate.retry_after)},
        )

    result = await verify_code(db, current_user, payload.code)
    if not result.ok:
        raise HTTPException(
            status_code=_VERIFY_ERROR_STATUS.get(result.reason, 400),
            detail=result.reason,
        )
    return UserRead.model_validate(current_user)


@router.post("/resend-verification", response_model=MessageResponse)
async def resend_verification(
    request: Request,
    background: BackgroundTasks,
    db: DBSession,
    redis: RedisClient,
    current_user: CurrentUserAllowUnverified,
) -> MessageResponse:
    if current_user.is_verified:
        return MessageResponse(message="Already verified")

    # Light throttle so the button can't be hammered into a mail flood.
    rate = await check_rate_limit(
        redis, f"rl:verify-resend:{current_user.id}", limit=4, window_seconds=600
    )
    if not rate.allowed:
        raise _too_many_requests(rate.retry_after)

    await _dispatch_verification_email(request, db, background, current_user)
    return MessageResponse(message="Verification email sent")


@router.post("/change-email", response_model=UserRead)
async def change_email(
    payload: ChangeEmailRequest,
    request: Request,
    background: BackgroundTasks,
    db: DBSession,
    redis: RedisClient,
    current_user: CurrentUserAllowUnverified,
) -> UserRead:
    """An account that never verified its address replaces it, and the code
    goes to the new one: the way out for a mistyped address or one whose mail
    never arrives."""
    # Every change mails a code, so it shares the resend button's budget.
    rate = await check_rate_limit(
        redis, f"rl:verify-resend:{current_user.id}", limit=4, window_seconds=600
    )
    if not rate.allowed:
        raise _too_many_requests(rate.retry_after)

    refusal = await change_unverified_email(db, current_user, payload.email)
    if refusal is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": refusal, "message": "The email cannot be changed"},
        )
    await _dispatch_verification_email(request, db, background, current_user)
    return UserRead.model_validate(current_user)


# --- forgetting and changing the password ------------------------------------


def _too_many_requests(retry_after: int) -> HTTPException:
    """Over a limit, with the seconds left so the client can say how long to
    wait."""
    return HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail={
            "code": PasswordRefusal.TOO_MANY_REQUESTS,
            "retry_after": retry_after,
            "message": "Too many requests. Please wait and try again.",
        },
        headers={"Retry-After": str(retry_after)},
    )


async def _limit(redis: RedisClient, key: str, limit: int, window_seconds: int) -> None:
    rate = await check_rate_limit(redis, key, limit=limit, window_seconds=window_seconds)
    if not rate.allowed:
        raise _too_many_requests(rate.retry_after)


def _send_password_email(
    request: Request,
    background: BackgroundTasks,
    user: User,
    kind: PasswordEmail,
    **extra,
) -> None:
    """Hand one of the flow's emails to the host app's hook
    (``async (email, kind, *, lang, code=None, providers=None)``)."""
    sender = getattr(request.app.state, "send_password_email", None)
    if sender is None:
        logger.warning("no send_password_email hook; %s email not sent", kind)
        return
    lang = _primary_language(request.headers.get("accept-language"))
    background.add_task(sender, user.email, kind, lang=lang, **extra)


@router.post("/password/forgot", response_model=MessageResponse)
async def forgot_password(
    payload: ForgotPasswordRequest,
    request: Request,
    background: BackgroundTasks,
    db: DBSession,
    redis: RedisClient,
) -> MessageResponse:
    """Email a code that resets the password. The answer is the same whether
    the address has an account or not; only its owner learns that, in the
    inbox. An account opened with Google or Apple gets told which button to
    use instead of a code."""
    email = payload.email.lower().strip()
    await _limit(redis, f"rl:pw-forgot-ip:{get_client_ip(request)}", 10, 3600)
    await _limit(redis, f"rl:pw-forgot:{email}", 4, 600)

    user = await passwords.user_by_email(db, email)
    if user is not None and user.is_active:
        providers = (
            await social_auth.providers_of(db, user.id)
            if user.password_hash is None
            else []
        )
        if providers:
            _send_password_email(
                request, background, user, PasswordEmail.NO_PASSWORD, providers=providers
            )
        else:
            code = await passwords.create_reset_code(db, user)
            _send_password_email(
                request, background, user, PasswordEmail.RESET_CODE, code=code
            )
    return MessageResponse(message="If the address has an account, an email is on its way")


@router.post("/password/reset", response_model=TokenResponse)
async def reset_password(
    payload: ResetPasswordRequest,
    request: Request,
    response: Response,
    background: BackgroundTasks,
    db: DBSession,
    redis: RedisClient,
) -> TokenResponse:
    """Set a new password with the emailed code. Every other session closes
    and this request signs in."""
    email = payload.email.lower().strip()
    await _limit(redis, f"rl:pw-reset:{email}", 15, 600)

    user = await passwords.user_by_email(db, email)
    if user is None or not user.is_active:
        check = CodeCheck.NO_CODE
    else:
        check = await passwords.reset_password(db, user, payload.code, payload.new_password)
    if check is not CodeCheck.MATCHED:
        raise HTTPException(
            status_code=_VERIFY_ERROR_STATUS.get(check, status.HTTP_400_BAD_REQUEST),
            detail={"code": check, "message": "The code did not reset the password"},
        )

    tokens = await issue_tokens(db, user)
    _send_password_email(request, background, user, PasswordEmail.CHANGED)
    _set_refresh_cookie(response, tokens)
    return _token_response(tokens)


@router.post("/password/change", response_model=TokenResponse)
async def change_password(
    payload: ChangePasswordRequest,
    request: Request,
    response: Response,
    background: BackgroundTasks,
    db: DBSession,
    redis: RedisClient,
    current_user: CurrentUser,
) -> TokenResponse:
    """Change the password with the current one. Every session closes,
    this one included, and the answer carries its replacement."""
    await _limit(redis, f"rl:pw-change:{current_user.id}", 5, 300)
    refusal = await passwords.change_password(
        db, current_user, payload.current_password, payload.new_password
    )
    if refusal is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": refusal, "message": "The password was not changed"},
        )

    tokens = await issue_tokens(db, current_user)
    _send_password_email(request, background, current_user, PasswordEmail.CHANGED)
    _set_refresh_cookie(response, tokens)
    return _token_response(tokens)
