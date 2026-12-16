from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "Luna Core"
    app_env: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    api_v1_prefix: str = "/api/v1"

    # Database (host app supplies the URL)
    database_url: str = "postgresql+asyncpg://luna:luna@localhost:5432/luna_core"
    database_pool_size: int = 10
    database_max_overflow: int = 20

    # Redis (rate limiting, pub/sub, Celery broker)
    redis_url: str = "redis://localhost:6379/0"

    # Security
    jwt_secret_key: str = Field(min_length=32)
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 180  # 3 hours
    refresh_token_expire_days: int = 30
    # A refresh token used again this soon after its rotation gets a fresh
    # token of the same session instead of a sign-out: the client most likely
    # lost the answer (the connection dropped, or the app was killed before it
    # saved the new token). Past this window a reuse reads as a stolen token.
    refresh_reuse_grace_seconds: int = 60

    # Sign in with Google / Apple. Comma-separated lists: the client IDs whose
    # Google ID tokens are accepted (web, iOS, …) and the bundle IDs Apple
    # tokens may be issued to. Empty turns that provider off.
    google_client_ids: str = ""
    apple_bundle_ids: str = ""
    # The Sign in with Apple key: exchanges the authorization code for a
    # refresh token and revokes it when the account is deleted. Without it the
    # sign-in still works, but there is nothing to revoke.
    apple_team_id: str | None = None
    apple_key_id: str | None = None
    apple_private_key: str | None = None

    # Credential encryption (Fernet — base64-encoded 32-byte key)
    encryption_key: str = Field(min_length=32)

    # Cookies
    refresh_cookie_name: str = "luna_refresh_token"
    refresh_cookie_secure: bool = False
    refresh_cookie_samesite: Literal["lax", "strict", "none"] = "lax"
    refresh_cookie_domain: str | None = None

    # Rate limiting
    login_rate_limit_attempts: int = 5
    login_rate_limit_window_seconds: int = 300

    # Email verification. Off by default in luna-core (a registered user is
    # immediately usable); host apps opt in via env or a Settings subclass. When
    # on, ``get_current_user`` returns 403 ``email_not_verified`` on protected
    # routes until the user confirms their address.
    email_verification_required: bool = False
    # Verification is a short numeric code typed into the app (no link). Brute
    # force is bounded by the per-code attempt cap plus this short expiry.
    email_verification_code_ttl_minutes: int = 30
    email_verification_max_attempts: int = 5
    # A password reset code is shorter-lived: typing it changes the password.
    password_reset_code_ttl_minutes: int = 15

    # Celery
    celery_broker_url: str | None = None
    celery_result_backend: str | None = None
    celery_task_default_queue: str = "luna_core"

    # Pub/sub channel template for run events
    run_event_channel_prefix: str = "luna_core:run_events"

    # Default Ollama settings used by the dev seed to bootstrap a baseline
    # LLMProvider row (core.llm_providers). Real chat providers — credentials,
    # base URL, model availability — live in the database and are managed
    # through the `/llm-providers` endpoints.
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "qwen2.5:7b"
    ollama_api_key: str = "ollama"

    # LLM rate limiting and retries
    llm_rate_limit_rpm: int = 60
    llm_rate_limit_window_seconds: int = 60
    llm_max_retries: int = 3
    # A streaming turn that goes this long without one event is stalled (a
    # healthy one streams its reasoning summary, text or tool input every few
    # seconds), and none runs past the cap: see LLMStreamStalled.
    llm_stream_idle_seconds: float = 60.0
    llm_call_max_seconds: float = 480.0
    # OpenAI models that take explicit prompt-cache breakpoints (gpt-5.6 and
    # later) get the system prompt as developer messages, its stable part
    # marked to be cached across conversations. Off: the system goes as
    # top-level ``instructions``, which no breakpoint can mark. The stable
    # part's cache lives this long ("30m" or "12h").
    responses_cache_breakpoints: bool = True
    responses_stable_cache_ttl: str = "12h"
    # How much of an OpenAI reasoning model's thinking comes back as its
    # readable summary: "auto", "concise" or "detailed" (the raw reasoning is
    # only returned encrypted). "detailed" when a run is to be read.
    responses_reasoning_summary: str = "auto"
    # Per-agent cap on a run's tool-calling rounds, as JSON {"agent name": N};
    # an agent not named keeps MAX_TOOL_ITERATIONS. A review that writes many
    # cards and reads many fiches needs more rounds than a chat turn.
    agent_tool_iterations: str = ""
    # Where a provider's calls go when it fails one for good (retries spent,
    # or an error a retry won't fix): a JSON object from a provider's name to
    # the fallback provider's name and what to prepend to the model id there,
    # e.g. {"openai": {"provider": "openrouter", "model_prefix": "openai/"}}.
    # Empty: no fallback, the error reaches the caller as before.
    llm_fallbacks: str = ""
    llm_retry_base_delay_seconds: float = 1.0

    # OpenAI flex processing: about half the price, slower, sometimes busy.
    # Comma-separated model names whose chat calls request it; empty turns it
    # off. A call the flex tier refuses or times out goes out once more on the
    # standard tier, so flex can cost latency but never a turn.
    llm_flex_models: str = ""
    llm_flex_timeout_seconds: float = 900.0

    # Claude Code CLI provider (kind=claude_cli rows). The binary must be
    # logged into a Claude subscription on this machine (`claude login`);
    # a row's base_url overrides the binary path per provider. Concurrency
    # is a hard semaphore — every call spawns a CLI process, so keep it low
    # on small hosts (Raspberry Pi: 1-2).
    claude_cli_binary: str = "claude"
    claude_cli_timeout_seconds: int = 300
    claude_cli_max_concurrency: int = 2
    # Turn cap when an agent has builtin tools (web search runs inside the
    # CLI and each search spends a turn). A proposal of one of our own tools
    # still ends the call immediately, whatever the cap.
    claude_cli_builtin_max_turns: int = 8

    # Anthropic API provider (kind=anthropic rows). What each model accepts
    # (thinking types, effort levels, server tools, output cap, fallbacks) is
    # read from the Models API and kept this long before asking again.
    anthropic_capabilities_ttl_seconds: int = 3600
    # A turn whose server-side tools (web search) run long comes back paused;
    # it is resumed in place at most this many times.
    anthropic_max_pause_continuations: int = 5
    # A round whose connection drops before any visible text reached the
    # user is sent again, this many times, after a short wait.
    anthropic_stream_retries: int = 2
    # Anthropic's price list, as the markdown its docs publish: the source the
    # price sync (services.pricing) reads, since no API returns prices.
    anthropic_pricing_url: str = "https://platform.claude.com/docs/en/about-claude/pricing.md"

    # Streaming + abort signal TTLs (Redis seconds)
    run_stream_key_ttl_seconds: int = 3600
    run_abort_key_ttl_seconds: int = 60

    # What one chat turn may carry. A turn over either cap is refused before
    # anything runs or is stored, with a code the client can explain.
    chat_max_message_chars: int = 4000
    chat_max_attachments: int = 6
    # One turn at a time per conversation: a second send (or an approval
    # decision) while a turn runs is refused. The lock is released when the
    # turn ends; this TTL only frees a conversation whose process died mid-turn.
    chat_turn_lock_seconds: int = 600

    # Iteration concurrency ceiling. The user-declared `concurrency` on a
    # scratchpad iteration node is clamped down to this value at dispatch
    # time so a misconfigured node can't blow past what the host hardware
    # (or the LLM provider's rate limit) can handle. Defaults to 8 — safe
    # for a Raspberry Pi 5 8GB with NVMe; raise to 20 on a real server via
    # env var `LUNA_ITERATION_CONCURRENCY_MAX`.
    iteration_concurrency_max: int = 8

    # Embedding service (OpenAI-compatible HTTP endpoint — Ollama / TEI / vLLM)
    # Defaults assume a local Ollama serving mxbai-embed-large (1024 dims).
    # Host apps override via env vars / their own Settings subclass.
    embedding_api_key: str | None = "ollama"
    embedding_base_url: str = "http://localhost:11434/v1"
    embedding_model: str = "mxbai-embed-large"
    embedding_dimensions: int = 1024

    # Realtime voice transcription (the generic /voice/transcribe WS proxy).
    # The API key comes from the LLMProvider row named `voice_stt_provider_name`
    # (hosts seed it — e.g. savia's `openai` row); model + realtime URL are
    # luna-core policy, never client-settable. Deriving the wss URL from the
    # provider's base_url is deliberately avoided: the realtime endpoint is not
    # part of the OpenAI-compatible REST surface that base_url promises.
    voice_stt_provider_name: str = "openai"
    voice_stt_model: str = "gpt-transcribe"
    voice_stt_realtime_url: str = (
        "wss://api.openai.com/v1/realtime?intent=transcription"
    )
    # `near_field` suits a phone held close; empty disables it.
    voice_stt_noise_reduction: str = "near_field"
    voice_stt_max_session_seconds: int = 300
    voice_stt_idle_timeout_seconds: int = 15
    voice_stt_start_timeout_seconds: int = 10
    # Upper bound on the post-stop grace period; the session closes as soon
    # as the in-flight turn's final lands (immediately if nothing is pending).
    voice_stt_finalize_timeout_seconds: float = 10.0
    # How long after a `stop` to give server VAD to report speech it may not
    # have flagged yet (audio appended moments before the stop, no VAD verdict
    # on it). Only applies when such fresh audio exists; trailing silence that
    # VAD has been ignoring for longer than this closes the session at once.
    voice_stt_vad_settle_seconds: float = 1.0
    # Dictation's draft session closes a turn on this much silence: shorter
    # than the API default so the draft shows up at the speaker's small
    # pauses. The draft is provisional, so a choppy cut costs nothing.
    voice_stt_draft_silence_ms: int = 250
    # Talking on without a pause, the draft is cut after this many seconds at
    # the first quiet chunk, and at the max regardless (see _DraftCutter).
    voice_stt_draft_cut_after_seconds: float = 2.0
    voice_stt_draft_cut_max_seconds: float = 4.0

    # MCP Server
    mcp_server_url: str = "http://localhost:8765"
    # A worker that boots beside the MCP server can reach it before it listens
    # (process start order is not a contract). Retry only failures that never
    # established a connection, so the request cannot have run twice: these
    # many attempts, sleeping base * 2^n between them (0.5 + 1 + 2 + 4 + 8 =
    # 15.5s over 6 attempts). Set attempts to 1 to fail on the first refusal.
    mcp_connect_attempts: int = 6
    mcp_connect_backoff_seconds: float = 0.5

    # OAuth2 (authorization_code) callback URL — the dashboard hosts a page at
    # this URL that finishes the handshake. Must match what's registered in
    # each OAuth2 provider (e.g. Upwork, Google) byte-for-byte. Override per
    # environment with LUNA_OAUTH2_CALLBACK_URL or via host Settings subclass.
    oauth2_callback_url: str = "http://localhost:5173/connectors/oauth2/callback"
    # `state` JWT lifetime — the user has this long to complete the popup
    # handshake before the state token expires.
    oauth2_state_ttl_seconds: int = 600

    # Storage backend (local | s3 | r2)
    storage_backend: Literal["local", "s3", "r2", "gcs"] = "local"
    storage_local_path: str = "./.storage"
    storage_base_url: str | None = None  # used by local + as CDN base for s3/r2
    storage_bucket: str | None = None
    storage_region: str | None = None
    storage_endpoint_url: str | None = None
    storage_account_id: str | None = None  # Cloudflare R2
    storage_access_key: str | None = None
    storage_secret_key: str | None = None

    # CORS (host apps may pass through)
    cors_origins: list[str] = Field(default_factory=list)

    @field_validator("refresh_cookie_domain", mode="before")
    @classmethod
    def _empty_to_none(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        return v

    @property
    def effective_celery_broker_url(self) -> str:
        return self.celery_broker_url or self.redis_url

    @property
    def effective_celery_result_backend(self) -> str:
        return self.celery_result_backend or self.redis_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]


settings = get_settings()
