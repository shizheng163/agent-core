"""配置加载与校验：Pydantic schema + BaseSettings（通用骨架版）。

约定（与 AlphaRadar 一致）：
- 用哪组配置由 AGENTCORE_ENV / --env 选 `config/settings.<env>.yaml` 决定（所见即所得，无 base 合并）。
- LLM 端点由 `config/providers.yaml` + `settings.<env>.yaml::provider` 决定；
  API key 走 `config/<provider>.keys.yaml`（key 池，gitignore），不进 `.env`。
- `.env` 只放真密钥（业务自行在 Settings 加字段）。
"""
from __future__ import annotations

import logging
import re as _re
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).parent
PROJECT_ROOT = CONFIG_DIR.parent


class Settings(BaseSettings):
    """从单一 `.env` 加载的真密钥（不入 git）。

    通用骨架默认无必需密钥（LLM key 走 key 池 yaml）。业务需要外部 API key 时，
    在此类加字段即可（extra=ignore，多余环境变量不报错）。
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


def _build_settings(env: str) -> Settings:
    """构造 Settings（单 `.env`，env 参数仅保留签名兼容）。"""
    return Settings()


# ============================================================
# 模型分层 + 思考默认 + per-Agent 覆盖
# ============================================================
class ThinkingDefaults(BaseModel):
    """档位默认 thinking + budget。

    `dialect`:
      - auto: 按模型名自动识别（claude→anthropic / gpt|o[1-9]→openai / 其他→none）
      - anthropic / openai / openrouter / none: 强制走指定方言（覆盖 auto）
    fast/standard/heavy 三档的默认 thinking 可被 ModelsConfig.agents[<name>].thinking 覆盖。
    """

    dialect: Literal["auto", "anthropic", "openai", "openrouter", "none"] = "auto"
    fast: Literal["off", "low", "medium", "high"] = "off"
    standard: Literal["off", "low", "medium", "high"] = "medium"
    heavy: Literal["off", "low", "medium", "high"] = "high"
    budget_low: int = Field(2000, ge=512, le=64000)
    budget_medium: int = Field(8000, ge=512, le=64000)
    budget_high: int = Field(16000, ge=512, le=64000)
    health_check: bool = True


class AgentModelOverride(BaseModel):
    """per-agent 覆盖。

    `model`: fast/standard/heavy 档位别名，或具体模型名（如 'claude-opus-4.8'）
    `thinking`: 显式 thinking 强度（覆盖档位默认）
    """

    model: Optional[str] = None
    thinking: Optional[Literal["off", "low", "medium", "high"]] = None


_TIER_ALIASES = ("fast", "standard", "heavy")


class ModelsConfig(BaseModel):
    """模型分层 + 思考默认 + per-Agent 覆盖。"""

    fast: str
    standard: str
    heavy: str
    thinking: ThinkingDefaults = Field(default_factory=ThinkingDefaults)
    agents: dict[str, AgentModelOverride] = Field(default_factory=dict)

    def resolve_agent(self, agent_name: str) -> tuple[str, str, Optional[str]]:
        """返回 (model_name, thinking, tier_label)。

        agent_name 可带 [xxx] 后缀，匹配时取前缀。
        model 解析：档位别名→对应档位模型；其他字符串→当具体模型名；未配→fallback standard + WARN。
        thinking 解析：override.thinking 显式→用它；否则档位别名→thinking.<tier>；具体模型名→"off"。
        """
        key = agent_name.split("[", 1)[0]
        override = self.agents.get(key)
        if override is None:
            logger.warning(
                "ModelsConfig.resolve_agent: agent %r 未配置，fallback standard 档", key,
            )
            return self.standard, self.thinking.standard, "standard"

        spec = override.model or "standard"
        if spec in _TIER_ALIASES:
            tier = spec
            model_name = getattr(self, tier)
            default_thinking = getattr(self.thinking, tier)
        else:
            tier = None
            model_name = spec
            default_thinking = "off"

        thinking = override.thinking or default_thinking
        return model_name, thinking, tier


# ============================================================
# 缓存配置（Agent 层断点续跑 / Tool 层 API 去重 / prompt 预热）
# ============================================================
class AgentCachePolicy(BaseModel):
    enabled: bool = True
    ttl: str = "1d"  # 支持 "30m" / "1h" / "1d" / "7d" / 秒数字符串


class ToolCachePolicy(BaseModel):
    enabled: bool = True
    ttl: str = "1h"


class AgentCacheSection(BaseModel):
    enabled: bool = True
    default_ttl: str = "1d"
    agents: dict[str, AgentCachePolicy] = Field(default_factory=dict)


class ToolCacheSection(BaseModel):
    enabled: bool = True
    default_ttl: str = "1h"
    tools: dict[str, ToolCachePolicy] = Field(default_factory=dict)


class PrewarmConfig(BaseModel):
    """Anthropic prompt cache 预热的分布式锁配置。"""

    enabled: bool = True
    ttl_seconds: int = Field(60, ge=1, le=600)
    lock_root: str = "/tmp"


class CacheConfig(BaseModel):
    """缓存配置。Agent 层用于断点续跑、Tool 层用于 API 去重。"""

    enabled: bool = True
    root: str = ".cache"
    strict: bool = False
    agent: AgentCacheSection = Field(default_factory=AgentCacheSection)
    tool: ToolCacheSection = Field(default_factory=ToolCacheSection)
    prewarm: PrewarmConfig = Field(default_factory=PrewarmConfig)
    # 多轮对话 prompt 缓存 TTL 升 1h（块B + 对话历史一起扛过问答间隔；tools/块A 本就 1h）。
    # 关掉 → 回 5min 默认。CLI 据此向 stream_turn 透传 cache_ttl。
    conversation_cache_1h: bool = True


class AppSettings(BaseModel):
    # provider 名（须在 config/providers.yaml 注册）；决定 LLM base_url + key 池。
    provider: str = Field(..., min_length=1)
    models: ModelsConfig
    max_iterations: int = Field(8, ge=1, le=20)
    temperature: float = Field(0.3, ge=0.0, le=2.0)
    log_level: str = "INFO"
    cache: CacheConfig = Field(default_factory=CacheConfig)


class AppContext(BaseModel):
    """聚合所有配置 + 敏感信息，启动时构造一次，沿用全程。"""

    env: str = "dev"
    settings: Settings
    app: AppSettings
    # 可选用户画像（自由 dict，注入块A system_prefix）。无 config/user_profile.yaml 时为 None。
    user_profile: Optional[dict] = None

    model_config = {"arbitrary_types_allowed": True}


# ============================================================
# LLM Provider 注册表（config/providers.yaml，入 git）
# ============================================================
class ModelPricing(BaseModel):
    """单个模型的计价（美元 / 每 100 万 token，输入输出分开）。"""

    input_per_1m: float = Field(..., ge=0)
    output_per_1m: float = Field(..., ge=0)


class ProviderEntry(BaseModel):
    """单个 provider 的协议端点 + 可对话模型列表 + 计价表。"""

    openai_base_url: str = Field(..., min_length=1)
    # 留空 "" → build_llm_client 尝试从 openai_base_url 剥 /v1 推导。
    anthropic_base_url: str = ""
    models: list[str] = Field(default_factory=list)
    # 模型 id → 计价（估算花费；缺失则该模型成本算 0）。
    pricing: dict[str, ModelPricing] = Field(default_factory=dict)
    # 必须用 adaptive thinking 才会返回思考摘要的模型 id（Opus 4.7+）。
    adaptive_thinking_models: list[str] = Field(default_factory=list)


class ProvidersConfig(BaseModel):
    providers: dict[str, ProviderEntry]
    # 美元 → 人民币汇率（成本同时展示 $ 与 ¥）。
    usd_to_rmb: float = Field(default=7.1, gt=0)


@lru_cache(maxsize=4)
def load_providers(config_dir: Optional[Path] = None) -> ProvidersConfig:
    """加载 config/providers.yaml → ProvidersConfig（缺文件/格式错 fail-fast）。"""
    cdir = config_dir or CONFIG_DIR
    path = cdir / "providers.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"Provider 注册表不存在: {path}（从 providers.example.yaml 复制）"
        )
    return ProvidersConfig(**_load_yaml(path))


def resolve_provider_endpoints(
    provider: str, *, config_dir: Optional[Path] = None
) -> tuple[str, str]:
    """provider 名 → (openai_base_url, anthropic_base_url)。未知 provider fail-fast。"""
    cfg = load_providers(config_dir)
    entry = cfg.providers.get(provider)
    if entry is None:
        known = ", ".join(sorted(cfg.providers)) or "(空)"
        raise ValueError(f"未知 provider: {provider!r}（providers.yaml 已注册: {known}）")
    return entry.openai_base_url, entry.anthropic_base_url


def model_needs_adaptive_thinking(model: str) -> bool:
    """该模型是否必须用 adaptive thinking 才能拿回思考摘要（providers.yaml 配置驱动）。

    全 provider 扫描 `adaptive_thinking_models`；匹配用全名 + 末段兜底。
    配置缺失/加载失败 → False（降级 enabled，不抛）。
    """
    name = (model or "").strip()
    if not name:
        return False
    suffix = name.split("/", 1)[1] if "/" in name else name
    try:
        cfg = load_providers()
    except Exception as e:  # noqa: BLE001
        logger.debug("load_providers 失败，adaptive 判定降级为 False：%s", e)
        return False
    for entry in cfg.providers.values():
        for m in entry.adaptive_thinking_models:
            if name == m or suffix == (m.split("/", 1)[1] if "/" in m else m):
                return True
    return False


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def _load_app_settings(cdir: Path, env: str) -> AppSettings:
    """直读 settings.<env>.yaml（无 base 合并）。所见即所得。"""
    path = cdir / f"settings.{env}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    return AppSettings(**_load_yaml(path))


# env 名称合法字符（防路径穿越，仅允许小写字母/数字/下划线/连字符）
_ENV_NAME_RE = _re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def _validate_env_name(env: str) -> None:
    if not env or not _ENV_NAME_RE.match(env):
        raise ValueError(
            f"非法 env 名: {env!r}（仅允许 [a-z0-9_-]，首字符必须为字母/数字）"
        )


def list_available_envs(config_dir: Optional[Path] = None) -> list[str]:
    """扫描 config/ 下所有 settings.<env>.yaml 返回可用 env 名列表（CLI 提示用）。"""
    cdir = config_dir or CONFIG_DIR
    envs = []
    for p in cdir.glob("settings.*.yaml"):
        name = p.stem.removeprefix("settings.")
        if name and _ENV_NAME_RE.match(name):
            envs.append(name)
    return sorted(envs)


@lru_cache(maxsize=8)
def load_config(
    config_dir: Optional[Path] = None,
    env: str = "dev",
) -> AppContext:
    """一次性加载并校验所有配置。失败立即抛 ValidationError / FileNotFoundError。

    最小必需文件：config/settings.<env>.yaml + config/providers.yaml + config/<provider>.keys.yaml。
    config/user_profile.yaml 可选（存在则作为自由 dict 注入块A）。
    """
    _validate_env_name(env)
    cdir = config_dir or CONFIG_DIR

    settings_yaml = cdir / f"settings.{env}.yaml"
    if not settings_yaml.exists():
        available = list_available_envs(cdir)
        raise FileNotFoundError(
            f"找不到 env 配置: {settings_yaml}\n"
            f"可用 env: {available}\n"
            f"新增 env 需创建 config/settings.<env>.yaml（含 provider 字段）"
        )

    profile_path = cdir / "user_profile.yaml"
    user_profile = _load_yaml(profile_path) if profile_path.exists() else None

    return AppContext(
        env=env,
        settings=_build_settings(env),
        app=_load_app_settings(cdir, env),
        user_profile=user_profile,
    )
