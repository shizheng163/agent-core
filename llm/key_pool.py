"""LLM Key 池（Phase 4 v2）：跨进程 flock 抢 key，按 provider 维度组织。

设计：
- 配置文件按 provider 分：`config/<provider>.keys.yaml`（`poe`/`deepseek`/...）。
  文件名前缀即 provider，内容只需 `keys: [{key: ..., alias: ...}, ...]`。
- provider 由 `settings.<env>.yaml::provider` 选定（base_url 从 `config/providers.yaml`
  解析）；`detect_provider(base_url)` 为旧路径保留，主链路不再使用。
- pipeline 入口由 provider → `acquire(provider)` 抢一个 key；
  全部被占用 → `KeyPoolExhausted`（**不排队**）。
- 锁文件：`<lock_root>/alpharadar_key_<provider>_<alias_slug>.lock`
  跨 env（dev/prod）共用同一 provider 池，锁也共用。
- 日志只 echo `alias`（业务别名）；key 本体永不出现。
"""
from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import yaml

logger = logging.getLogger(__name__)


class KeyPoolError(Exception):
    """Key 池基础异常。"""


class KeyPoolConfigError(KeyPoolError):
    """配置文件缺失 / 格式错 / base_url 无法识别 provider。"""


class KeyPoolExhausted(KeyPoolError):
    """所有 key 都被占用。"""


@dataclass(frozen=True)
class KeyEntry:
    key: str
    alias: str
    provider: str


@dataclass
class KeyLease:
    entry: KeyEntry
    _lock_fd: int | None        # None = 无锁租约（pin_first 的兜底，见 acquire）
    _lock_path: Path | None

    @property
    def key(self) -> str:
        return self.entry.key

    @property
    def alias(self) -> str:
        return self.entry.alias

    @property
    def provider(self) -> str:
        return self.entry.provider

    def release(self) -> None:
        if self._lock_fd is None:
            return  # 无锁租约：无需释放
        try:
            fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(self._lock_fd)
        except OSError:
            pass


# base_url 关键字 → provider；按出现顺序匹配，先命中即返回
_PROVIDER_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("poe.com", "poe"),
    ("openrouter", "openrouter"),
    ("deepseek", "deepseek"),
    ("api.openai.com", "openai"),
    ("anthropic", "anthropic"),
)


def detect_provider(base_url: str | None) -> str:
    """根据 base_url 关键字识别 provider；未匹配抛 KeyPoolConfigError。"""
    url = (base_url or "").lower().strip()
    if not url:
        raise KeyPoolConfigError("base_url 为空，无法识别 provider")
    for kw, prov in _PROVIDER_KEYWORDS:
        if kw in url:
            return prov
    raise KeyPoolConfigError(
        f"base_url 未匹配任何 provider 关键字: {base_url!r}（已知: "
        + ", ".join(p for _, p in _PROVIDER_KEYWORDS) + ")"
    )


_ALIAS_SLUG_RE = re.compile(r"[^a-zA-Z0-9_\-]+")
_PROVIDER_RE = re.compile(r"^[a-z][a-z0-9_-]*$")


def _alias_slug(alias: str) -> str:
    s = _ALIAS_SLUG_RE.sub("_", alias).strip("_")
    return s or "anon"


def _validate_provider(provider: str) -> None:
    if not provider or not _PROVIDER_RE.match(provider):
        raise KeyPoolConfigError(
            f"非法 provider 名: {provider!r}（仅允许 [a-z0-9_-]，首字符必须小写字母）"
        )


def _default_config_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "config"


def _config_path(provider: str, config_dir: Path | None = None) -> Path:
    cdir = config_dir or _default_config_dir()
    return cdir / f"{provider}.keys.yaml"


def _legacy_yaml_path(provider: str, config_dir: Path | None = None) -> Path:
    """v0.36 旧命名 `llm_key_pool.<provider>.yaml`，仅用于迁移提示。"""
    cdir = config_dir or _default_config_dir()
    return cdir / f"llm_key_pool.{provider}.yaml"


def load_pool(provider: str, *, config_dir: Path | None = None) -> list[KeyEntry]:
    """加载 `config/<provider>.keys.yaml` → entries。

    YAML 结构：
        keys:
          - {key: sk-xxx, alias: alpharadar-prod-1}
    """
    _validate_provider(provider)
    path = _config_path(provider, config_dir)
    if not path.exists():
        legacy = _legacy_yaml_path(provider, config_dir)
        if legacy.exists():
            raise KeyPoolConfigError(
                f"Key 池已改名为 {path.name}，但仍找到旧命名 {legacy.name}。"
                f"请 `git mv {legacy.name} {path.name}`（或手动改名）。"
            )
        raise KeyPoolConfigError(
            f"Key 池配置不存在: {path}（provider={provider}，"
            f"请创建该文件，或在 settings.<env>.yaml::provider 选有池配置的 provider）"
        )
    try:
        raw = yaml.safe_load(path.read_text("utf-8")) or {}
    except yaml.YAMLError as e:
        raise KeyPoolConfigError(f"Key 池 YAML 解析失败: {path}: {e}") from e
    if not isinstance(raw, dict):
        raise KeyPoolConfigError(f"Key 池 YAML 顶层需为 dict: {path}")

    raw_keys = raw.get("keys") or []
    if not isinstance(raw_keys, list) or not raw_keys:
        raise KeyPoolConfigError(f"Key 池缺少 keys 列表: {path}")

    entries: list[KeyEntry] = []
    seen_aliases: set[str] = set()
    for i, item in enumerate(raw_keys):
        if not isinstance(item, dict):
            raise KeyPoolConfigError(f"{path}: keys[{i}] 不是对象: {item!r}")
        k = (item.get("key") or "").strip()
        a = (item.get("alias") or "").strip()
        if not k or not a:
            raise KeyPoolConfigError(f"{path}: keys[{i}] 缺少 key/alias: alias={a!r}")
        if a in seen_aliases:
            raise KeyPoolConfigError(f"{path}: keys[{i}] alias 重复: {a!r}")
        seen_aliases.add(a)
        entries.append(KeyEntry(key=k, alias=a, provider=provider))
    return entries


def list_pool_sizes(*, config_dir: Path | None = None) -> dict[str, int]:
    """扫所有 `<provider>.keys.yaml` 返回 {provider: size}。文件错误静默跳过。

    供 WebUI 启动时算总容量（max_workers = sum(sizes.values())）。
    """
    cdir = config_dir or _default_config_dir()
    result: dict[str, int] = {}
    if not cdir.exists():
        return result
    for path in cdir.glob("*.keys.yaml"):
        provider = path.name.removesuffix(".keys.yaml")
        if provider == "keys.example" or provider == "example":
            continue
        if not _PROVIDER_RE.match(provider):
            continue
        try:
            entries = load_pool(provider, config_dir=cdir)
        except KeyPoolConfigError as e:
            logger.warning("list_pool_sizes: 跳过 %s (%s)", path.name, e)
            continue
        result[provider] = len(entries)
    return result


def _try_lock(entry: "KeyEntry", root: Path, provider: str) -> KeyLease | None:
    """尝试 flock 一个 entry：成功→KeyLease，被占/出错→None。"""
    lock_path = root / f"alpharadar_key_{provider}_{_alias_slug(entry.alias)}.lock"
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    except OSError as e:
        logger.warning("key pool lock open failed (%s): %s", lock_path, e)
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, OSError):
        try:
            os.close(fd)
        except OSError:
            pass
        return None
    logger.info("🔑 key pool acquired | provider=%s | alias=%s", provider, entry.alias)
    return KeyLease(entry=entry, _lock_fd=fd, _lock_path=lock_path)


def _sticky_index(pin_key: str, n: int) -> int:
    """把 pin_key 稳定映射到 [0, n) 的一个下标。

    用 blake2b（非内建 `hash()`：后者受 PYTHONHASHSEED 影响、每进程变、跨重启不稳，
    会让同一会话重启后落到别的 key、丢缓存）。同一 pin_key 在任何进程/任何机器恒定同值。
    """
    if n <= 1:
        return 0
    h = hashlib.blake2b(pin_key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big") % n


def _pin_entry(entry: "KeyEntry", root: Path, provider: str) -> KeyLease:
    """钉死返回指定 entry：先试 flock，锁不到也**不换 key**——无锁复用同一项以保缓存命中。

    Anthropic 缓存按 key/org 作用域，换 key 就丢命中；故钉选场景宁可放弃互斥也不轮询其它 key。
    """
    lease = _try_lock(entry, root, provider)
    if lease is not None:
        return lease
    logger.info(
        "pin: provider=%s 选中 key(%s) 已被占，无锁复用以保缓存命中", provider, entry.alias
    )
    return KeyLease(entry=entry, _lock_fd=None, _lock_path=None)


def acquire(
    provider: str,
    *,
    config_dir: Path | None = None,
    lock_root: str = "/tmp",
    pin_first: bool = False,
    pin_key: str | None = None,
) -> KeyLease:
    """从 provider 对应的池抢一个 key。

    遍历 entries 顺序试 `flock(LOCK_EX | LOCK_NB)`：抢到→KeyLease，全失败→KeyPoolExhausted。

    pin_key=<稳定标识>（盘中 chat/summary 用，**优先级高于 pin_first**）：把会话稳定映射到池里
    **一把固定 key**（`entries[_sticky_index(pin_key, n)]`）。同一会话跨轮恒定同 key 保缓存命中；
    不同会话经哈希**摊到多把 key**，各自缓存域互不打扰——避免「所有会话挤一把 key、并发时把彼此
    前缀挤出缓存」的冷写。选中 key 被占也不换（同 pin_first 回退语义）。

    pin_first=True：**永远返回 entries[0]，绝不换 key**（保留供无 session 标识的钉选场景）。
    Anthropic 缓存按 key/org 作用域，换 key 就丢命中。两者都先试 flock（让并发 premarket 轮询跳过），
    锁不到则无锁复用同一项（缓存命中优先于互斥，最多是限速风险、不破缓存）。
    """
    entries = load_pool(provider, config_dir=config_dir)
    root = Path(lock_root)
    root.mkdir(parents=True, exist_ok=True)

    if pin_key is not None:
        if not entries:
            raise KeyPoolExhausted(f"provider={provider} key 池为空")
        entry = entries[_sticky_index(pin_key, len(entries))]
        logger.info(
            "pin_key: provider=%s session=%s → key(%s)", provider, pin_key, entry.alias
        )
        return _pin_entry(entry, root, provider)

    if pin_first:
        if not entries:
            raise KeyPoolExhausted(f"provider={provider} key 池为空")
        return _pin_entry(entries[0], root, provider)

    for entry in entries:
        lease = _try_lock(entry, root, provider)
        if lease is not None:
            return lease

    raise KeyPoolExhausted(
        f"provider={provider} key 池耗尽（{len(entries)} 个 key 全部被占用）"
    )


@contextmanager
def lease(
    provider: str,
    *,
    config_dir: Path | None = None,
    lock_root: str = "/tmp",
) -> Iterator[KeyLease]:
    lz = acquire(provider, config_dir=config_dir, lock_root=lock_root)
    try:
        yield lz
    finally:
        lz.release()
