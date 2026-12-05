"""凭据与运行配置。

key 的解析顺序（先找到先用）：
  1. 环境变量 DEEPSEEK_API_KEY
  2. 项目目录下的 .env 文件（KEY=sk-...）
  3. ~/.config/deeplexity/key（一行）
  4. 交互式输入（终端里第一次跑时提示，可选存到 ~/.config/deeplexity/key）

不打印 key，不写日志，不落盘到项目目录。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

BASE_URL = "https://api.deepseek.com"

DEFAULT_CHAT_MODEL = "deepseek-flash"
DEFAULT_PROVIDER_LABEL = "deepseek"

# 用户级配置目录，与项目目录分开：项目可能被 git 跟踪，家目录不会
USER_CONFIG_DIR = Path.home() / ".config" / "deeplexity"
USER_KEY_FILE = USER_CONFIG_DIR / "key"


class MissingKey(RuntimeError):
    pass


def _read_first_line(p: Path) -> str | None:
    try:
        if not p.exists():
            return None
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                return line
    except OSError:
        return None
    return None


def _from_dotenv() -> str | None:
    """项目根目录的 .env。方便团队/CI，也方便临时换 key。"""
    p = Path(__file__).resolve().parent.parent / ".env"
    if not p.exists():
        return None
    try:
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            if k.strip() in ("DEEPSEEK_API_KEY", "DEEPLEXITY_API_KEY"):
                v = v.strip().strip("\"'")
                if v.startswith("sk-"):
                    return v
    except OSError:
        return None
    return None


def _prompt_for_key() -> str | None:
    """交互式输入。只在真正连终端时问，管道/脚本调用直接放弃。

    存不存由用户决定——默认不存，下次还会问。
    """
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None

    print("", file=sys.stderr)
    print("需要 DeepSeek API key（https://platform.deepseek.com/api_keys）", file=sys.stderr)
    try:
        key = input("粘贴 key（输入不回显）: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("", file=sys.stderr)
        return None

    if not key.startswith("sk-"):
        print("格式不像 DeepSeek key（应以 sk- 开头），跳过。", file=sys.stderr)
        return None

    try:
        ans = input(f"存到 {USER_KEY_FILE} 供以后使用？[y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        ans = ""

    if ans in ("y", "yes"):
        try:
            USER_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            USER_KEY_FILE.write_text(key + "\n", encoding="utf-8")
            USER_KEY_FILE.chmod(0o600)
            print(f"已保存到 {USER_KEY_FILE}（权限 600）", file=sys.stderr)
        except OSError as e:
            print(f"保存失败（不影响本次使用）：{e}", file=sys.stderr)

    return key


def resolve_api_key(*, allow_prompt: bool = True) -> str:
    env = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if env.startswith("sk-"):
        return env

    v = _from_dotenv()
    if v:
        return v

    v = _read_first_line(USER_KEY_FILE)
    if v and v.startswith("sk-"):
        return v

    if allow_prompt:
        v = _prompt_for_key()
        if v:
            return v

    raise MissingKey(
        "找不到 DeepSeek API key。用以下任一方式配置：\n"
        "  1. export DEEPSEEK_API_KEY=sk-...\n"
        "  2. 在项目根目录建 .env，写 DEEPSEEK_API_KEY=sk-...\n"
        "  3. 写入 ~/.config/deeplexity/key（一行）\n"
        "  4. 直接运行 ./dp，会提示你粘贴"
    )


def key_hint() -> str:
    """只用于诊断输出，绝不返回完整 key。"""
    try:
        k = resolve_api_key(allow_prompt=False)
    except MissingKey:
        return "未配置"
    return f"{k[:6]}…{k[-4:]}"


def data_dir() -> Path:
    env = os.environ.get("DEEPLEXITY_DATA", "").strip()
    p = Path(env) if env else Path(__file__).resolve().parent.parent / "data"
    p.mkdir(parents=True, exist_ok=True)
    return p
