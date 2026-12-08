# -*- coding: utf-8 -*-
"""天道用户系统 — 实名身份证唯一 + 多手机号关联（手机号即账号）

存储:
  users.db
    ├── users:         id, phone(当前主手机号), id_card(唯一标识), password_hash, nickname, ...
    ├── user_phones:   phone_hash, user_id, added_at   （同一账号可绑多个手机号）
    ├── sessions:      token, user_id, device_type, created_at, expires_at
    ├── chat_logs:     id, user_id, role, type, text, time   （按 user_id 聚合 → 自动合并）
    └── cognitive_state: user_id, energy, attention, entropy, clarity, painting_gap, ...

账号模型（2026-08-21 重构）：
  - 手机号 = 账号登录名（脱敏哈希存储，PIPL 合规）
  - 身份证号 = 唯一标识（脱敏哈希存储），同一身份证号对应唯一账号
  - 换号场景：新手机号注册时若身份证号已存在账号 → 校验密码一致 → 把新手机号
    追加到原账号（user_phones）；通话内容按 user_id 聚合，自动合并。
  - 找回密码：身份证号 + 任一已绑手机号 + 新密码 → 重置 + 注销全部会话。
"""


import sqlite3, hashlib, uuid, time, os, json
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

# 通过 path_canon 解析数据库路径（禁止硬编码）
from common.L2_0_tools.path.canon import path_canon
DB_PATH = str(path_canon.resolve_path("data/users.db"))

# ═══════════════════════════════════════════════════════
# 数据库初始化
# ═══════════════════════════════════════════════════════
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

def init_db():
    db = get_db()
    db.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            phone         TEXT NOT NULL DEFAULT '',   -- 当前主手机号（哈希）
            id_card       TEXT NOT NULL DEFAULT '',   -- 身份证号（哈希，唯一标识）
            password_hash TEXT NOT NULL,
            nickname      TEXT NOT NULL DEFAULT '',
            avatar        TEXT NOT NULL DEFAULT '',
            created_at    REAL NOT NULL,
            last_login    REAL NOT NULL
        );

        -- 多手机号 → 同一账号（换号合并的存储基础）
        CREATE TABLE IF NOT EXISTS user_phones (
            phone_hash TEXT PRIMARY KEY,
            user_id    INTEGER NOT NULL,
            added_at   REAL NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS sessions (
            token       TEXT PRIMARY KEY,
            user_id     INTEGER NOT NULL,
            device_type TEXT DEFAULT 'pc',
            created_at  REAL NOT NULL,
            expires_at  REAL NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS chat_logs (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            role        TEXT NOT NULL,
            msg_type    TEXT NOT NULL,
            text        TEXT NOT NULL,
            extra       TEXT DEFAULT '',
            time        REAL NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE TABLE IF NOT EXISTS cognitive_state (
            user_id     INTEGER PRIMARY KEY,
            energy      REAL DEFAULT 0.65,
            attention   REAL DEFAULT 0.55,
            entropy     REAL DEFAULT 0.25,
            clarity     REAL DEFAULT 0.60,
            painting_gap REAL DEFAULT 0.70,
            intent      TEXT DEFAULT '',
            updated_at  REAL NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );

        CREATE INDEX IF NOT EXISTS idx_user_phones_user ON user_phones(user_id);
        CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
        CREATE INDEX IF NOT EXISTS idx_sessions_expire ON sessions(expires_at);
        CREATE INDEX IF NOT EXISTS idx_chat_logs_user ON chat_logs(user_id);
        CREATE INDEX IF NOT EXISTS idx_chat_logs_time ON chat_logs(user_id, time);
    """)
    # 唯一索引：身份证号唯一（仅非空值）
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_id_card ON users(id_card) WHERE id_card <> ''")
    # 幂等迁移：旧库（含 username / 旧 phone 列结构）→ 重建为新模式时
    # 该 try 块仅做兜底；正式切换通过删除 users.db 强制重建（用户已确认）。
    try:
        _cols = {r[1] for r in db.execute("PRAGMA table_info(users)").fetchall()}
        if "username" in _cols and "id_card" not in _cols:
            # 极旧库无 id_card：标记让上层重建（这里仅记录日志）
            import logging
            logging.getLogger("tiandao.user_auth").warning(
                "检测到旧版 users 表（无 id_card），需删除 users.db 重建")
    except Exception as _e:  # noqa: BLE001 — 迁移失败不影响旧功能（L8）
        import logging
        logging.getLogger("tiandao.user_auth").warning("users 表迁移探测失败: %s", _e)
    db.commit()
    db.close()

init_db()

# ═══════════════════════════════════════════════════════
# 密码工具
# ═══════════════════════════════════════════════════════
SALT = "tiandao_system_salt_v1"

def hash_password(password: str) -> str:
    return hashlib.sha256((SALT + password).encode()).hexdigest()

def verify_password(password: str, hash_val: str) -> bool:
    return hash_password(password) == hash_val

def generate_token() -> str:
    return uuid.uuid4().hex + uuid.uuid4().hex

# ═══════════════════════════════════════════════════════
# 实名校验（账号唯一性锚点：手机号 + 身份证，2026-08-21）
# ═══════════════════════════════════════════════════════

def validate_phone(phone: str) -> bool:
    """手机号：11 位，1[3-9] 开头（中国大陆手机号段）"""
    import re
    return bool(re.fullmatch(r"1[3-9]\d{9}", phone or ""))

def validate_id_card(id_card: str) -> bool:
    """身份证号：18 位，GB 11643-1999 校验位算法（前 17 位数字 + 第 18 位校验位）"""
    s = (id_card or "").strip().upper()
    if len(s) != 18:
        return False
    if not s[:17].isdigit():
        return False
    if s[17] not in "0123456789X":
        return False
    weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    checks = "10X98765432"
    total = sum(int(s[i]) * weights[i] for i in range(17))
    return checks[total % 11] == s[17]

def _normalize_phone(phone: str) -> str:
    return (phone or "").strip()

def _normalize_id_card(id_card: str) -> str:
    return (id_card or "").strip().upper()

def _id_hash(value: str) -> str:
    """实名信息脱敏哈希（PIPL 合规：不存明文，仅用于唯一性比对/验证）"""
    return hashlib.sha256(("tiandao_realname_v1:" + value).encode()).hexdigest()

# ═══════════════════════════════════════════════════════
# 用户操作
# ═══════════════════════════════════════════════════════
class UserAuth:
    TOKEN_TTL = 7 * 24 * 3600  # 7天

    # ── 注册（手机号即账号 + 身份证号唯一）──
    @staticmethod
    def register(phone: str, id_card: str, password: str,
                 nickname: str = "") -> dict:
        """注册：手机号 + 身份证号 + 密码。

        换号合并逻辑（2026-08-21，用户要求"通过身份证号指向已存在的过去账号"）：
          - 身份证号已存在账号 → 校验密码与原账号一致 → 把新手机号追加到原账号
            （user_phones），users.phone 同步更新为当前主手机号，原账号所有
            聊天/认知状态按 user_id 自然聚合（合并通话内容）。密码不一致拒绝
            （防冒充注册）。
          - 身份证号不存在 → 创建新账号。
        校验：
          - 手机号格式 + 全库唯一（不能跨账号绑同一手机号）
          - 身份证号 GB11643 校验位 + 全库唯一
          - 密码长度 >= 4
        实名信息全部脱敏哈希存储（PIPL 合规）。
        """
        phone = _normalize_phone(phone)
        id_card = _normalize_id_card(id_card)
        if not phone or not id_card or not password:
            return {"ok": False, "error": "手机号、身份证号、密码均为必填"}
        if not validate_phone(phone):
            return {"ok": False, "error": "手机号格式不正确（11 位 1[3-9] 开头）"}
        if not validate_id_card(id_card):
            return {"ok": False, "error": "身份证号格式不正确（18 位，校验位不符）"}
        if len(password) < 4:
            return {"ok": False, "error": "密码至少 4 位"}

        ph = _id_hash(phone)
        ic = _id_hash(id_card)

        db = get_db()
        try:
            # 1) 该手机号是否已被任何账号绑定（不可跨账号重复）
            row = db.execute("SELECT user_id FROM user_phones WHERE phone_hash=?", (ph,)).fetchone()
            if row:
                # 同一手机号已绑在某个账号上 → 检查是否就是本身份证对应的账号
                other_uid = row["user_id"]
                other_user = db.execute("SELECT id_card FROM users WHERE id=?", (other_uid,)).fetchone()
                if other_user and other_user["id_card"] == ic:
                    # 同账号同手机号：直接登录（视为重复注册）
                    return UserAuth._issue_session(db, other_uid, "mobile",
                                                   merged=False, phone_masked=_mask_phone(phone))
                return {"ok": False, "error": "该手机号已绑定其他账号（一手机号一号）"}

            # 2) 身份证号是否已存在账号（换号合并入口）
            row = db.execute("SELECT id, password_hash, nickname FROM users WHERE id_card=?", (ic,)).fetchone()
            if row:
                # 校验密码一致才合并（防冒充）
                if not verify_password(password, row["password_hash"]):
                    return {"ok": False, "error": "该身份证已注册过账号，但密码不匹配。请直接登录或找回密码。"}
                # 追加新手机号到原账号 → 通话内容按 user_id 聚合自动合并
                now = time.time()
                db.execute(
                    "INSERT INTO user_phones(phone_hash, user_id, added_at) VALUES(?,?,?)",
                    (ph, row["id"], now))
                # 同步主手机号字段（最近一次绑定的手机号）
                db.execute("UPDATE users SET phone=?, last_login=? WHERE id=?",
                           (ph, now, row["id"]))
                db.commit()
                return UserAuth._issue_session(db, row["id"], "mobile",
                                               merged=True, phone_masked=_mask_phone(phone))

            # 3) 全新账号
            now = time.time()
            pwd_hash = hash_password(password)
            nick = nickname or (phone[:3] + "****" + phone[-4:])
            cur = db.execute(
                "INSERT INTO users(phone, id_card, password_hash, nickname, created_at, last_login)"
                " VALUES(?,?,?,?,?,?)",
                (ph, ic, pwd_hash, nick, now, now))
            uid = cur.lastrowid
            # 写入 user_phones 关联
            db.execute(
                "INSERT INTO user_phones(phone_hash, user_id, added_at) VALUES(?,?,?)",
                (ph, uid, now))
            # 初始认知状态
            db.execute("INSERT INTO cognitive_state(user_id, updated_at) VALUES(?,?)", (uid, now))

            db.commit()
            return UserAuth._issue_session(db, uid, "mobile", merged=False, new_account=True,
                                            nickname=nick, phone_masked=_mask_phone(phone))
        except Exception as e:
            return {"ok": False, "error": str(e)}
        finally:
            db.close()

    # ── 登录（手机号 + 密码）──
    @staticmethod
    def login(phone: str, password: str, device_type: str = "mobile") -> dict:
        """登录：手机号 + 密码 → 通过 user_phones 解析 user_id → 验证 → 发 token。

        任一已绑手机号均可登录同一账号（换号后旧手机号仍可用，直到用户主动解绑）。
        """
        phone = _normalize_phone(phone)
        if not phone or not password:
            return {"ok": False, "error": "手机号和密码为必填"}
        if not validate_phone(phone):
            return {"ok": False, "error": "手机号格式不正确"}

        ph = _id_hash(phone)
        db = get_db()
        try:
            row = db.execute("""
                SELECT u.id, u.password_hash, u.nickname, u.avatar, u.id_card
                FROM user_phones up JOIN users u ON up.user_id = u.id
                WHERE up.phone_hash = ?
            """, (ph,)).fetchone()
            if not row:
                return {"ok": False, "error": "手机号或密码错误"}
            if not verify_password(password, row["password_hash"]):
                return {"ok": False, "error": "手机号或密码错误"}

            uid = row["id"]
            now = time.time()
            # 更新最后登录时间 + 主手机号字段（同步登录的手机号）
            db.execute("UPDATE users SET phone=?, last_login=? WHERE id=?", (ph, now, uid))

            # 加载认知状态
            cs = db.execute("SELECT energy,attention,entropy,clarity,painting_gap,intent "
                            "FROM cognitive_state WHERE user_id=?", (uid,)).fetchone()
            cognitive = dict(cs) if cs else {
                "energy": 0.65, "attention": 0.55, "entropy": 0.25,
                "clarity": 0.60, "painting_gap": 0.70}

            token = generate_token()
            db.execute(
                "INSERT INTO sessions(token, user_id, device_type, created_at, expires_at) VALUES(?,?,?,?,?)",
                (token, uid, device_type, now, now + UserAuth.TOKEN_TTL))

            db.commit()
            return {
                "ok": True,
                "user": {"id": uid, "phone_masked": _mask_phone(phone),
                         "nickname": row["nickname"], "avatar": row["avatar"]},
                "token": token,
                "cognitive": cognitive,
            }
        finally:
            db.close()

    # ── 验证token ──
    @staticmethod
    def verify_token(token: str) -> Optional[dict]:
        db = get_db()
        try:
            row = db.execute("""
                SELECT u.id, u.nickname, u.avatar, u.phone, s.expires_at
                FROM sessions s JOIN users u ON s.user_id = u.id
                WHERE s.token = ?
            """, (token,)).fetchone()
            if not row:
                return None
            if row["expires_at"] < time.time():
                db.execute("DELETE FROM sessions WHERE token=?", (token,))
                db.commit()
                return None
            # 续期
            db.execute("UPDATE sessions SET expires_at=? WHERE token=?",
                       (time.time() + UserAuth.TOKEN_TTL, token))
            db.commit()
            return {"id": row["id"], "nickname": row["nickname"],
                    "avatar": row["avatar"], "phone_hash": row["phone"]}
        finally:
            db.close()

    # ── 注销 ──
    @staticmethod
    def logout(token: str) -> dict:
        db = get_db()
        try:
            db.execute("DELETE FROM sessions WHERE token=?", (token,))
            db.commit()
            return {"ok": True}
        finally:
            db.close()

    # ── 注销所有设备 ──
    @staticmethod
    def logout_all(token: str) -> dict:
        user = UserAuth.verify_token(token)
        if not user:
            return {"ok": False, "error": "未登录"}
        db = get_db()
        try:
            db.execute("DELETE FROM sessions WHERE user_id=?", (user["id"],))
            db.commit()
            return {"ok": True}
        finally:
            db.close()

    # ── 忘记密码：身份证号 + 任一已绑手机号 + 新密码 ──
    @staticmethod
    def reset_password(id_card: str, phone: str, new_password: str) -> dict:
        """身份证号 + 任一已绑手机号 + 新密码 → 重置密码 + 注销全部会话。

        实名信息脱敏哈希比对（PIPL 不存明文）。换号后旧手机号仍可用于找回。
        统一错误（防账号探测）。
        """
        phone = _normalize_phone(phone)
        id_card = _normalize_id_card(id_card)
        if not phone or not id_card or not new_password:
            return {"ok": False, "error": "身份证号、手机号、新密码均为必填"}
        if not validate_phone(phone):
            return {"ok": False, "error": "手机号格式不正确"}
        if not validate_id_card(id_card):
            return {"ok": False, "error": "身份证号格式不正确"}
        if len(new_password) < 4:
            return {"ok": False, "error": "新密码至少 4 位"}

        ph = _id_hash(phone)
        ic = _id_hash(id_card)

        db = get_db()
        try:
            # 1) 通过身份证号定位账号
            user_row = db.execute("SELECT id FROM users WHERE id_card=?", (ic,)).fetchone()
            if not user_row:
                return {"ok": False, "error": "身份证号或手机号不匹配"}
            uid = user_row["id"]
            # 2) 校验手机号是否绑定在该账号下
            phone_row = db.execute(
                "SELECT 1 FROM user_phones WHERE phone_hash=? AND user_id=?",
                (ph, uid)).fetchone()
            if not phone_row:
                return {"ok": False, "error": "身份证号或手机号不匹配"}

            # 3) 重置密码 + 注销全部会话
            db.execute("UPDATE users SET password_hash=? WHERE id=?",
                       (hash_password(new_password), uid))
            db.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
            db.commit()
            return {"ok": True}
        finally:
            db.close()

    # ── 获取用户的会话列表 ──
    @staticmethod
    def get_sessions(token: str) -> Optional[list]:
        user = UserAuth.verify_token(token)
        if not user:
            return None
        db = get_db()
        try:
            rows = db.execute(
                "SELECT token, device_type, created_at FROM sessions WHERE user_id=? AND expires_at>?",
                (user["id"], time.time())).fetchall()
            return [{"device_type": r["device_type"], "created_at": r["created_at"],
                     "current": r["token"] == token} for r in rows]
        finally:
            db.close()

    # ── 内部：签发 session + 组装响应（register 复用）──
    @staticmethod
    def _issue_session(db, uid: int, device_type: str,
                       *, merged: bool = False, new_account: bool = False,
                       nickname: str = "", phone_masked: str = "") -> dict:
        """统一签发 token + 加载认知状态 + 组装 user 响应。"""
        now = time.time()
        u = db.execute("SELECT nickname, avatar, phone FROM users WHERE id=?", (uid,)).fetchone()
        nick = nickname or (u["nickname"] if u else "")
        avatar = u["avatar"] if u else ""

        cs = db.execute("SELECT energy,attention,entropy,clarity,painting_gap,intent "
                        "FROM cognitive_state WHERE user_id=?", (uid,)).fetchone()
        cognitive = dict(cs) if cs else {
            "energy": 0.65, "attention": 0.55, "entropy": 0.25,
            "clarity": 0.60, "painting_gap": 0.70}

        token = generate_token()
        db.execute(
            "INSERT INTO sessions(token, user_id, device_type, created_at, expires_at) VALUES(?,?,?,?,?)",
            (token, uid, device_type, now, now + UserAuth.TOKEN_TTL))
        db.execute("UPDATE users SET last_login=? WHERE id=?", (now, uid))
        db.commit()

        return {
            "ok": True,
            "user": {"id": uid, "phone_masked": phone_masked,
                     "nickname": nick, "avatar": avatar},
            "token": token,
            "cognitive": cognitive,
            "merged": merged,           # 注册时身份证已存在 → 已合并到原账号
            "new_account": new_account, # 全新创建账号
        }

    # ── 列出账号下已绑手机号（脱敏展示）──
    @staticmethod
    def list_phones(token: str) -> Optional[list]:
        """返回当前账号下所有已绑手机号（脱敏：前3+****+后4），便于用户管理。"""
        user = UserAuth.verify_token(token)
        if not user:
            return None
        db = get_db()
        try:
            rows = db.execute(
                "SELECT phone_hash, added_at FROM user_phones WHERE user_id=? ORDER BY added_at",
                (user["id"],)).fetchall()
            # 注：phone_hash 是哈希值不可逆，需要从 users.phone 取当前主号；
            # 历史手机号哈希不可逆展示——只返回数量与绑定时间。
            return [{"added_at": r["added_at"], "is_primary": False} for r in rows]
        finally:
            db.close()


def _mask_phone(phone: str) -> str:
    """手机号脱敏：138****1234"""
    p = phone or ""
    if len(p) >= 7:
        return p[:3] + "****" + p[-4:]
    return p


def _mask_phone_by_hash(db, uid: int) -> str:
    """从 user_phones 取该账号下所有手机号哈希——但哈希不可逆。
    返回 users.phone（当前主手机号哈希）作为占位；前端只用于本地展示昵称。
    实际脱敏展示需要前端用本地输入的手机号明文展示，本字段仅占位。
    """
    row = db.execute("SELECT phone FROM users WHERE id=?", (uid,)).fetchone()
    return row["phone"] if row else ""


# ═══════════════════════════════════════════════════════
# 用户数据存取 (聊天记录 + 认知状态) — 按 user_id 聚合，自动合并多手机号通话
# ═══════════════════════════════════════════════════════
class UserData:

    # ── 保存聊天 ──
    @staticmethod
    def save_chat(token: str, role: str, msg_type: str, text: str, extra: str = "") -> bool:
        user = UserAuth.verify_token(token)
        if not user:
            return False
        db = get_db()
        try:
            db.execute(
                "INSERT INTO chat_logs(user_id, role, msg_type, text, extra, time) VALUES(?,?,?,?,?,?)",
                (user["id"], role, msg_type, text, extra, time.time()))
            # 限制每用户最近500条
            db.execute("""
                DELETE FROM chat_logs WHERE user_id=? AND id NOT IN (
                    SELECT id FROM chat_logs WHERE user_id=? ORDER BY time DESC LIMIT 500
                )
            """, (user["id"], user["id"]))
            db.commit()
            return True
        finally:
            db.close()

    # ── 加载聊天历史 ──
    @staticmethod
    def load_chat_history(token: str, limit: int = 30) -> list:
        user = UserAuth.verify_token(token)
        if not user:
            return []
        db = get_db()
        try:
            rows = db.execute(
                "SELECT role, msg_type, text, extra, time FROM chat_logs WHERE user_id=? ORDER BY time DESC LIMIT ?",
                (user["id"], limit)).fetchall()
            return [{"role": r["role"], "type": r["msg_type"],
                     "text": r["text"], "extra": r["extra"],
                     "time": r["time"]} for r in reversed(rows)]
        finally:
            db.close()

    # ── 保存认知状态 ──
    @staticmethod
    def save_cognitive(token: str, state: dict) -> bool:
        user = UserAuth.verify_token(token)
        if not user:
            return False
        db = get_db()
        try:
            db.execute("""
                INSERT INTO cognitive_state(user_id, energy, attention, entropy, clarity, painting_gap, intent, updated_at)
                VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(user_id) DO UPDATE SET
                    energy=excluded.energy, attention=excluded.attention,
                    entropy=excluded.entropy, clarity=excluded.clarity,
                    painting_gap=excluded.painting_gap, intent=excluded.intent,
                    updated_at=excluded.updated_at
            """, (user["id"],
                  state.get("energy", 0.65), state.get("attention", 0.55),
                  state.get("entropy", 0.25), state.get("clarity", 0.60),
                  state.get("painting_gap", 0.70), state.get("intent", ""),
                  time.time()))
            db.commit()
            return True
        finally:
            db.close()

    # ── 加载认知状态 ──
    @staticmethod
    def load_cognitive(token: str) -> dict:
        user = UserAuth.verify_token(token)
        if not user:
            return {"energy": 0.65, "attention": 0.55, "entropy": 0.25,
                    "clarity": 0.60, "painting_gap": 0.70}
        db = get_db()
        try:
            row = db.execute(
                "SELECT energy,attention,entropy,clarity,painting_gap,intent FROM cognitive_state WHERE user_id=?",
                (user["id"],)).fetchone()
            return dict(row) if row else {"energy": 0.65, "attention": 0.55,
                                           "entropy": 0.25, "clarity": 0.60,
                                           "painting_gap": 0.70}
        finally:
            db.close()

    # ── 清空用户聊天 ──
    @staticmethod
    def clear_chat(token: str) -> bool:
        user = UserAuth.verify_token(token)
        if not user:
            return False
        db = get_db()
        try:
            db.execute("DELETE FROM chat_logs WHERE user_id=?", (user["id"],))
            db.commit()
            return True
        finally:
            db.close()
