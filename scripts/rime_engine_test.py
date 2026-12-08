# -*- coding: utf-8 -*-
"""[P439] Rime 引擎级验证 v6（真实 API 索引）
索引来自命名导出地址 ↔ RimeApi 表槽位匹配（tmp/rime_slot_map2.py）：
  setup=1 initialize=3 finalize=4 start_maint=5 is_maint=6 join=7
  create=14 destroy=16 process_key=19 get_commit=22 get_context=24
  get_status=26 get_schema_list=32 select_schema=35 simulate=48
验证目标：p439 方案在 librime 引擎内真实工作（buhaoyisi → 不好意思）
"""
import ctypes
import os
import sys

RIME_DLL = r"C:\Program Files\Rime\weasel-0.17.4\rime.dll"
USER_DIR = os.environ.get("APPDATA") + r"\Rime"
SHARED_DIR = r"C:\Program Files\Rime\weasel-0.17.4\data"

I = {
    "setup": 1, "initialize": 3, "finalize": 4, "start_maint": 5,
    "is_maint": 6, "join": 7, "create": 14, "destroy": 16,
    "process_key": 19, "get_commit": 22, "get_context": 24,
    "get_status": 26, "get_schema_list": 32, "select_schema": 35,
    "simulate": 48,
}


class RimeTraits(ctypes.Structure):
    _fields_ = [
        ("data_size", ctypes.c_int),
        ("shared_data_size", ctypes.c_int),
        ("shared_data_dir", ctypes.c_char_p),
        ("user_data_dir", ctypes.c_char_p),
        ("distribution_name", ctypes.c_char_p),
        ("distribution_code_name", ctypes.c_char_p),
        ("distribution_version", ctypes.c_char_p),
        ("app_name", ctypes.c_char_p),
        ("modules", ctypes.c_void_p),
        ("log_dir", ctypes.c_char_p),
    ]


class RimeCommit(ctypes.Structure):
    _fields_ = [
        ("data_size", ctypes.c_int),
        ("preedit", ctypes.c_int),
        ("text", ctypes.c_char_p),
    ]


class RimeStatus(ctypes.Structure):
    _fields_ = [
        ("data_size", ctypes.c_int),
        ("is_ascii_mode", ctypes.c_int),
        ("is_full_shape", ctypes.c_int),
        ("is_simplified", ctypes.c_int),
        ("is_traditional", ctypes.c_int),
        ("is_extended", ctypes.c_int),
        ("schema_id", ctypes.c_char_p),
        ("schema_name", ctypes.c_char_p),
    ]


class RimeCandidate(ctypes.Structure):
    _fields_ = [
        ("data_size", ctypes.c_int),
        ("text", ctypes.c_char_p),
        ("comment", ctypes.c_char_p),
        ("reserved", ctypes.c_void_p),
    ]


class RimeComposition(ctypes.Structure):
    _fields_ = [("length", ctypes.c_int), ("cursor_pos", ctypes.c_int),
                ("sel_start", ctypes.c_int), ("sel_end", ctypes.c_int),
                ("preedit", ctypes.c_char_p)]


class RimeMenu(ctypes.Structure):
    _fields_ = [("page_size", ctypes.c_int), ("page_no", ctypes.c_int),
                ("is_last_page", ctypes.c_int),
                ("highlighted_candidate_index", ctypes.c_int),
                ("num_candidates", ctypes.c_int),
                ("candidates", ctypes.POINTER(RimeCandidate)),
                ("highlighted_candidate", ctypes.POINTER(RimeCandidate)),
                ("is_prev_page", ctypes.c_int), ("is_next_page", ctypes.c_int)]


class RimeContext(ctypes.Structure):
    _fields_ = [("data_size", ctypes.c_int), ("composition", RimeComposition),
                ("menu", RimeMenu), ("commit", RimeCommit)]


class RimeSchemaListItem(ctypes.Structure):
    _fields_ = [
        ("schema_id", ctypes.c_char_p),
        ("name", ctypes.c_char_p),
        ("reserved", ctypes.c_void_p),
    ]


class RimeSchemaList(ctypes.Structure):
    _fields_ = [
        ("data_size", ctypes.c_int),
        ("size", ctypes.c_int),
        ("list", ctypes.POINTER(RimeSchemaListItem)),
    ]


def main():
    dll = ctypes.CDLL(RIME_DLL)
    get_api = dll.rime_get_api
    get_api.restype = ctypes.c_void_p
    api = get_api()

    def fnptr(idx):
        return ctypes.c_uint64.from_address(api + idx * 8).value

    P = ctypes.POINTER(RimeTraits)
    f_setup = ctypes.CFUNCTYPE(ctypes.c_bool, P)(fnptr(I["setup"]))
    f_init = ctypes.CFUNCTYPE(ctypes.c_bool, P)(fnptr(I["initialize"]))
    f_final = ctypes.CFUNCTYPE(ctypes.c_bool)(fnptr(I["finalize"]))
    f_start = ctypes.CFUNCTYPE(ctypes.c_bool)(fnptr(I["start_maint"]))
    f_join = ctypes.CFUNCTYPE(ctypes.c_bool)(fnptr(I["join"]))
    f_create = ctypes.CFUNCTYPE(ctypes.c_uint64)(fnptr(I["create"]))
    f_destroy = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_uint64)(fnptr(I["destroy"]))
    f_process = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_uint64, ctypes.c_int, ctypes.c_int)(fnptr(I["process_key"]))
    f_sim = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_uint64, ctypes.c_char_p)(fnptr(I["simulate"]))
    f_commit = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_uint64, ctypes.POINTER(RimeCommit))(fnptr(I["get_commit"]))
    f_ctx = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_uint64, ctypes.POINTER(RimeContext))(fnptr(I["get_context"]))
    f_status = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_uint64, ctypes.POINTER(RimeStatus))(fnptr(I["get_status"]))
    f_schemas = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_uint64, ctypes.POINTER(RimeSchemaList))(fnptr(I["get_schema_list"]))
    f_select = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_uint64, ctypes.c_char_p)(fnptr(I["select_schema"]))
    f_run_task = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_char_p)(fnptr(51))

    traits = RimeTraits()
    traits.data_size = ctypes.sizeof(RimeTraits)
    traits.shared_data_size = ctypes.sizeof(RimeTraits)
    traits.shared_data_dir = SHARED_DIR.encode("utf-8")
    traits.user_data_dir = USER_DIR.encode("utf-8")
    traits.distribution_name = b"Weasel"
    traits.distribution_code_name = b"Weasel"
    traits.distribution_version = b"0.17.4"
    traits.app_name = b"weasel"
    modules = (ctypes.c_char_p * 5)(b"core", b"gears", b"dict", b"deployer", None)
    traits.modules = ctypes.cast(modules, ctypes.c_void_p)

    print("setup:", f_setup(ctypes.byref(traits)))
    print("initialize:", f_init(ctypes.byref(traits)))
    print("run_task schema_update:", f_run_task(b"schema_update"))
    print("run_task installation_update:", f_run_task(b"installation_update"))
    print("run_task workspace_update:", f_run_task(b"workspace_update"))

    sid = f_create()
    print("session:", sid)
    if not sid:
        return 1

    sl = RimeSchemaList()
    sl.data_size = ctypes.sizeof(RimeSchemaList)
    if f_schemas(sid, ctypes.byref(sl)):
        print("schema_list size:", sl.size)
        if sl.size and sl.list:
            for i in range(min(sl.size, 15)):
                it = sl.list[i]
                print("  ", it.schema_id.decode("utf-8") if it.schema_id else "?")
    else:
        print("get_schema_list false")

    print("select p439:", f_select(sid, b"p439"))
    st = RimeStatus()
    st.data_size = ctypes.sizeof(RimeStatus)
    if f_status(sid, ctypes.byref(st)):
        print("current schema:", st.schema_id.decode("utf-8") if st.schema_id else None)

    # 全拼输入
    print("simulate buhaoyisi:", f_sim(sid, b"buhaoyisi"))
    ctx = RimeContext()
    ctx.data_size = ctypes.sizeof(RimeContext)
    if f_ctx(sid, ctypes.byref(ctx)):
        print("menu candidates:", ctx.menu.num_candidates)
        for i in range(min(ctx.menu.num_candidates, 8)):
            cand = ctx.menu.candidates[i]
            print("  [%d] %s" % (i, cand.text.decode("utf-8") if cand.text else ""))
    else:
        print("get_context false")

    print("simulate Return:", f_sim(sid, b"Return"))
    c = RimeCommit()
    c.data_size = ctypes.sizeof(RimeCommit)
    ok = f_commit(sid, ctypes.byref(c))
    print("commit ok:", ok)
    print("commit text:", c.text.decode("utf-8") if ok and c.text else "(empty)")

    # 缩写
    print("--- abbr bhys ---")
    print("simulate Escape:", f_sim(sid, b"Escape"))
    print("simulate bhys:", f_sim(sid, b"bhys"))
    ctx2 = RimeContext()
    ctx2.data_size = ctypes.sizeof(RimeContext)
    if f_ctx(sid, ctypes.byref(ctx2)):
        print("menu candidates:", ctx2.menu.num_candidates)
        for i in range(min(ctx2.menu.num_candidates, 8)):
            cand = ctx2.menu.candidates[i]
            print("  [%d] %s" % (i, cand.text.decode("utf-8") if cand.text else ""))
    print("simulate Return:", f_sim(sid, b"Return"))
    c2 = RimeCommit()
    c2.data_size = ctypes.sizeof(RimeCommit)
    if f_commit(sid, ctypes.byref(c2)):
        print("commit text:", c2.text.decode("utf-8") if c2.text else "(empty)")

    f_destroy(sid)
    f_final()
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
