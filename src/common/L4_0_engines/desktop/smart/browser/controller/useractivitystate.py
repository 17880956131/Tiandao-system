from common.L3_0_base import BaseModule
# -*- coding: utf-8 -*-


class UserActivityState(BaseModule):
    last_mouse_time: float = 0.0
    last_keyboard_time: float = 0.0
    last_user_input: float = 0.0
    is_user_active: bool = False
    idle_duration: float = 0.0
