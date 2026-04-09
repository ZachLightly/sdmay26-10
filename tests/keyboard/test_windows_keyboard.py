"""
Tests for the Windows keyboard backend with mocked SendInput calls.
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from backend.platforms.WindowsKeyboardBackend import WindowsKeyboardBackend


@pytest.fixture
def backend():
    mock_send = Mock(return_value=1)
    mock_get_last_error = Mock(return_value=0)
    windll = SimpleNamespace(
        user32=SimpleNamespace(SendInput=mock_send),
        kernel32=SimpleNamespace(GetLastError=mock_get_last_error),
    )

    with patch("backend.platforms.WindowsKeyboardBackend.ctypes.windll", new=windll, create=True):
        backend_instance = WindowsKeyboardBackend()
        assert backend_instance.initialize()
        yield backend_instance
        backend_instance.shutdown()


class TestWindowsKeyboardBackend:
    def test_backend_initialization(self, backend):
        assert backend.is_available()
        assert backend.get_failure_reason() is None
        assert backend.KEY_MAPPING["enter"] == 0x0D

    def test_tap_single_key(self, backend):
        assert backend.tap_key("a") is True
        assert backend.tap_key("space") is True
        assert backend.tap_key("enter") is True
        assert backend._send_input.call_count >= 6

    def test_key_down_up(self, backend):
        assert backend.key_down("left_shift") is True
        assert backend.key_up("left_shift") is True
        assert backend._send_input.call_count >= 2

    def test_tap_hotkey(self, backend):
        assert backend.tap_hotkey(["left_ctrl", "c"]) is True
        assert backend._send_input.call_count >= 4

    def test_type_text(self, backend):
        assert backend.type_text("test") is True
        assert backend._send_input.call_count >= 8

    def test_get_windows_vk(self, backend):
        assert backend.get_windows_vk("a") == 0x41
        assert backend.get_windows_vk("enter") == 0x0D
        assert backend.get_windows_vk("space") == 0x20
        assert backend.get_windows_vk("left_ctrl") == 0xA2

    def test_release_all_keys(self, backend):
        assert backend.key_down("left_shift") is True
        assert backend.key_down("left_ctrl") is True
        backend.release_all_keys()
        assert backend._held_keys == set()

    def test_unknown_key_returns_false(self, backend):
        assert backend.tap_key("not_a_real_key") is False
        assert backend.key_down("not_a_real_key") is False
        assert backend.key_up("not_a_real_key") is False

    def test_get_windows_vk_unknown_key(self, backend):
        value = backend.get_windows_vk("not_a_real_key")
        assert value in (None, 0)

    def test_empty_text_typing(self, backend):
        start_count = backend._send_input.call_count
        assert backend.type_text("") is False
        assert backend._send_input.call_count == start_count

    def test_type_single_character(self, backend):
        start_count = backend._send_input.call_count
        assert backend.type_text("A") is True
        assert backend._send_input.call_count >= start_count + 2

    def test_type_text_with_space(self, backend):
        start_count = backend._send_input.call_count
        assert backend.type_text("a b") is True
        assert backend._send_input.call_count >= start_count + 6

    def test_key_down_tracks_held_key(self, backend):
        assert "left_shift" not in backend._held_keys
        assert backend.key_down("left_shift") is True
        assert "left_shift" in backend._held_keys

    def test_key_up_removes_held_key(self, backend):
        assert backend.key_down("left_shift") is True
        assert "left_shift" in backend._held_keys
        assert backend.key_up("left_shift") is True
        assert "left_shift" not in backend._held_keys

    def test_repeated_key_down_returns_false_and_does_not_duplicate_held_keys(self, backend):
        assert backend.key_down("left_shift") is True
        assert backend.key_down("left_shift") is False
        assert backend._held_keys == {"left_shift"}

    def test_release_all_keys_when_empty(self, backend):
        backend.release_all_keys()
        assert backend._held_keys == set()

    def test_tap_hotkey_single_key(self, backend):
        assert backend.tap_hotkey(["c"]) is True

    def test_tap_hotkey_empty_list(self, backend):
        result = backend.tap_hotkey([])
        assert result is False

    def test_tap_hotkey_releases_all_keys_after_completion(self, backend):
        assert backend.tap_hotkey(["left_ctrl", "left_shift", "c"]) is True
        assert backend._held_keys == set()

    def test_shift_aliases_exist(self, backend):
        assert backend.get_windows_vk("left_shift") is not None
        assert backend.get_windows_vk("right_shift") is not None

    def test_ctrl_aliases_exist(self, backend):
        assert backend.get_windows_vk("left_ctrl") is not None
        assert backend.get_windows_vk("right_ctrl") is not None

    def test_alt_aliases_exist(self, backend):
        assert backend.get_windows_vk("left_alt") is not None
        assert backend.get_windows_vk("right_alt") is not None

    def test_send_input_failure_returns_false(self):
        mock_send = Mock(return_value=0)
        mock_get_last_error = Mock(return_value=5)
        windll = SimpleNamespace(
            user32=SimpleNamespace(SendInput=mock_send),
            kernel32=SimpleNamespace(GetLastError=mock_get_last_error),
        )

        with patch("backend.platforms.WindowsKeyboardBackend.ctypes.windll", new=windll, create=True):
            backend = WindowsKeyboardBackend()
            assert backend.initialize()
            assert backend.tap_key("a") is False
            backend.shutdown()

    def test_failure_reason_stays_none_after_successful_init(self, backend):
        assert backend.get_failure_reason() is None

    def test_shutdown_clears_held_keys(self, backend):
        assert backend.key_down("left_shift") is True
        assert backend.key_down("left_ctrl") is True
        assert backend._held_keys == {"left_shift", "left_ctrl"}

        backend.shutdown()
        assert backend._held_keys == set()

    def test_initialize_twice_is_safe(self):
        mock_send = Mock(return_value=1)
        mock_get_last_error = Mock(return_value=0)
        windll = SimpleNamespace(
            user32=SimpleNamespace(SendInput=mock_send),
            kernel32=SimpleNamespace(GetLastError=mock_get_last_error),
        )

        with patch("backend.platforms.WindowsKeyboardBackend.ctypes.windll", new=windll, create=True):
            backend = WindowsKeyboardBackend()
            assert backend.initialize() is True
            assert backend.initialize() is True
            backend.shutdown()

    def test_get_windows_vk_static(self):
        assert WindowsKeyboardBackend.get_windows_vk_static("a") == 0x41
        assert WindowsKeyboardBackend.get_windows_vk_static("enter") == 0x0D
        assert WindowsKeyboardBackend.get_windows_vk_static("not_a_real_key") is None

    def test_initialize_failure_sets_failure_reason(self):
        with patch(
                "backend.platforms.WindowsKeyboardBackend.ctypes.windll",
                new=SimpleNamespace(),
                create=True,
        ):
            backend = WindowsKeyboardBackend()
            assert backend.initialize() is False
            assert backend.get_failure_reason() is not None

    def test_is_available_false_when_send_input_missing(self):
        backend = WindowsKeyboardBackend()
        assert backend.is_available() is False

    def test_is_available_false_when_keyboard_disabled(self, backend):
        backend._keyboard_disabled = True
        assert backend.is_available() is False

    def test_send_key_event_disables_after_too_many_failures(self):
        mock_send = Mock(return_value=0)
        mock_get_last_error = Mock(return_value=5)
        windll = SimpleNamespace(
            user32=SimpleNamespace(SendInput=mock_send),
            kernel32=SimpleNamespace(GetLastError=mock_get_last_error),
        )

        with patch("backend.platforms.WindowsKeyboardBackend.ctypes.windll", new=windll, create=True):
            backend = WindowsKeyboardBackend()
            assert backend.initialize()

            for _ in range(backend._MAX_CONSECUTIVE_SEND_FAILS):
                backend.tap_key("a")

            assert backend._keyboard_disabled is True
            assert backend.get_failure_reason() == "Too many SendInput failures"

    def test_send_failure_counter_resets_after_success(self, backend):
        backend._keyboard_send_failures = 3
        assert backend.tap_key("a") is True
        assert backend._keyboard_send_failures == 0

    def test_key_down_failure_does_not_add_held_key(self):
        mock_send = Mock(return_value=0)
        mock_get_last_error = Mock(return_value=5)
        windll = SimpleNamespace(
            user32=SimpleNamespace(SendInput=mock_send),
            kernel32=SimpleNamespace(GetLastError=mock_get_last_error),
        )

        with patch("backend.platforms.WindowsKeyboardBackend.ctypes.windll", new=windll, create=True):
            backend = WindowsKeyboardBackend()
            assert backend.initialize()
            assert backend.key_down("left_shift") is False
            assert "left_shift" not in backend._held_keys

    def test_key_up_failure_still_removes_held_key(self, backend):
        backend._held_keys.add("left_shift")

        with patch.object(backend, "_send_key_event", return_value=False):
            assert backend.key_up("left_shift") is False
            assert "left_shift" not in backend._held_keys

    def test_tap_hotkey_invalid_key_returns_false(self, backend):
        assert backend.tap_hotkey(["left_ctrl", "not_a_real_key"]) is False

    def test_tap_hotkey_press_failure_releases_already_pressed_keys(self, backend):
        calls = []

        def fake_send(vk_code, key_up=False):
            calls.append((vk_code, key_up))
            # fail on second key press
            if len(calls) == 2 and key_up is False:
                return False
            return True

        with patch.object(backend, "_send_key_event", side_effect=fake_send):
            assert backend.tap_hotkey(["left_ctrl", "c"]) is False

        # expected:
        # ctrl down succeeds
        # c down fails
        # ctrl up cleanup happens
        assert calls[0][1] is False
        assert calls[1][1] is False
        assert calls[2][1] is True

    def test_tap_hotkey_release_failure_returns_false(self, backend):
        sequence = [True, True, False, True]  # down ctrl, down c, up c fails, up ctrl succeeds

        with patch.object(backend, "_send_key_event", side_effect=sequence):
            assert backend.tap_hotkey(["left_ctrl", "c"]) is False
            assert backend._held_keys == set()

    def test_type_text_fails_when_unicode_keydown_fails(self):
        mock_send = Mock(side_effect=[0])  # first send fails
        mock_get_last_error = Mock(return_value=5)
        windll = SimpleNamespace(
            user32=SimpleNamespace(SendInput=mock_send),
            kernel32=SimpleNamespace(GetLastError=mock_get_last_error),
        )

        with patch("backend.platforms.WindowsKeyboardBackend.ctypes.windll", new=windll, create=True):
            backend = WindowsKeyboardBackend()
            assert backend.initialize()
            assert backend.type_text("a") is False

    def test_type_text_fails_when_unicode_keyup_fails(self):
        mock_send = Mock(side_effect=[1, 0])  # down ok, up fails
        mock_get_last_error = Mock(return_value=5)
        windll = SimpleNamespace(
            user32=SimpleNamespace(SendInput=mock_send),
            kernel32=SimpleNamespace(GetLastError=mock_get_last_error),
        )

        with patch("backend.platforms.WindowsKeyboardBackend.ctypes.windll", new=windll, create=True):
            backend = WindowsKeyboardBackend()
            assert backend.initialize()
            assert backend.type_text("a") is False

    def test_type_text_exception_returns_false(self, backend):
        with patch.object(backend, "_send_input", side_effect=Exception("boom")):
            assert backend.type_text("a") is False

    def test_release_all_keys_clears_state_even_on_exception(self, backend):
        backend._held_keys = {"left_shift", "left_ctrl"}

        def fake_send(*args, **kwargs):
            raise Exception("boom")

        with patch.object(backend, "_send_key_event", side_effect=fake_send):
            backend.release_all_keys()

        assert backend._held_keys == set()