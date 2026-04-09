"""
Tests for the Linux keyboard backend with mocked subprocess and pynput calls.
"""

from unittest.mock import MagicMock, Mock, patch

import pytest

from backend.platforms.LinuxKeyboardBackend import LinuxKeyboardBackend


@pytest.fixture
def backend():
    with patch("backend.platforms.LinuxKeyboardBackend.subprocess.run") as mock_run, patch(
        "backend.platforms.LinuxKeyboardBackend.PyNputKeyboard"
    ) as mock_pynput_keyboard:
        mock_run.return_value = Mock(returncode=0)
        mock_controller = MagicMock()
        mock_pynput_keyboard.return_value = mock_controller

        backend_instance = LinuxKeyboardBackend()
        backend_instance._xdotool_path = "/usr/bin/xdotool"
        backend_instance._ydotool_path = "/usr/bin/ydotool"

        assert backend_instance.initialize()
        yield backend_instance
        backend_instance.shutdown()


class TestLinuxKeyboardBackend:
    def test_backend_initialization(self, backend):
        assert backend.is_available()
        assert backend.KEY_MAPPING["left_ctrl"] == "Control_L"

    def test_backend_order_x11(self, backend):
        backend._session_type = ""
        order = backend._get_backend_order()
        assert "pynput" in order

    def test_backend_order_wayland(self, backend):
        backend._session_type = "wayland"
        order = backend._get_backend_order()
        assert "pynput" in order
        if "ydotool" in order and "xdotool" in order:
            assert order.index("ydotool") < order.index("xdotool")

    def test_tap_single_key(self, backend):
        assert backend.tap_key("a") is True
        assert backend.tap_key("space") is True
        assert backend.tap_key("enter") is True

    def test_key_down_up(self, backend):
        assert backend.key_down("left_shift") is True
        assert backend.key_up("left_shift") is True

    def test_tap_hotkey(self, backend):
        assert backend.tap_hotkey(["left_ctrl", "c"]) is True

    def test_type_text(self, backend):
        assert backend.type_text("test") is True

    def test_key_code_conversion_xdotool(self, backend):
        assert backend._logical_to_xdotool_key("a") == "a"
        assert backend._logical_to_xdotool_key("enter") == "Return"
        assert backend._logical_to_xdotool_key("left_ctrl") == "Control_L"
        assert backend._logical_to_xdotool_key("space") == "space"

    def test_key_code_conversion_ydotool(self, backend):
        assert backend._logical_to_ydotool_code("a") == 30
        assert backend._logical_to_ydotool_code("enter") == 28
        assert backend._logical_to_ydotool_code("left_ctrl") == 29
        assert backend._logical_to_ydotool_code("space") == 57

    def test_release_all_keys(self, backend):
        backend.key_down("left_shift")
        backend.key_down("left_ctrl")
        backend.release_all_keys()
        assert backend._held_keys == set()

    def test_initialize_failure_sets_reason(self):
        with patch("backend.platforms.LinuxKeyboardBackend.PyNputKeyboard", side_effect=Exception("init failed")):
            backend = LinuxKeyboardBackend()
            assert backend.initialize() is False
            assert "Failed to initialize Linux keyboard backend" in backend.get_failure_reason()
            assert "init failed" in backend.get_failure_reason()

    def test_shutdown_calls_release_all_keys(self, backend):
        with patch.object(backend, "release_all_keys") as mock_release:
            backend.shutdown()
            mock_release.assert_called_once()

    def test_backend_order_only_pynput_available(self, backend):
        backend._session_type = "wayland"
        backend._xdotool_path = None
        backend._ydotool_path = None

        order = backend._get_backend_order()

        assert order == ["pynput"]

    def test_run_input_command_success(self, backend):
        assert backend._run_input_command(["xdotool", "key", "--", "a"]) is True

    def test_run_input_command_failure_returncode(self, backend):
        with patch("backend.platforms.LinuxKeyboardBackend.subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=1)
            assert backend._run_input_command(["xdotool", "key", "--", "a"]) is False

    def test_run_input_command_exception(self, backend):
        with patch(
                "backend.platforms.LinuxKeyboardBackend.subprocess.run",
                side_effect=Exception("command failed"),
        ):
            assert backend._run_input_command(["xdotool", "key", "--", "a"]) is False

    def test_get_xdotool_key_single_char(self):
        assert LinuxKeyboardBackend.get_xdotool_key("a") == "a"

    def test_get_xdotool_key_normalized_named_key(self):
        assert LinuxKeyboardBackend.get_xdotool_key("ENTER") == "Return"
        assert LinuxKeyboardBackend.get_xdotool_key("left_ctrl") == "Control_L"

    def test_get_xdotool_key_unknown(self):
        assert LinuxKeyboardBackend.get_xdotool_key("not_a_key") is None

    def test_key_code_conversion_xdotool_unknown(self, backend):
        assert backend._logical_to_xdotool_key("not_a_key") is None

    def test_key_code_conversion_ydotool_letters_digits_and_named_keys(self, backend):
        assert backend._logical_to_ydotool_code("a") == 30
        assert backend._logical_to_ydotool_code("z") == 44
        assert backend._logical_to_ydotool_code("1") == 2
        assert backend._logical_to_ydotool_code("0") == 11
        assert backend._logical_to_ydotool_code("enter") == 28
        assert backend._logical_to_ydotool_code("left_ctrl") == 29
        assert backend._logical_to_ydotool_code("space") == 57
        assert backend._logical_to_ydotool_code("f12") == 88

    def test_key_code_conversion_ydotool_invalid(self, backend):
        assert backend._logical_to_ydotool_code("") is None
        assert backend._logical_to_ydotool_code(None) is None
        assert backend._logical_to_ydotool_code("not_a_key") is None
        assert backend._logical_to_ydotool_code("@") is None

    def test_tap_key_via_xdotool_success(self, backend):
        with patch.object(backend, "_run_input_command", return_value=True) as mock_run:
            assert backend._tap_key_via_xdotool("enter") is True
            mock_run.assert_called_once_with(["/usr/bin/xdotool", "key", "--", "Return"])

    def test_tap_key_via_xdotool_invalid_key(self, backend):
        with patch.object(backend, "_run_input_command") as mock_run:
            assert backend._tap_key_via_xdotool("not_a_key") is False
            mock_run.assert_not_called()

    def test_tap_key_via_ydotool_success(self, backend):
        with patch.object(backend, "_run_input_command", return_value=True) as mock_run:
            assert backend._tap_key_via_ydotool("enter") is True
            mock_run.assert_called_once_with(["/usr/bin/ydotool", "key", "28:1", "28:0"])

    def test_tap_key_via_ydotool_invalid_key(self, backend):
        with patch.object(backend, "_run_input_command") as mock_run:
            assert backend._tap_key_via_ydotool("not_a_key") is False
            mock_run.assert_not_called()

    def test_pynput_key_from_logical_char(self, backend):
        assert backend._pynput_key_from_logical("a") == "a"

    def test_pynput_key_from_logical_named_key(self, backend):
        key = backend._pynput_key_from_logical("enter")
        assert key is not None

    def test_pynput_key_from_logical_unknown(self, backend):
        assert backend._pynput_key_from_logical("not_a_key") is None

    def test_tap_key_via_pynput_success(self, backend):
        assert backend._tap_key_via_pynput("a") is True
        backend._pynput_keyboard.press.assert_called_with("a")
        backend._pynput_keyboard.release.assert_called_with("a")

    def test_tap_key_via_pynput_invalid_key(self, backend):
        assert backend._tap_key_via_pynput("not_a_key") is False

    def test_tap_key_via_pynput_exception(self, backend):
        backend._pynput_keyboard.press.side_effect = Exception("press failed")
        assert backend._tap_key_via_pynput("a") is False

    def test_tap_key_prefers_xdotool_when_available(self, backend):
        with patch.object(backend, "_get_backend_order", return_value=["xdotool", "pynput"]), patch.object(
                backend, "_tap_key_via_xdotool", return_value=True
        ) as mock_xdo, patch.object(backend, "_tap_key_via_pynput") as mock_pynput:
            assert backend.tap_key("a") is True
            mock_xdo.assert_called_once_with("a")
            mock_pynput.assert_not_called()

    def test_tap_key_falls_back_to_pynput(self, backend):
        with patch.object(backend, "_get_backend_order", return_value=["xdotool", "ydotool", "pynput"]), patch.object(
                backend, "_tap_key_via_xdotool", return_value=False
        ) as mock_xdo, patch.object(
            backend, "_tap_key_via_ydotool", return_value=False
        ) as mock_ydo, patch.object(
            backend, "_tap_key_via_pynput", return_value=True
        ) as mock_pynput:
            assert backend.tap_key("a") is True
            mock_xdo.assert_called_once_with("a")
            mock_ydo.assert_called_once_with("a")
            mock_pynput.assert_called_once_with("a")

    def test_tap_key_invalid_input(self, backend):
        assert backend.tap_key("") is False
        assert backend.tap_key(None) is False

    def test_tap_key_returns_false_when_all_backends_fail(self, backend):
        with patch.object(backend, "_get_backend_order", return_value=["xdotool", "ydotool", "pynput"]), patch.object(
                backend, "_tap_key_via_xdotool", return_value=False
        ), patch.object(
            backend, "_tap_key_via_ydotool", return_value=False
        ), patch.object(
            backend, "_tap_key_via_pynput", return_value=False
        ):
            assert backend.tap_key("a") is False

    def test_key_down_duplicate_returns_false(self, backend):
        assert backend.key_down("left_shift") is True
        assert backend.key_down("left_shift") is False

    def test_key_down_invalid_key(self, backend):
        assert backend.key_down("not_a_key") is False

    def test_key_down_invalid_input(self, backend):
        assert backend.key_down("") is False
        assert backend.key_down(None) is False

    def test_key_down_exception(self, backend):
        backend._pynput_keyboard.press.side_effect = Exception("press failed")
        assert backend.key_down("left_shift") is False

    def test_key_up_invalid_key(self, backend):
        assert backend.key_up("not_a_key") is False

    def test_key_up_invalid_input(self, backend):
        assert backend.key_up("") is False
        assert backend.key_up(None) is False

    def test_key_up_exception(self, backend):
        backend._pynput_keyboard.release.side_effect = Exception("release failed")
        assert backend.key_up("left_shift") is False

    def test_tap_hotkey_xdotool_success(self, backend):
        backend._session_type = "x11"
        backend._xdotool_path = "/usr/bin/xdotool"

        with patch.object(backend, "_run_input_command", return_value=True) as mock_run:
            assert backend.tap_hotkey(["left_ctrl", "c"]) is True
            mock_run.assert_called_once_with(["/usr/bin/xdotool", "key", "--", "Control_L+c"])

    def test_tap_hotkey_ydotool_success(self, backend):
        backend._session_type = "wayland"
        backend._ydotool_path = "/usr/bin/ydotool"
        backend._xdotool_path = None

        with patch.object(backend, "_run_input_command", return_value=True) as mock_run:
            assert backend.tap_hotkey(["left_ctrl", "c"]) is True
            mock_run.assert_called_once_with(["/usr/bin/ydotool", "key", "29:1", "46:1", "46:0", "29:0"])

    def test_tap_hotkey_fallback_to_pynput(self, backend):
        backend._session_type = "x11"
        backend._xdotool_path = "/usr/bin/xdotool"

        with patch.object(backend, "_run_input_command", return_value=False), patch.object(
                backend, "_tap_hotkey_via_pynput", return_value=True
        ) as mock_pynput:
            assert backend.tap_hotkey(["left_ctrl", "c"]) is True
            mock_pynput.assert_called_once_with(["left_ctrl", "c"])

    def test_tap_hotkey_invalid_empty(self, backend):
        assert backend.tap_hotkey([]) is False

    def test_tap_hotkey_invalid_key(self, backend):
        assert backend.tap_hotkey(["left_ctrl", "not_a_key"]) is False

    def test_tap_hotkey_via_pynput_success(self, backend):
        assert backend._tap_hotkey_via_pynput(["left_ctrl", "c"]) is True
        assert backend._pynput_keyboard.press.call_count == 2
        assert backend._pynput_keyboard.release.call_count == 2

    def test_tap_hotkey_via_pynput_invalid_key(self, backend):
        assert backend._tap_hotkey_via_pynput(["left_ctrl", "not_a_key"]) is False

    def test_tap_hotkey_via_pynput_exception_during_press(self, backend):
        backend._pynput_keyboard.press.side_effect = Exception("press failed")
        assert backend._tap_hotkey_via_pynput(["left_ctrl", "c"]) is False

    def test_type_text_xdotool_success(self, backend):
        backend._session_type = "x11"
        backend._xdotool_path = "/usr/bin/xdotool"

        with patch.object(backend, "_run_input_command", return_value=True) as mock_run:
            assert backend.type_text("test") is True
            mock_run.assert_called_once_with(
                ["/usr/bin/xdotool", "type", "--clearmodifiers", "--delay", "0", "--", "test"]
            )

    def test_type_text_ydotool_success(self, backend):
        backend._session_type = "wayland"
        backend._xdotool_path = None
        backend._ydotool_path = "/usr/bin/ydotool"

        with patch.object(backend, "_run_input_command", return_value=True) as mock_run:
            assert backend.type_text("test") is True
            mock_run.assert_called_once_with(["/usr/bin/ydotool", "type", "test"])

    def test_type_text_pynput_fallback_success(self, backend):
        backend._session_type = ""
        backend._xdotool_path = None
        backend._ydotool_path = None

        assert backend.type_text("test") is True
        backend._pynput_keyboard.type.assert_called_once_with("test")

    def test_type_text_empty_returns_false(self, backend):
        assert backend.type_text("") is False
        assert backend.type_text(None) is False

    def test_type_text_pynput_exception(self, backend):
        backend._session_type = ""
        backend._xdotool_path = None
        backend._ydotool_path = None
        backend._pynput_keyboard.type.side_effect = Exception("type failed")

        assert backend.type_text("test") is False

    def test_release_all_keys_ignores_release_errors(self, backend):
        backend._held_keys = {"left_shift", "left_ctrl"}

        def release_side_effect(key):
            raise Exception("release failed")

        backend._pynput_keyboard.release.side_effect = release_side_effect

        backend.release_all_keys()

        assert backend._held_keys == set()

    def test_is_available_false_when_not_initialized(self):
        backend = LinuxKeyboardBackend()
        backend._pynput_keyboard = None
        assert backend.is_available() is False