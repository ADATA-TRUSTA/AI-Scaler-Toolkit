"""The settings page asks its questions itself, and every one that destroys something says so.

There is no browser in the test run, so these read the page back. What they hold in place was
each found by using the page: the browser's own confirm put "127.0.0.1:<port> says" over
the question; a button pressed from the keyboard sends a click with no position, which a
click-outside check took for a click outside and so cancelled the very thing being confirmed.
"""

from pathlib import Path

PAGE = (Path(__file__).resolve().parents[1] / "launcher" / "ui" / "settings.html").read_text(
    encoding="utf-8")


def test_the_page_asks_with_its_own_dialog_and_not_the_browsers():
    assert '<dialog class="confirm" id="confirm"' in PAGE
    # Left once, as the fallback for an embedded browser with no <dialog>.
    assert PAGE.count("window.confirm(") == 1
    assert PAGE.count("window.alert(") == 1


def test_a_keyboard_press_on_a_button_is_not_a_click_outside_the_dialog():
    assert "if (e.target !== dlg) { return; }" in PAGE


def test_everything_that_removes_something_is_red_and_defaults_to_cancel():
    for confirm in ('confirm: "Remove", danger: true',
                    'confirm: "Reinstall", danger: true',
                    'confirm: "Make new key", danger: true'):
        assert confirm in PAGE, confirm
    assert PAGE.count('confirm: "Remove", danger: true') == 2     # the engine's and ComfyUI's
    # danger moves the focus to Cancel, so Enter does not do the destructive thing.
    assert "(opts.danger && !opts.single ? cancel : ok).focus()" in PAGE


def test_a_button_in_the_dialog_is_named_for_what_it_does():
    for label in ("Install and switch", "Switch", "Remove", "Reinstall", "Make new key"):
        assert f'confirm: "{label}"' in PAGE, label


def test_a_refusal_from_the_service_is_a_notice_not_a_browser_alert():
    assert 'notice("Could not remove it", [r.error])' in PAGE


def test_remove_is_a_button_not_a_blue_underlined_link():
    # It frees several gigabytes, so it is drawn as the button it is: small, outlined, quiet
    # until pointed at, then the colour of what it does. The link style is for going somewhere.
    assert PAGE.count('class="row-action" data-remove=') == 1
    assert PAGE.count('class="row-action" data-comfy-remove=') == 1
    assert 'class="link" data-remove=' not in PAGE
    assert 'class="link" data-comfy-remove=' not in PAGE
    assert "button.row-action:hover:not(:disabled)" in PAGE


def test_a_row_says_its_state_and_offers_its_one_action_in_one_place():
    assert PAGE.count('<div class="device-side">') == 2        # the engine's rows and ComfyUI's


def test_both_switch_questions_say_the_service_restarts_and_unloads_the_model():
    # A model that is loaded does not survive the restart; saying so is what stops it being a
    # surprise. The remove questions do not restart anything and do not say it.
    assert PAGE.count("a model that is loaded has to be") == 2
