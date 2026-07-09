import sys
from unittest.mock import MagicMock

# This file exercises modules.images' pure sanitize_filename_part() logic
# without booting the full app, by faking its heavy transitive dependencies
# (gradio-adjacent modules.shared, etc.) for the duration of this one import.
#
# Snapshot whatever's already in sys.modules for each name we're about to fake,
# so we can put it back afterwards -- other test files (e.g. test_image_saver_async.py,
# test_xpu_*.py) need the REAL modules.images/PIL/numpy, and a stale mocked
# entry left behind here would silently break them depending on run order.
_MOCKED_MODULE_NAMES = [
    "modules.shared", "pytz", "numpy", "piexif", "piexif.helper",
    "PIL", "PIL.Image", "PIL.ImageFont", "PIL.ImageDraw", "PIL.ImageColor",
    "PIL.PngImagePlugin", "PIL.ImageOps", "pillow_avif",
    "modules.sd_samplers", "modules.script_callbacks", "modules.errors",
    "modules.stealth_infotext", "modules.paths_internal", "modules.images",
]
_original_modules = {name: sys.modules.get(name) for name in _MOCKED_MODULE_NAMES}

mock_shared = MagicMock()
mock_shared.cmd_opts.unix_filenames_sanitization = False
mock_shared.cmd_opts.filenames_max_length = 128
sys.modules["modules.shared"] = mock_shared

sys.modules["pytz"] = MagicMock()
sys.modules["numpy"] = MagicMock()
sys.modules["piexif"] = MagicMock()
sys.modules["piexif.helper"] = MagicMock()
sys.modules["PIL"] = MagicMock()
sys.modules["PIL.Image"] = MagicMock()
sys.modules["PIL.ImageFont"] = MagicMock()
sys.modules["PIL.ImageDraw"] = MagicMock()
sys.modules["PIL.ImageColor"] = MagicMock()
sys.modules["PIL.PngImagePlugin"] = MagicMock()
sys.modules["PIL.ImageOps"] = MagicMock()
sys.modules["pillow_avif"] = MagicMock()

sys.modules["modules.sd_samplers"] = MagicMock()
sys.modules["modules.script_callbacks"] = MagicMock()
sys.modules["modules.errors"] = MagicMock()
sys.modules["modules.stealth_infotext"] = MagicMock()
sys.modules["modules.paths_internal"] = MagicMock()

# Now import the function to test, against the faked dependency graph above.
from modules.images import sanitize_filename_part
_images_built_with_fakes = sys.modules["modules.images"]

# Restore sys.modules to their pre-fake state now that we hold direct
# references to what we need. Other test files importing modules.images (or
# PIL/numpy directly) after this point get the real thing, not these fakes.
for _name, _original in _original_modules.items():
    if _original is None:
        sys.modules.pop(_name, None)
    else:
        sys.modules[_name] = _original


def test_sanitize_filename_part_none():
    assert sanitize_filename_part(None) is None

def test_sanitize_filename_part_replace_spaces():
    assert sanitize_filename_part("hello world") == "hello_world"
    assert sanitize_filename_part("hello world", replace_spaces=False) == "hello world"

def test_sanitize_filename_part_invalid_chars():
    # default invalid_filename_chars = '#<>:"/\\|?*\n\r\t'
    original_chars = _images_built_with_fakes.invalid_filename_chars
    _images_built_with_fakes.invalid_filename_chars = '#<>:"/\\|?*\n\r\t'
    try:
        assert sanitize_filename_part("a#b<c>d:e\"f/g\\h|i?j*k\nl\rm\tn") == "a_b_c_d_e_f_g_h_i_j_k_l_m_n"
    finally:
        _images_built_with_fakes.invalid_filename_chars = original_chars

def test_sanitize_filename_part_lstrip():
    # invalid_filename_prefix = ' '
    # If replace_spaces=True (default), "  hello" becomes "__hello"
    # and lstrip(' ') does nothing to underscores.
    assert sanitize_filename_part("  hello") == "__hello"
    assert sanitize_filename_part("  hello", replace_spaces=False) == "hello"

def test_sanitize_filename_part_rstrip():
    # invalid_filename_postfix = ' .'
    # If replace_spaces=True (default), "hello. " becomes "hello._"
    # and rstrip(' .') does nothing to underscores.
    assert sanitize_filename_part("hello. ") == "hello._"
    assert sanitize_filename_part("hello. ", replace_spaces=False) == "hello"

    assert sanitize_filename_part("hello..") == "hello"
    assert sanitize_filename_part("hello ") == "hello_"
    # "hello . ." -> "hello_._." -> rstrip(' .') -> "hello_._"
    assert sanitize_filename_part("hello . .") == "hello_._"

def test_sanitize_filename_part_max_length():
    old_max = _images_built_with_fakes.max_filename_part_length
    _images_built_with_fakes.max_filename_part_length = 5
    try:
        assert sanitize_filename_part("verylongfilename") == "veryl"
    finally:
        _images_built_with_fakes.max_filename_part_length = old_max

def test_sanitize_filename_part_unix_sanitization():
    old_chars = _images_built_with_fakes.invalid_filename_chars
    _images_built_with_fakes.invalid_filename_chars = '/'
    try:
        assert sanitize_filename_part("a#b/c") == "a#b_c"
    finally:
        _images_built_with_fakes.invalid_filename_chars = old_chars

def test_sanitize_filename_part_empty_and_restricted():
    assert sanitize_filename_part("") == ""
    # Space becomes _ then lstrip ' ' doesn't remove it.
    assert sanitize_filename_part(" ") == "_"
    # replace_spaces=False, " " lstrip ' ' becomes ""
    assert sanitize_filename_part(" ", replace_spaces=False) == ""
    # " . " -> "_._"
    assert sanitize_filename_part(" . ") == "_._"
    # " . " replace_spaces=False -> " . " -> lstrip ' ' -> ". " -> rstrip ' .' -> ""
    assert sanitize_filename_part(" . ", replace_spaces=False) == ""
