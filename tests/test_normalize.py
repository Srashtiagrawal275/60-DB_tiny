from src.text.normalize import dedup_key, script_of


def test_dedup_key_basic():
    assert dedup_key("Hello,  World!") == "hello world"
    assert dedup_key("  ") == ""
    assert dedup_key(None) == ""


def test_dedup_key_devanagari_kept_and_danda_removed():
    assert dedup_key("नमस्ते दुनिया।") == "नमस्ते दुनिया"


def test_dedup_key_keeps_combining_marks():
    # virama, matras, nukta, anusvara must survive punctuation stripping
    for w in ["क्या", "प्रशिक्षण", "ज़रूर", "हिंदी", "हूँ"]:
        assert dedup_key(w) == w


def test_dedup_key_mixed_script():
    assert dedup_key("इस Tutorial में") == "इस tutorial में"


def test_dedup_key_zero_width_removed():
    assert dedup_key("क‍ष") == "कष"


def test_script_of():
    assert script_of("क") == "devanagari"
    assert script_of("a") == "latin"
    assert script_of("5") == "digit"
    assert script_of("!") == "symbol"
