from clip_naming import build_clip_basename, sanitize_filename_part, unique_basename


def test_build_clip_basename_uses_product_pattern():
    assert build_clip_basename(91, "Não tire o olhar de Jesus") == \
        "91 - Não tire o olhar de Jesus - Rev. Fabrício"


def test_sanitize_removes_windows_reserved_chars_but_keeps_accents():
    assert sanitize_filename_part('  Título: "teste"?  ') == "Título teste"
    assert sanitize_filename_part("...") == "Sem titulo"


def test_unique_basename_adds_suffix_only_on_collision():
    used = set()
    assert unique_basename("91 - X - Rev. Fabrício", used) == "91 - X - Rev. Fabrício"
    assert unique_basename("91 - X - Rev. Fabrício", used) == "91 - X - Rev. Fabrício (2)"
