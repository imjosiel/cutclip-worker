from clip_selection import _is_generic_reference_title


def test_book_reference_only_is_rejected():
    assert _is_generic_reference_title("Segunda Crônicas 16,9")
    assert _is_generic_reference_title("Salmos 23")
    assert _is_generic_reference_title("João 3,16")


def test_hook_text_is_kept():
    # Texto com gancho real não é rótulo, mesmo citando um livro bíblico.
    assert not _is_generic_reference_title("Segunda Crônicas 16,9: olhos passam por toda a terra")
    assert not _is_generic_reference_title("Quando Deus não encontra ninguém na brecha, as coisas pioram")
