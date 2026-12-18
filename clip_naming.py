"""Naming central dos cortes renderizados.

Padrão definido pelo produto:

    {nota 0-100} - {título} - Rev. Fabrício.mp4

O mesmo nome é usado para o MP4, o XML e os nomes dentro do FCPXML — o Stage 4
deriva todos os nomes do `output_mp4_filename` gerado aqui.
"""
import re
import unicodedata


def sanitize_filename_part(value: str, max_len: int = 120) -> str:
    """Remove o que é inválido no Windows e limita o tamanho, preservando
    acentos (o usuário escreve títulos em português)."""
    text = unicodedata.normalize("NFC", (value or "").strip())
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", text)
    text = re.sub(r"\s+", " ", text).strip().rstrip(". ")
    if len(text) > max_len:
        text = text[:max_len].rstrip()
    return text or "Sem titulo"


def build_clip_basename(score: int, title: str) -> str:
    return f"{int(score)} - {sanitize_filename_part(title)} - Rev. Fabrício"


def unique_basename(base: str, used: set[str]) -> str:
    """Evita que dois cortes com nota e título iguais sobrescrevam o arquivo
    do outro (o sufixo só aparece nesse caso)."""
    if base not in used:
        used.add(base)
        return base
    n = 2
    while f"{base} ({n})" in used:
        n += 1
    name = f"{base} ({n})"
    used.add(name)
    return name
