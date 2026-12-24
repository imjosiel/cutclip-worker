"""Reescrita dos títulos via modelo Hy4 flash free (OpenCode CLI).

O worker chama `opencode run --model opencode/hy4-flash-free --format json`
e extrai o texto do evento `text`. Custo zero; o modelo tem boa leitura de
gancho/contexto em português.

Chamado depois da Stage 2, antes da UI de aprovação: os títulos propostos
pelo LLM de seleção são enviados ao Hy4, que devolve versões melhores
indexadas por candidate_id. A UI continua permitindo edição manual depois.
"""
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Optional

import config

CLI = os.getenv("OPENCODE_CLI", "opencode")
MODEL = os.getenv("HY4_MODEL", "opencode/hy4-flash-free")
TIMEOUT_SEC = float(os.getenv("HY4_TIMEOUT_SEC", "600"))


def _system_hint(focus: str) -> str:
    editorial = (
        f"Foco editorial: {focus}. Quando o trecho permitir, "
        "amarre o título a esse tema com uma revelação ou pergunta; não force se "
        "o trecho for de outro assunto.\n"
    ) if focus else ""
    return (
        "Você é um editor de Shorts/TikTok. Reescreva os títulos dos cortes.\n"
        f"{editorial}"
        "Regras: até 55 caracteres, português CORRETO (com acentos e nomes próprios "
        "com maiúscula: Deus, Davi), só a primeira letra maiúscula da frase, sem "
        "referência bíblica solta, sem copiar a primeira frase. Cada título deve "
        "prometer uma revelação ou criar uma pergunta que o vídeo responde. Nada "
        "de descrição neutra. Seja específico e ousado, sem exageros.\n"
        "Responda APENAS com um objeto JSON: "
        '{"titulos": {"cand_01": "titulo melhorado", ...}} — sem markdown, sem texto extra.'
    )


def _extract_text(stdout: str) -> str:
    parts = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "text":
            part = event.get("part") or {}
            if part.get("type") == "text":
                parts.append(part.get("text") or "")
    return "".join(parts).strip()


def _parse_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise RuntimeError(f"Hy4 não retornou JSON: {raw[:200]!r}")
    return json.loads(text[start:end + 1])


def improve_titles(candidates, editorial_focus: Optional[str] = None) -> dict[str, str]:
    if not candidates:
        return {}

    linhas = []
    for c in candidates:
        linhas.append(
            f"- {c.candidate_id} | nota {round(c.quality_score * 100)} | "
            f"{c.duration_sec:.0f}s | título atual: {c.title!r} | "
            f"motivo: {c.reason!r}"
        )
    focus = config.effective_editorial_focus(editorial_focus)
    prompt = _system_hint(focus) + "\n\nCortes:\n" + "\n".join(linhas)

    result = subprocess.run(
        [CLI, "run", "--model", MODEL, "--format", "json", "--pure", "--", prompt],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=TIMEOUT_SEC,
        cwd=str(Path(__file__).parent),
    )
    if result.returncode != 0:
        raise RuntimeError(f"Hy4 CLI falhou ({result.returncode}): {result.stderr[-500:]}")

    data = _parse_json(_extract_text(result.stdout))
    titulos = data.get("titulos", data.get("titles", {}))
    if not isinstance(titulos, dict):
        raise RuntimeError(f"Hy4 retornou formato inesperado: {str(data)[:200]}")

    improved = {}
    for c in candidates:
        title = str(titulos.get(c.candidate_id, "")).strip()
        if not title:
            continue
        # Corrige a tendência do modelo de minúsculas em nomes próprios.
        title = re.sub(r"\bdeus\b", "Deus", title, flags=re.IGNORECASE)
        title = re.sub(r"\bdavi\b", "Davi", title, flags=re.IGNORECASE)
        improved[c.candidate_id] = title[:120]
    print(f"[Hy4] {len(improved)} título(s) reescrito(s).", flush=True)
    return improved
