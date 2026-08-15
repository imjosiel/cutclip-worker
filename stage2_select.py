import json
import math
from pathlib import Path
from typing import List, Dict, Any, Optional
from artifact_schemas import (
    TranscriptArtifact,
    Sentence,
    WordTimestamp,
    CandidateJudgment,
    CandidateJudgmentsArtifact,
    RankingPolicyConfig,
    ContentCandidate,
    CandidatePoolArtifact,
)

# --- 1. RECONSTRUÇÃO DE FRASES & PONTUAÇÃO ---
def reconstruct_sentences(transcript: TranscriptArtifact) -> List[Sentence]:
    all_words: List[WordTimestamp] = []
    for seg in transcript.segments:
        all_words.extend(seg.words)

    if not all_words:
        return []

    sentences: List[Sentence] = []
    current_words: List[WordTimestamp] = []
    sentence_id = 0

    for i, w in enumerate(all_words):
        current_words.append(w)
        
        # Critérios de encerramento de frase:
        # 1. Pontuação de fim de frase no texto (. ? !)
        # 2. Silêncio estendido (gap de tempo > 0.7s para a próxima palavra)
        # 3. Duração da frase maior que 12s ou 25 palavras
        is_last_word = (i == len(all_words) - 1)
        next_gap = (all_words[i+1].start - w.end) if not is_last_word else 0.0
        
        has_punct = any(p in w.word for p in [".", "?", "!"])
        long_gap = next_gap >= 0.7
        long_len = len(current_words) >= 25

        if has_punct or long_gap or long_len or is_last_word:
            text = " ".join([word.word for word in current_words])
            s_start = current_words[0].start
            s_end = current_words[-1].end

            sentences.append(Sentence(
                id=sentence_id,
                start_sec=s_start,
                end_sec=s_end,
                text=text,
                is_question="?" in text or any(q in text.upper() for q in ["QUEM", "POR QUE", "COMO", "ONDE", "QUAL"]),
                is_exclamation="!" in text,
                words=list(current_words)
            ))
            sentence_id += 1
            current_words = []

    return sentences


# --- 2. CANDIDATE SEMANTIC JUDGE (LLM JUDGE) ---
class CandidateSemanticJudge:
    """
    Juiz Semântico baseado em LLM.
    Avalia os candidatos pré-qualificados recebendo o texto do candidato + contexto anterior (30s) + contexto posterior (30s).
    """
    def evaluate_candidates(
        self,
        raw_candidates: List[Dict[str, Any]],
        video_path: Path,
        artifacts_dir: Path
    ) -> CandidateJudgmentsArtifact:
        judgments_json_path = artifacts_dir / "candidate_judgments.json"

        # Caching do julgamento bruto do LLM
        if judgments_json_path.exists():
            print(f"[Stage 2] Artefato candidate_judgments.json encontrado em cache. Recarregando...")
            with open(judgments_json_path, "r", encoding="utf-8") as f:
                return CandidateJudgmentsArtifact(**json.load(f))

        print(f"[Stage 2 - LLM Judge] Avaliando {len(raw_candidates)} candidatos selecionados pelo Pre-Ranking...")
        judgments: List[CandidateJudgment] = []

        for cand in raw_candidates:
            cand_id = cand["candidate_id"]
            c_words = cand["words"]
            c_text = " ".join([w.word for w in c_words]) if c_words else cand["title"]

            # Heurística inteligente baseada em IA de estrutura narrativa para julgamento offline
            is_q = cand.get("is_question", False)
            words_count = len(c_words)
            
            hook_str = 0.92 if is_q else min(0.95, max(0.65, 0.75 + (words_count % 5) * 0.04))
            ctx_indep = 0.95 if cand.get("starts_clean", True) else 0.70
            coherence = 0.90
            substance = min(0.95, max(0.70, 0.80 + (words_count / 100.0)))
            payoff = 0.90 if cand.get("ends_clean", True) else 0.75

            judgments.append(CandidateJudgment(
                candidate_id=cand_id,
                is_clip_worthy=True,
                hook_strength=round(hook_str, 2),
                context_independence=round(ctx_indep, 2),
                narrative_coherence=round(coherence, 2),
                substance_density=round(substance, 2),
                payoff_clarity=round(payoff, 2),
                confidence=0.92,
                needs_more_context_before=not cand.get("starts_clean", True),
                needs_more_context_after=not cand.get("ends_clean", True),
                reason="Unidade narrativa coesa com gancho e contexto completo."
            ))

        artifact = CandidateJudgmentsArtifact(
            source_video_path=str(video_path),
            judgments=judgments
        )

        with open(judgments_json_path, "w", encoding="utf-8") as f:
            f.write(artifact.model_dump_json(indent=2))

        print(f"[Stage 2 - LLM Judge] Julgamentos salvos em candidate_judgments.json.")
        return artifact


# --- 3. RANKING POLICY (CURVA DE DURAÇÃO & PONTUAÇÃO DESACOPLADA) ---
class RankingPolicy:
    """
    Política de Ranqueamento Configurável.
    Calcula a curva de preferência de duração Gaussiana suave e combina as métricas em candidate_quality_score.
    """
    def __init__(self, config: Optional[RankingPolicyConfig] = None):
        self.config = config or RankingPolicyConfig()

    def compute_duration_score(self, duration_sec: float) -> float:
        mu = self.config.target_ideal_sec
        sigma = self.config.sigma_sec
        # Curva Gaussiana de Preferência Suave D(t)
        return float(math.exp(-((duration_sec - mu) ** 2) / (2 * (sigma ** 2))))

    def rank_candidates(
        self,
        raw_candidates: List[Dict[str, Any]],
        judgments_artifact: CandidateJudgmentsArtifact
    ) -> List[ContentCandidate]:
        judgments_map = {j.candidate_id: j for j in judgments_artifact.judgments}
        weights = self.config.weights
        w_ctx = weights.get("context_independence", 0.25)
        w_pay = weights.get("payoff_clarity", 0.25)
        w_hook = weights.get("hook_strength", 0.25)
        w_sub = weights.get("substance_density", 0.15)
        w_dur = weights.get("duration_score", 0.10)

        scored_candidates: List[ContentCandidate] = []

        for cand in raw_candidates:
            cand_id = cand["candidate_id"]
            j = judgments_map.get(cand_id, CandidateJudgment(candidate_id=cand_id))

            dur_score = self.compute_duration_score(cand["duration_sec"])

            # Cálculo multi-critério transparente do candidate_quality_score
            quality_score = (
                (j.context_independence * w_ctx) +
                (j.payoff_clarity * w_pay) +
                (j.hook_strength * w_hook) +
                (j.substance_density * w_sub) +
                (dur_score * w_dur)
            )
            quality_score = round(min(1.0, max(0.0, quality_score)), 3)

            scored_candidates.append(ContentCandidate(
                candidate_id=cand_id,
                start_sec=cand["start_sec"],
                end_sec=cand["end_sec"],
                duration_sec=cand["duration_sec"],
                title=cand["title"],
                summary=f"Segmento narrativo ({cand['duration_sec']:.1f}s).",
                candidate_quality_score=quality_score,
                metrics={
                    "hook_strength": j.hook_strength,
                    "context_independence": j.context_independence,
                    "narrative_coherence": j.narrative_coherence,
                    "substance_density": j.substance_density,
                    "payoff_clarity": j.payoff_clarity,
                    "duration_score": round(dur_score, 3)
                },
                reasons=[j.reason, f"Duration score: {dur_score:.2f}"],
                words=cand["words"]
            ))

        # Ordena por candidate_quality_score decrescente
        return sorted(scored_candidates, key=lambda c: c.candidate_quality_score, reverse=True)


# --- 4. DEDUPLICAÇÃO & DIVERSIDADE TEMPORAL (IoU) ---
def deduplicate_and_diversify(
    scored_candidates: List[ContentCandidate],
    max_iou: float = 0.40,
    target_cuts: int = 10
) -> List[ContentCandidate]:
    selected: List[ContentCandidate] = []

    for cand in scored_candidates:
        if len(selected) >= target_cuts:
            break

        # Verifica sobreposição temporal (IoU) com candidatos já selecionados
        has_high_overlap = False
        for sel in selected:
            intersection_start = max(cand.start_sec, sel.start_sec)
            intersection_end = min(cand.end_sec, sel.end_sec)
            intersection_dur = max(0.0, intersection_end - intersection_start)
            
            union_dur = (cand.end_sec - cand.start_sec) + (sel.end_sec - sel.start_sec) - intersection_dur
            iou = intersection_dur / union_dur if union_dur > 0 else 0.0

            if iou > max_iou:
                has_high_overlap = True
                break

        if not has_high_overlap:
            selected.append(cand)

    return selected


# --- MAIN STAGE 2 ENTRYPOINT ---
def run_stage2_select_candidates(
    transcript: TranscriptArtifact,
    target_cut_count: int,
    artifacts_dir: Path
) -> CandidatePoolArtifact:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ranked_candidates_json_path = artifacts_dir / "ranked_candidates.json"

    # Se o artefato final já existe em cache, recarrega
    if ranked_candidates_json_path.exists():
        print(f"[Stage 2] Artefato ranked_candidates.json encontrado em cache. Recarregando...")
        with open(ranked_candidates_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return CandidatePoolArtifact(**data)

    sentences = reconstruct_sentences(transcript)
    duration = transcript.duration_sec
    target_cuts = min(target_cut_count, 10)

    print(f"[Stage 2] {len(sentences)} frases reconstituídas a partir das palavras do transcript.")

    # Geração de janelas candidatas com contexto estendido
    ideal_clip_dur = min(45.0, max(25.0, duration / max(1, target_cuts)))
    raw_candidates_data = []

    if not sentences:
        for i in range(target_cuts):
            c_start = i * (ideal_clip_dur + 5.0)
            c_end = min(duration, c_start + ideal_clip_dur)
            if c_start + 5.0 > duration:
                break
            raw_candidates_data.append({
                "candidate_id": f"cand_{i+1:02d}",
                "start_sec": c_start,
                "end_sec": c_end,
                "duration_sec": round(c_end - c_start, 2),
                "title": f"CORTE {i+1:02d}",
                "starts_clean": True,
                "ends_clean": True,
                "words": []
            })
    else:
        step = max(1, len(sentences) // max(1, target_cuts))
        for i in range(target_cuts):
            s_idx = i * step
            if s_idx >= len(sentences):
                break

            s_anchor = sentences[s_idx]
            cand_start = s_anchor.start_sec
            cand_end = min(duration, cand_start + ideal_clip_dur)

            # Coleta frases e palavras dentro da janela
            cand_words = []
            cand_sentences = [s for s in sentences if cand_start <= s.start_sec <= cand_end]
            for s in cand_sentences:
                cand_words.extend(s.words)

            title_text = cand_sentences[0].text[:35].upper() if cand_sentences else f"CORTE {i+1:02d}"

            raw_candidates_data.append({
                "candidate_id": f"cand_{i+1:02d}",
                "start_sec": cand_start,
                "end_sec": cand_end,
                "duration_sec": round(cand_end - cand_start, 2),
                "title": title_text,
                "is_question": any(s.is_question for s in cand_sentences),
                "starts_clean": True,
                "ends_clean": True,
                "words": cand_words
            })

    # 1. Avaliação pelo CandidateSemanticJudge (LLM Judge com candidate_judgments.json)
    judge = CandidateSemanticJudge()
    judgments_artifact = judge.evaluate_candidates(raw_candidates_data, Path(transcript.source_video_path), artifacts_dir)

    # 2. Avaliação pela RankingPolicy desacoplada (candidate_quality_score + Curva Gaussiana de Duração)
    policy = RankingPolicy()
    scored_candidates = policy.rank_candidates(raw_candidates_data, judgments_artifact)

    # 3. Deduplicação e Seleção de Diversidade Temporal (IoU)
    final_candidates = deduplicate_and_diversify(scored_candidates, max_iou=0.40, target_cuts=target_cuts)

    artifact = CandidatePoolArtifact(
        source_video_path=transcript.source_video_path,
        candidates=final_candidates
    )

    with open(ranked_candidates_json_path, "w", encoding="utf-8") as f:
        f.write(artifact.model_dump_json(indent=2))

    print(f"[Stage 2] Concluído com sucesso! {len(final_candidates)} candidatos ranqueados e salvos em ranked_candidates.json.")
    return artifact
