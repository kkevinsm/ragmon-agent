import json
import os
import subprocess
import time
from typing import Any

import requests

_GEMINI_CACHE: dict[str, tuple[float, list[str]]] = {}
_GEMINI_CACHE_TTL_S = 300.0
_DEFAULT_GEMINI_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest"]


def resolve_api_key(custom_api_key: str | None = None) -> tuple[str, str]:
    """Mengambil GEMINI_API_KEY opsional atau fallback ke Gemini CLI OAuth lokal."""
    if custom_api_key and custom_api_key.strip():
        return custom_api_key.strip(), "gemini"

    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key, "gemini"

    return "", "gemini-cli"


def resolve_gemini_models(api_key: str) -> list[str]:
    """Mengambil daftar model gemini-*-flash terbaru dari API Gemini dengan cache & fallback."""
    now = time.time()
    cached = _GEMINI_CACHE.get(api_key)
    if cached and (now - cached[0]) < _GEMINI_CACHE_TTL_S:
        return cached[1]

    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    excluded = ("embedding", "imagen", "tts", "audio", "transcribe")
    try:
        resp = requests.get(url, timeout=3.5)
        resp.raise_for_status()
        raw_models = resp.json().get("models", [])
        candidates: list[str] = []
        for item in raw_models:
            name = str(item.get("name", "")).removeprefix("models/")
            methods = item.get("supportedGenerationMethods", [])
            if "generateContent" not in methods:
                continue
            low = name.lower()
            if "gemini-" in low and "flash" in low and not any(bad in low for bad in excluded):
                candidates.append(name)
        if candidates:
            candidates.sort(reverse=True)
            _GEMINI_CACHE[api_key] = (now, candidates)
            return candidates
    except requests.RequestException:
        pass

    return list(_DEFAULT_GEMINI_MODELS)


def _call_gemini_rest(
    api_key: str,
    model: str,
    system_instruction: str,
    user_prompt: str,
    timeout_s: float,
    json_output: bool = False,
) -> requests.Response:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    gen_config: dict[str, Any] = {"temperature": 0.2, "maxOutputTokens": 4096}
    if json_output:
        gen_config["responseMimeType"] = "application/json"

    return requests.post(
        url,
        headers={"Content-Type": "application/json"},
        json={
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        },
        timeout=timeout_s,
    )


def _extract_gemini_text(payload: dict) -> str:
    candidates = payload.get("candidates", [])
    parts = candidates[0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts).strip()


def call_gemini_cli(prompt: str) -> tuple[str, str, str]:
    """Fallback ke Gemini CLI OAuth lokal saat tidak ada GEMINI_API_KEY di server."""
    models_to_try: list[str] = []
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    if env_model:
        models_to_try.append(env_model)
    fallback_env = os.getenv("GEMINI_FALLBACK_MODELS", "")
    for item in fallback_env.split(","):
        cleaned = item.strip()
        if cleaned and cleaned not in models_to_try:
            models_to_try.append(cleaned)
    if not models_to_try:
        models_to_try = [""]

    last_err = ""
    for model in models_to_try:
        cmd = ["gemini", "-p", prompt, "-o", "json"]
        if model:
            cmd.extend(["-m", model])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        stdout = (proc.stdout or "").strip()
        stderr = (proc.stderr or "").strip()

        json_start = stdout.find("{")
        if json_start != -1:
            try:
                payload = json.loads(stdout[json_start:])
                if "error" in payload:
                    last_err = payload["error"].get("message", str(payload["error"]))
                    continue
                if "response" in payload:
                    return str(payload["response"]).strip(), "gemini-cli", model or "default"
            except json.JSONDecodeError:
                pass

        if proc.returncode == 0 and stdout:
            return stdout, "gemini-cli", model or "default"
        last_err = stderr or stdout or f"exit code {proc.returncode}"

    raise RuntimeError(f"Gemini CLI error: {last_err}")


def generate_with_ai(
    system_instruction: str,
    user_prompt: str,
    api_key: str | None = None,
    preferred_model: str | None = None,
    timeout_s: float = 25.0,
    json_output: bool = False,
) -> tuple[str, str, str]:
    """Menjalankan inferensi Gemini (CLI OAuth lokal atau GEMINI_API_KEY dengan failover model)."""
    resolved_key, resolved_provider = resolve_api_key(api_key)
    if not resolved_key or resolved_provider == "gemini-cli":
        combined_prompt = f"{system_instruction}\n\n{user_prompt}"
        return call_gemini_cli(combined_prompt)

    candidates = resolve_gemini_models(resolved_key)
    if preferred_model and preferred_model.strip():
        pref = preferred_model.strip()
        candidates = [pref] + [m for m in candidates if m != pref]

    last_error = "Tidak ada model Gemini kandidat yang tersedia."
    for model in candidates:
        try:
            resp = _call_gemini_rest(
                resolved_key,
                model,
                system_instruction,
                user_prompt,
                timeout_s,
                json_output=json_output,
            )
        except requests.RequestException as exc:
            last_error = str(exc)
            continue

        if resp.status_code in {401, 403}:
            raise RuntimeError(
                f"GEMINI_API_KEY tidak valid atau ditolak (HTTP {resp.status_code})."
            )

        if resp.status_code in {404, 429, 500, 502, 503} or not resp.ok:
            last_error = f"HTTP {resp.status_code} pada model {model}: {resp.text[:200]}"
            continue

        text = _extract_gemini_text(resp.json())
        if text:
            return text, "gemini", model

    raise RuntimeError(f"Semua model Gemini gagal ({last_error}).")


REWRITE_SYSTEM_INSTRUCTION = (
    "Kamu adalah asisten query-rewriting untuk sistem pencarian dokumen (RAG). "
    "Tugasmu mengubah pertanyaan lanjutan pengguna menjadi satu kueri pencarian mandiri yang jelas "
    "berdasarkan riwayat percakapan terakhir. Pertahankan kata kunci spesifik, kode, nama, dan bahasa asli pengguna. "
    "Balas HANYA dengan teks kueri pencarian akhir tanpa penjelasan atau tanda kutip."
)


def rewrite_search_query(
    question: str,
    chat_history: list[dict],
    api_key: str | None = None,
) -> str:
    """Menulis ulang pertanyaan lanjutan menjadi kueri pencarian mandiri berbasis riwayat chat."""
    cleaned_question = question.strip()
    if not cleaned_question or not chat_history:
        return cleaned_question or question

    recent = [
        f"{'User' if m.get('role') == 'user' else 'Assistant'}: {str(m.get('content', '')).strip()}"
        for m in chat_history[-4:]
        if str(m.get("content", "")).strip()
    ]
    if not recent:
        return cleaned_question

    prompt = (
        "Riwayat Percakapan:\n" + "\n".join(recent) + "\n\n"
        f"Pertanyaan Terbaru: {cleaned_question}\n\n"
        "Kueri Pencarian Mandiri:"
    )
    try:
        rewritten, _, _ = generate_with_ai(
            system_instruction=REWRITE_SYSTEM_INSTRUCTION,
            user_prompt=prompt,
            api_key=api_key,
            timeout_s=10.0,
        )
        candidate = rewritten.strip().strip('"').strip("'")
        return candidate if candidate else cleaned_question
    except Exception:
        return cleaned_question
