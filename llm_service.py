import json
import logging
from typing import Any, Dict, List, Optional

import requests

import config

logger = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class LLMService:

    def __init__(self):
        self._api_key = getattr(config, "OPENROUTER_API_KEY", "") or ""
        if not self._api_key:
            logger.warning("OPENROUTER_API_KEY not set — LLM reports disabled")

    @property
    def is_available(self) -> bool:
        return bool(self._api_key)

    def _call_api(self, model: str, messages: List[Dict], max_tokens: int = 1000) -> Optional[str]:
        if not self._api_key:
            return None

        try:
            response = requests.post(
                OPENROUTER_URL,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://forlyze.com",
                    "X-Title": "Forlyze DMS",
                },
                json={
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": 0.3,
                },
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"]
        except requests.Timeout:
            logger.error("OpenRouter API timeout")
            return None
        except requests.RequestException as exc:
            logger.error("OpenRouter API error: %s", exc)
            return None
        except (KeyError, IndexError) as exc:
            logger.error("Unexpected API response format: %s", exc)
            return None

    def generate_session_report(self, stats: Dict[str, Any]) -> Optional[str]:
        prompt = f"""Sen bir sürücü güvenliği uzmanısın. Aşağıdaki oturum verilerini analiz ederek kısa bir Türkçe rapor oluştur.

Oturum Verileri:
{json.dumps(stats, indent=2, ensure_ascii=False, default=str)}

Rapor formatı:
1. **Genel Değerlendirme**: Sürücünün dikkat seviyesi hakkında 1-2 cümle
2. **Risk Faktörleri**: Tespit edilen sorunlar (uyuklama, dikkat dağınıklığı, esnetme vb.)
3. **Öneriler**: Sürücü için 2-3 pratik öneri (mola, havalandırma, vb.)
4. **Dikkat Skoru**: Ortalama dikkat skorunu değerlendir

Kısa ve net yaz, maksimum 200 kelime."""

        return self._call_api(
            model="anthropic/claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=800,
        )

    def analyze_patterns(self, sessions: List[Dict[str, Any]]) -> Optional[str]:
        if not sessions:
            return None

        session_summaries = []
        for s in sessions[:20]:
            summary = {
                "tarih": s.get("start_time", ""),
                "sure_dk": round(s.get("duration_seconds", 0) / 60, 1),
                "uyuklama_sayisi": s.get("total_drowsy_count", 0),
                "alarm_sayisi": s.get("total_alarm_count", 0),
                "ort_dikkat": s.get("avg_attention_score"),
                "ort_ear": s.get("avg_ear"),
                "surucu": s.get("driver_name", "unknown"),
            }
            session_summaries.append(summary)

        prompt = f"""Sen bir sürücü güvenliği analisti ve koçusun. Aşağıdaki çoklu oturum verilerini analiz ederek haftalık bir Türkçe değerlendirme raporu oluştur.

Oturum Verileri ({len(session_summaries)} oturum):
{json.dumps(session_summaries, indent=2, ensure_ascii=False, default=str)}

Rapor formatı:
1. **Haftalık Özet**: Genel eğilim (iyileşme/kötüleşme)
2. **Desen Analizi**: Hangi saatlerde/günlerde dikkat düşüyor?
3. **Risk Değerlendirmesi**: Kritik seviyede olan oturumlar
4. **Kişiselleştirilmiş Öneriler**: Sürücüye özel 3-5 öneri
5. **Trend**: Dikkat skoru trendi (yükselen/düşen/stabil)

Detaylı ama okunabilir yaz, maksimum 400 kelime."""

        return self._call_api(
            model="anthropic/claude-sonnet-4-6",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1500,
        )

    def generate_coaching_tip(self, current_score: int, recent_events: List[str]) -> Optional[str]:
        prompt = f"""Sürücü dikkat skoru: {current_score}/100
Son olaylar: {', '.join(recent_events[-5:])}

Sürücüye kısa, motive edici bir Türkçe mesaj yaz (1-2 cümle).
Skor 80+ ise olumlu geri bildirim, 50-79 ise hafif uyarı, 50 altı ise ciddi uyarı ver."""

        return self._call_api(
            model="anthropic/claude-haiku-4-5-20251001",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
        )
