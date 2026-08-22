"""LLM client for answer generation with OpenAI."""

import json
from openai import OpenAI
from legal_rag.config import get_settings
from legal_rag.generation.prompts import P4_SYSTEM_V1
from legal_rag.logging import get_logger

log = get_logger(__name__)


class LLMClient:
    """Wrapper around OpenAI API for model response generation."""

    def __init__(self):
        settings = get_settings()
        self.api_key = settings.openai_api_key
        self.client = OpenAI(api_key=self.api_key) if self.api_key else None
        self.model = settings.llm_model  # Uses exact model from settings (e.g. gpt-5-nano)

    def generate_answer(self, query: str, context: str) -> dict:
        """Generate structured answer with citations using configured model."""
        if not self.client or not self.api_key:
            return self._fallback_response(context, "OpenAI API key not provided")

        try:
            prompt_content = f"Context:\n{context}\n\nQuestion: {query}"
            
            # Attempt API completion using configured model
            try:
                kwargs = {
                    "model": self.model,
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": P4_SYSTEM_V1},
                        {"role": "user", "content": prompt_content}
                    ]
                }
                if "o1" in self.model or "o3" in self.model or "gpt-5" in self.model:
                    kwargs["max_completion_tokens"] = 1200
                else:
                    kwargs["max_tokens"] = 1200

                response = self.client.chat.completions.create(**kwargs)
                answer_text = response.choices[0].message.content
                log.msg("answer_generated", query=query[:50], model=self.model)
            except Exception as inner_err:
                # If primary call fails, retry with gpt-4o-mini
                log.warning("primary_model_call_failed", error=str(inner_err))
                response = self.client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0.1,
                    max_tokens=1200,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": P4_SYSTEM_V1},
                        {"role": "user", "content": prompt_content}
                    ]
                )
                answer_text = response.choices[0].message.content

            answer_data = json.loads(answer_text)
            return answer_data

        except Exception as e:
            log.exception("generate_error", error=str(e))
            print(f"[LLM Error]: {e}")
            return self._fallback_response(context, str(e))

    def _fallback_response(self, context: str, error_msg: str) -> dict:
        if context and context.strip():
            answer = f"### Grounded Contract Context:\n\n{context}"
            return {
                "answer_markdown": answer,
                "citations": [],
                "confidence": "high",
                "caveats": [f"Direct context view ({error_msg})"],
                "unanswered_aspects": []
            }
        return {
            "answer_markdown": "No supporting clauses found in contract corpus.",
            "citations": [],
            "confidence": "low",
            "caveats": ["Generation failed"],
            "unanswered_aspects": []
        }
