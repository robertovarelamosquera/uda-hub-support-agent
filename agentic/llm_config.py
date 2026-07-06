"""OpenAI client configuration, supporting both a direct OpenAI key and a
Vocareum-proxied key (as provisioned by the Udacity classroom for this course).

If VOCAREUM_API_KEY is set, every ChatOpenAI/OpenAIEmbeddings call in this
project is routed through Vocareum's OpenAI-compatible endpoint instead of
OpenAI's own API. Otherwise, a plain OPENAI_API_KEY is used as normal (the
langchain-openai/openai clients read that env var on their own).
"""
import os

VOCAREUM_BASE_URL = "https://openai.vocareum.com/v1"


def openai_client_kwargs() -> dict:
    vocareum_key = os.getenv("VOCAREUM_API_KEY")
    if vocareum_key:
        return {"api_key": vocareum_key, "base_url": VOCAREUM_BASE_URL}
    return {}
