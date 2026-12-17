"""Provider configuration stays outside the graph."""
import os
from pathlib import Path

from dotenv import dotenv_values


class ConfigError(ValueError):
    pass


def settings():
    return {**dotenv_values(Path(__file__).with_name(".env")), **os.environ}


def make_model(config=None):
    cfg = settings() if config is None else config

    def require(name):
        value = (cfg.get(name) or "").strip()
        if not value:
            raise ConfigError(f"Missing {name}. Set it in .env.")
        return value

    provider = require("LLM_PROVIDER").lower()
    if provider == "watsonx":
        key = require("WATSONX_APIKEY")
        url = require("WATSONX_URL")
        if url not in {f"https://{r}.ml.cloud.ibm.com" for r in
                       ("eu-de", "us-south", "eu-gb", "jp-tok", "au-syd", "ca-tor")}:
            raise ConfigError("Check WATSONX_URL against the IBM regional endpoint.")
        from langchain_ibm import ChatWatsonx
        return ChatWatsonx(
            apikey=key, url=url, project_id=require("WATSONX_PROJECT_ID"),
            model_id=require("WATSONX_MODEL_ID"),
            params={"temperature": 0, "max_tokens": 512},
        )
    if provider == "groq":
        key = require("GROQ_API_KEY")
        try:
            from langchain_groq import ChatGroq
        except ImportError as exc:
            raise ConfigError("Install requirements-groq.txt first.") from exc
        return ChatGroq(api_key=key, model=cfg.get("GROQ_MODEL") or "llama-3.3-70b-versatile",
                        temperature=0, max_tokens=512)
    raise ConfigError("LLM_PROVIDER must be watsonx or groq.")
