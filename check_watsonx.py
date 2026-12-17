"""Run a small watsonx tool-call check without printing credentials or raw responses."""
import logging
import socket
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

from dotenv import dotenv_values
from langchain_core.tools import tool
from langchain_ibm import ChatWatsonx


@tool
def lookup_page(topic: str) -> str:
    """Look up the page for a topic in a fictional document index."""
    return "7" if topic.lower() == "solar" else "Unknown"


def check(config):
    for name in ("WATSONX_APIKEY", "WATSONX_PROJECT_ID", "WATSONX_URL", "WATSONX_MODEL_ID"):
        if not (config.get(name) or "").strip():
            raise SystemExit(f"Missing {name} in .env")
    url = config["WATSONX_URL"]
    if url != "https://eu-de.ml.cloud.ibm.com":
        raise SystemExit("Check the Frankfurt URL in .env.")
    try:
        socket.getaddrinfo("iam.cloud.ibm.com", 443)
        socket.getaddrinfo("eu-de.ml.cloud.ibm.com", 443)
    except socket.gaierror:
        raise SystemExit("DNS lookup failed. Check your network. No API request sent.") from None

    stage = "model setup"
    try:
        with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            model = ChatWatsonx(
                model_id=config["WATSONX_MODEL_ID"],
                url=url,
                apikey=config["WATSONX_APIKEY"],
                project_id=config["WATSONX_PROJECT_ID"],
                params={"temperature": 0, "max_tokens": 120},
            )
            stage = "tool request"
            reply = model.bind_tools([lookup_page]).invoke(
                "Call lookup_page exactly once with topic 'solar'. Do not guess the page."
            )
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        raise SystemExit(f"Failed during {stage}: {type(exc).__name__}, HTTP {status or 'unknown'}") from None

    print("PASS: watsonx returned a response.")
    calls = reply.tool_calls
    if len(calls) != 1 or calls[0]["name"] != "lookup_page" or calls[0]["args"] != {"topic": "solar"}:
        raise SystemExit("FAIL: expected one lookup_page call with topic solar.")
    print("PASS: model requested lookup_page('solar').")


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    check(dotenv_values(Path(__file__).with_name(".env")))
