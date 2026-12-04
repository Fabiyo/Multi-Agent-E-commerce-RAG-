"""NovaMart AgentCore Runtime MCP entrypoint."""

import os
import uuid

# AgentCore/ADOT observability must be configured before importing the agent graph.
os.environ.setdefault("AGENT_OBSERVABILITY_ENABLED", "true")
os.environ.setdefault("OTEL_PYTHON_DISTRO", "aws_distro")
os.environ.setdefault("OTEL_PYTHON_CONFIGURATOR", "aws_configurator")
os.environ.setdefault("OTEL_TRACES_EXPORTER", "otlp")
os.environ.setdefault("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
os.environ.setdefault("OTEL_LOGS_EXPORTER", "otlp")
os.environ.setdefault("OTEL_METRICS_EXPORTER", "awsemf")
os.environ.setdefault("OTEL_AWS_APPLICATION_SIGNALS_ENABLED", "false")
os.environ.setdefault("AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT", "false")
os.environ.setdefault("OTEL_SERVICE_NAME", "novamart-agentcore")

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from agent_orchestrator import (
    build_inventory_agent,
    build_refund_agent,
    build_policy_agent,
    build_communication_agent,
    build_orchestrator_agent,
)

app = BedrockAgentCoreApp()
_orchestrator = None


def _get_orchestrator():
    global _orchestrator
    if _orchestrator is None:
        inventory = build_inventory_agent()
        refund = build_refund_agent()
        policy = build_policy_agent()
        communication = build_communication_agent()
        _orchestrator = build_orchestrator_agent(
            inventory, refund, policy, communication
        )
    return _orchestrator


@app.entrypoint
def handler(payload):
    """Process one AgentCore Runtime MCP invocation."""
    if isinstance(payload, dict):
        prompt = (
            payload.get("prompt")
            or payload.get("inputText")
            or payload.get("message")
            or ""
        )
        customer_id = payload.get("customer_id", "UNKNOWN")
        session_id = payload.get("session_id") or str(uuid.uuid4())
    else:
        prompt = str(payload)
        customer_id = "UNKNOWN"
        session_id = str(uuid.uuid4())

    enriched = (
        f"[Session ID: {session_id}] "
        f"[Customer ID: {customer_id}] {prompt}"
    )
    return str(_get_orchestrator()(enriched))


if __name__ == "__main__":
    app.run()
