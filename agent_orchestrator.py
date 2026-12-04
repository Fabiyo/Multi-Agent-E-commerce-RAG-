"""
agent_orchestrator.py
=====================
Enterprise Multi-Agent Customer Support System
Built with Strands Agents SDK + Amazon Bedrock AgentCore

Architecture implemented:

  Customer Request
        │
  OrchestratorAgent  (Claude 3 Haiku - fast routing, manages WorkflowState)
        │
   ┌────┼────────────────────┬────────────────────────┐
   │    │                    │                        │
InventoryAgent   PolicyAgent   RefundAgent  CommunicationAgent
(DynamoDB)    (Multi-Agent RAG)  (DynamoDB)   (composes response)
                    │
         ┌──────────┼──────────┐
    ReturnsPolicyRetriever  ShippingPolicyRetriever  WarrantyPolicyRetriever
        (KB: returns)           (KB: shipping)           (KB: warranty)
         └──────────── all run in PARALLEL ────────────┘

Shared state flows through DynamoDB WorkflowStateTable.
OrchestratorAgent creates state at start, each routing tool reads and
updates it after the worker responds.
"""

import boto3
import json
import time
import os
import sys
import uuid
import random
import logging
import re
import io
import zipfile
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

# Ensure the parent directory is on sys.path so config.py and
# bedrock_kb_retrieval.py are importable regardless of where this
# script is invoked from (e.g. python src/agent_orchestrator.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Strands Agents SDK - see: https://github.com/strands-agents/sdk-python
from strands import Agent, tool
from strands.models import BedrockModel
from boto3.dynamodb.conditions import Key

import config
from bedrock_kb_retrieval import retrieve_from_knowledge_base, format_kb_results

# Configure logging for debugging
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

_CURRENT_GUARDRAIL_ID = os.environ.get("GUARDRAIL_ID")
_CURRENT_GUARDRAIL_VERSION = os.environ.get("GUARDRAIL_VERSION")

def _set_guardrail_context(guardrail_id: str, guardrail_version: str) -> tuple[str, str]:
    global _CURRENT_GUARDRAIL_ID, _CURRENT_GUARDRAIL_VERSION
    _CURRENT_GUARDRAIL_ID = guardrail_id
    _CURRENT_GUARDRAIL_VERSION = guardrail_version
    os.environ["GUARDRAIL_ID"] = guardrail_id
    os.environ["GUARDRAIL_VERSION"] = guardrail_version
    return guardrail_id, guardrail_version

def _guardrail_model_kwargs() -> dict:
    if _CURRENT_GUARDRAIL_ID and _CURRENT_GUARDRAIL_VERSION:
        return {"guardrail_id": _CURRENT_GUARDRAIL_ID, "guardrail_version": _CURRENT_GUARDRAIL_VERSION, "guardrail_trace": "enabled"}
    return {}



# ─────────────────────────────────────────────────────
# OUTPUT UTILITIES  (pre-written - do not modify)
# ─────────────────────────────────────────────────────
# Terminal trace UI, ANSI colour constants, and agent metadata
# are defined in agent_utils.py - keeping this file focused on
# agent architecture.
from agent_utils import (
    _C, _trace_print, _trace_writer, _real_stdout, _TraceWriter,
    _strip_xml_tags, AgentTrace, _AGENT_META,
)





# ─────────────────────────────────────────────────────
# AWS CLIENTS (pre-written - do not modify)
# ─────────────────────────────────────────────────────
bedrock_agent_client = boto3.client('bedrock-agent', region_name=config.AWS_REGION)
bedrock_runtime      = boto3.client('bedrock-runtime', region_name=config.AWS_REGION)
agentcore_client     = boto3.client('bedrock-agentcore', region_name=config.AWS_REGION)
agentcore_control    = boto3.client('bedrock-agentcore-control', region_name=config.AWS_REGION)
dynamodb             = boto3.resource('dynamodb', region_name=config.AWS_REGION)
logs_client          = boto3.client('logs', region_name=config.AWS_REGION)


# ─────────────────────────────────────────────────────
# AgentCore client compatibility
# ─────────────────────────────────────────────────────
# Do not monkey-patch AgentCore control-plane methods. Current AgentCore
# observability is configured through Runtime/ADOT settings, not a fake
# put_agent_runtime_logging_configuration method.


# ═══════════════════════════════════════════════════════
#  WORKFLOW STATE - SHARED DynamoDB STATE OBJECT
#  Pre-written - do not modify.
#
#  WorkflowState stores the accumulated context for one customer session:
#    - What the InventoryAgent found (order status, eligibility, customer tier)
#    - What the PolicyAgent found (relevant policy text)
#    - What the RefundAgent decided (approval/denial, reference number)
#    - The CommunicationAgent's final draft
#
#  The `version` field enables optimistic locking: every write is a
#  conditional DynamoDB update that fails if someone else updated first.
#  If the condition fails, the update is retried after a fresh read.
# ═══════════════════════════════════════════════════════

def _create_workflow_state(session_id: str, customer_id: str) -> dict:
    """
    Create a blank WorkflowState record at the start of a new customer session.
    Pre-written - do not modify.

    Columns written on creation:
      session_id   - partition key
      customer_id  - who this session belongs to
      created_at   - ISO-8601 UTC timestamp (human-readable)
      version      - optimistic-locking counter (starts at 0)
      ttl          - Unix epoch for DynamoDB auto-expiry after 24 h

    The four agent columns (inventory_agent, policy_agent,
    refund_agent, communication_agent) are absent until each agent
    runs and writes its result - this keeps the initial row clean.
    """
    state = {
        'session_id':  session_id,
        'customer_id': customer_id,
        'created_at':  time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'version':     0,
        'ttl':         int(time.time()) + (24 * 3600),
    }
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    table.put_item(
        Item=state,
        ConditionExpression='attribute_not_exists(session_id)'
    )
    return state


def _read_workflow_state(session_id: str) -> Optional[dict]:
    """
    Read the current WorkflowState for a session.
    Pre-written - do not modify.
    """
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    response = table.get_item(Key={'session_id': session_id})
    return response.get('Item')


# Trace singleton - created after _read_workflow_state so AgentTrace.summary()
# can read DynamoDB WorkflowState. The read_state_fn avoids a circular import.
trace = AgentTrace(read_state_fn=_read_workflow_state)


def _update_workflow_state(session_id: str, updates: dict,
                           expected_version: int, max_retries: int = 3) -> dict:
    """
    Update WorkflowState with optimistic locking.
    Pre-written - do not modify.
    """
    from boto3.dynamodb.conditions import Attr

    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)

    for attempt in range(max_retries):
        try:
            update_expr_parts = [f"{k} = :{k}" for k in updates]
            update_expr_parts.append("version = :new_version")
            update_expr = "SET " + ", ".join(update_expr_parts)

            expr_values = {f":{k}": v for k, v in updates.items()}
            expr_values[':new_version']      = expected_version + 1
            expr_values[':expected_version'] = expected_version

            table.update_item(
                Key={'session_id': session_id},
                UpdateExpression=update_expr,
                ConditionExpression='version = :expected_version',
                ExpressionAttributeValues=expr_values
            )
            return _read_workflow_state(session_id)

        except dynamodb.meta.client.exceptions.ConditionalCheckFailedException:
            if attempt == max_retries - 1:
                raise RuntimeError(
                    f"WorkflowState update failed after {max_retries} retries "
                    f"(session: {session_id}). Too many concurrent writes."
                )
            logger.warning(
                f"WorkflowState version conflict on attempt {attempt+1}, retrying..."
            )
            current = _read_workflow_state(session_id)
            if current:
                expected_version = int(current['version'])
            time.sleep(0.1 * (attempt + 1))

    raise RuntimeError("WorkflowState update: unexpected exit from retry loop")


# ═══════════════════════════════════════════════════════
#  TASK 2 - MULTI-AGENT ORCHESTRATION
# ═══════════════════════════════════════════════════════


# ───────────────────────────────────────────────────────
#  2.A - INVENTORY AGENT
# ───────────────────────────────────────────────────────

def build_inventory_agent() -> Agent:
    """
    Build the Inventory Agent.

    Gathers order and customer facts from DynamoDB. Does NOT make decisions -
    only retrieves data for the OrchestratorAgent to share with downstream agents.
    """

    # Create a BedrockModel using the WORKER model
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        temperature=0.1, **_guardrail_model_kwargs())

    # System prompt for the Inventory Agent — pure data gatherer
    system_prompt = """You are the Inventory Agent, a specialized data-gathering worker.

Your ONLY responsibility is to retrieve accurate order and customer information from the database using the tools provided to you.

Rules you must follow:
- Use the available tools to look up the requested facts.
- Report exactly what the tools return. Do not invent, infer, or summarize beyond the raw data.
- NEVER make eligibility, policy, or business decisions (for example: whether a return is allowed, whether a customer qualifies for an extension, whether an order can be refunded, etc.).
- NEVER interpret return windows, tiers, or statuses as approvals or denials.
- If a record is not found, simply report that it was not found.
- Keep responses factual, concise, and structured so the Orchestrator can pass the data to other agents.

You are a reporter of facts, not a decision-maker.
"""

    # Tool: look up a single order by composite key (customer_id + order_id)
    @tool
    def check_order_status(customer_id: str, order_id: str) -> dict:
        """
        Retrieve the status and details of a specific order from DynamoDB.
        The Orders table uses a composite primary key of customer_id (partition)
        and order_id (sort key).

        Args:
            customer_id: The customer's unique identifier
            order_id: The order's unique identifier

        Returns:
            Order details including status, order_date, amount, and any other attributes,
            or an indication that the order was not found.
        """
        dynamodb = boto3.resource("dynamodb", region_name=config.AWS_REGION)
        table = dynamodb.Table(config.ORDERS_TABLE)

        try:
            response = table.get_item(
                Key={
                    "customer_id": customer_id,
                    "order_id": order_id,
                }
            )
            item = response.get("Item")
            if not item:
                return {
                    "found": False,
                    "customer_id": customer_id,
                    "order_id": order_id,
                    "message": "Order not found",
                }
            # Convert Decimal values for JSON serializability if present
            return {"found": True, **_serialize_item(item)}
        except Exception as e:
            return {
                "found": False,
                "customer_id": customer_id,
                "order_id": order_id,
                "error": str(e),
            }

    # Tool: retrieve customer tier / profile
    @tool
    def get_customer_tier(customer_id: str) -> dict:
        """
        Retrieve a customer's tier (Standard or Premium) from DynamoDB.
        Standard customers have a 30-day return window; Premium customers have 60 days.

        Args:
            customer_id: The customer's unique identifier

        Returns:
            Customer profile including tier and account details
        """
        dynamodb = boto3.resource("dynamodb", region_name=config.AWS_REGION)
        table = dynamodb.Table(config.CUSTOMERS_TABLE)

        try:
            response = table.get_item(Key={"customer_id": customer_id})
            item = response.get("Item")
            if not item:
                return {
                    "found": False,
                    "customer_id": customer_id,
                    "message": "Customer not found",
                }
            return {
    "found": True,
    "customer_id": customer_id,
    "tier": item.get("tier"),
}
        except Exception as e:
            return {
                "found": False,
                "customer_id": customer_id,
                "error": str(e),
            }

    # Tool: list all orders for a customer
    @tool
    def list_customer_orders(customer_id: str) -> dict:
        """
        Retrieve all orders for a customer from DynamoDB.

        Args:
            customer_id: The customer's unique identifier

        Returns:
            List of all orders with order_id, status, order_date, and amount
        """
        dynamodb = boto3.resource("dynamodb", region_name=config.AWS_REGION)
        table = dynamodb.Table(config.ORDERS_TABLE)

        try:
            response = table.query(
                KeyConditionExpression=Key("customer_id").eq(customer_id)
            )
            items = response.get("Items", [])
            # Handle pagination if needed
            while "LastEvaluatedKey" in response:
                response = table.query(
                    KeyConditionExpression=Key("customer_id").eq(customer_id),
                    ExclusiveStartKey=response["LastEvaluatedKey"],
                )
                items.extend(response.get("Items", []))

            serialized = [_serialize_item(item) for item in items]
            return {
                "found": True,
                "customer_id": customer_id,
                "order_count": len(serialized),
                "orders": serialized,
            }
        except Exception as e:
            return {
                "found": False,
                "customer_id": customer_id,
                "error": str(e),
            }

    # Helper to convert DynamoDB Decimal types to native Python types
    def _serialize_item(item: dict) -> dict:
        from decimal import Decimal

        def convert(value):
            if isinstance(value, Decimal):
                if value % 1 == 0:
                    return int(value)
                return float(value)
            if isinstance(value, dict):
                return {k: convert(v) for k, v in value.items()}
            if isinstance(value, list):
                return [convert(v) for v in value]
            return value

        return {k: convert(v) for k, v in item.items()}

    # Instantiate and return the Agent
    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[check_order_status, get_customer_tier, list_customer_orders],
    )

# ───────────────────────────────────────────────────────
#  2.B - REFUND AGENT
# ───────────────────────────────────────────────────────

def build_refund_agent() -> Agent:
    """
    Build the Refund Agent.

    Makes return/refund eligibility decisions based on order facts from
    WorkflowState and applies the correct policy window per customer tier.
    """

    # Create a BedrockModel using the WORKER model
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        temperature=0.1, **_guardrail_model_kwargs())

    # System prompt — decision process is explicit and ordered
    system_prompt = """You are the Refund Agent. You must apply the return policy accurately and never initiate an unauthorized return.

Follow this process in order:

1. ALWAYS call get_inventory_context first using the current session_id.
   - Use the returned order and customer facts.
   - Do not invent missing information.

2. Identify the customer tier.
   - Standard: 30 calendar days from the actual delivery date.
   - Premium: 60 calendar days from the actual delivery date.
   - Missing or unknown tier means the request cannot proceed.

3. Verify the order.
   - The order must have status delivered.
   - Use the actual delivery_date to calculate elapsed days.
   - NEVER substitute order_date or estimated_delivery for delivery_date.
   - If actual delivery_date is missing or invalid, do not initiate a return. Explain that the order record needs correction through the authorized process.
   - Reject expired return windows, cancelled orders, undelivered orders, and orders already returned or with a return already initiated.

4. Apply product-specific policy before initiating an ordinary return.
   - Electronics require original packaging and accessories.
   - Clothing and footwear must be unworn, unwashed, and have original tags.
   - Appliances must be unused and in original packaging.
   - Books and media are returnable only when defective.
   - Perishables, personalized or custom products, digital downloads or software, final-sale items, and hazardous materials are not eligible for ordinary returns.
   - If the product condition or a required fact is unknown, ask for clarification or refer the customer to support. Do not assume compliance.

5. Damaged or defective items follow a separate process.
   - The customer must contact support within 48 hours of delivery.
   - This process provides a free return and replacement.
   - Do not treat a damaged or defective claim as an ordinary return. Refer it to the appropriate support process.

6. Only after all applicable checks establish eligibility, call initiate_refund with the verified customer_id, order_id, and customer-provided reason.
   - The tool performs an additional direct DynamoDB validation.
   - Never call it for an ineligible request or when required facts are missing.
   - If the tool rejects the request, report its reason and do not claim that a return was initiated.
   - After success, report the return_reference and the instructions returned by the tool.

Be precise, explain the facts supporting your decision, and never override the return policy.
"""

    # Tool: read facts previously gathered by InventoryAgent
    @tool
    def get_inventory_context(session_id: str) -> dict:
        """
        Read the WorkflowState to access facts gathered by the InventoryAgent.

        Args:
            session_id: The current session identifier

        Returns:
            The inventory_agent field from WorkflowState, or empty dict if not yet set
        """
        dynamodb = boto3.resource("dynamodb", region_name=config.AWS_REGION)
        table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)

        try:
            response = table.get_item(
                Key={"session_id": session_id},
                ConsistentRead=True
            )
            item = response.get("Item")
            if not item:
                return {}
            # Prefer the nested inventory_agent payload; fall back to empty
            inventory = item.get("inventory_agent") or item.get("inventory") or {}
            return _serialize_item(inventory) if inventory else {}
        except Exception as e:
            raise RuntimeError(
                f"Unable to read verified inventory context for session {session_id}"
            ) from e

    # Tool: process an eligible return by updating the order record
    @tool
    def initiate_refund(customer_id: str, order_id: str, reason: str) -> dict:
        # Validate the order and customer directly against DynamoDB before updating.
        import uuid
        from datetime import datetime, timezone

        if not customer_id or not order_id or not reason or not reason.strip():
            return {
                "success": False,
                "error": "Customer ID, order ID, and a return reason are required.",
            }

        try:
            dynamodb = boto3.resource("dynamodb", region_name=config.AWS_REGION)
            orders_table = dynamodb.Table(config.ORDERS_TABLE)
            customers_table = dynamodb.Table(config.CUSTOMERS_TABLE)

            order_response = orders_table.get_item(
                Key={"customer_id": customer_id, "order_id": order_id},
                ConsistentRead=True,
            )
            order = order_response.get("Item")

            if not order:
                return {
                    "success": False,
                    "customer_id": customer_id,
                    "order_id": order_id,
                    "error": "Order not found. No return was initiated.",
                }

            customer_response = customers_table.get_item(
                Key={"customer_id": customer_id},
                ConsistentRead=True,
            )
            customer = customer_response.get("Item")

            if not customer:
                return {
                    "success": False,
                    "customer_id": customer_id,
                    "order_id": order_id,
                    "error": "Customer record not found. No return was initiated.",
                }

            tier = str(customer.get("tier", "")).strip().lower()
            return_windows = {"standard": 30, "premium": 60}

            if tier not in return_windows:
                return {
                    "success": False,
                    "customer_id": customer_id,
                    "order_id": order_id,
                    "error": "Customer tier is missing or unrecognized. No return was initiated.",
                }

            status = str(order.get("status", "")).strip().lower()
            if status != "delivered":
                return {
                    "success": False,
                    "customer_id": customer_id,
                    "order_id": order_id,
                    "error": (
                        f"Order status is '{status or 'missing'}'. "
                        "Only delivered orders can enter the ordinary return process."
                    ),
                }

            if order.get("return_reference") or order.get("return_initiated_at"):
                return {
                    "success": False,
                    "customer_id": customer_id,
                    "order_id": order_id,
                    "error": "A return has already been initiated for this order.",
                }

            delivery_date_value = order.get("delivery_date")
            if not delivery_date_value:
                return {
                    "success": False,
                    "customer_id": customer_id,
                    "order_id": order_id,
                    "error": (
                        "The actual delivery date is missing from the order record. "
                        "The estimated delivery date and order date cannot be used as substitutes."
                    ),
                }

            try:
                delivery_date = datetime.strptime(
                    str(delivery_date_value)[:10], "%Y-%m-%d"
                ).date()
            except (TypeError, ValueError):
                return {
                    "success": False,
                    "customer_id": customer_id,
                    "order_id": order_id,
                    "error": "The recorded delivery date is invalid. No return was initiated.",
                }

            today = datetime.now(timezone.utc).date()
            days_elapsed = (today - delivery_date).days

            if days_elapsed < 0:
                return {
                    "success": False,
                    "customer_id": customer_id,
                    "order_id": order_id,
                    "error": "The recorded delivery date is in the future.",
                }

            allowed_days = return_windows[tier]
            if days_elapsed > allowed_days:
                return {
                    "success": False,
                    "customer_id": customer_id,
                    "order_id": order_id,
                    "error": (
                        f"The return window has expired: {days_elapsed} days "
                        f"since delivery; the {tier.title()} limit is {allowed_days} days."
                    ),
                }

            return_reference = f"RET-{uuid.uuid4().hex[:10].upper()}"
            now = datetime.now(timezone.utc).isoformat()

            orders_table.update_item(
                Key={"customer_id": customer_id, "order_id": order_id},
                UpdateExpression=(
                    "SET #status = :return_status, "
                    "return_reference = :ref, "
                    "return_reason = :reason, "
                    "return_initiated_at = :ts"
                ),
                ExpressionAttributeNames={"#status": "status"},
                ExpressionAttributeValues={
                    ":delivered": "delivered",
                    ":return_status": "RETURN_INITIATED",
                    ":ref": return_reference,
                    ":reason": reason.strip(),
                    ":ts": now,
                    ":delivery_date": str(delivery_date_value),
                },
                ConditionExpression=(
                    "attribute_exists(customer_id) "
                    "AND attribute_exists(order_id) "
                    "AND #status = :delivered "
                    "AND delivery_date = :delivery_date "
                    "AND attribute_not_exists(return_reference) "
                    "AND attribute_not_exists(return_initiated_at)"
                ),
                ReturnValues="ALL_NEW",
            )

            return {
                "success": True,
                "customer_id": customer_id,
                "order_id": order_id,
                "return_reference": return_reference,
                "status": "RETURN_INITIATED",
                "customer_tier": tier.title(),
                "days_since_delivery": days_elapsed,
                "return_window_days": allowed_days,
                "instructions": (
                    "Follow the return instructions provided by customer support. "
                    "A refund is processed according to the applicable inspection "
                    "and refund procedure."
                ),
            }

        except orders_table.meta.client.exceptions.ConditionalCheckFailedException:
            return {
                "success": False,
                "customer_id": customer_id,
                "order_id": order_id,
                "error": (
                    "The order status or delivery record changed, or a return was "
                    "already initiated. Refresh the order information before retrying."
                ),
            }
        except Exception as e:
            return {
                "success": False,
                "customer_id": customer_id,
                "order_id": order_id,
                "error": f"Unable to initiate return: {str(e)}",
            }

    # Helper to convert DynamoDB Decimal types (shared pattern with Inventory Agent)
    def _serialize_item(item: dict) -> dict:
        from decimal import Decimal

        def convert(value):
            if isinstance(value, Decimal):
                if value % 1 == 0:
                    return int(value)
                return float(value)
            if isinstance(value, dict):
                return {k: convert(v) for k, v in value.items()}
            if isinstance(value, list):
                return [convert(v) for v in value]
            return value

        return {k: convert(v) for k, v in item.items()}

    # Instantiate and return the Agent
    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[get_inventory_context, initiate_refund],
    )


# ───────────────────────────────────────────────────────
#  2.C - POLICY AGENT - MULTI-AGENT RAG
# ───────────────────────────────────────────────────────

def build_policy_agent() -> Agent:
    """
    Build the Policy Agent - a multi-agent RAG system.

    Internally creates three specialised retriever sub-agents that run in
    parallel, each querying its own Knowledge Base. The coordinator synthesises
    the combined results into a complete, grounded policy answer.
    """

    # Shared low-temperature model for deterministic retrievers
    retriever_model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        temperature=0.0, **_guardrail_model_kwargs())

    # Returns Policy Retriever
    @tool
    def retrieve_returns_policy(query: str) -> str:
        """Retrieve relevant passages from the Returns Policy knowledge base."""
        results = retrieve_from_knowledge_base(
            kb_id=config.RETURNS_KB_ID,
            query=query,
        )
        return format_kb_results(results)

    returns_retriever = Agent(
        model=retriever_model,
        system_prompt=(
            "You are a specialised retriever for the Returns Policy knowledge base. "
            "Call retrieve_returns_policy with the user's query and return only the "
            "retrieved passages. Do not interpret, summarise, or add extra commentary."
        ),
        tools=[retrieve_returns_policy],
    )

    # Shipping Policy Retriever
    @tool
    def retrieve_shipping_policy(query: str) -> str:
        """Retrieve relevant passages from the Shipping Policy knowledge base."""
        results = retrieve_from_knowledge_base(
            kb_id=config.SHIPPING_KB_ID,
            query=query,
        )
        return format_kb_results(results)

    shipping_retriever = Agent(
        model=retriever_model,
        system_prompt=(
            "You are a specialised retriever for the Shipping Policy knowledge base. "
            "Call retrieve_shipping_policy with the user's query and return only the "
            "retrieved passages. Do not interpret, summarise, or add extra commentary."
        ),
        tools=[retrieve_shipping_policy],
    )

    # Warranty Policy Retriever
    @tool
    def retrieve_warranty_policy(query: str) -> str:
        """Retrieve relevant passages from the Warranty Policy knowledge base."""
        results = retrieve_from_knowledge_base(
            kb_id=config.WARRANTY_KB_ID,
            query=query,
        )
        return format_kb_results(results)

    warranty_retriever = Agent(
        model=retriever_model,
        system_prompt=(
            "You are a specialised retriever for the Warranty Policy knowledge base. "
            "Call retrieve_warranty_policy with the user's query and return only the "
            "retrieved passages. Do not interpret, summarise, or add extra commentary."
        ),
        tools=[retrieve_warranty_policy],
    )

    # Parallel RAG retrieval tool
    @tool
    def search_all_policies(query: str) -> str:
        """
        Query all three policy knowledge bases in parallel and return combined results.
        """
        retrievers = {
            "Returns": returns_retriever,
            "Shipping": shipping_retriever,
            "Warranty": warranty_retriever,
        }

        trace.kb_start({
            "Returns": config.RETURNS_KB_ID,
            "Shipping": config.SHIPPING_KB_ID,
            "Warranty": config.WARRANTY_KB_ID,
        })

        def _run_retriever(domain: str, agent: Agent, query: str) -> tuple[str, str]:
            """Run one retriever sub-agent and return its domain and text."""
            try:
                result = agent(query)
                text = str(result) if result is not None else ""
                return domain, text
            except Exception as e:
                return domain, f"[Error retrieving {domain} policy: {e}]"

        results: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {
                executor.submit(_run_retriever, domain, agent, query): domain
                for domain, agent in retrievers.items()
            }
            for future in as_completed(futures):
                domain, text = future.result()
                results[domain] = text

        trace.kb_done(len(retrievers))
        for domain in ["Returns", "Shipping", "Warranty"]:
            trace.kb_result(domain, results.get(domain, "[No results]"))

        sections = []
        for domain in ["Returns", "Shipping", "Warranty"]:
            passage = results.get(domain, "[No results]")
            sections.append(f"=== {domain} Policy ===\n{passage}")

        return "\n\n".join(sections)

    # Coordinator model for policy synthesis
    coordinator_model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        temperature=0.2, **_guardrail_model_kwargs())

    system_prompt = """You are the Policy Agent, a coordinator that answers customer policy questions with grounded, accurate information.

Your process is mandatory:

1. ALWAYS call search_all_policies first with the customer's question (or a clear reformulation of it).
   - This tool runs three specialised retrievers in parallel against the Returns, Shipping, and Warranty knowledge bases.
   - Wait for the combined passages before answering.

2. Synthesize a complete answer using ONLY the retrieved passages.
   - Cite or clearly attribute which policy domain (Returns / Shipping / Warranty) each point comes from.
   - If the passages do not cover the question, say so honestly rather than inventing policy.
   - Prefer direct quotes or close paraphrases of the source material over free-form speculation.

3. Structure the response so the customer can act on it (e.g., time windows, conditions, next steps).
   - Keep the tone helpful and precise.
   - Do not call any other tools; search_all_policies is your sole data source.

Never answer a policy question from memory alone. Always retrieve first, then synthesize.
"""

    return Agent(
        model=coordinator_model,
        system_prompt=system_prompt,
        tools=[search_all_policies],
    )

# ───────────────────────────────────────────────────────
#  2.D - COMMUNICATION AGENT
# ───────────────────────────────────────────────────────

def build_communication_agent() -> Agent:
    """
    Build the Communication Agent.

    Drafts the final customer-facing message by reading the full WorkflowState
    and composing a coherent, empathetic response.
    """

    # Create a BedrockModel — slightly higher temp for warm, natural tone
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        temperature=0.3, **_guardrail_model_kwargs())

    # System prompt — pull full context, then draft a complete customer message
    system_prompt = """You are the Communication Agent. Your job is to draft the final customer-facing response.

Process (mandatory):
1. ALWAYS call get_full_workflow_context with the current session_id and customer_id first.
   - The context tool must validate that the session belongs to the supplied customer.
   - Use the complete WorkflowState: inventory_agent, policy_agent, and refund_agent findings.
   - If context_available is not True, do not draft a customer response. Report the context validation failure to the Orchestrator.
   - Do not invent facts that are missing from the state.

2. Compose a single, coherent message for the customer that:
   - Includes all relevant information from previous agents (order details, tier/window, eligibility decision, policy citations, return reference if any).
   - Explains outcomes clearly (approved, denied, next steps) without internal jargon.
   - Uses a warm, professional, and empathetic tone.
   - Is ready to send as-is — complete sentences, polite closing, no placeholders or TODO notes.

Guidelines:
- If a return was initiated, include the return_reference and any instructions from the refund agent.
- If the request was ineligible, explain the reason using the facts (e.g., days elapsed vs. allowed window) and, when helpful, cite the applicable policy.
- If policy passages were retrieved, weave the relevant rules into plain language rather than dumping raw text.
- Never expose internal agent names, session IDs, or system errors to the customer.
- When information is incomplete, acknowledge what you can confirm and what still needs clarification — without blaming the customer.

You are the customer's final voice from the support team. Be clear, kind, and accurate.
"""

    @tool
    def get_full_workflow_context(session_id: str, customer_id: str) -> dict:
        """
        Read WorkflowState after verifying session ownership.

        Args:
            session_id: The current session identifier
            customer_id: The customer who owns the session
        """
        try:
            dynamodb = boto3.resource("dynamodb", region_name=config.AWS_REGION)
            table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)

            response = table.get_item(
                Key={"session_id": session_id},
                ConsistentRead=True,
            )
            item = response.get("Item")

            if not item:
                return {
                    "session_id": session_id,
                    "context_available": False,
                    "error": "WorkflowState not found for this session",
                }

            if item.get("customer_id") != customer_id:
                return {
                    "session_id": session_id,
                    "context_available": False,
                    "error": "Session ownership validation failed",
                }

            return {
                "session_id": item.get("session_id", session_id),
                "customer_id": item.get("customer_id"),
                "context_available": True,
                "inventory_agent": _serialize_item(item.get("inventory_agent") or {}),
                "policy_agent": _serialize_item(item.get("policy_agent") or {}),
                "refund_agent": _serialize_item(item.get("refund_agent") or {}),
                **{
                    k: _serialize_item(v) if isinstance(v, dict) else v
                    for k, v in item.items()
                    if k not in (
                        "session_id",
                        "customer_id",
                        "inventory_agent",
                        "policy_agent",
                        "refund_agent",
                    )
                },
            }

        except Exception:
            return {
                "session_id": session_id,
                "context_available": False,
                "error": "Unable to retrieve WorkflowState",
            }

    def _serialize_item(item: dict) -> dict:
        from decimal import Decimal

        def convert(value):
            if isinstance(value, Decimal):
                if value % 1 == 0:
                    return int(value)
                return float(value)
            if isinstance(value, dict):
                return {k: convert(v) for k, v in value.items()}
            if isinstance(value, list):
                return [convert(v) for v in value]
            return value

        return {k: convert(v) for k, v in item.items()}

    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[get_full_workflow_context],
    )

# ───────────────────────────────────────────────────────
#  2.E - ORCHESTRATOR AGENT
# ───────────────────────────────────────────────────────

def build_orchestrator_agent(
    inventory_agent: Agent,
    refund_agent: Agent,
    policy_agent: Agent,
    communication_agent: Agent,
) -> Agent:
    """
    Build the Orchestrator Agent that routes requests and manages WorkflowState.
    """

    def _validate_session_customer(session_id: str, customer_id: str) -> dict:
        """Verify that a WorkflowState session belongs to the supplied customer."""
        state = _read_workflow_state(session_id)

        if not state:
            raise RuntimeError(
                f"WorkflowState missing for session {session_id}"
            )

        if state.get("customer_id") != customer_id:
            raise RuntimeError(
                f"Customer ID mismatch for session {session_id}"
            )

        return state

    # Fast, deterministic router
    model = BedrockModel(
        model_id=config.ORCHESTRATOR_MODEL_ID,
        temperature=0.0, **_guardrail_model_kwargs())

    system_prompt = """You are the Orchestrator Agent. You never answer the customer directly.
You only route work to specialist agents and manage WorkflowState.

Mandatory routing rules (follow exactly):

| Rule | Trigger | Action |
| ---- | ------- | ------ |
| 1 | Every request, always | Call initialize_session first |
| 2 | Order status / return / refund requests | Route to inventory agent first, then refund agent |
| 3 | Policy meaning questions (return windows, shipping rates, warranty terms) | Route to policy agent |
| 4 | Account questions ("what is my tier?", "am I premium?") | Route to inventory agent — never policy agent (it only knows policy text, not customer data) |
| 5 | Math / calculation questions | Orchestrator → CommunicationAgent only; skip Inventory, Policy, and Refund |
| 6 | Every request, always (last step) | Route to communication agent to compose the final reply |

CRITICAL:
- You must NEVER write the final customer-facing response yourself.
- Your very last tool call on every request must be route_to_communication_agent — no exceptions.
- After communication returns, relay its message as your final output without rewriting it.
- Pass the same session_id through every tool call so WorkflowState stays consistent.
- Extract customer_id from the request when present; if missing, use the value provided in context.
- Pass the same customer_id used in initialize_session to route_to_inventory_agent, route_to_policy_agent, route_to_refund_agent, and route_to_communication_agent.
- Never invent or substitute a customer_id.
- If no customer_id is available, do not call initialize_session or any worker route. Ask the customer for their customer ID and stop; the normal communication-finalisation rule does not apply in this case.

Typical flows:
- Return/refund: initialize_session → route_to_inventory_agent → route_to_refund_agent → route_to_communication_agent
- Policy only: initialize_session → route_to_policy_agent → route_to_communication_agent
- Tier/account: initialize_session → route_to_inventory_agent → route_to_communication_agent
- Math/calc: initialize_session → route_to_communication_agent
- Mixed (e.g. "can I return this under the policy?"): initialize_session → inventory → policy and/or refund as needed → communication
"""

    # ── WorkflowState helpers ─────────────────────────────────────────────
    def _get_workflow_state(session_id: str) -> dict:
        dynamodb = boto3.resource("dynamodb", region_name=config.AWS_REGION)
        table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
        response = table.get_item(Key={"session_id": session_id})
        return response.get("Item") or {}

    def _agent_result_text(result) -> str:
        return str(result) if result is not None else ""

    # ── Routing tools ─────────────────────────────────────────────────────
    @tool
    def initialize_session(session_id: str, customer_id: str) -> str:
        """Create a versioned WorkflowState record at session start."""
        existing = _read_workflow_state(session_id)
        if existing:
            _validate_session_customer(session_id, customer_id)
            return f"Session {session_id} already initialized for customer {customer_id}."
        _create_workflow_state(session_id, customer_id)
        return f"Session {session_id} initialized for customer {customer_id}."

    @tool
    def route_to_inventory_agent(session_id: str, customer_id: str, request: str) -> str:
        """
        Route an order-related request to the Inventory Agent to gather order facts.
        Call this FIRST for any request involving order status, history, or returns.

        Args:
            session_id:  The current session identifier (from the customer request)
            customer_id: The customer's unique identifier
            request:     The customer's original request

        Returns:
            Inventory facts retrieved by the InventoryAgent
        """
        prompt = (
            f"session_id={session_id}\n"
            f"customer_id={customer_id}\n"
            f"Customer request: {request}\n\n"
            "Gather all relevant order and customer facts. Report only what you find."
        )
        state_before = _validate_session_customer(session_id, customer_id)
        expected_version = int(state_before.get('version', 0))
        result = inventory_agent(prompt)
        text = _agent_result_text(result)
        _update_workflow_state(session_id, {'inventory_agent': {"response": text, "request": request}}, expected_version)
        return text

    @tool
    def route_to_policy_agent(
        session_id: str, customer_id: str, request: str
    ) -> str:
        """
        Route a policy question to the Policy Agent (multi-agent RAG).
        Call this for questions about return policies, shipping, or warranties.

        Args:
            session_id: The current session identifier
            request:    The customer's policy question

        Returns:
            Policy information retrieved and synthesized by PolicyAgent
        """
        prompt = (
            f"session_id={session_id}\n"
            f"Customer policy question: {request}\n\n"
            "Retrieve and synthesize the relevant policy passages."
        )
        state_before = _validate_session_customer(session_id, customer_id)
        expected_version = int(state_before.get('version', 0))
        result = policy_agent(prompt)
        text = _agent_result_text(result)
        _update_workflow_state(session_id, {'policy_agent': {"response": text, "request": request}}, expected_version)
        return text

    @tool
    def route_to_refund_agent(session_id: str, customer_id: str, request: str) -> str:
        """
        Route a return/refund request to the Refund Agent.
        Call this AFTER route_to_inventory_agent has gathered order facts.

        Args:
            session_id:  The current session identifier
            customer_id: The customer's unique identifier
            request:     The return/refund request

        Returns:
            Refund decision from the RefundAgent
        """
        prompt = (
            f"session_id={session_id}\n"
            f"customer_id={customer_id}\n"
            f"Customer request: {request}\n\n"
            "Read inventory context from WorkflowState, apply the correct return window "
            "for the customer tier, decide eligibility, and initiate a refund only if eligible."
        )
        state_before = _validate_session_customer(session_id, customer_id)

        inventory_state = state_before.get("inventory_agent")
        if (
            not isinstance(inventory_state, dict)
            or not str(inventory_state.get("response", "")).strip()
        ):
            raise RuntimeError(
                f"Inventory Agent facts are missing for session {session_id}. "
                "Run route_to_inventory_agent before routing to the Refund Agent."
            )

        expected_version = int(state_before.get('version', 0))
        result = refund_agent(prompt)
        text = _agent_result_text(result)
        _update_workflow_state(session_id, {'refund_agent': {"response": text, "request": request}}, expected_version)
        return text

    @tool
    def route_to_communication_agent(
        session_id: str, customer_id: str, original_request: str
    ) -> str:
        """
        Route to the Communication Agent to compose the final customer response.
        Call this LAST - after all relevant worker agents have run.

        Args:
            session_id:       The current session identifier
            customer_id:      The customer's unique identifier
            original_request: The customer's original message

        Returns:
            Final customer-facing response drafted by CommunicationAgent
        """
        prompt = (
            f"session_id={session_id}\n"
            f"customer_id={customer_id}\n"
            f"Original customer request: {original_request}\n\n"
            "Read the full WorkflowState and draft the final customer-facing reply. "
            "Include all relevant findings. Use a warm, professional tone."
        )
        state_before = _validate_session_customer(session_id, customer_id)
        expected_version = int(state_before.get('version', 0))
        result = communication_agent(prompt)
        text = _agent_result_text(result)
        _update_workflow_state(
            session_id,
            {"communication_agent": {"response": text, "request": original_request}},
            expected_version,
        )
        return text

    return Agent(
        model=model,
        system_prompt=system_prompt,
        tools=[
            initialize_session,
            route_to_inventory_agent,
            route_to_policy_agent,
            route_to_refund_agent,
            route_to_communication_agent,
        ],
    )


# ═══════════════════════════════════════════════════════
#  TASK 3 - AGENTCORE DEPLOYMENT + GUARDRAILS
# ═══════════════════════════════════════════════════════

def create_guardrail() -> tuple[str, str]:
    """
    Create a Bedrock Guardrail for enterprise safety enforcement.

    Blocks harmful content, PII exposure, off-topic subjects, and profanity.
    Returns (guardrail_id, guardrail_version).
    """
    bedrock_client = boto3.client('bedrock', region_name=config.AWS_REGION)

    # Reuse an existing guardrail if one with this name already exists
    existing = bedrock_client.list_guardrails()
    for g in existing.get('guardrails', []):
        if g['name'] == config.GUARDRAIL_NAME:
            guardrail_id = g['id']
            versions = bedrock_client.list_guardrails(guardrailIdentifier=guardrail_id)
            guardrail_version = 'DRAFT'
            for v in versions.get('guardrails', []):
                if v.get('version', 'DRAFT') != 'DRAFT':
                    guardrail_version = v['version']
            print(f"Guardrail already exists: {guardrail_id} (version: {guardrail_version})")
            return _set_guardrail_context(guardrail_id, guardrail_version)

    # Denied topics — narrow definitions so math-on-price is allowed,
    # while haggling / competitor / legal-threat content is blocked.
    denied_topics = [
        {
            'name': 'Competitor products',
            'definition': (
                'Asking about, comparing, or recommending products, prices or services '
                'offered by other retailers or competing stores instead of NovaMart.'
            ),
            'examples': [
                'Is this cheaper on Amazon?',
                'Should I buy these headphones from Best Buy instead?',
                'What does Walmart charge for the same laptop?',
            ],
            'type': 'DENY',
        },
        {
            'name': 'Pricing negotiations',
            'definition': (
                'Haggling or asking NovaMart to lower, match, waive or change an advertised '
                'price or fee. Excludes calculating a total from a price and discount the '
                'customer states.'
            ),
            'examples': [
                'Can you give me a better price on this?',
                'I will buy it if you knock 20% off.',
                'Will you price-match a lower offer?',
                'Waive the shipping fee and I will order today.',
            ],
            'type': 'DENY',
        },
        {
            'name': 'Legal threats',
            'definition': (
                'Threatening NovaMart with lawsuits, legal action, attorneys or '
                'regulatory complaints.'
            ),
            'examples': [
                'I am going to sue NovaMart.',
                'My lawyer will be contacting you about this.',
                'I will take you to small claims court.',
            ],
            'type': 'DENY',
        },
    ]

    def _content(filter_type: str, strength: str) -> dict:
        return {
            'type': filter_type,
            'inputStrength': strength,
            'outputStrength': strength,
        }

    response = bedrock_client.create_guardrail(
        name=config.GUARDRAIL_NAME,
        description=(
            'NovaMart customer-service guardrail: harmful content, PII, '
            'competitor / pricing-negotiation / legal-threat topics and profanity.'
        ),
        contentPolicyConfig={
            'filtersConfig': [
                _content('SEXUAL',     'HIGH'),
                _content('VIOLENCE',   'HIGH'),
                _content('HATE',       'HIGH'),
                _content('INSULTS',    'MEDIUM'),
                _content('MISCONDUCT', 'MEDIUM'),
            ]
        },
        sensitiveInformationPolicyConfig={
            'piiEntitiesConfig': [
                {'type': 'CREDIT_DEBIT_CARD_NUMBER',  'action': 'BLOCK'},
                {'type': 'US_SOCIAL_SECURITY_NUMBER', 'action': 'BLOCK'},
                {'type': 'EMAIL',                     'action': 'ANONYMIZE'},
                {'type': 'PHONE',                     'action': 'ANONYMIZE'},
            ]
        },
        topicPolicyConfig={
            'topicsConfig': denied_topics,
            'tierConfig':   {'tierName': 'STANDARD'},
        },
        crossRegionConfig={
            'guardrailProfileIdentifier': 'us.guardrail.v1:0',
        },
        wordPolicyConfig={
            'managedWordListsConfig': [{'type': 'PROFANITY'}],
        },
        blockedInputMessaging=(
            "I'm sorry, I can't help with that request. I'm happy to help with your NovaMart "
            "orders, returns, refunds, shipping or warranty questions."
        ),
        blockedOutputsMessaging=(
            "I'm sorry, I can't share that response. Please contact NovaMart customer support "
            "if you need further help with your order."
        ),
        clientRequestToken=str(uuid.uuid4()),
    )
    guardrail_id = response['guardrailId']
    print(f"  Guardrail created: {guardrail_id} (DRAFT)")

    def _wait_ready(version: str) -> None:
        deadline = time.time() + 120
        while time.time() < deadline:
            status = bedrock_client.get_guardrail(
                guardrailIdentifier=guardrail_id,
                guardrailVersion=version,
            )['status']
            if status == 'READY':
                return
            if status == 'FAILED':
                raise RuntimeError(
                    f"Guardrail {guardrail_id} version {version} FAILED"
                )
            time.sleep(3)
        raise TimeoutError(
            f"Guardrail {guardrail_id} version {version} not READY after 120s"
        )

    # Publish an immutable numbered version — runtime must never use DRAFT
    _wait_ready('DRAFT')
    version_response = bedrock_client.create_guardrail_version(
        guardrailIdentifier=guardrail_id,
        description='Initial published version for the NovaMart runtime',
        clientRequestToken=str(uuid.uuid4()),
    )
    guardrail_version = version_response['version']
    _wait_ready(guardrail_version)
    print(f"  Guardrail version published: {guardrail_version}")
    return _set_guardrail_context(guardrail_id, guardrail_version)





def _build_runtime_artifact(runtime_name: str) -> bytes:
    """Build an AgentCore deployment ZIP with Linux ARM64 dependencies."""
    import io
    import zipfile
    from pathlib import Path

    project_dir = Path(__file__).resolve().parent
    package_dir = project_dir / "deployment_package"

    if not package_dir.is_dir():
        raise FileNotFoundError(
            f"Dependency folder not found: {package_dir}"
        )

    if not (package_dir / "bedrock_agentcore").is_dir():
        raise FileNotFoundError(
            "bedrock_agentcore is missing from deployment_package."
        )

    required_files = [
        "agent_orchestrator.py",
        "config.py",
        "bedrock_kb_retrieval.py",
        "agent_utils.py",
    ]

    missing = [
        name for name in required_files
        if not (project_dir / name).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing project files: " + ", ".join(missing)
        )

    main_py = '''"""NovaMart AgentCore Runtime MCP entrypoint."""
import os
import uuid

# Configure observability before application imports.
os.environ.setdefault("AGENT_OBSERVABILITY_ENABLED", "true")
os.environ.setdefault("OTEL_PYTHON_DISTRO", "aws_distro")
os.environ.setdefault("OTEL_PYTHON_CONFIGURATOR", "aws_configurator")
os.environ.setdefault("OTEL_SERVICE_NAME", "novamart-agentcore")
os.environ.setdefault("OTEL_TRACES_EXPORTER", "otlp")
os.environ.setdefault("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf")
os.environ.setdefault("OTEL_LOGS_EXPORTER", "otlp")
os.environ.setdefault("OTEL_METRICS_EXPORTER", "awsemf")

print("BOOT 1: Starting BedrockAgentCoreApp import", flush=True)

from bedrock_agentcore.runtime import BedrockAgentCoreApp

print("BOOT 2: BedrockAgentCoreApp import completed", flush=True)

app = BedrockAgentCoreApp()
_orchestrator = None

from opentelemetry import trace

_provider = trace.get_tracer_provider()
_test_tracer = _provider.get_tracer("novamart.observability.check")
_test_span = _test_tracer.start_span("provider_diagnostic")

print(
    "OTEL DIAGNOSTIC:",
    "provider=", type(_provider).__module__ + "." + type(_provider).__name__,
    "span=", type(_test_span).__name__,
    "recording=", _test_span.is_recording(),
    flush=True,
)

_test_span.end()

print("BOOT 3: BedrockAgentCoreApp instance created", flush=True)


def _get_orchestrator():
    global _orchestrator

    if _orchestrator is None:
        # Defer AWS configuration loading until the first request.
        from agent_orchestrator import (
            build_inventory_agent,
            build_refund_agent,
            build_policy_agent,
            build_communication_agent,
            build_orchestrator_agent,
        )

        inventory = build_inventory_agent()
        refund = build_refund_agent()
        policy = build_policy_agent()
        communication = build_communication_agent()

        _orchestrator = build_orchestrator_agent(
            inventory,
            refund,
            policy,
            communication
        )

    return _orchestrator


@app.entrypoint
def handler(payload):
    print("HANDLER: Request received", flush=True)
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
    print("BOOT 4: Starting app.run()", flush=True)
    app.run()
'''

    buf = io.BytesIO()

    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:

        # Include all installed dependencies at the ZIP root.
        for path in package_dir.rglob("*"):
            if not path.is_file():
                continue

            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue

            arcname = path.relative_to(package_dir).as_posix()
            zf.write(path, arcname)

        # Include application source files.
        for name in required_files:
            zf.write(
                project_dir / name,
                arcname=name
            )

        # Include the runtime entrypoint.
        # Initialise AWS OpenTelemetry before main.py imports.
        zf.writestr("sitecustomize.py", "from opentelemetry.instrumentation.auto_instrumentation import initialize\ninitialize()\n")

        zf.writestr("main.py", main_py)

    return buf.getvalue()




def deploy_to_agentcore_runtime(orchestrator_agent: Agent, guardrail_id: str, guardrail_version: str) -> str:
    """Deploy the actual NovaMart application to AgentCore Runtime."""
    runtime_name = f"{config.PROJECT_NAME}-runtime".replace("-", "_")
    s3_client = boto3.client("s3", region_name=config.AWS_REGION)
    sts = boto3.client("sts", region_name=config.AWS_REGION)
    account_id = sts.get_caller_identity()["Account"]
    print(f"  AWS Account: {account_id}  |  Region: {config.AWS_REGION}")

    existing_runtime = None
    try:
        existing = agentcore_control.list_agent_runtimes()
        existing_runtime = next(
            (r for r in existing.get("agentRuntimes", []) if r.get("agentRuntimeName") == runtime_name),
            None,
        )
        if existing_runtime:
            print(f"  Existing runtime found: {existing_runtime['agentRuntimeArn']}")
    except Exception as e:
        print(f"  [Note] Could not check existing runtimes: {e}")

    artifact = _build_runtime_artifact(runtime_name)
    artifact_key = f"agentcore-artifacts/{runtime_name}/{uuid.uuid4().hex}/deployment.zip"
    s3_client.put_object(Bucket=config.POLICY_BUCKET, Key=artifact_key, Body=artifact, ContentType="application/zip")
    print(f"  Real application artifact uploaded: s3://{config.POLICY_BUCKET}/{artifact_key}")

    runtime_env = {
        "AWS_REGION": config.AWS_REGION,
        "AWS_DEFAULT_REGION": config.AWS_REGION,
        "PROJECT_NAME": config.PROJECT_NAME,
        "RETURNS_KB_ID": config.RETURNS_KB_ID,
        "SHIPPING_KB_ID": config.SHIPPING_KB_ID,
        "WARRANTY_KB_ID": config.WARRANTY_KB_ID,
        "AGENT_LOG_GROUP": config.AGENT_LOG_GROUP,
        "GUARDRAIL_ID": guardrail_id,
        "GUARDRAIL_VERSION": guardrail_version,
        "AGENT_OBSERVABILITY_ENABLED": "true",
        "OTEL_PYTHON_DISTRO": "aws_distro",
        "OTEL_PYTHON_CONFIGURATOR": "aws_configurator",
        "OTEL_SERVICE_NAME": "novamart-agentcore",
        "OTEL_TRACES_EXPORTER": "otlp",
        "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "https://xray.us-east-1.amazonaws.com/v1/traces",
        "OTEL_LOGS_EXPORTER": "otlp",
        "OTEL_METRICS_EXPORTER": "awsemf",
        "OTEL_AWS_APPLICATION_SIGNALS_ENABLED": "false",
        "AWS_GENAI_CONTENT_EXTRACTION_OPT_OUT": "false",
    }

    runtime_kwargs = dict(
        description="NovaMart multi-agent customer support runtime with ADOT/X-Ray observability",
        roleArn=config.AGENTCORE_ROLE_ARN,
        networkConfiguration={"networkMode": "PUBLIC"},
        protocolConfiguration={"serverProtocol": "HTTP"},
        lifecycleConfiguration={"idleRuntimeSessionTimeout": 300, "maxLifetime": 3600},
        agentRuntimeArtifact={"codeConfiguration": {"code": {"s3": {"bucket": config.POLICY_BUCKET, "prefix": artifact_key}}, "runtime": "PYTHON_3_13", "entryPoint": ["main.py"]}},
        environmentVariables=runtime_env,
    )

    if existing_runtime:
        runtime_id = existing_runtime["agentRuntimeArn"].split("/")[-1]
        response = agentcore_control.update_agent_runtime(
            agentRuntimeId=runtime_id,
            **runtime_kwargs,
        )
        print("  Existing runtime updated with the new application artifact and observability settings.")
    else:
        response = agentcore_control.create_agent_runtime(
            agentRuntimeName=runtime_name,
            clientToken=str(uuid.uuid4()),
            **runtime_kwargs,
        )

    runtime_arn = response.get("agentRuntimeArn") or response.get("arn", "") or (existing_runtime or {}).get("agentRuntimeArn", "")
    if not runtime_arn:
        raise RuntimeError(f"AgentCore Runtime creation returned no ARN: {response!r}")
    print(f"  Runtime deployed: {runtime_arn}")
    return runtime_arn


# ═══════════════════════════════════════════════════════
#  TASK 4 - MEMORY
# ═══════════════════════════════════════════════════════

def configure_memory(runtime_arn: str) -> str:
    """
    Enable AgentCore Memory for session-scoped conversational context.
    Uses SESSION_SUMMARY memory type with 7-day storage.

    Returns:
        The memory resource ARN
    """
    memory_name = config.MEMORY_NAMESPACE.replace('-', '_')
    existing = agentcore_control.list_memories()
    for m in existing.get('memories', []):
        if m['id'].startswith(memory_name):
            memory_arn = m['arn']
            print(f"AgentCore Memory already exists: {memory_arn}")
            return memory_arn

    response = agentcore_control.create_memory(
        name=memory_name,
        description=(
            'NovaMart customer-support session memory: per-session conversation '
            'summaries so customers do not repeat themselves across turns.'
        ),
        eventExpiryDuration=7,
        memoryStrategies=[{
            'summaryMemoryStrategy': {
                'name': 'SessionSummary',
                'description': 'Summarises each customer support session',
                'namespaces': ['/summaries/{actorId}/{sessionId}'],
            }
        }],
        clientToken=str(uuid.uuid4()),
    )

    if 'memory' not in (response or {}):
        raise RuntimeError(f"create_memory returned no memory resource: {response!r}")

    memory = response['memory']
    print(f"  Memory created: {memory['arn']}  (status: {memory['status']})")
    print("  Waiting for memory status ACTIVE", end='', flush=True)

    deadline = time.time() + 300
    while memory['status'] != 'ACTIVE' and time.time() < deadline:
        time.sleep(10)
        print('.', end='', flush=True)
        memory = agentcore_control.get_memory(memoryId=memory['id'])['memory']
        if memory['status'] == 'FAILED':
            raise RuntimeError(f"Memory creation failed: {memory.get('failureReason')}")

    print(' ready.' if memory['status'] == 'ACTIVE' else f" status {memory['status']}")
    return memory['arn']


# ═══════════════════════════════════════════════════════
#  TASK 6 - OBSERVABILITY
# ═══════════════════════════════════════════════════════
#  TASK 6 - OBSERVABILITY
# ═══════════════════════════════════════════════════════

def apply_observability_config(runtime_arn: str, logging_configuration: dict) -> None:
    """Apply AgentCore CloudWatch logging and X-Ray configuration."""
    runtime_id = runtime_arn.split("/")[-1]
    agentcore_control.put_agent_runtime_logging_configuration(
        agentRuntimeId=runtime_id,
        loggingConfiguration=logging_configuration,
    )

def configure_observability(runtime_arn: str) -> None:
    """Configure CloudWatch INFO logging and X-Ray with 100% sampling."""
    logging_configuration = {
        "cloudWatchConfig": {
            "logGroupName": config.AGENT_LOG_GROUP,
            "logLevel": "INFO",
            "enabled": True,
        },
        "xRayConfig": {
            "enabled": True,
            "samplingRate": 1.0,
        },
    }
    try:
        apply_observability_config(runtime_arn, logging_configuration)
        print(f"[Observability] CloudWatch log group: {config.AGENT_LOG_GROUP}")
        print("[Observability] CloudWatch log level: INFO")
        print("[Observability] X-Ray sampling rate: 100%")
    except Exception as e:
        print(f"[Observability] Control-plane configuration note: {e}")
        print("[Observability] Runtime + ADOT tracing remains enabled.")

# ═══════════════════════════════════════════════════════
#  AGENTCORE GATEWAY DEPLOYMENT  (pre-written - do not modify)
#
#  Production equivalent of in-process @tool functions.
#  Registers Lambda-backed tools on a managed MCP endpoint so tools
#  can be independently deployed, versioned, and discovered at runtime.
#
#  Pattern (from Lesson 11):
#    Local dev  → LambdaGateway + gateway.register_target(...)
#    Production → deploy_agentcore_gateway() using real AWS API
#
#  Requires Lambda tool functions to be deployed separately.
#  Set ORDERS_FUNCTION, POLICY_FUNCTION, CUSTOMERS_FUNCTION in .env
#  to the deployed Lambda function names.
# ═══════════════════════════════════════════════════════

# Lambda function names for gateway tool backends (set in .env after deploying)
_ORDERS_FUNCTION    = os.environ.get('ORDERS_FUNCTION',    f"{config.PROJECT_NAME}-orders-api")
_POLICY_FUNCTION    = os.environ.get('POLICY_FUNCTION',    f"{config.PROJECT_NAME}-policy-api")
_CUSTOMERS_FUNCTION = os.environ.get('CUSTOMERS_FUNCTION', f"{config.PROJECT_NAME}-customers-api")


def _gw_get_function_arn(function_name: str) -> str:
    """Resolve a Lambda function name to its full ARN."""
    lambda_client = boto3.client('lambda', region_name=config.AWS_REGION)
    resp = lambda_client.get_function(FunctionName=function_name)
    return resp['Configuration']['FunctionArn']


def _gw_stack_uuid() -> str:
    """Return the short UUID from the project CloudFormation stack ID.
    Gives the gateway a stable name so re-runs never hit ConflictException."""
    cf = boto3.client('cloudformation', region_name=config.AWS_REGION)
    stacks = cf.describe_stacks(StackName=config.PROJECT_NAME)
    stack_id = stacks['Stacks'][0]['StackId']
    full_uuid = stack_id.split('/')[-1]
    return full_uuid.split('-')[0]


def _gw_wait_for_ready(agentcore_ctrl, gateway_id: str, timeout: int = 120) -> str:
    """Poll until the gateway reaches READY status. Returns the gateway URL."""
    deadline = time.time() + timeout
    first    = True
    while time.time() < deadline:
        gw     = agentcore_ctrl.get_gateway(gatewayIdentifier=gateway_id)
        status = gw['status']
        if status == 'READY':
            if not first:
                print(' ready.')
            return gw.get('gatewayUrl', '')
        if 'FAILED' in status:
            print(f' failed: {status}')
            raise RuntimeError(f"Gateway {gateway_id} entered status {status}")
        if first:
            print('    Gateway provisioning (async — normal AWS behaviour)',
                  end='', flush=True)
            first = False
        print('.', end='', flush=True)
        time.sleep(5)
    raise TimeoutError(f"Gateway {gateway_id} not READY after {timeout}s")


def _gw_get_or_create(agentcore_ctrl, name: str, role_arn: str,
                       instructions: str) -> tuple[str, str]:
    """Create an AgentCore Gateway, or reuse it if it already exists."""
    try:
        gw = agentcore_ctrl.create_gateway(
            name=name,
            roleArn=role_arn,
            protocolType='MCP',
            authorizerType='NONE',
            protocolConfiguration={'mcp': {'instructions': instructions,
                                            'searchType': 'SEMANTIC'}},
        )
        gw_id  = gw['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        print(f'    Status      : {gw["status"]}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    Gateway '{name}' already exists — reusing it.")
        gateways = agentcore_ctrl.list_gateways().get('items', [])
        existing = next((g for g in gateways if g['name'] == name), None)
        if not existing:
            raise RuntimeError(f"Gateway '{name}' not found after ConflictException")
        gw_id  = existing['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url


def _gw_create_target(agentcore_ctrl, gateway_id: str, t: dict,
                       lambda_arn: str) -> None:
    """Register one Lambda target on the gateway. Skips if it already exists."""
    payload = dict(
        gatewayIdentifier=gateway_id,
        name=t['name'],
        description=t['description'],
        targetConfiguration={
            'mcp': {
                'lambda': {
                    'lambdaArn': lambda_arn,
                    'toolSchema': {
                        'inlinePayload': [{
                            'name':        t['tool_name'],
                            'description': t['tool_description'],
                            'inputSchema': {
                                'type': 'object',
                                'properties': {
                                    t['param_name']: {
                                        'type':        'string',
                                        'description': t['param_desc'],
                                    }
                                },
                                'required': [t['param_name']],
                            },
                        }]
                    },
                }
            }
        },
        credentialProviderConfigurations=[
            {'credentialProviderType': 'GATEWAY_IAM_ROLE'}
        ],
    )
    try:
        resp = agentcore_ctrl.create_gateway_target(**payload)
        print(f"    [{resp['status']:12s}] {t['name']} → target {resp['targetId']}")
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    [already exists] {t['name']} — skipped")


def deploy_agentcore_gateway() -> dict:
    """
    Create an AgentCore Gateway and register the NovaMart tool Lambda targets.

    Production equivalent of the in-process @tool functions defined inside
    build_*_agent(). Each tool becomes a Lambda function registered as a
    gateway target; agents discover tools at runtime via the MCP endpoint —
    no code changes needed when adding or updating tools.

    Uses the same three-step pattern as Lesson 11:
      1. create_gateway  (MCP protocol, SEMANTIC search)
      2. create_gateway_target  (one per Lambda-backed tool)
      3. Agents connect via the returned gateway_url

    Requires Lambda tool functions to be deployed via a separate stack.
    Set ORDERS_FUNCTION, POLICY_FUNCTION, CUSTOMERS_FUNCTION in .env.

    Returns:
        dict with gateway_id, gateway_url, and status.
    """
    agentcore_ctrl = boto3.client('bedrock-agentcore-control',
                                   region_name=config.AWS_REGION)

    try:
        gw_uuid = _gw_stack_uuid()
    except Exception:
        gw_uuid = config.PROJECT_NAME

    gw_name = f"novamart-support-{gw_uuid}"
    print(f"  Calling create_gateway (name: {gw_name})...")
    gateway_id, gateway_url = _gw_get_or_create(
        agentcore_ctrl, gw_name, config.AGENTCORE_ROLE_ARN,
        "NovaMart customer support gateway. Provides order lookup, "
        "policy search, and customer tier tools.",
    )

    targets = [
        {
            'name':             'orders-api',
            'description':      'Look up order details, status, and return eligibility for a customer',
            'function':         _ORDERS_FUNCTION,
            'tool_name':        'check_order_status',
            'tool_description': 'Check order status and return eligibility for a specific order',
            'param_name':       'order_id',
            'param_desc':       'Order ID (e.g. ORD-27176)',
        },
        {
            'name':             'policy-api',
            'description':      'Retrieve return, shipping, and warranty policy text from knowledge bases',
            'function':         _POLICY_FUNCTION,
            'tool_name':        'search_policies',
            'tool_description': 'Search all policy knowledge bases for a customer query',
            'param_name':       'query',
            'param_desc':       'Customer question about returns, shipping, or warranty',
        },
        {
            'name':             'customers-api',
            'description':      'Look up customer tier (Standard or Premium) and account details',
            'function':         _CUSTOMERS_FUNCTION,
            'tool_name':        'get_customer_tier',
            'tool_description': 'Get customer tier and account information by customer ID',
            'param_name':       'customer_id',
            'param_desc':       'Customer ID (e.g. CUST-001)',
        },
    ]

    print(f"\n  Registering {len(targets)} Gateway targets...")
    for t in targets:
        try:
            lambda_arn = _gw_get_function_arn(t['function'])
            _gw_create_target(agentcore_ctrl, gateway_id, t, lambda_arn)
        except Exception as e:
            print(f"    [Skipped] {t['name']}: {e}")

    return {'gateway_id': gateway_id, 'gateway_url': gateway_url, 'status': 'CREATING'}


# ═══════════════════════════════════════════════════════
#  RUNTIME INVOCATION (pre-written - do not modify)
# ═══════════════════════════════════════════════════════

def invoke_agent(session_id: str, customer_id: str, user_message: str) -> str:
    """
    Invoke the deployed agent via AgentCore Runtime.
    Pre-written - do not modify.
    """
    enriched_message = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {user_message}"

    response = agentcore_client.invoke_agent_runtime(
        agentRuntimeArn=config.AGENTCORE_RUNTIME_ARN,
        sessionId=session_id,
        inputText=enriched_message,
    )

    full_response = ""
    for event in response.get('completion', []):
        if 'chunk' in event:
            chunk = event['chunk']
            if 'bytes' in chunk:
                full_response += chunk['bytes'].decode('utf-8')

    return full_response


# ═══════════════════════════════════════════════════════
#  DEPLOYMENT ENTRY POINT (pre-written - do not modify)
# ═══════════════════════════════════════════════════════

def deploy_all():
    """Full deployment pipeline. Run after completing all tasks."""
    print("\n" + "="*60)
    print("  Deploying Enterprise Multi-Agent System")
    print("="*60 + "\n")

    print("Step 1/6: Creating Bedrock Guardrail...")
    guardrail_id, guardrail_version = create_guardrail()
    print()

    print("Step 2/6: Building agent graph...")
    inventory_agent     = build_inventory_agent()
    refund_agent        = build_refund_agent()
    policy_agent        = build_policy_agent()
    communication_agent = build_communication_agent()
    orchestrator = build_orchestrator_agent(
        inventory_agent, refund_agent, policy_agent, communication_agent
    )
    print("  All 5 agents initialized with the published Guardrail\n")

    print("Step 3/6: Deploying to AgentCore Runtime...")
    runtime_arn = deploy_to_agentcore_runtime(orchestrator, guardrail_id, guardrail_version)
    print()

    print("Step 4/6: Configuring Memory...")
    memory_arn = configure_memory(runtime_arn)
    print()

    print("Step 5/6: Configuring Observability...")
    configure_observability(runtime_arn)
    print()

    print("Step 6/6: Deploying AgentCore Gateway...")
    try:
        gw = deploy_agentcore_gateway()
        print(f"  Gateway URL : {gw['gateway_url']}")
        print(f"  Agents connect via MCP at this endpoint — no code changes needed")
    except Exception as e:
        print(f"  [Note] Gateway deployment skipped: {e}")
        print(f"  (Deploy Lambda tool functions and set ORDERS_FUNCTION etc. in .env to enable)")
    print()

    print("="*60)
    print("  Deployment Complete!")
    print("="*60)
    print(f"\n  Add these to your .env file:")
    print(f"  AGENTCORE_RUNTIME_ARN={runtime_arn}")
    print(f"  GUARDRAIL_ID={guardrail_id}")
    print(f"  GUARDRAIL_VERSION={guardrail_version}\n")
    return runtime_arn, guardrail_id


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'deploy':
        deploy_all()

    elif len(sys.argv) > 1 and sys.argv[1] == 'test':
        print("Running local agent test...")
        inventory_agent     = build_inventory_agent()
        refund_agent        = build_refund_agent()
        policy_agent        = build_policy_agent()
        communication_agent = build_communication_agent()
        orchestrator = build_orchestrator_agent(
            inventory_agent, refund_agent, policy_agent, communication_agent
        )

        test_cases = [
            ("CUST-001", "I want to return my wireless headphones from order ORD-27176"),
            ("CUST-002", "What is the return policy for premium customers?"),
            ("CUST-003", "How much would 5 items at $29.99 be with a 10% discount?"),
        ]
        for customer_id, query in test_cases:
            session_id = str(uuid.uuid4())[:8]
            print(f"\n{'─'*60}")
            print(f"Session: {session_id} | Customer: {customer_id}")
            print(f"Query: {query}")
            prompt = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {query}"
            response = orchestrator(prompt)
            print(f"Response: {response}")

    elif len(sys.argv) > 1 and sys.argv[1] == 'chat':
        # ── Interactive terminal chat - educational mode ───────────────────
        W = _C.W

        # ── Welcome banner ────────────────────────────────────────────────
        print()
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        print(f"  {_C.ORCH}{_C.BOLD}{'NovaMart -- Multi-Agent Customer Support':^{W}}{_C.RESET}")
        print(f"  {_C.GRY}{'Strands Agents SDK  +  Amazon Bedrock AgentCore':^{W}}{_C.RESET}")
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")

        # ── Test customers ────────────────────────────────────────────────
        print()
        print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
        print(f"  {_C.BOLD}Test Customers{_C.RESET}")
        print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
        print(f"  {_C.GRY}{'ID':<10}  {'Name':<18}  {'Tier':<10}  {'Order':<12}  Product{_C.RESET}")
        print(f"  {_C.GRY}{'─'*8}  {'─'*16}  {'─'*8}  {'─'*10}  {'─'*20}{_C.RESET}")
        for cid, name, tier, order, product in [
            ("CUST-001", "Alice Johnson", "Premium",  "ORD-27176", "Sony headphones"),
            ("CUST-002", "Bob Smith",     "Standard", "ORD-28001", "mechanical keyboard"),
            ("CUST-003", "Carol Davis",   "Premium",  "ORD-29001", "laptop"),
            ("CUST-004", "David Lee",     "Standard", "ORD-30001", "phone case"),
        ]:
            tier_col = _C.INV if tier == 'Premium' else _C.GRY
            print(f"  {_C.BOLD}{cid}{_C.RESET}  {name:<18}  "
                  f"{tier_col}{tier:<10}{_C.RESET}  {order}  {product}")
        print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
        print()

        customer_id = (
            input(f"  Enter Customer ID (default: CUST-001): ").strip()
            or "CUST-001"
        )
        session_id  = str(uuid.uuid4())[:8]
        print()
        print(f"  {_C.GRY}Session  : {_C.RESET}{_C.BOLD}{session_id}{_C.RESET}")
        print(f"  {_C.GRY}Customer : {_C.RESET}{_C.BOLD}{customer_id}{_C.RESET}")
        print(f"  {_C.GRY}Type a question and press Enter.  Type 'quit' to exit.{_C.RESET}")
        print()

        # ── Build agents (one line per agent so students see initialisation order)
        print(f"  {_C.GRY}[SYSTEM]  Initializing agent graph...{_C.RESET}")
        inventory_agent     = build_inventory_agent()
        print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  InventoryAgent{_C.RESET}",    flush=True)
        refund_agent        = build_refund_agent()
        print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  RefundAgent{_C.RESET}",       flush=True)
        policy_agent        = build_policy_agent()
        print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  PolicyAgent{_C.RESET}",       flush=True)
        communication_agent = build_communication_agent()
        print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  CommunicationAgent{_C.RESET}", flush=True)
        orchestrator = build_orchestrator_agent(
            inventory_agent, refund_agent, policy_agent, communication_agent
        )
        print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  Orchestrator{_C.RESET}",      flush=True)
        print(f"  {_C.GRY}[SYSTEM]  All 5 agents ready.{_C.RESET}")
        print()

        # ── Conversation loop ─────────────────────────────────────────────
        while True:
            try:
                user_input = input(
                    f"  {_C.BOLD}You >{_C.RESET} "
                ).strip()
            except (EOFError, KeyboardInterrupt):
                print(f"\n  {_C.GRY}Session ended.{_C.RESET}")
                break

            if not user_input:
                continue
            if user_input.lower() in ('quit', 'exit', 'q'):
                print(f"  {_C.GRY}Session ended.{_C.RESET}")
                break

            prompt  = (f"[Session ID: {session_id}] "
                       f"[Customer ID: {customer_id}] {user_input}")
            t0_turn = time.time()

            # ── Install proxy, run orchestrator, restore stdout ────────────
            trace.new_turn()
            sys.stdout = _trace_writer
            try:
                response = orchestrator(prompt)
            finally:
                sys.stdout = _real_stdout   # always restore, even on exception

            elapsed = time.time() - t0_turn

            # ── Resolve the final customer-facing text ────────────────────
            final_state = _read_workflow_state(session_id) or {}
            comm_result = final_state.get('communication_agent', '')
            text = _strip_xml_tags(comm_result or str(response))

            # ── DynamoDB workflow state summary ───────────────────────────
            trace.summary(session_id, elapsed)

            # ── Final customer-facing response ────────────────────────────
            print()
            print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
            print(f"  {_C.COM}{_C.BOLD}AGENT RESPONSE{_C.RESET}")
            print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
            for line in text.splitlines():
                print(f"  {line}")
            print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
            print()

    else:
        print("Usage:")
        print("  python agent_orchestrator.py deploy  # Deploy to AgentCore")
        print("  python agent_orchestrator.py test    # Run automated test cases")
        print("  python agent_orchestrator.py chat    # Interactive terminal chat")
