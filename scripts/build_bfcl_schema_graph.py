"""Build a conservative pilot graph from eight BFCL public function documents."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DOCUMENTS = {
    "GorillaFileSystem": "gorilla_file_system.json",
    "MathAPI": "math_api.json",
    "MessageAPI": "message_api.json",
    "TicketAPI": "ticket_api.json",
    "TradingBot": "trading_bot.json",
    "TravelAPI": "travel_booking.json",
    "TwitterAPI": "posting_api.json",
    "VehicleControlAPI": "vehicle_control.json",
}

# Explicit semantic families reviewed against public descriptions. Match exact
# scalar types only, with no conversion, list extraction, or runtime assumptions.
RULES = (
    ("MessageAPI", "message_user_id", "string",
     {"add_contact": "user_id", "get_user_id": "user_id"},
     {"delete_message": "receiver_id", "send_message": "receiver_id",
      "message_login": "user_id"}),
    ("TicketAPI", "ticket_id", "integer", {"create_ticket": "id", "get_ticket": "id"},
     {name: "ticket_id" for name in ("get_ticket", "close_ticket", "edit_ticket", "resolve_ticket")}),
    ("TradingBot", "order_id", "integer", {"place_order": "order_id", "get_order_details": "id"},
     {"get_order_details": "order_id", "cancel_order": "order_id"}),
    ("TravelAPI", "booking_id", "string", {"book_flight": "booking_id"},
     {name: "booking_id" for name in ("cancel_booking", "contact_customer_support",
                                      "purchase_insurance", "retrieve_invoice")}),
    ("TravelAPI", "credit_card_id", "string", {"register_credit_card": "card_id"},
     {name: "card_id" for name in ("book_flight", "get_credit_card_balance", "purchase_insurance")}),
    ("TravelAPI", "insurance_id", "string", {"purchase_insurance": "insurance_id"},
     {"retrieve_invoice": "insurance_id"}),
    ("TwitterAPI", "tweet_id", "integer", {"post_tweet": "id", "get_tweet": "id"},
     {name: "tweet_id" for name in ("get_tweet", "get_tweet_comments", "comment", "mention", "retweet")}),
)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def build(docs: Path) -> dict[str, bytes]:
    """Return portable JSON artifacts derived only from allowlisted public docs."""
    inventory = {}
    input_hashes = {}
    for backend, filename in sorted(DOCUMENTS.items()):
        payload = (docs / filename).read_bytes()
        input_hashes[filename] = sha(payload)
        for line in payload.decode().splitlines():
            if not line.strip():
                continue
            schema = json.loads(line)
            method = schema["name"]
            alias = f"{backend}__{method}"
            if alias in inventory:
                raise ValueError(f"Duplicate tool ID: {alias}")
            inventory[alias] = dict(alias=alias, tool_id=f"{backend}::{method}",
                                    backend=backend, method=method, source=filename,
                                    schema=dict(schema, name=alias))
    if len(inventory) != 128:
        raise ValueError(f"Expected 128 tools, found {len(inventory)}")
    adjacency = {alias: [] for alias in sorted(inventory)}
    for backend, semantic, expected_type, producers, consumers in RULES:
        for producer, output in sorted(producers.items()):
            src = f"{backend}__{producer}"
            for consumer, parameter in sorted(consumers.items()):
                dst = f"{backend}__{consumer}"
                if src == dst:
                    continue
                out_field = inventory[src]["schema"]["response"]["properties"][output]
                in_field = inventory[dst]["schema"]["parameters"]["properties"][parameter]
                if any(field["type"] != expected_type or not field.get("description")
                       for field in (out_field, in_field)):
                    raise ValueError(f"Evidence changed for {src} → {dst} ({semantic})")
                adjacency[src].append(dict(
                    from_tool=src, to_tool=dst, relation="supplies_parameter",
                    semantic=semantic, weight=1.0, field_type=expected_type,
                    output_path=f"/response/properties/{output}",
                    input_path=f"/parameters/properties/{parameter}",
                    output_description=out_field["description"],
                    input_description=in_field["description"],
                    source_documents=[inventory[src]["source"], inventory[dst]["source"]],
                ))
    graph = dict(version="public-schema-pilot-v1", id_namespace="BFCL alias Class__method",
                 absent_edge="unknown_or_unmodeled", adjacency=adjacency)
    files = {
        "tool_inventory.jsonl": b"".join(
            (json.dumps(inventory[k], ensure_ascii=False, sort_keys=True) + "\n").encode()
            for k in sorted(inventory)),
        "schema_graph.json": json_bytes(graph),
    }
    files["graph_manifest.json"] = json_bytes(dict(
        mode="conservative_manual_semantic_rules", source_scope="public_function_documents_only",
        inputs_sha256=input_hashes, builder_sha256=sha(Path(__file__).read_bytes()),
        outputs_sha256={name: sha(data) for name, data in files.items()},
        nodes=len(inventory), edges=sum(map(len, adjacency.values())),
        tools_with_outgoing_edges=sum(bool(edges) for edges in adjacency.values()),
        backends_with_outgoing_edges=sorted({inventory[a]["backend"] for a, edges in adjacency.items() if edges}),
    ))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, required=True, help="Directory of BFCL public function documents")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = build(args.docs)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = args.output / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Artifact changed, use a new output directory: {path}")
    for name, data in files.items():
        (args.output / name).write_bytes(data)
    print(f"Built {len(files)} artifacts in {args.output}")


if __name__ == "__main__":
    main()
