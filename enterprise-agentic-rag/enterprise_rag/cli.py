"""Command line: python -m enterprise_rag.cli <command>"""
from __future__ import annotations

import argparse
import getpass
import json
import os

from .security import LEVELS
from .service import RAGService

DEMO_USERS = [("admin", ["admin"], 3), ("alice", ["hr", "employee"], 2),
              ("bob", ["engineering", "employee"], 1), ("carol", ["finance", "employee"], 2)]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="enterprise-rag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="load sample documents and demo users")
    p = sub.add_parser("ingest")
    p.add_argument("path")
    p.add_argument("--roles", required=True, help="comma separated, or *")
    p.add_argument("--classification", default="internal", choices=list(LEVELS))
    p = sub.add_parser("add-user")
    p.add_argument("username")
    p.add_argument("--roles", required=True)
    p.add_argument("--clearance", default="internal", choices=list(LEVELS))
    for name in ("ask", "chat"):
        p = sub.add_parser(name)
        p.add_argument("--user", required=True)
        if name == "ask":
            p.add_argument("question")
            p.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    service = RAGService()

    if args.cmd == "demo":
        password = os.getenv("RAG_DEMO_PASSWORD") or getpass.getpass("Password for demo users: ")
        for name, roles, clearance in DEMO_USERS:
            service.store.add_user(name, password, roles, clearance)
        manifest = os.path.join(os.path.dirname(__file__), "..", "data", "sample", "manifest.json")
        print(f"Loaded {service.ingest_manifest(manifest)} documents and {len(DEMO_USERS)} users")
    elif args.cmd == "ingest":
        doc_id, count = service.ingest_file(args.path, args.roles.split(","), args.classification)
        print(f"{doc_id}: {count} chunks")
    elif args.cmd == "add-user":
        service.store.add_user(args.username, getpass.getpass(), args.roles.split(","),
                               LEVELS[args.clearance])
        print("user saved")
    else:
        # The CLI is a local operator tool: whoever can read the DB file is already trusted.
        user = service.store.get_principal(args.user)
        if not user:
            raise SystemExit(f"unknown user: {args.user}")

        def show(question, as_json=False):
            result = service.ask(question, user)
            if as_json:
                print(json.dumps(result.to_dict(), indent=2))
                return
            print(result.answer)
            for c in result.citations:
                print(f"  [{c.number}] {c.title} ({c.source})")

        if args.cmd == "ask":
            show(args.question, args.json)
        else:
            while True:
                try:
                    question = input("\n> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if question.lower() in {"exit", "quit"}:
                    break
                if question:
                    show(question)


if __name__ == "__main__":
    main()
