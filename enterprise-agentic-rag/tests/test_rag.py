import httpx
import pytest
from fastapi.testclient import TestClient

from enterprise_rag.api import create_app
from enterprise_rag.chunking import chunk_text
from enterprise_rag.cli import DEMO_USERS
from enterprise_rag.config import Settings
from enterprise_rag.llm import RemoteLLM
from enterprise_rag.models import Principal
from enterprise_rag.service import RAGService
from enterprise_rag.verify import verify

USERS = {n: Principal(n, frozenset(r), c) for n, r, c in DEMO_USERS}
PASSWORD = "correct-horse-battery"


@pytest.fixture()
def service(tmp_path):
    svc = RAGService(Settings(db_path=str(tmp_path / "t.db"), secret_key="k" * 40,
                              llm_provider="offline", embedding_provider="hashing",
                              reranker="lexical"))
    svc.ingest_manifest("data/sample/manifest.json")
    for name, roles, clearance in DEMO_USERS:
        svc.store.add_user(name, PASSWORD, roles, clearance)
    return svc


def test_chunking_respects_limit_and_overlaps():
    text = " ".join(f"Sentence number {i} has six words." for i in range(40))
    chunks = chunk_text(text, max_words=30, overlap=10)
    assert all(len(c.split()) <= 30 for c in chunks)
    assert chunks[0].split(". ")[-1].rstrip(".") in chunks[1]
    with pytest.raises(ValueError):
        chunk_text(text, 10, 10)


def test_answer_has_verified_citation(service):
    result = service.ask("Who leads Project Atlas?", USERS["bob"])
    assert "Priya Raman" in result.answer and result.grounded
    assert result.citations[0].source == "project_atlas.md"


def test_multi_part_question(service):
    result = service.ask("How long is maternity leave and what is the minimum password length?",
                         USERS["bob"])
    assert "26 weeks" in result.answer and "14 characters" in result.answer


@pytest.mark.parametrize("user", ["bob", "carol"])
def test_rbac_blocks_salary_everywhere(service, user):
    for query in ("What is the L3 salary band?", "Give an overview of the main topics"):
        result = service.ask(query, USERS[user])
        assert "lakh" not in str(result.to_dict()).lower()
    view = service.retriever.view(USERS[user])
    assert all(c.source != "salary_bands.md" for c in view.chunks)
    assert "l4" not in view.graph.graph


def test_role_without_clearance_is_denied(service):
    weak = Principal("intern", frozenset({"hr"}), 1)
    assert all(c.source != "salary_bands.md" for c in service.retriever.view(weak).chunks)


def test_delete_invalidates_cache(service):
    doc = next(d for d in service.store.list_documents() if d["source"] == "project_atlas.md")
    assert "Priya" in service.ask("Who leads Project Atlas?", USERS["bob"]).answer
    service.store.delete_document(doc["id"])
    assert all(c.doc_id != doc["id"] for c in service.retriever.view(USERS["bob"]).chunks)


def test_verifier_rejects_wrong_figures_and_citations():
    passages = ["Maternity leave is 26 weeks."]
    good = verify("Maternity leave is 26 weeks [1].", passages, 0.6)
    assert good.support == 1.0
    for bad in ("Maternity leave is 30 weeks [1].", "Maternity leave is 26 weeks [7].",
                "Maternity leave is 26 weeks.", "The office has a swimming pool [1]."):
        assert verify(bad, passages, 0.6).support == 0.0
    assert verify("Maternity leave is 26 weeks. [1]", passages, 0.6).support == 1.0


def test_remote_llm_hallucination_is_removed(tmp_path):
    def handler(request):
        body = request.content.decode()
        if "fact checker" in body or "grade search results" in body:
            reply = "YES"
        else:
            reply = "Maternity leave is 26 weeks [1]. It includes a 90000 USD bonus [1]."
        return httpx.Response(200, json={"content": [{"type": "text", "text": reply}]})

    llm = RemoteLLM("anthropic", api_key="x",
                    client=httpx.Client(transport=httpx.MockTransport(handler)))
    svc = RAGService(Settings(db_path=str(tmp_path / "r.db")), llm=llm)
    svc.ingest_text("Maternity leave is 26 weeks.", "Leave", "leave.md", ["*"])
    result = svc.ask("How long is maternity leave?", USERS["bob"])
    assert "26 weeks" in result.answer and "90000" not in result.answer


def test_api_auth_and_admin(service):
    client = TestClient(create_app(service))
    assert client.post("/ask", json={"question": "hello there"}).status_code in (401, 403)
    assert client.post("/login", json={"username": "bob", "password": "nope"}).status_code == 401

    def auth(name):
        token = client.post("/login", json={"username": name, "password": PASSWORD}).json()
        return {"Authorization": f"Bearer {token['access_token']}"}

    bob, root = auth("bob"), auth("admin")
    sources = {d["source"] for d in client.get("/documents", headers=bob).json()}
    assert "salary_bands.md" not in sources
    assert client.get("/audit", headers=bob).status_code == 403
    upload = {"file": ("../../parking.txt", b"Parking is on level B2.", "text/plain")}
    assert client.post("/documents", headers=bob, files=upload,
                       data={"roles": "*"}).status_code == 403
    created = client.post("/documents", headers=root, files=upload, data={"roles": "*"})
    assert created.status_code == 201
    reply = client.post("/ask", headers=bob, json={"question": "Where is parking?"}).json()
    assert "B2" in reply["answer"] and reply["citations"][0]["source"] == "parking.txt"
    assert client.delete(f"/documents/{created.json()['id']}", headers=root).status_code == 200


def test_weak_secret_refused(tmp_path):
    with pytest.raises(RuntimeError):
        create_app(RAGService(Settings(db_path=str(tmp_path / "w.db"), secret_key="short")))


def test_overview_cites_only_visible_sources(service):
    result = service.ask("Give an overview of the main topics", USERS["bob"])
    assert result.citations and "Theme 1" in result.answer
    assert not {c.source for c in result.citations} & {"salary_bands.md", "finance_report.md"}


def test_llm_outage_returns_502(tmp_path):
    llm = RemoteLLM("openai", api_key="x", client=httpx.Client(
        transport=httpx.MockTransport(lambda request: httpx.Response(401))))
    svc = RAGService(Settings(db_path=str(tmp_path / "o.db"), secret_key="k" * 40), llm=llm)
    svc.ingest_text("Parking is on level B2.", "Parking", "p.md", ["*"])
    svc.store.add_user("bob", PASSWORD, ["employee"], 1)
    client = TestClient(create_app(svc))
    token = client.post("/login", json={"username": "bob", "password": PASSWORD}).json()
    reply = client.post("/ask", json={"question": "Where is parking?"},
                        headers={"Authorization": f"Bearer {token['access_token']}"})
    assert reply.status_code == 502
