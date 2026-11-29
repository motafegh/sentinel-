"""Synthetic transport seam checks. No network, external services or actual model inference."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import httpx
import pytest
from fastapi.testclient import TestClient

@pytest.mark.parametrize("name", ["inference","rag","audit","graph_inspector","representation"])
def test_mcp_health_and_post_only_boundary(name, monkeypatch):
    from importlib import import_module
    module=import_module(f"src.mcp.servers.{name}_server")
    if name=="inference":
        monkeypatch.setattr(module,"_on_startup",AsyncMock())
        monkeypatch.setattr(module,"_on_shutdown",AsyncMock())
    elif name=="rag":
        monkeypatch.setattr(module,"_on_startup",lambda:None)
        monkeypatch.setattr(module,"_retriever",SimpleNamespace(chunks=[]))
    elif name=="audit":
        lifecycle=import_module("src.mcp.servers.audit._lifecycle")
        monkeypatch.setattr(lifecycle,"_on_startup",AsyncMock())
        monkeypatch.setattr(lifecycle,"_on_shutdown",AsyncMock())
    with patch("uvicorn.run") as run:
        module.run_server()
    run.assert_called_once()
    assert run.call_args.kwargs["host"]=="127.0.0.1"
    app=run.call_args.args[0]
    assert any(getattr(route,"path",None)=="/sse" for route in app.routes)
    with TestClient(app) as client:
        health=client.get("/health")
        assert health.status_code==200 and health.json()["server"]
        method=client.get("/messages/")
        assert method.status_code==405
        assert method.headers.get("allow")=="POST"

def test_real_provider_serialization_with_fake_transport(monkeypatch):
    from src.llm import client
    from langchain_openai import ChatOpenAI,OpenAIEmbeddings
    seen=[]
    def handler(request):
        body=json.loads(request.content)
        assert request.url.host=="sentinel.invalid"
        seen.append((request.url.path,body))
        if request.url.path=="/v1/chat/completions":
            return httpx.Response(200,json={"id":"synthetic-chat","object":"chat.completion","created":1,"model":body["model"],"choices":[{"index":0,"message":{"role":"assistant","content":"SYNTHETIC_OK"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}})
        if request.url.path=="/v1/embeddings":
            assert body["input"]==["synthetic text"]
            return httpx.Response(200,json={"object":"list","model":body["model"],"data":[{"object":"embedding","index":0,"embedding":[0.25,0.75]}],"usage":{"prompt_tokens":1,"total_tokens":1}})
        pytest.fail(f"unexpected path {request.url.path}")
    monkeypatch.setattr(client,"LM_STUDIO_BASE_URL","https://sentinel.invalid/v1")
    monkeypatch.setattr(client,"LM_STUDIO_API_KEY","synthetic-key")
    with httpx.Client(transport=httpx.MockTransport(handler)) as transport:
        monkeypatch.setattr(client,"ChatOpenAI",lambda **kw:ChatOpenAI(**kw,http_client=transport,max_retries=0))
        monkeypatch.setattr(client,"OpenAIEmbeddings",lambda **kw:OpenAIEmbeddings(**kw,http_client=transport,max_retries=0))
        model=client.get_llm(model="synthetic-model",max_tokens=32)
        assert model.invoke("synthetic text").content=="SYNTHETIC_OK"
        embed=client.get_embedding_model()
        response=embed.client.create(input=["synthetic text"],model=embed.model)
        assert response.data[0].embedding==[0.25,0.75]
    assert [p for p,_ in seen]==["/v1/chat/completions","/v1/embeddings"]
    assert seen[0][1]["model"]=="synthetic-model"
