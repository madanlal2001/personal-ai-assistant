from app.models.router import ModelRouter, TaskCategory
from tests.fakes import FakeLLMProvider


def test_router_selects_configured_default_provider_and_model():
    provider = FakeLLMProvider()
    router = ModelRouter(provider=provider, default_model="qwen2.5:3b-instruct")

    decision = router.route("hello there")

    assert decision.provider is provider
    assert decision.model == "qwen2.5:3b-instruct"


def test_router_classifies_code():
    router = ModelRouter(provider=FakeLLMProvider(), default_model="m")
    decision = router.route("Please refactor this python function, it has a bug.")
    assert decision.category == TaskCategory.CODE


def test_router_classifies_data_analysis():
    router = ModelRouter(provider=FakeLLMProvider(), default_model="m")
    decision = router.route("What is the average of this dataset?")
    assert decision.category == TaskCategory.DATA_ANALYSIS


def test_router_classifies_tool_use():
    router = ModelRouter(provider=FakeLLMProvider(), default_model="m")
    decision = router.route("Please use the calculator tool to get the answer.")
    assert decision.category == TaskCategory.TOOL_USE


def test_router_classifies_reasoning():
    router = ModelRouter(provider=FakeLLMProvider(), default_model="m")
    decision = router.route("Explain step by step why the sky appears blue.")
    assert decision.category == TaskCategory.REASONING


def test_router_defaults_to_general_when_uncertain():
    router = ModelRouter(provider=FakeLLMProvider(), default_model="m")
    decision = router.route("What's the weather like today?")
    assert decision.category == TaskCategory.GENERAL
