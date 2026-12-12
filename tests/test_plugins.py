import pytest

from assay.models import ProviderResponse, ScoreResult, ScorerSettings
from assay import plugins
from assay.plugins import _PROVIDER_FACTORIES, _SCORER_FACTORIES, register_provider, register_scorer
from assay.providers.base import Provider
from assay.providers.factory import create_provider
from assay.scorers.base import Scorer
from assay.scorers.builtins import build_scorers


class StartsWithScorer(Scorer):
    name = "starts_with"

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix

    def score(self, output: str, expected: str | None) -> ScoreResult:
        del expected
        passed = output.startswith(self.prefix)
        return ScoreResult(scorer=self.name, passed=passed, score=float(passed))


class FakePluginProvider(Provider):
    name = "plugin"

    def __init__(self, timeout_seconds: float) -> None:
        self.timeout_seconds = timeout_seconds

    async def generate(self, **kwargs) -> ProviderResponse:
        return ProviderResponse(output="fake")


def test_registered_scorer_plugin_receives_yaml_options(monkeypatch) -> None:
    monkeypatch.setitem(_SCORER_FACTORIES, "starts_with", lambda options: StartsWithScorer(options["prefix"]))
    settings = ScorerSettings(
        exact_match=False,
        contains_text=False,
        regex_match=False,
        valid_json=False,
        plugins={"starts_with": {"prefix": "Hello"}},
    )

    scorers = build_scorers(settings)

    assert len(scorers) == 1
    assert scorers[0].score("Hello world", None).passed


def test_unknown_scorer_plugin_fails_clearly() -> None:
    settings = ScorerSettings(
        exact_match=False, contains_text=False, regex_match=False, valid_json=False,
        plugins={"not_registered": {}},
    )
    with pytest.raises(ValueError, match="not registered"):
        build_scorers(settings)


def test_provider_plugin_factory_gets_timeout_setting(monkeypatch) -> None:
    monkeypatch.setitem(_PROVIDER_FACTORIES, "fake-plugin", FakePluginProvider)

    provider = create_provider("FAKE-PLUGIN", timeout_seconds=12.5)

    assert isinstance(provider, FakePluginProvider)
    assert provider.timeout_seconds == 12.5


def test_plugin_registration_rejects_duplicate_unless_replaced(monkeypatch) -> None:
    monkeypatch.setitem(_SCORER_FACTORIES, "temporary", lambda options: StartsWithScorer(""))
    with pytest.raises(ValueError, match="already registered"):
        register_scorer("temporary", lambda options: StartsWithScorer(""))
    register_scorer("temporary", lambda options: StartsWithScorer("new"), replace=True)
    assert _SCORER_FACTORIES["temporary"]({}).prefix == "new"

    monkeypatch.setitem(_PROVIDER_FACTORIES, "temporary", FakePluginProvider)
    with pytest.raises(ValueError, match="already registered"):
        register_provider("temporary", FakePluginProvider)


def test_scorer_entrypoint_factory_is_loaded(monkeypatch) -> None:
    class FakeEntryPoint:
        name = "from_entrypoint"

        def load(self):
            def make_scorer(options):
                scorer = StartsWithScorer(options.get("prefix", "entry"))
                scorer.name = "from_entrypoint"
                return scorer
            return make_scorer

    monkeypatch.setattr(plugins, "_LOADED_ENTRYPOINT_GROUPS", set())
    monkeypatch.setattr(plugins, "entry_points", lambda *, group: [FakeEntryPoint()])
    monkeypatch.delitem(_SCORER_FACTORIES, "from_entrypoint", raising=False)
    settings = ScorerSettings(
        exact_match=False, contains_text=False, regex_match=False, valid_json=False,
        plugins={"from_entrypoint": {"prefix": "entry"}},
    )

    try:
        scorers = build_scorers(settings)
        assert scorers[0].score("entry point", None).passed
    finally:
        _SCORER_FACTORIES.pop("from_entrypoint", None)
