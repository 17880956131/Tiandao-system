import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestEnvironmentLoader:
    def test_resolve_default_env(self):
        from tiandao.toolkit.environment_loader import resolve_env
        env = resolve_env(None)
        assert env in ("development", "staging", "production")

    def test_resolve_explicit(self):
        from tiandao.toolkit.environment_loader import resolve_env
        assert resolve_env("production") == "production"
        assert resolve_env("staging") == "staging"

    def test_invalid_env_fallback(self):
        from tiandao.toolkit.environment_loader import resolve_env
        assert resolve_env("nonexistent") == "development"

    def test_load_environment_merges(self):
        from tiandao.toolkit.environment_loader import load_environment
        cfg = load_environment("production")
        assert cfg["_meta"]["resolved_env"] == "production"
        assert "runtime" in cfg
        assert cfg["runtime"]["log_level"] == "WARNING"

    def test_development_overrides_base(self):
        from tiandao.toolkit.environment_loader import load_environment
        cfg = load_environment("development")
        assert cfg["runtime"]["debug"] is True
        assert cfg["runtime"]["log_level"] == "DEBUG"

    def test_deep_merge_preserves_base_keys(self):
        from tiandao.toolkit.environment_loader import load_environment
        cfg = load_environment("production")
        assert "loop_frequencies" in cfg
        assert cfg["loop_frequencies"]["snn_learning"] == 100

    def test_env_var_resolution(self, monkeypatch):
        from tiandao.toolkit import environment_loader
        monkeypatch.setenv("TIANDAO_ENV", "staging")
        assert environment_loader.resolve_env(None) == "staging"


class TestDeprecationConfig:
    def test_deprecation_file_valid(self):
        import yaml
        path = os.path.join(os.path.dirname(__file__), '..',
                            'configs', 'lifecycle', 'deprecation.yaml')
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        assert "deprecations" in data
        assert len(data["deprecations"]) > 0

    def test_deprecation_entries_complete(self):
        import yaml
        path = os.path.join(os.path.dirname(__file__), '..',
                            'configs', 'lifecycle', 'deprecation.yaml')
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        for d in data["deprecations"]:
            assert d.get("symbol")
            assert d.get("deprecated_since")
            assert d.get("remove_at")
            assert d.get("replaced_by")


class TestEnvironmentProfiles:
    def test_all_profiles_exist(self):
        base = os.path.join(os.path.dirname(__file__), '..',
                            'configs', 'environment')
        for name in ("base", "development", "staging", "production"):
            assert os.path.exists(os.path.join(base, f"{name}.yaml"))


class TestPolicyLoader:
    def test_load_fallback_policies(self):
        from tiandao.toolkit.policy_loader import load_fallback_policies
        policies = load_fallback_policies()
        assert len(policies) > 0
        assert all("name" in p and "primary" in p for p in policies)

    def test_load_circuit_breakers(self):
        from tiandao.toolkit.policy_loader import load_circuit_breakers
        cbs = load_circuit_breakers()
        assert len(cbs) > 0
        assert all("target" in c and "failure_threshold" in c for c in cbs)

    def test_load_rate_limits(self):
        from tiandao.toolkit.policy_loader import load_rate_limits
        rls = load_rate_limits()
        assert len(rls) > 0

    def test_get_fallback_by_name(self):
        from tiandao.toolkit.policy_loader import get_fallback
        p = get_fallback("knowledge_retrieval")
        assert p is not None
        assert "chain" in p

    def test_get_circuit_breaker_by_target(self):
        from tiandao.toolkit.policy_loader import get_circuit_breaker
        cb = get_circuit_breaker("web_fetch")
        assert cb is not None
        assert cb["failure_threshold"] == 5

    def test_get_rate_limit_by_target(self):
        from tiandao.toolkit.policy_loader import get_rate_limit
        rl = get_rate_limit("snn_learning")
        assert rl is not None
        assert rl["max_per_sec"] == 100

    def test_unknown_target_returns_none(self):
        from tiandao.toolkit.policy_loader import get_circuit_breaker
        assert get_circuit_breaker("nonexistent") is None


class TestRecoveryPlan:
    def test_recovery_plan_valid(self):
        import yaml
        path = os.path.join(os.path.dirname(__file__), '..',
                            'configs', 'recovery', 'recovery_plan.yaml')
        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        levels = data.get("recovery_levels", [])
        assert len(levels) == 3
        for lv in levels:
            assert lv.get("level")
            assert lv.get("trigger")
            assert lv.get("steps")
