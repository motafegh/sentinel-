"""Shared pytest configuration for the AGENTS test suite.

The default test session must not inherit an enabled LLM setting from a
developer's live runtime environment. Tests of enabled behavior can still
explicitly override the flag with monkeypatch while mocking external calls.
Real runtime entry points do not use this pytest hook.
"""

import os


def pytest_configure(config):
    flag = "AGENTS_DISABLE_LLM"
    previous = os.environ.get(flag)

    def restore():
        if previous is None:
            os.environ.pop(flag, None)
        else:
            os.environ[flag] = previous

    # Restore even when pytest.main() is used in-process or collection fails.
    config.add_cleanup(restore)
    os.environ[flag] = "1"
