import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("anonymity_check", ROOT / "scripts" / "anonymity_check.py")
ac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ac)


def kinds(text, deny=()):
    return [what for _, what in ac.scan_text(text, list(deny))]


def test_flags_real_addresses_and_emails():
    assert kinds("host 8.8.4.4 here") == ["IP address 8.8.4.4"]  # anonymity-check: ignore
    assert kinds("AAAA 2a00:1450:4001::1") == ["IP address 2a00:1450:4001::1"]  # anonymity-check: ignore
    assert kinds("mail someone@gmail.com") == ["email address someone@gmail.com"]  # anonymity-check: ignore


def test_ignore_marker():
    assert kinds("8.8.4.4  # anonymity-check: " + "ignore") == []  # anonymity-check: ignore


def test_versions_are_not_addresses_but_urls_are():
    assert kinds("User-Agent Chrome/143.0.0.0") == []
    assert kinds("see http://8.8.4.4/x") == ["IP address 8.8.4.4"]  # anonymity-check: ignore


def test_allows_documentation_and_private_values():
    text = "192.0.2.10 2001:db8::10 10.0.0.1 127.0.0.1 hostmaster@example.org x@y.invalid version 1.2.3 12:30:00"
    assert kinds(text) == []


def test_denylist_reports_entry_number_not_term():
    found = kinds("deployed at MyCompany.tld", deny=["nothing", "mycompany.tld"])
    assert found == ["denylist entry #2"]


def test_this_repository_is_clean(monkeypatch):
    """The repo itself must pass the check it ships."""
    monkeypatch.chdir(ROOT)
    assert ac.main([]) == 0
