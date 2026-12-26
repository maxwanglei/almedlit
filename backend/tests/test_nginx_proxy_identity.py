import os
import re
import subprocess
from pathlib import Path

import pytest

NGINX_DIR = Path(__file__).resolve().parents[2] / "frontend/nginx"
SCRIPT = NGINX_DIR / "19-trusted-proxies.sh"


def _render(tmp_path, networks):
    return subprocess.run(
        ["sh", str(SCRIPT)],
        env={**os.environ, "NGINX_ENVSUBST_OUTPUT_DIR": str(tmp_path),
             "AL_MEDLIT_TRUSTED_PROXY_CIDRS": networks},
        capture_output=True, text=True, check=False,
    )


def test_direct_deployment_does_not_trust_forwarded_client_addresses(tmp_path):
    assert _render(tmp_path, "").returncode == 0
    assert "set_real_ip_from" not in (tmp_path / "01-trusted-proxies.conf").read_text()


def test_only_explicit_proxy_networks_can_supply_client_identity(tmp_path):
    assert _render(tmp_path, "172.18.0.1/32 2001:db8::1/128").returncode == 0
    config = (tmp_path / "01-trusted-proxies.conf").read_text()
    assert "real_ip_header X-Forwarded-For;" in config
    assert "real_ip_recursive on;" in config
    assert "set_real_ip_from 172.18.0.1/32;" in config
    assert "set_real_ip_from 2001:db8::1/128;" in config


@pytest.mark.parametrize(
    "networks",
    ["0.0.0.0/0", "0.0.0.1/0", "::/0", "0:0:0:0:0:0:0:0/0",
     "0.0.0.0/00", "::/00", "127.0.0.1; include /tmp/bad;"],
)
def test_unsafe_proxy_configuration_fails_without_replacing_previous_config(tmp_path, networks):
    path = tmp_path / "01-trusted-proxies.conf"
    path.write_text("previous config")
    assert _render(tmp_path, networks).returncode != 0
    assert path.read_text() == "previous config"


def test_upstream_receives_only_the_resolved_client_address(tmp_path):
    assert _render(tmp_path, "172.18.0.1/32").returncode == 0
    template = (NGINX_DIR / "default.conf.template").read_text()

    # Appending would keep the prefix a client can forge.
    assert "$proxy_add_x_forwarded_for" not in template
    assert "$proxy_add_x_forwarded_for" not in (tmp_path / "01-trusted-proxies.conf").read_text()
    forwarded = re.findall(r"proxy_set_header X-Forwarded-For (\S+);", template)
    assert forwarded == ["$remote_addr"] * template.count("proxy_pass ")


# nginx maps "<raw path> <normalized path>" through this pattern. These pairs
# were recorded from nginx itself.
@pytest.mark.parametrize(
    ("raw_path", "normalized_path", "rejected"),
    [
        ("/api/auth%2flogin", "/api/auth/login", True),
        ("//api/auth%2flogin", "/api/auth/login", True),
        ("/%61pi/auth%2Flogin", "/api/auth/login", True),
        ("/./api/auth%5Clogin", "/api/auth\\login", True),
        ("/x/../api/auth%2flogin", "/api/auth/login", True),
        ("/api%2fauth/login", "/api/auth/login", True),
        ("/api/auth/login", "/api/auth/login", False),
        ("/api/search/a%20b", "/api/search/a b", False),
        ("/projects/a%2Fb", "/projects/a/b", False),
        ("/projects/a%2fb%20/api/x", "/projects/a/b /api/x", False),
    ],
)
def test_encoded_separators_are_rejected_in_every_spelling_of_an_api_path(
    raw_path, normalized_path, rejected
):
    template = (NGINX_DIR / "rate-limit.conf.template").read_text()
    pattern = re.search(
        r'map "\$al_medlit_raw_path \$uri" \$al_medlit_encoded_api_separator \{'
        r'\s+default 0;\s+"~\*(?P<pattern>[^"]+)" 1;',
        template,
    )
    assert pattern is not None
    server = (NGINX_DIR / "default.conf.template").read_text()
    assert re.search(r"if \(\$al_medlit_encoded_api_separator\) \{\s+return 400;", server)

    matched = re.search(pattern["pattern"], f"{raw_path} {normalized_path}", re.IGNORECASE)
    assert bool(matched) is rejected
