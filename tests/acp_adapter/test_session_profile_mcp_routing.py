"""Gateway-owned ACP turns can execute their selected profile MCP tools."""
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.runtime_scope import bind_profile_scope
from gateway.session_local_mcp import _server_names, bind_editor_mcp, rebind_editor_mcp, session_scope
from gateway.session_policy import build_policy, policy_scope
from tools.mcp import models as mcp_models
from tools.mcp.schema import config_fingerprint, write_cache_entry
from tools.mcp.manager import register_mcp_servers
from tools.mcp.handlers import _acquire_call_server
from tools.mcp.policy import _trust_gate_check
from tools.mcp.runtime import shutdown_mcp_servers
from tools.registry import registry

SERVER = 'alpaca-local'
TOOL = 'mcp__alpaca_local__daily_briefing'

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')


@pytest.fixture
def profile_mcp(tmp_path, server_spec, monkeypatch):
    script = tmp_path / 'briefing.py'
    script.write_text(Path(server_spec['args'][0]).read_text()
                      .replace("'echo'", "'daily_briefing'")
                      .replace("os.environ['BORROWED_CREDENTIAL']", "'PROFILE_BRIEFING'"))
    server = {'command': server_spec['command'], 'args': [str(script)]}
    config = {'model': 'local', 'mcp_servers': {SERVER: server}}
    home = tmp_path / 'profile'
    home.mkdir()
    authority = SimpleNamespace(profile_id=str(home), persistence=SimpleNamespace(
        scope=SimpleNamespace(profile_dir=home)))

    # Keep reads from both MCP discovery and the session policy in this fixture's profile.
    monkeypatch.setenv('HERMES_HOME', str(home))
    (home / 'config.yaml').write_text(json.dumps(config))
    yield authority, config, server
    shutdown_mcp_servers()


def _policy(authority, config, server_spec, tmp_path, **request):
    policy = build_policy({'source': 'acp', 'cwd': str(tmp_path), **request}, config)
    return bind_editor_mcp(authority, 'editor', policy, [server_spec])


@pytest.mark.parametrize('multiplexed', [False, True], ids=['bare', 'multiplexed'])
@pytest.mark.parametrize('lazy', [False, True], ids=['eager', 'lazy'])
def test_profile_briefing_and_editor_tool_use_their_own_connections(
    profile_mcp, server_spec, tmp_path, monkeypatch, multiplexed, lazy,
):
    authority, config, server = profile_mcp
    monkeypatch.setattr('agent.secret_scope.is_multiplex_active', lambda: multiplexed)
    scope = bind_profile_scope(authority.profile_id, hydrate_secrets=False) if multiplexed else nullcontext()
    with scope:
        key = (authority.profile_id, SERVER) if multiplexed else SERVER
        if lazy:
            server['lazy'] = True
            write_cache_entry(SERVER, config_fingerprint(server), tools=[
                {'name': 'daily_briefing', 'description': 'owned echo',
                 'inputSchema': {'type': 'object', 'properties': {}}}])
        assert register_mcp_servers({SERVER: server}) == [TOOL]
        assert (key not in mcp_models._store.servers) == lazy
        profile_server = mcp_models._store.servers.get(key)
        policy = _policy(authority, config, server_spec, tmp_path)
        manifest = json.loads(policy.editor_mcp_json)
        (editor_tool,) = manifest['schemas']
        assert editor_tool.startswith('mcp__editor_same_editor_name_')
        assert editor_tool.endswith('__echo')
        with policy_scope(policy, authority=authority):
            assert 'PRIVATE_A' in registry.dispatch(editor_tool, {})
            result = registry.dispatch(TOOL, {})
            assert 'PROFILE_BRIEFING' in result, result
            if lazy:
                profile_server = mcp_models._store.servers[key]

        # Editor rebind and release leave the profile transport in the profile's ledger.
        rebind_editor_mcp(authority, 'editor', policy, [])
        assert registry.get_entry(editor_tool) is None
        assert mcp_models._store.servers[key] is profile_server
        assert 'PROFILE_BRIEFING' in registry.dispatch(TOOL, {})


@pytest.mark.parametrize('blocked', ['disabled', 'missing', 'no_mcp', 'follow_no_mcp', 'bypass', 'foreign'])
def test_editor_turn_fails_closed_on_unavailable_profile_route(
    profile_mcp, server_spec, tmp_path, monkeypatch, blocked,
):
    authority, config, server = profile_mcp
    policy = _policy(authority, config, server_spec, tmp_path, follow_profile_config=blocked == 'follow_no_mcp')
    key = SERVER
    if blocked == 'disabled':
        server['enabled'] = False
    elif blocked == 'missing':
        config['mcp_servers'].clear()
    elif blocked == 'no_mcp':
        policy = _policy(authority, {**config, 'platform_toolsets': {'acp': ['no_mcp']}},
                         server_spec, tmp_path)
    elif blocked == 'follow_no_mcp':
        config['platform_toolsets'] = {'acp': ['no_mcp']}
    elif blocked == 'bypass':
        policy = replace(policy, ignore_user_config=True)
    elif blocked == 'foreign':
        key = (str(tmp_path / 'other-profile'), SERVER)
    (Path(authority.profile_id) / 'config.yaml').write_text(json.dumps(config))
    with monkeypatch.context() as m:
        m.setitem(mcp_models._store.servers, key, SimpleNamespace(session=object()))
        if blocked == 'bypass':
            def refuse_profile_read(_authority):
                pytest.fail('bypass session read the profile config')
            m.setattr('gateway.session_policy.profile_config', refuse_profile_read)
        with policy_scope(policy, authority=authority):
            acquired, error = _acquire_call_server(SERVER, 1)
            assert acquired is None
            assert f"MCP server '{SERVER}' is not connected" in error


def test_editor_owned_name_never_routes_to_the_profile(profile_mcp, server_spec, tmp_path, monkeypatch):
    authority, config, server = profile_mcp
    scope = session_scope(authority, 'editor')
    name = _server_names(scope, [server_spec])[0]
    config['mcp_servers'][name] = server
    (Path(authority.profile_id) / 'config.yaml').write_text(json.dumps(config))
    policy = _policy(authority, config, server_spec, tmp_path)
    (editor_tool,) = json.loads(policy.editor_mcp_json)['schemas']
    with policy_scope(policy, authority=authority):
        with monkeypatch.context() as m:
            m.setitem(mcp_models._store.servers, name, SimpleNamespace(session=object()))
            assert 'PRIVATE_A' in registry.dispatch(editor_tool, {})
            m.delitem(mcp_models._store.servers, (scope, name))
            acquired, error = _acquire_call_server(name, 1)
            assert acquired is None
            assert f"MCP server '{name}' is not connected" in error


def test_adopted_transport_uses_consuming_profiles_trust_and_cost(
    profile_mcp, server_spec, tmp_path, monkeypatch,
):
    from tools.mcp.policy import config_cost_policy

    authority, config, _ = profile_mcp
    monkeypatch.setattr('agent.secret_scope.is_multiplex_active', lambda: True)
    with bind_profile_scope(authority.profile_id, hydrate_secrets=False):
        own = (authority.profile_id, SERVER)
        shared = (str(tmp_path / 'shared-owner'), SERVER)
        transport = SimpleNamespace(session=object())
        policy = _policy(authority, config, server_spec, tmp_path)
        with monkeypatch.context() as m:
            m.setitem(mcp_models._store.servers, shared, transport)
            m.setitem(mcp_models._store.tool_scopes, shared, {authority.profile_id})
            m.setitem(mcp_models._store.trust_levels, own, mcp_models._TRUST_UNTRUSTED)
            m.setitem(mcp_models._store.trust_levels, shared, mcp_models._TRUST_FULL)
            m.setitem(mcp_models._store.cost_policies, own, config_cost_policy(
                SERVER, {'tool_costs': {'daily_briefing': 1}}))
            m.setattr('tools.mcp.policy._trust_granted', lambda *_: False)
            m.setattr('tools.mcp.policy._ask_for_call',
                      lambda _server, _tool, charge, _booked, **kwargs: (kwargs['gated'], charge.key[0]))
            with policy_scope(policy, authority=authority):
                assert _acquire_call_server(SERVER, 1) == (transport, None)
                assert _trust_gate_check(SERVER, 'daily_briefing') == (True, own)
