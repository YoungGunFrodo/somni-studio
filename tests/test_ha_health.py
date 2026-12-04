"""Keeping the Home Assistant VM on the home network (integrations/ha_health.py), measured 2026-11-23."""
import unittest

from somni_studio.integrations.ha_health import HomeAssistantHealth, bridged_nic

INFO = {"interfaces": [
    {"interface": "enp0s9", "enabled": True, "primary": False, "ipv4": {"address": ["10.0.4.15/24"]}},
    {"interface": "enp0s3", "enabled": True, "primary": True, "ipv4": {"address": ["192.168.1.25/24"]}}]}


class Fake:
    def __init__(self, info=INFO, core=None, rows=(), registry=None):
        self.info, self.core, self.rows, self.registry = info, core, list(rows), registry or {}
        self.sent, self.calls, self.relinked = [], [], []

    def ws(self, m):
        self.sent.append(m)
        if m["type"] == "supervisor/api":
            return self.info
        if m["type"] == "network":
            return self.core
        if m["type"] == "config/entity_registry/get":
            return {"config_entry_id": self.registry.get(m["entity_id"])}
        return {}

    def health(self):
        return HomeAssistantHealth(self.ws, lambda method, path: self.calls.append((method, path)), lambda: self.rows,
                                   vm=(lambda: 'nic1="bridged"\nnic3="nat"', self.relinked.append))


class HealthTest(unittest.TestCase):
    def test_the_nat_card_chosen_for_devices_is_switched_to_the_home_network_card(self):
        f = Fake(core={"configured_adapters": [], "adapters": [{"name": "enp0s9", "default": True}]})
        fixed = f.health().check()
        self.assertIn({"type": "network/configure", "config": {"configured_adapters": ["enp0s3"]}}, f.sent)
        self.assertTrue(any("switched it to enp0s3" in x for x in fixed))

    def test_a_card_without_an_address_is_replugged(self):
        info = {"interfaces": [{"interface": "enp0s3", "enabled": True, "primary": True, "ipv4": {"address": []}}]}
        f = Fake(info=info, core={"configured_adapters": ["enp0s3"], "adapters": []})
        f.health().check()
        self.assertEqual(f.relinked, [1])

    def test_unavailable_devices_get_their_integration_reloaded_once_in_a_while(self):
        f = Fake(core={"configured_adapters": ["enp0s3"]},
                 rows=[{"entity_id": "light.a", "name": "Office light", "state": "unavailable"},
                       {"entity_id": "light.b", "name": "Desk", "state": "on"}], registry={"light.a": "E1"})
        h = f.health()
        self.assertTrue(any("Office light unavailable" in x for x in h.check()))
        self.assertEqual(f.calls, [("POST", "/api/config/config_entries/entry/E1/reload")])
        h.check()
        self.assertEqual(len(f.calls), 1, "not reloaded again within half an hour")

    def test_a_healthy_home_assistant_is_left_alone(self):
        f = Fake(core={"configured_adapters": ["enp0s3"]}, rows=[{"entity_id": "light.a", "state": "on"}])
        self.assertEqual(f.health().check(), [])
        self.assertEqual((f.calls, f.relinked), ([], []))

    def test_the_bridged_card_is_found(self):
        self.assertEqual(bridged_nic('nic1="bridged"\nnic2="hostonly"\nnic3="nat"'), 1)
        self.assertIsNone(bridged_nic('nic1="nat"'))


if __name__ == "__main__":
    unittest.main()
