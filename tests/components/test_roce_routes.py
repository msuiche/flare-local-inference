# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Route, partner, and relay planning for RoCE preparation."""

import ipaddress
import random

import pytest

from ignition.components.roce._routes import (
    Endpoint,
    _breadths,
    _index_pairing_valid,
    _lldp_adjacent,
    _same_link,
    neighbor_ranks,
    partners,
    plan_routes,
    relay_plan,
)


def _ep(name, address, *, link=None, mac=None, neighbors=()):
    ipv4 = ipaddress.IPv4Interface(address) if address is not None else None
    return Endpoint(name, ipv4, link=link, mac=mac, neighbors=tuple(neighbors))


def _assert_symmetric(plans):
    for a, plan_a in enumerate(plans):
        assert plan_a[a] == []
        for b, links_ab in enumerate(plan_a):
            assert list(links_ab) == [(r, l) for l, r in plans[b][a]], (
                f"ranks {a} and {b} disagree: {links_ab} vs {plans[b][a]}"
            )


@pytest.mark.parametrize("rails,expected_0_1", [(1, [(1, 1)]), (2, [(1, 1), (0, 0)])])
def test_open_chain_routes_match_across_ranks(rails, expected_0_1):
    # Shared switch on dev0, pairwise cables 0-1 and 1-2 on dev1.
    endpoints = [
        [_ep("sw", "10.0.0.1/24"), _ep("c01", "10.0.1.1/24")],
        [_ep("sw", "10.0.0.2/24"), _ep("c01", "10.0.1.2/24"), _ep("c12", "10.0.2.2/24")],
        [_ep("sw", "10.0.0.3/24"), _ep("c12", "10.0.2.3/24")],
    ]
    plans = [plan_routes(endpoints, rank, rails, ring_open=True) for rank in range(3)]
    _assert_symmetric(plans)
    assert plans[0][1] == expected_0_1
    assert plans[0][2] == []
    assert plans[2][0] == []
    assert len(plans[1][2]) == rails


@pytest.mark.parametrize("mode", [{"ring": True}, {"ring_open": True}])
def test_ring_and_chain_agree_when_neighborhoods_have_different_breadths(mode):
    # 10.0.0.0/24 covers {0, 1, 2} and 10.0.1.0/24 covers {0, 1, 3}.
    endpoints = [
        [_ep("a", "10.0.0.1/24"), _ep("b", "10.0.1.1/24")],
        [_ep("a", "10.0.0.2/24"), _ep("b", "10.0.1.2/24")],
        [_ep("a", "10.0.0.3/24"), _ep("c", "10.0.2.3/24")],
        [_ep("b", "10.0.1.4/24"), _ep("c", "10.0.2.4/24")],
    ]
    plans = [plan_routes(endpoints, rank, 1, **mode) for rank in range(4)]
    _assert_symmetric(plans)
    ring_open = bool(mode.get("ring_open", False))
    for rank, plan in enumerate(plans):
        expected = neighbor_ranks(rank, 4, ring_open=ring_open)
        for peer, links in enumerate(plan):
            if peer in expected:
                assert len(links) == 1
                l, r = links[0]
                assert _same_link(endpoints[rank][l], endpoints[peer][r])
            else:
                assert links == []


@pytest.mark.parametrize("rails,expected_0_1", [(1, [(0, 0)]), (2, [(0, 0), (1, 1)])])
def test_closed_ring_dual_rail_order_matches_at_both_ends(rails, expected_0_1):
    endpoints = [
        [_ep("d0", "10.0.1.1/24"), _ep("d1", "10.0.2.1/24"), _ep("d2", "10.0.4.1/24")],
        [_ep("d0", "10.0.1.2/24"), _ep("d1", "10.0.2.2/24"), _ep("d2", "10.0.5.2/24")],
        [
            _ep("d0", "10.0.1.3/24"),
            _ep("d1", "10.0.3.3/24"),
            _ep("d2", "10.0.5.3/24"),
            _ep("d3", "10.0.6.3/24"),
        ],
        [
            _ep("d0", "10.0.2.4/24"),
            _ep("d1", "10.0.3.4/24"),
            _ep("d2", "10.0.4.4/24"),
            _ep("d3", "10.0.6.4/24"),
        ],
    ]
    plans = [plan_routes(endpoints, rank, rails, ring=True) for rank in range(4)]
    _assert_symmetric(plans)
    assert plans[0][1] == expected_0_1
    assert plans[0][2] == []
    assert plans[1][3] == []


def test_ring_error_uses_global_peer_rank():
    endpoints = [
        [_ep("d0", "10.0.1.1/24"), _ep("d1", "10.0.2.1/24")],
        [_ep("d0", "10.0.1.2/24"), _ep("d1", "10.0.2.2/24")],
        [_ep("d0", "10.0.1.3/24"), _ep("d1", "10.0.3.3/24")],
        [_ep("d0", "10.0.2.4/24"), _ep("d1", "10.0.3.4/24")],
    ]
    with pytest.raises(RuntimeError, match=r"rank 0: 1 of 2 RoCE rails have a link to rank 3"):
        plan_routes(endpoints, 0, 2, ring=True)
    with pytest.raises(RuntimeError, match=r"rank 3: 1 of 2 RoCE rails have a link to rank 0"):
        plan_routes(endpoints, 3, 2, ring=True)


@pytest.mark.parametrize("rails", [1, 2])
@pytest.mark.parametrize("ring,ring_open", [(True, False), (False, True)])
def test_index_pairing_leaves_non_neighbors_empty(rails, ring, ring_open):
    endpoints = [
        [_ep("sw0", f"10.1.0.{rank + 1}/24"), _ep("sw1", f"10.2.0.{rank + 1}/24")]
        for rank in range(4)
    ]
    assert _index_pairing_valid(endpoints, rails, _breadths(endpoints))
    expected_pair = [(h, h) for h in range(rails)]
    plans = [
        plan_routes(endpoints, rank, rails, ring=ring, ring_open=ring_open)
        for rank in range(4)
    ]
    _assert_symmetric(plans)
    for rank, plan in enumerate(plans):
        neighbors = neighbor_ranks(rank, 4, ring_open=ring_open)
        for peer, links in enumerate(plan):
            assert links == (expected_pair if peer in neighbors else [])


def test_switchless_open_chain_routes_neighbors_without_end_link():
    endpoints = [
        [_ep("a", "10.0.0.1/30")],
        [_ep("b", "10.0.0.2/30"), _ep("c", "10.0.1.1/30")],
        [_ep("d", "10.0.1.2/30"), _ep("e", "10.0.2.1/30")],
        [_ep("f", "10.0.2.2/30")],
    ]
    plans = [plan_routes(endpoints, rank, 1, ring_open=True) for rank in range(4)]
    _assert_symmetric(plans)
    assert plans[0] == [[], [(0, 0)], [], []]
    assert plans[1] == [[(0, 0)], [], [(1, 0)], []]
    assert plans[2] == [[], [(0, 1)], [], [(1, 0)]]
    assert plans[3] == [[], [], [(0, 1)], []]
    with pytest.raises(RuntimeError, match=r"rank 0: 0 of 1 RoCE rails have a link to rank 3"):
        plan_routes(endpoints, 0, 1, ring=True)


@pytest.mark.parametrize("world", [2, 3, 4, 6, 8])
def test_switchless_ring_routes_neighbors_only(world):
    endpoints = []
    for rank in range(world):
        prev = (rank - 1) % world
        endpoints.append(
            [
                _ep("p0f0", f"10.{rank + 1}.0.1/30"),
                _ep("p0f1", f"10.{rank + 1}.1.1/30"),
                _ep("p1f0", f"10.{prev + 1}.0.2/30"),
                _ep("p1f1", f"10.{prev + 1}.1.2/30"),
            ]
        )
    if world > 3:
        with pytest.raises(RuntimeError, match=r"0 of 2 RoCE rails"):
            plan_routes(endpoints, 0, 2)
    plans = [plan_routes(endpoints, rank, 2, ring=True) for rank in range(world)]
    _assert_symmetric(plans)
    for rank, plan in enumerate(plans):
        neighbors = neighbor_ranks(rank, world, ring_open=False)
        for peer, links in enumerate(plan):
            if peer in neighbors:
                assert len(links) == 2
                for l, r in links:
                    assert _same_link(endpoints[rank][l], endpoints[peer][r])
            else:
                assert links == []


def test_plan_routes_rejects_invalid_arguments():
    endpoints = [[_ep("sw0", f"10.0.0.{rank + 1}/24")] for rank in range(3)]
    with pytest.raises(ValueError, match="ring and ring_open exclude each other"):
        plan_routes(endpoints, 0, 1, ring=True, ring_open=True)
    with pytest.raises(ValueError, match="rails must be 1..2"):
        plan_routes(endpoints, 0, 0)
    with pytest.raises(ValueError, match="rails must be 1..2"):
        plan_routes(endpoints, 0, 3)
    with pytest.raises(ValueError, match="rank outside the endpoint list"):
        plan_routes(endpoints, 3, 1)
    with pytest.raises(ValueError, match="experimental ring requires 2..16 ranks"):
        plan_routes(endpoints[:1], 0, 1, ring=True)
    with pytest.raises(ValueError, match="experimental ring requires 2..16 ranks"):
        plan_routes(endpoints[:1], 0, 1, ring_open=True)
    too_many = [[_ep("sw0", f"10.0.0.{rank + 1}/24")] for rank in range(17)]
    with pytest.raises(ValueError, match="experimental ring requires 2..16 ranks"):
        plan_routes(too_many, 0, 1, ring=True)


def test_index_pairing_rejects_link_local_rail_device():
    endpoints = [
        [
            _ep("p", f"169.254.1.{rank + 1}/16"),
            _ep("s0", f"192.168.0.{rank + 1}/24"),
            _ep("s1", f"192.168.1.{rank + 1}/24"),
        ]
        for rank in range(4)
    ]
    assert not _index_pairing_valid(endpoints, 2, _breadths(endpoints))
    plans = [plan_routes(endpoints, rank, 2) for rank in range(4)]
    _assert_symmetric(plans)
    for rank in range(4):
        for peer in range(4):
            if peer != rank:
                assert plans[rank][peer] == [(1, 1), (2, 2)]

    # Link-local device after the rail devices leaves index pairing valid.
    trailing = [[d[1], d[2], d[0]] for d in endpoints]
    assert _index_pairing_valid(trailing, 2, _breadths(trailing))
    assert plan_routes(trailing, 0, 2)[2] == [(0, 0), (1, 1)]


def test_per_peer_pairing_requires_lldp_for_link_local():
    # Private cable 10.9.0.0/24 between ranks 0 and 2 disables index pairing; ranks 1 and 3 hold
    # link-local addresses on device 2 alongside switch subnets 192.168.{0,1}.0/24.
    third = ["10.9.0.1/24", "169.254.7.1/16", "10.9.0.3/24", "169.254.9.4/16"]
    endpoints = [
        [
            _ep("s0", f"192.168.0.{rank + 1}/24"),
            _ep("s1", f"192.168.1.{rank + 1}/24"),
            _ep("c", third[rank]),
        ]
        for rank in range(4)
    ]
    plans = [plan_routes(endpoints, rank, 2) for rank in range(4)]
    _assert_symmetric(plans)
    assert plans[1][3] == [(0, 0), (1, 1)]
    assert plans[0][2] == [(2, 2), (0, 0)]

    # One-sided LLDP discovery turns device 2 into a verified cable between ranks 1 and 3.
    adjacent = [list(devices) for devices in endpoints]
    adjacent[1][2] = _ep("c", "169.254.7.1/16", mac="02:00:00:00:01:02")
    adjacent[3][2] = _ep(
        "c", "169.254.9.4/16", mac="02:00:00:00:03:02", neighbors=("02:00:00:00:01:02",)
    )
    plans = [plan_routes(adjacent, rank, 2) for rank in range(4)]
    _assert_symmetric(plans)
    assert plans[1][3] == [(2, 2), (0, 0)]


@pytest.mark.parametrize("prefix_len", [16, 24])
def test_link_local_only_ranks_fail_without_lldp(prefix_len):
    only = [
        [_ep("p", f"169.254.1.1/{prefix_len}")],
        [_ep("p", f"169.254.1.2/{prefix_len}")],
    ]
    with pytest.raises(
        RuntimeError,
        match=r"rank 0: 0 of 1 RoCE rails have a link to rank 1; "
        r"link-local addresses link only devices that are LLDP neighbors",
    ):
        plan_routes(only, 0, 1)

    cabled = [
        [_ep("p", f"169.254.1.1/{prefix_len}", mac="02:00:00:00:00:01")],
        [
            _ep(
                "p",
                f"169.254.1.2/{prefix_len}",
                mac="02:00:00:00:00:02",
                neighbors=("02:00:00:00:00:01",),
            )
        ],
    ]
    plans = [plan_routes(cabled, rank, 1) for rank in range(2)]
    _assert_symmetric(plans)
    assert plans[0][1] == [(0, 0)]


def test_partners_and_relay_plan_skip_unconnected_link_local():
    endpoints = []
    for rank in range(4):
        pair = rank // 2
        host = 11 + rank
        endpoints.append(
            [
                _ep("ll", f"169.254.1.{host}/16"),
                _ep("sw0", f"192.168.0.{host}/24", link="0001:01:00"),
                _ep("sw1", f"192.168.1.{host}/24", link="0002:01:00"),
                _ep("c0", f"10.201.{2 * pair}.{host}/24", link="0001:01:00"),
                _ep("c1", f"10.201.{2 * pair + 1}.{host}/24", link="0002:01:00"),
            ]
        )
    plans = [plan_routes(endpoints, rank, 2) for rank in range(4)]
    _assert_symmetric(plans)
    assert plans[0][2] == [(1, 1), (2, 2)]
    assert plans[0][1] == [(3, 3), (4, 4)]
    assert partners(endpoints, 2) == [1, 0, 3, 2]
    assert relay_plan(endpoints, 0, 2) == [-1, -1, -1, 2, -1, -1, 1, -1]
    assert relay_plan(endpoints, 1, 2) == [-1, -1, 3, -1, -1, -1, -1, 0]

    link_local_only = [[_ep("ll", f"169.254.1.{rank + 1}/16")] for rank in range(4)]
    with pytest.raises(RuntimeError, match="LLDP neighbors"):
        partners(link_local_only, 1)
    with pytest.raises(RuntimeError, match="LLDP neighbors"):
        relay_plan(link_local_only, 0, 1)


def test_random_topologies_stay_symmetric_and_valid():
    rng = random.Random(2026)
    succeeded = {
        (mode, rails): 0
        for mode in ("mesh", "ring", "chain")
        for rails in (1, 2)
    }

    for trial in range(300):
        world = rng.choice([2, 3, 4, 5, 6])
        subnet_pool = [
            ("192.168.0", set(range(world))),
            ("192.168.1", set(range(world))),
            ("169.254.5", set(range(world))),
        ]
        for idx in range(4):
            members = set(rng.sample(range(world), rng.randint(2, world)))
            subnet_pool.append((f"10.{idx + 1}.0", members))
        for r in range(world):
            subnet_pool.append((f"10.50.{r}", {r, (r + 1) % world}))

        raw = []
        for rank in range(world):
            devs = []
            used = set()
            for dev in range(rng.randint(2, 4)):
                mac = f"02:00:00:{trial & 0xFF:02x}:{rank:02x}:{dev:02x}"
                pcie = rng.choice([None, "0001:01:00", "0002:01:00"])
                if rng.random() < 0.08:
                    devs.append((f"d{dev}", None, pcie, mac))
                    continue
                eligible = [p for p, m in subnet_pool if rank in m and p not in used]
                prefix = rng.choice(eligible)
                used.add(prefix)
                mask = 16 if prefix.startswith("169.254.") else 24
                devs.append((f"d{dev}", f"{prefix}.{rank + 10}/{mask}", pcie, mac))
            raw.append(devs)

        neighbors = {(r, d): set() for r in range(world) for d in range(len(raw[r]))}
        for _ in range(rng.randint(0, world)):
            a, b = rng.sample(range(world), 2)
            da, db = rng.randrange(len(raw[a])), rng.randrange(len(raw[b]))
            neighbors[(a, da)].add(raw[b][db][3])
            if rng.random() < 0.5:
                neighbors[(b, db)].add(raw[a][da][3])

        endpoints = [
            [
                _ep(name, addr, link=pcie, mac=mac, neighbors=sorted(neighbors[(r, d)]))
                for d, (name, addr, pcie, mac) in enumerate(devs)
            ]
            for r, devs in enumerate(raw)
        ]

        for label, kwargs in (("mesh", {}), ("ring", {"ring": True}), ("chain", {"ring_open": True})):
            ring_open = bool(kwargs.get("ring_open", False))
            for rails in (1, 2):
                plans = []
                for rank in range(world):
                    try:
                        plans.append(plan_routes(endpoints, rank, rails, **kwargs))
                    except RuntimeError:
                        plans.append(None)
                if all(plan is not None for plan in plans):
                    succeeded[(label, rails)] += 1
                    _assert_symmetric(plans)
                for rank, plan in enumerate(plans):
                    if plan is None:
                        continue
                    assert plan[rank] == []
                    expected = (
                        neighbor_ranks(rank, world, ring_open=ring_open)
                        if label != "mesh"
                        else set(range(world)) - {rank}
                    )
                    for peer, links in enumerate(plan):
                        if peer not in expected:
                            assert links == []
                            continue
                        assert len(links) == rails
                        assert len({l for l, _ in links}) == rails
                        assert len({r for _, r in links}) == rails
                        if plans[peer] is not None:
                            assert links == [(r, l) for l, r in plans[peer][rank]]
                        for l, r in links:
                            x, y = endpoints[rank][l], endpoints[peer][r]
                            if x.ipv4 is not None and y.ipv4 is not None:
                                assert _same_link(x, y)
                                if x.ipv4.network.is_link_local:
                                    assert _lldp_adjacent(x, y)

    for key, count in succeeded.items():
        assert count >= 20, f"only {count} topologies succeeded for {key}"
