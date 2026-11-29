# Acme network: overview and addressing plan

Acme runs a small three-site network: headquarters (HQ), a branch office and a datacenter (DC),
plus a guest Wi-Fi segment. Six routers run FRR. Two of them (core1, core2) form the backbone;
hq, branch, dc and guest are access/edge routers.

## Devices

| Router | Loopback / router-id | Role |
|---|---|---|
| core1 | 10.0.0.1 | backbone |
| core2 | 10.0.0.2 | backbone |
| hq | 10.0.0.11 | HQ edge (users and management LANs) |
| branch | 10.0.0.12 | branch edge |
| dc | 10.0.0.13 | datacenter edge (web and db LANs) |
| guest | 10.0.0.14 | guest Wi-Fi edge |

## Point-to-point links

All router-to-router links are /31 networks carved from 10.255.0.0/24, one link per /31,
allocated in order of creation. Interfaces are named ethN; the lower address of each /31 is on the
device listed first below.

- core1 eth1 - core2 eth1 (10.255.0.0/31)
- core1 eth2 - hq eth1 (10.255.0.2/31)
- core2 eth2 - hq eth2 (10.255.0.4/31)
- core1 eth3 - branch eth1 (10.255.0.6/31)
- core2 eth3 - branch eth2 (10.255.0.8/31)
- core1 eth4 - dc eth1 (10.255.0.10/31)
- core2 eth4 - dc eth2 (10.255.0.12/31)
- core2 eth5 - guest eth1 (10.255.0.14/31)

## LANs and zones

| Zone | Prefix | Gateway (router interface) | Hosts |
|---|---|---|---|
| hq-users | 10.1.10.0/24 | hq eth3 (10.1.10.1) | hq-pc |
| mgmt | 10.1.99.0/24 | hq eth4 (10.1.99.1) | mgmt-pc |
| branch-users | 10.2.10.0/24 | branch eth3 (10.2.10.1) | branch-pc |
| web | 10.3.10.0/24 | dc eth3 (10.3.10.1) | web1 |
| db | 10.3.20.0/24 | dc eth4 (10.3.20.1) | db1 |
| guest-wifi | 10.4.10.0/24 | guest eth2 (10.4.10.1) | guest-pc |

Two aggregate zones are used in policy: `datacenter` (10.3.0.0/16, the web and db LANs) and
`internal` (10.0.0.0/8, everything above). Hosts use the .10 address in their LAN and the router
interface (.1) as default gateway.

## Servers

- web1 (10.3.10.10): SSH (22), HTTP (80), HTTPS (443). Host firewall enabled.
- db1 (10.3.20.10): SSH (22), PostgreSQL (5432). Host firewall enabled.
- Workstations (hq-pc, mgmt-pc, branch-pc, guest-pc) run no listening services.
