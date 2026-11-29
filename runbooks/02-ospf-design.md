# OSPF design

## Summary

Single area: every router is in OSPF area 0. FRR (`ip ospf area 0` on each interface) is used in
place of `network` statements. The router-id equals the loopback address.

## Interface types

- Router-to-router links use `ip ospf network point-to-point`, so there is no DR/BDR election
  and adjacencies come up directly to FULL.
- Host-facing LAN interfaces are listed under `passive-interface`: their prefix is advertised
  into OSPF but no hello packets are sent, so no adjacency can form with a host.
- The loopback is advertised in area 0 and is used as router-id.

## Costs

No explicit `ip ospf cost` is configured anywhere. Every interface uses the FRR default derived from
interface bandwidth, so all point-to-point links have the same cost. Consequences:

- Paths are chosen by hop count. When two paths have the same total cost, FRR installs both
  next hops (equal-cost multipath, ECMP) and traffic is hashed across them.
- There is no preferred or backup link by design; any cost change must be reviewed because it
  changes which equal-cost paths exist.

## Redundancy

Each of hq, branch and dc has one uplink to core1 and one to core2. The guest router has a single
uplink, to core2. The two core routers are directly linked to each other.

## Authentication and timers

Default hello (10 s) and dead (40 s) timers are used. No authentication is configured on the lab
network. The lab has no BGP and no static routes; OSPF is the only routing protocol.
