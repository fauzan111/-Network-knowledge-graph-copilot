# Datacenter connectivity and redundancy

## Attachment

The datacenter router `dc` hosts two LANs: web (10.3.10.0/24, eth3, server web1) and db
(10.3.20.0/24, eth4, server db1). Both servers use dc as their default gateway.

## Uplinks

dc has two uplinks, both point-to-point /31 links running OSPF area 0:

- eth1 to core1 eth4 (10.255.0.10/31)
- eth2 to core2 eth4 (10.255.0.12/31)

Each uplink is intended to carry traffic independently, with ECMP across both when costs
are equal. The LAN interfaces are passive, so there is no OSPF peering with servers.

## Access to the servers

- HQ users reach web1 over HTTP and HTTPS.
- The web tier (web1) reaches db1 on tcp/5432.
- Management (mgmt-pc) reaches both servers over SSH.
- Nothing else is permitted; see the security policy.

## Change and maintenance notes

- Maintenance on a core router or an uplink should be coordinated with the redundancy in mind:
  consider what the dc router relies on while an uplink is out of service.
- After any maintenance, verify OSPF adjacencies on both dc uplinks and run the business
  flow probes.
