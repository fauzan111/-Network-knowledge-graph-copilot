# Security policy

The access policy is enforced by host firewalls (iptables, INPUT chain, default DROP) on the two
servers. Routers do not filter traffic. The policy is also written as machine-checkable
invariants that every change must satisfy before deployment.

## Intent

1. **Guest isolation.** Guest Wi-Fi (guest-wifi zone) must never reach a server in the
   datacenter, on any port. Invariant `guest-isolated-from-datacenter`.
2. **No direct database access from branch.** Branch users never talk to the database
   directly; only the web tier does. Invariant `branch-no-database`.
3. **Database port from the web tier only.** tcp/5432 on db1 is reachable only from the web
   zone. Invariant `db-only-from-web`.
4. **SSH from management only.** tcp/22 on web1 and db1 is reachable only from the mgmt zone.
   Invariant `ssh-only-from-mgmt`.
5. **Business flows must keep working.** Invariants `hq-web-http`, `hq-web-https`, `web-db`,
   `mgmt-ssh-web1`, `mgmt-ssh-db1`.

## Host firewall conventions

- Rules are stateless: a connection needs an INPUT rule for the request on the server and an
  INPUT rule for the reply on the client side when the client is also firewalled (for example,
  web1 accepts replies from the db zone using a source-port match on 5432).
- Only the verifier-safe dialect is used: no connection-tracking modules, no interface matches.
- web1 accepts management ICMP and SSH, and HTTP/HTTPS from the HQ users zone.
- db1 accepts management ICMP and SSH, and tcp/5432 from the web zone.
- Workstations have no host firewall.

## Control-plane invariants

Every point-to-point link has an established OSPF session, every router reaches every other
router's loopback, and there are no forwarding loops.
