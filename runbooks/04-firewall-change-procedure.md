# Firewall change procedure

Applies to any edit of a host `iptables.rules` file or a router `frr.conf`.

1. **Raise the request.** State the intent in plain words (who, to what, which port, why,
   until when). Link the ticket.
2. **Render the candidate.** Edit the config in the repository, never on the device. Keep to the
   verifier-safe dialect: stateless rules, `-s`, `-p`, `--dport`/`--sport`, no `-m` modules.
3. **Verify before deploy.** Load the candidate into Batfish and run all invariants: the deny,
   only and require rules, OSPF adjacency, loopback mesh and loop detection. A change that breaks any
   invariant is rejected.
4. **Check scope.** Compare reachability before and after. Flows that change but are outside the
   request are collateral damage and must be explained or the change reworked.
5. **Review.** A second engineer reads the diff and the verifier report.
6. **Deploy.** Apply to the lab, then run the probes: one TCP probe per business flow.
7. **Rollback.** Re-apply the previous known-good state. Rollback is always a full file replacement,
   not a hand edit. If a probe fails after deploy, roll back first and investigate afterwards.

## Common mistakes

- Adding a request rule but forgetting the reply direction (stateless firewalls).
- Widening a source prefix (for example /24 to /16) and unintentionally admitting another zone.
- Rule order: the first matching rule wins and the default policy is DROP.
