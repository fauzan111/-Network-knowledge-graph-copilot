# Troubleshooting: OSPF adjacency down

Symptoms: `ospf-neighbor-down` alarm, missing routes, traffic shifting to the remaining paths.

## Steps

1. On the router raising the alarm, run `show ip ospf neighbor`. Note the state
   (Down, Init, 2-Way, ExStart, Full) and the interface.
2. Check the interface: `show interface ethN`. If the link is down at layer 1/2, the neighbour
   cannot be reached; follow the link to the far end and check its interface state.
3. Check the far end. If the peer router is entirely unresponsive, every one of its neighbours
   will report an adjacency loss on the interface facing it.
4. If both interfaces are up but the adjacency is stuck: compare area id, network type
   (point-to-point on both ends), hello/dead timers and /31 addressing.
5. Check that the interface is not marked passive. Passive interfaces never form adjacencies.
6. After the fix, confirm the session reaches Full and that `show ip route ospf` lists the expected
   next hops again.

## Interpreting alarms

- One router with `ospf-neighbor-down` for one interface only, and the same interface-down: the link
  is the suspect.
- Several routers reporting neighbour loss towards the same peer: suspect the peer itself.
- Remember that downstream effects (service probes failing) are consequences and not causes.
