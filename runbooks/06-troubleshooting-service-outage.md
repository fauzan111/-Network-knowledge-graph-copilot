# Troubleshooting: service outage

Symptoms: `service-probe-failed` alarm for a business service (for example HQ web access).

## Steps

1. Identify the flow: source host, destination host and port from the probe definition.
2. Test the path: from the source, ping the destination and the destination's gateway. Run a
   traceroute and note where it stops.
3. If the path stops in the middle, look for routing alarms (`interface-down`,
   `ospf-neighbor-down`) near the last responding hop. A routing cause usually breaks
   several flows at once.
4. If the path reaches the server but the connection fails, inspect the server: is the service
   listening (`ss -ltn`), and does the host firewall permit the source (`iptables -S INPUT`)?
5. Remember statelessness. The reply must also be permitted: the client side may need a rule
   for the return traffic when it is firewalled.
6. A single failed probe with no routing alarms points at the destination host or its
   firewall, especially after a recent change. Compare the current rules with the last
   approved version.
7. Resolve by fixing the underlying cause, then wait for the probe to turn green. Close the
   incident only when all related probes recover.

## Correlation hints

Alarms that fire within the same minute and touch the same device or neighbouring devices
probably share a cause. Independent failures can overlap in time; check whether every alarm
is explained by the proposed cause before closing.
