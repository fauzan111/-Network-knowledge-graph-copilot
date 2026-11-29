# Alarm glossary

Each alarm carries: type, device, optional interface, optional service, timestamp (UTC).

## interface-down

Raised by a router when a physical or logical interface loses carrier or is administratively
disabled. Device and interface identify the local end only. A link failure normally raises this
on both ends; a failed neighbour router raises it only on the surviving side.

## ospf-neighbor-down

Raised by a router when an OSPF adjacency on an interface leaves FULL (dead timer expiry, link
down, or neighbour reset). Device and interface identify the local end of the adjacency. It
usually follows interface-down within seconds when the link itself failed, and can appear on its
own when the neighbour stops responding.

## service-probe-failed

Raised by the synthetic probe system when a business flow stops working. The device is the
probe's target host, and the service is the business service id (for example `hq-web-https`).
It is a symptom: it never says what failed, only what users would notice. It can be caused by
routing loss or by a host firewall change.

## Severity and ordering

Timestamps from different devices are not synchronised to better than a few seconds, so alarm order
in a feed can differ from causal order. Do not assume the first alarm shown is the cause.
