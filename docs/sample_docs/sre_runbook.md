# SRE Runbook — Incident Response

## On-Call Responsibilities
The on-call engineer is responsible for triaging, diagnosing, and resolving production incidents within defined SLOs.

## Severity Levels
- **SEV1**: Customer-facing outage, all hands. MTTD < 2 min, MTTR < 15 min.
- **SEV2**: Degraded performance, on-call + TL. MTTD < 5 min, MTTR < 30 min.
- **SEV3**: Minor issue, next business day.

## Common Runbooks

### CrashLoopBackOff
1. `kubectl describe pod <pod-name> -n <namespace>`
2. Check logs: `kubectl logs <pod-name> --previous`
3. Check resource limits — OOM is common cause
4. Verify ConfigMaps/Secrets are mounted correctly
5. If recurring, check Prometheus for memory leak pattern

### High CPU Alert
1. Identify noisy pod: `kubectl top pods -n production`
2. Check for runaway goroutine or tight loop in logs
3. If EKS node: check `node_cpu_utilization` in CloudWatch
4. Consider HPA scaling trigger if sustained > 80%

### Database Connection Exhaustion
1. Check RDS `DatabaseConnections` metric in CloudWatch
2. Identify offending service via `pg_stat_activity`
3. Increase `max_connections` in parameter group or add PgBouncer
4. Restart offending pods to reset connection pool

## Escalation Path
SEV1: On-call → TL → VP Engineering → CTO
SEV2: On-call → TL
