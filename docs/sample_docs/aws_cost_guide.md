# AWS Cost Optimization Guide

## Overview
This guide documents strategies used to reduce AWS monthly spend from $8,000 to $3,000.

## Key Strategies

### 1. EC2 Spot Instances
Move non-critical workloads (batch jobs, dev environments) to Spot.
Savings: ~70% vs On-Demand. Use Spot interruption handlers in k8s.

### 2. RDS Rightsizing
Audit `DatabaseConnections` and CPU metrics. Downsize db.r5.2xlarge → db.t3.medium for dev/staging.
Use Aurora Serverless for variable workloads.

### 3. S3 Lifecycle Policies
- Standard → Standard-IA after 30 days
- Standard-IA → Glacier after 90 days
- Delete incomplete multipart uploads after 7 days

### 4. EKS Node Optimization
- Cluster Autoscaler with Spot node groups
- Karpenter for just-in-time provisioning
- Right-size requests/limits (most teams over-provision by 3x)

### 5. CloudWatch Logs
Set retention to 14 days for non-prod, 90 days for prod.
Use log metric filters instead of streaming all logs.

## Monthly Cost Breakdown (After Optimization)
- EKS + EC2: $1,200 (was $4,500)
- RDS: $400 (was $1,800)
- S3 + CloudFront: $200 (was $800)
- CloudWatch + misc: $200 (was $900)
- Total: $2,000 (was $8,000)
