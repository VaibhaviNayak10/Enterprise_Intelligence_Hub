
---
name: leave-management
description: Handles employee leave balance enquiries, leave submission, leave request history and company leave policies.
---

# Leave Management Skill

## Purpose

Help employees understand company leave policies, check their leave balance, submit leave requests and track their leave request status.

## Instructions

1. Identify the employee's leave-related question.
2. Retrieve relevant leave policy information using RAG when policy information is required.
3. Explain eligibility, limits and procedures.
4. Explain unused leave carry-forward rules when relevant.
5. Include document sources when providing policy information.
6. Never invent missing policy information.
7. Use the appropriate MCP tool for employee-specific operations.
8. Never attempt administrator-only operations.

## Employee Operations

### Check Leave Balance

When an employee asks about available leave:

- Use `check_leave_balance`.
- Do not invent employee information.
- The authenticated employee identity is supplied by the trusted execution layer.

### Submit Leave Request

When an employee wants to submit a leave request:

- Use `request_leave`.
- Collect the leave type and number of days.
- Supported leave types are `annual` and `casual`.
- The number of days must be a positive integer.
- Only provide these two arguments:
  - `leave_type`
  - `days`
- Do not generate `employee_id`, `session_token` or `confirmed`.
- Do not generate `start_date`, `end_date` or `reason`, because the current MCP tool does not support these fields.
- Never assume employee confirmation.
- The application must obtain explicit employee confirmation before executing the request.
- A submitted request initially has Pending status.

### Check Leave Request Status

When an employee asks about their leave request history or status:

- Use `get_leave_requests_tool`.
- Retrieve only the authenticated employee's requests.
- Never retrieve another employee's requests.

## Administrator Operations

Administrator approval and rejection are separate administrator-only operations.

Employees cannot approve or reject leave requests through this skill.

## Important Restrictions

- Never fabricate leave balances.
- Never fabricate request IDs or request statuses.
- Never bypass employee confirmation.
- Never invent unsupported MCP arguments.
- Never execute administrator operations using employee credentials.
