# Code review

Report findings first, ordered by severity, with file and line references. If
there are no findings, say so and name any residual risks.

For every memory-access finding, give one concrete caller example. Identify the
input or resource, how it reaches the invalid access, and the API guarantee or
trust boundary that fails. Include relevant lifetime and ordering details. A
source trace is sufficient. Say whether you observed the failure or inferred it
from the code.

Apply the [runtime trust model](../../AGENTS.md#runtime-trust-model) when judging reachability.
For the concrete example, identify whether the caller, the library, or the
surrounding application owns the guarantee at issue.

Rate how readily the trigger arises under the API's documented behavior and
established usage.

- **Likely** means a common supported operation or frequent caller mistake can
  trigger the failure.
- **Plausible** means a realistic scenario reaches it with a less common input,
  lifetime, or ordering. This includes narrow races between supported operations
  and inputs an untrusted party controls at a boundary the API is expected to
  enforce.
- **Very unlikely under normal use** means the only known triggers require
  contrived inputs, unusual callback behavior, or an atypical violation of a
  documented caller responsibility.
- **Unknown** means the evidence leaves reachability in real use unclear.

Omit very unlikely cases from findings and residual-risk summaries. Investigate
unknown reachability before presenting a finding. Use both realistic likelihood
and caller impact to assign severity.
