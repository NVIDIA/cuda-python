# Test authorship markers

Read this before you add a unit test or materially change one. The root
[`AGENTS.md`](../../AGENTS.md) holds the summary.

Use pytest markers to make the provenance of newly added unit tests explicit.
Keep this provenance system minimal: choose from only these three markers.
Place the marker immediately above each test function. A class-level marker is
acceptable only when every test method in the class has the same provenance.
Do not use module-level `pytestmark` for authorship provenance; it is too easy
to miss in large files and makes later per-test provenance changes ambiguous.

- `@pytest.mark.agent_authored(model="<model>")`: the test was authored by an
  agent and has not yet been materially reviewed or rewritten by a human.
  Agents must add this marker when generating new unit tests, for example:

  ```python
  import pytest


  @pytest.mark.agent_authored(model="gpt-5.5")
  def test_something(): ...
  ```

- `@pytest.mark.human_reviewed`: a human has materially reviewed or rewritten
  an agent-authored test. Prefer replacing
  `@pytest.mark.agent_authored(model="<model>")` with this marker instead of
  keeping both.
- `@pytest.mark.human_authored`: the test was authored by a human, or
  rewritten enough that the authorship is primarily human.

Use at most one authorship marker per test. Treat missing markers as legacy or
unknown provenance, not as implicit `@pytest.mark.human_authored`. Because
these are pytest markers, tests can be selected with `pytest -m`, for example
`pytest -m agent_authored`.

When an agent notices a human adding a new test or materially modifying an
existing test, suggest adding `@pytest.mark.human_authored` or replacing
`@pytest.mark.agent_authored(model="<model>")` with
`@pytest.mark.human_reviewed` as appropriate.
