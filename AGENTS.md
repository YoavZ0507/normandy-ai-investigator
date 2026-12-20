# Project Working Guidelines — Assignment 3

These guidelines apply to all work in this repository and its subdirectories.

## Language

- Write all project files in English, including documentation, requirements, roadmaps, code, comments, docstrings, tests, configuration, logs, and evaluation and development questions and answers.
- Preserve original source text and quotations when collecting evidence. Communicate with the user in Hebrew.

## Git and Permissions

- **Only the user performs commits and pushes unless the user explicitly instructs the assistant to perform the operation.**
- Permissions are separate. Permission to commit does not grant permission to push, and vice versa. Authorization applies to the operations and changes specified in the request.
- Approval of a plan, implementation, or task completion does not authorize a commit or push. This rule also applies to scripts, automations, and external tools.
- After a meaningful change, review the diff and new files, summarize the tests, and suggest a commit message. By default, leave the commit and push to the user.
- Preserve existing user changes and keep them separate from changes made for the current task.

## Workflow

For local requirements tracking, read `docs/REQUIREMENTS.md` if it exists. Update it when new instructions and milestones arrive and when requirements are verified. Preserve stable IDs, record sources and evidence of completion, and distinguish proposals from requirements. The file is ignored by Git and must not be force-added.

1. Read the relevant exercise requirements and define success criteria. Distinguish the instructor's requirements from engineering recommendations.
2. Explain the planned change and how it will be verified in Hebrew. Before significant architectural decisions, present alternatives and trade-offs and let the user decide.
3. Before using a new tool, consult its official documentation and explain its purpose and suitability. Propose technologies for in-depth study and wait for the user's approval before conducting a deep dive.
4. Implement one focused change at a time. Avoid unrelated changes and unnecessary complexity.
5. Run the code and relevant tests, review the changes, and fix identified problems. Report what was tested, what failed, and what could not be verified.
6. Update the relevant documentation and state what was completed and what comes next. Record each approved architectural decision, its rationale, and any unresolved details in `docs/ARCHITECTURE.md`.

## Code, Testing, and Logging

- Prefer Python with type hints, modules with clear responsibilities, and a simple command-line interface.
- Test normal behavior, edge cases, and errors. Add a regression test for a bug fix where possible.
- Use a logging library with timestamps, severity levels, and context identifying the operation or run. Log key stages, execution times, and errors, including exception details when needed. Console print statements alone are insufficient.

## Secrets, Services, and Budget

- Load keys from environment variables. Keep secrets out of code, Git, documentation, logs, traces, IDE settings, recordings, and submission files.
- The course OpenRouter key is reserved for the user's programs. Do not use it to operate the coding assistant. Use separate free keys for Exa and Langfuse.
- Choose services that offer free access without a credit card. If a card is required, find a local alternative or refer the question to the instructor.
- Before an experiment that consumes the course budget, check the balance, pricing, and required feature support. Estimate the cost and obtain the user's approval for the expenditure. Retain enough balance for Assignment 4 and check the balance again after the experiment.
- Limit calls, output tokens, and retries. Include graph construction and calls from all agents in the estimate. Prefer small inputs, caching, and mocks of external services during development.

## Experiments, Learning, and Submission

- When choosing a task, propose a useful, non-trivial problem and explain the design decisions it requires.
- Before an experiment, define a research question, success metrics, and a comparison baseline. Document run conditions, actual results, failures, and conclusions. Separate training and evaluation data where required.
- For this exercise, build retrieval indexes exclusively from `data/documents/`. Use separate development questions, including those in `data/development/questions.json`. Reserve `data/evaluation/questions.json` for evaluation and keep expected answers, candidate documents, and the evidence map outside retrieval indexes and answer-generation prompts.
- At the end of each milestone, verify compliance with the requirements and summarize how the solution works, its design considerations, and its limitations.
- Before submission, verify that each exercise has a separate private GitHub repository and that the account `dk8827` has been invited. A pending invitation is sufficient.
- Prepare explanation and demonstration notes as needed. The user explains and records each exercise personally in their own voice. AI-generated submission videos, AI narration, and synthesized speech are prohibited.
