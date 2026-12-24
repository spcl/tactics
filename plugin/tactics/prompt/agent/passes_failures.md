## When something fails

- A pass that fails, or that makes the program wrong, names itself. Do not resend it unchanged.
- A refusal (4xx) grades nothing and names what was expected next to what arrived. `judge_fault: true`, or a 500
  saying `score failed`, means the judge failed and your passes did not: retry once.
- Your passes survive a timeout, a 503 and a judge fault. A call that ran out of time keeps what it built and
  measured, so calling it again goes on from there. `applied_moves` lists what the program holds.
