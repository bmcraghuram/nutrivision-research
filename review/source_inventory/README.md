# NutriVision source text screening

Snapshot: `b2d3b2a8093923acdb0212f9b5f2f7d74d26548b`.

All 125 tracked Python source files were retrieved and checked against their Git blob identities. The inventory lists source lines, definitions and potential review cues. [Files 1–18](part_000.json) · [Files 19–36](part_018.json) · [Files 37–54](part_036.json) · [Files 55–72](part_054.json) · [Files 73–90](part_072.json) · [Files 91–108](part_090.json) · [Files 109–125](part_108.json).

This is lexical screening, not a complete semantic or security audit. Model and optimizer checkpoint deserialization appears in the frozen training/reconstruction workflow, so only trusted, verified local artifacts should be loaded. Dataset acquisition, verification and service code contains network calls and selected exception-handling paths; these are contextual review candidates, not verified defects. Existing execution receipts remain authoritative. The separate notebook runner performs actual compilation and execution in an authorized Python environment; no private hosted compute was provisioned.
