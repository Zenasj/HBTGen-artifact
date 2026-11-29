You are given compiler-interface invocation snippets from PyTorch issues whose model definitions belong to the same cluster. Extract a reusable invocation pattern from the snippets.

Describe the compiler entry points, backend and mode choices, configuration parameters, input handling, and eager-versus-compiled comparison that recur in the group. Keep alternatives as explicit placeholders with the constraints required for valid combinations. Preserve uncommon but shared bug-triggering conditions. If the snippets disagree, distinguish the alternatives instead of inventing a common call.

Return a concise Markdown pattern containing the shared invocation structure, configurable choices, and compatibility constraints. Do not copy an entire issue, generate a model definition, or write a complete test script. Use only PyTorch interfaces supported by the supplied snippets.
